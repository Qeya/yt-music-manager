"""Local AI music generation via MusicGen on Apple Silicon MPS / CPU."""

from __future__ import annotations

import gc
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np
import torch
from scipy.io import wavfile
from transformers import AutoProcessor, MusicgenForConditionalGeneration

from yt_music_manager.presets import StationPreset, get_preset
from yt_music_manager.video import TrackInput

DEFAULT_MODEL_ID = "facebook/musicgen-small"
# MusicGen generates ~50 autoregressive frames per second of audio;
# ~1500 tokens (~30s) is the native window of musicgen-small.
TOKENS_PER_SECOND = 50
MAX_NATIVE_CLIP_SECONDS = 30.0


@dataclass(frozen=True)
class GenerationConfig:
    """Configuration for generating a batch of instrumental tracks."""

    model_id: str = DEFAULT_MODEL_ID
    clip_seconds: float = 28.0
    crossfade_seconds: float = 8.0
    batch_size: int = 4
    guidance_scale: float = 3.0
    temperature: float = 1.0
    top_k: int = 250
    device: str = "auto"


def resolve_device(requested: str = "auto") -> torch.device:
    """Choose the best available PyTorch device (MPS -> CUDA -> CPU)."""
    if requested != "auto":
        return torch.device(requested)
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


class LocalMusicGenerator:
    """Generates smooth instrumental tracks locally using MusicGen."""

    def __init__(self, config: GenerationConfig | None = None) -> None:
        self.config = config or GenerationConfig()
        self.device = resolve_device(self.config.device)
        self._dtype = torch.float16 if self.device.type in {"mps", "cuda"} else torch.float32
        self._processor = None
        self._model = None

    def load(self) -> None:
        """Load the processor and model weights into device memory once."""
        if self._model is not None and self._processor is not None:
            return
        self._processor = AutoProcessor.from_pretrained(self.config.model_id)
        try:
            self._model = MusicgenForConditionalGeneration.from_pretrained(
                self.config.model_id,
                dtype=self._dtype,
            ).to(self.device)
        except TypeError:
            self._model = MusicgenForConditionalGeneration.from_pretrained(
                self.config.model_id,
                torch_dtype=self._dtype,
            ).to(self.device)
        self._model.eval()

    @property
    def sample_rate(self) -> int:
        if self._model is None:
            self.load()
        assert self._model is not None
        return int(self._model.config.audio_encoder.sampling_rate)

    def generate_batch(
        self,
        prompts: list[str],
        output_paths: list[Path],
        *,
        seconds: float | None = None,
    ) -> tuple[list[Path], float]:
        """Generate multiple WAV clips in parallel on device and return (paths, elapsed_sec)."""
        if len(prompts) != len(output_paths):
            raise ValueError("prompts and output_paths must have identical lengths.")
        if not prompts:
            return [], 0.0

        self.load()
        assert self._processor is not None and self._model is not None

        clip_sec = min(seconds or self.config.clip_seconds, MAX_NATIVE_CLIP_SECONDS)
        max_new_tokens = max(50, int(round(clip_sec * TOKENS_PER_SECOND)))

        inputs = self._processor(
            text=prompts,
            padding=True,
            return_tensors="pt",
        ).to(self.device)

        t0 = time.perf_counter()
        with torch.no_grad():
            audio_values = self._model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=True,
                guidance_scale=self.config.guidance_scale,
                temperature=self.config.temperature,
                top_k=self.config.top_k,
            )
        if self.device.type == "mps":
            torch.mps.synchronize()
        elapsed = time.perf_counter() - t0

        sr = self.sample_rate
        for idx, out_wav in enumerate(output_paths):
            waveform = audio_values[idx, 0].detach().cpu().float().numpy()
            peak = float(np.max(np.abs(waveform))) if waveform.size else 0.0
            if peak > 1e-6:
                waveform = waveform / max(peak, 1.0)
            pcm16 = (np.clip(waveform, -1.0, 1.0) * 32767.0).astype(np.int16)
            out_wav.parent.mkdir(parents=True, exist_ok=True)
            wavfile.write(out_wav, sr, pcm16)

        # Keep unified memory clean across long multi-track runs on 8GB Macs
        del audio_values, inputs
        gc.collect()
        if self.device.type == "mps":
            torch.mps.empty_cache()

        return output_paths, elapsed

    def generate_clip(self, prompt: str, output_wav: Path, *, seconds: float | None = None) -> tuple[Path, float]:
        """Generate a single WAV clip from a text prompt and return (path, elapsed_sec)."""
        paths, elapsed = self.generate_batch([prompt], [output_wav], seconds=seconds)
        return paths[0], elapsed

    def generate_mix_tracks(
        self,
        preset_name: str,
        output_dir: Path,
        *,
        target_minutes: float = 60.0,
        progress_cb: Callable[[int, int, Path, float], None] | None = None,
    ) -> list[TrackInput]:
        """Generate enough tracks in parallel batches to reach target_minutes after crossfades."""
        preset: StationPreset = get_preset(preset_name)
        target_seconds = max(10.0, target_minutes * 60.0)
        clip_sec = min(self.config.clip_seconds, MAX_NATIVE_CLIP_SECONDS)
        effective_step = max(5.0, clip_sec - self.config.crossfade_seconds)

        if target_seconds <= clip_sec:
            num_tracks = 1
            per_clip_sec = target_seconds
        else:
            num_tracks = 1 + math.ceil((target_seconds - clip_sec) / effective_step)
            per_clip_sec = clip_sec

        output_dir.mkdir(parents=True, exist_ok=True)
        batch_size = max(1, self.config.batch_size)
        tracks: list[TrackInput] = []

        for start in range(0, num_tracks, batch_size):
            end = min(start + batch_size, num_tracks)
            batch_prompts = [preset.prompts[i % len(preset.prompts)] for i in range(start, end)]
            batch_paths = [output_dir / f"track_{i + 1:03d}.wav" for i in range(start, end)]
            _, elapsed = self.generate_batch(batch_prompts, batch_paths, seconds=per_clip_sec)
            per_item_sec = elapsed / len(batch_paths)

            for offset, (wav_path, prompt) in enumerate(zip(batch_paths, batch_prompts)):
                idx = start + offset
                tracks.append(
                    TrackInput(
                        path=wav_path,
                        title=f"track {idx + 1:02d}",
                        prompt=prompt,
                    )
                )
                if progress_cb is not None:
                    progress_cb(idx + 1, num_tracks, wav_path, per_item_sec)

        return tracks
