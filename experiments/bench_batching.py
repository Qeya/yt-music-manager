"""Benchmark MusicGen-Small throughput on Apple Silicon MPS across batch sizes and CFG."""

from __future__ import annotations

import gc
import time
from pathlib import Path

import torch
from scipy.io import wavfile
from transformers import AutoProcessor, MusicgenForConditionalGeneration

from yt_music_manager.presets import get_preset

OUT_DIR = Path("experiments/out/bench_batching")


def run_case(
    model: MusicgenForConditionalGeneration,
    processor: AutoProcessor,
    device: torch.device,
    *,
    label: str,
    prompts: list[str],
    seconds: float = 15.0,
    guidance_scale: float = 3.0,
) -> dict:
    max_new_tokens = int(round(seconds * 50))
    inputs = processor(text=prompts, padding=True, return_tensors="pt").to(device)

    t0 = time.perf_counter()
    with torch.no_grad():
        audio_values = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=True,
            guidance_scale=guidance_scale,
            temperature=1.0,
            top_k=250,
        )
    if device.type == "mps":
        torch.mps.synchronize()
    elapsed = time.perf_counter() - t0

    sr = int(model.config.audio_encoder.sampling_rate)
    batch_size = len(prompts)
    total_audio_sec = batch_size * seconds
    rtf = total_audio_sec / elapsed
    est_hour_min = (3600.0 / rtf) / 60.0

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for i in range(batch_size):
        wav = audio_values[i, 0].detach().cpu().float().numpy()
        peak = max(float(abs(wav).max()), 1.0)
        pcm = (wav / peak * 32767.0).astype("int16")
        wavfile.write(OUT_DIR / f"{label}_{i+1:02d}.wav", sr, pcm)

    del audio_values, inputs
    gc.collect()
    if device.type == "mps":
        torch.mps.empty_cache()

    return {
        "label": label,
        "batch": batch_size,
        "guidance_scale": guidance_scale,
        "clip_sec": seconds,
        "total_audio_sec": total_audio_sec,
        "wall_sec": round(elapsed, 2),
        "audio_per_wall": round(rtf, 3),
        "est_1h_minutes": round(est_hour_min, 1),
    }


def main() -> None:
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    model_id = "facebook/musicgen-small"
    print(f"Benchmarking {model_id} on {device}...")

    processor = AutoProcessor.from_pretrained(model_id)
    model = MusicgenForConditionalGeneration.from_pretrained(model_id, dtype=torch.float16).to(device)
    model.eval()

    prompts = list(get_preset("elevator_bossa").prompts)

    # Short warmup so Metal shader compilation doesn't skew batch=1
    run_case(model, processor, device, label="warmup", prompts=prompts[:1], seconds=2.0, guidance_scale=3.0)

    results = [
        run_case(model, processor, device, label="b1_cfg3", prompts=prompts[:1], seconds=15.0, guidance_scale=3.0),
        run_case(model, processor, device, label="b2_cfg3", prompts=prompts[:2], seconds=15.0, guidance_scale=3.0),
        run_case(model, processor, device, label="b4_cfg3", prompts=prompts[:4], seconds=15.0, guidance_scale=3.0),
        run_case(model, processor, device, label="b4_cfg1", prompts=prompts[:4], seconds=15.0, guidance_scale=1.0),
    ]

    print("\n--- Results ---")
    for r in results:
        print(
            f"{r['label']:10s} | batch={r['batch']} | cfg={r['guidance_scale']} | "
            f"{r['total_audio_sec']:4.0f}s audio in {r['wall_sec']:5.1f}s "
            f"({r['audio_per_wall']:.2f}x RT) -> est 1h mix: {r['est_1h_minutes']} min"
        )


if __name__ == "__main__":
    main()
