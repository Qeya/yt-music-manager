"""Audio mastering, equal-power crossfading, chapter generation, and FFmpeg video assembly."""

from __future__ import annotations

import json
import math
import shutil
import subprocess
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
from scipy.io import wavfile
from scipy.signal import resample_poly

from yt_music_manager.presets import format_description_header

TARGET_SAMPLE_RATE = 44100


@dataclass(frozen=True)
class TrackInput:
    """An input audio clip and its metadata for chapter generation."""

    path: Path
    title: str
    prompt: str = ""


@dataclass(frozen=True)
class ChapterEntry:
    """A timestamped chapter in the stitched mix."""

    index: int
    start_seconds: float
    title: str
    prompt: str = ""

    @property
    def timestamp(self) -> str:
        return format_timestamp(self.start_seconds)


@dataclass(frozen=True)
class BuildResult:
    """Artifacts produced by stitching audio and rendering video."""

    audio_path: Path
    video_path: Path
    metadata_path: Path
    duration_seconds: float
    chapters: list[ChapterEntry]


def format_timestamp(seconds: float) -> str:
    """Format seconds as MM:SS or H:MM:SS for YouTube chapter descriptions."""
    total = max(0, int(round(seconds)))
    hours, rem = divmod(total, 3600)
    minutes, secs = divmod(rem, 60)
    if hours > 0:
        return f"{hours}:{minutes:02d}:{secs:02d}"
    return f"{minutes:02d}:{secs:02d}"


def format_chapters_description(chapters: list[ChapterEntry], header: str = "") -> str:
    """Build a YouTube-compatible chapter list description."""
    lines: list[str] = []
    if header.strip():
        lines.append(header.strip())
        lines.append("")
    for ch in chapters:
        lines.append(f"{ch.timestamp} {ch.title}")
    return "\n".join(lines)


def _load_wav_stereo_float(path: Path, target_sr: int = TARGET_SAMPLE_RATE) -> np.ndarray:
    """Load a WAV file as float32 stereo array of shape (samples, 2) in [-1.0, 1.0]."""
    sr, data = wavfile.read(path)
    if np.issubdtype(data.dtype, np.integer):
        max_val = float(np.iinfo(data.dtype).max)
        audio = data.astype(np.float32) / max_val
    else:
        audio = data.astype(np.float32)

    if audio.ndim == 1:
        audio = np.stack([audio, audio], axis=-1)
    elif audio.shape[1] == 1:
        audio = np.repeat(audio, 2, axis=1)
    elif audio.shape[1] > 2:
        audio = audio[:, :2]

    if sr != target_sr:
        gcd = math.gcd(sr, target_sr)
        up = target_sr // gcd
        down = sr // gcd
        audio = resample_poly(audio, up, down, axis=0).astype(np.float32)

    return np.clip(audio, -1.0, 1.0)


def _normalize_rms(audio: np.ndarray, target_dbfs: float = -18.0, peak_limit_dbfs: float = -1.0) -> np.ndarray:
    """Normalize track loudness by RMS and softly limit peaks to prevent clipping."""
    rms = float(np.sqrt(np.mean(np.square(audio), dtype=np.float64)))
    if rms < 1e-6:
        return audio
    target_rms = 10.0 ** (target_dbfs / 20.0)
    gain = target_rms / rms
    scaled = audio * gain

    peak_limit = 10.0 ** (peak_limit_dbfs / 20.0)
    peak = float(np.max(np.abs(scaled)))
    if peak > peak_limit:
        scaled = scaled * (peak_limit / peak)
    return scaled.astype(np.float32)


def _apply_fade(audio: np.ndarray, fade_in_samples: int = 0, fade_out_samples: int = 0) -> np.ndarray:
    """Apply smooth sine-squared fade-in and fade-out at boundaries."""
    out = audio.copy()
    n = out.shape[0]
    if fade_in_samples > 0:
        fi = min(fade_in_samples, n)
        curve = np.sin(np.linspace(0.0, math.pi / 2.0, fi, dtype=np.float32))[:, None]
        out[:fi] *= curve
    if fade_out_samples > 0:
        fo = min(fade_out_samples, n)
        curve = np.cos(np.linspace(0.0, math.pi / 2.0, fo, dtype=np.float32))[:, None]
        out[-fo:] *= curve
    return out


def _to_pcm16_bytes(audio: np.ndarray) -> bytes:
    """Clip float32 stereo audio to [-0.98, 0.98] and serialize as interleaved PCM16 bytes."""
    clipped = np.clip(audio, -0.98, 0.98)
    return (clipped * 32767.0).astype("<i2").tobytes()


def stitch_tracks_crossfade(
    tracks: list[TrackInput],
    output_wav: Path,
    *,
    crossfade_seconds: float = 8.0,
    fade_in_seconds: float = 2.0,
    fade_out_seconds: float = 5.0,
    sample_rate: int = TARGET_SAMPLE_RATE,
) -> tuple[Path, list[ChapterEntry], float]:
    """Normalize, equal-power crossfade (streaming O(1) RAM), and write mastered stereo WAV."""
    if not tracks:
        raise ValueError("No tracks provided to stitch.")

    requested_xfade = max(0, int(round(crossfade_seconds * sample_rate)))
    fade_in_samples = max(0, int(round(fade_in_seconds * sample_rate)))
    fade_out_samples = max(0, int(round(fade_out_seconds * sample_rate)))

    output_wav.parent.mkdir(parents=True, exist_ok=True)
    chapters: list[ChapterEntry] = []
    total_written_samples = 0

    with wave.open(str(output_wav), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)

        prev = _normalize_rms(_load_wav_stereo_float(tracks[0].path, target_sr=sample_rate))
        prev = _apply_fade(prev, fade_in_samples=fade_in_samples, fade_out_samples=0)
        chapters.append(ChapterEntry(index=1, start_seconds=0.0, title=tracks[0].title, prompt=tracks[0].prompt))

        if len(tracks) == 1:
            prev = _apply_fade(prev, fade_in_samples=0, fade_out_samples=fade_out_samples)
            wf.writeframes(_to_pcm16_bytes(prev))
            total_written_samples = prev.shape[0]
        else:
            # Hold only the un-written tail of the previous clip in memory
            tail_len = min(requested_xfade, prev.shape[0] // 2)
            if tail_len > 0:
                head = prev[:-tail_len]
                tail = prev[-tail_len:]
            else:
                head = prev
                tail = np.zeros((0, 2), dtype=np.float32)

            if head.shape[0] > 0:
                wf.writeframes(_to_pcm16_bytes(head))
                total_written_samples += head.shape[0]

            for idx in range(1, len(tracks)):
                nxt = _normalize_rms(_load_wav_stereo_float(tracks[idx].path, target_sr=sample_rate))
                xfade = min(tail.shape[0], nxt.shape[0] // 2)

                if xfade > 0:
                    start_sec = total_written_samples / sample_rate
                    t = np.linspace(0.0, math.pi / 2.0, xfade, dtype=np.float32)[:, None]
                    # Flush any un-overlapped prefix of tail if nxt was unusually short
                    if tail.shape[0] > xfade:
                        extra = tail[:-xfade]
                        wf.writeframes(_to_pcm16_bytes(extra))
                        total_written_samples += extra.shape[0]
                        start_sec = total_written_samples / sample_rate
                    overlap = tail[-xfade:] * np.cos(t) + nxt[:xfade] * np.sin(t)
                    wf.writeframes(_to_pcm16_bytes(overlap))
                    total_written_samples += overlap.shape[0]
                    rest = nxt[xfade:]
                else:
                    if tail.shape[0] > 0:
                        wf.writeframes(_to_pcm16_bytes(tail))
                        total_written_samples += tail.shape[0]
                    start_sec = total_written_samples / sample_rate
                    rest = nxt

                chapters.append(
                    ChapterEntry(
                        index=idx + 1,
                        start_seconds=start_sec,
                        title=tracks[idx].title,
                        prompt=tracks[idx].prompt,
                    )
                )

                is_last = idx == len(tracks) - 1
                if is_last:
                    rest = _apply_fade(rest, fade_in_samples=0, fade_out_samples=fade_out_samples)
                    if rest.shape[0] > 0:
                        wf.writeframes(_to_pcm16_bytes(rest))
                        total_written_samples += rest.shape[0]
                else:
                    next_tail = min(requested_xfade, rest.shape[0])
                    if next_tail > 0:
                        body = rest[:-next_tail]
                        tail = rest[-next_tail:]
                    else:
                        body = rest
                        tail = np.zeros((0, 2), dtype=np.float32)
                    if body.shape[0] > 0:
                        wf.writeframes(_to_pcm16_bytes(body))
                        total_written_samples += body.shape[0]

    duration_sec = total_written_samples / sample_rate
    return output_wav, chapters, duration_sec


def _wav_duration_seconds(audio_path: Path) -> float | None:
    """Return exact duration of a WAV file in seconds without loading samples."""
    try:
        with wave.open(str(audio_path), "rb") as wf:
            frames = wf.getnframes()
            rate = wf.getframerate()
            return frames / rate if rate > 0 else None
    except wave.Error:
        return None


def render_static_video(
    image_path: Path,
    audio_path: Path,
    output_mp4: Path,
) -> Path:
    """Mux a static 16:9 image and master WAV into a YouTube-ready H.264 MP4 via FFmpeg."""
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError("ffmpeg binary not found in PATH.")

    duration_sec = _wav_duration_seconds(audio_path)
    output_mp4.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        ffmpeg,
        "-y",
        "-loop",
        "1",
        "-framerate",
        "1",
        "-i",
        str(image_path),
        "-i",
        str(audio_path),
        "-c:v",
        "libx264",
        "-tune",
        "stillimage",
        "-preset",
        "ultrafast",
        "-crf",
        "23",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        "-b:a",
        "192k",
        "-movflags",
        "+faststart",
        "-shortest",
    ]
    if duration_sec is not None:
        cmd.extend(["-t", f"{duration_sec:.3f}"])
    cmd.append(str(output_mp4))
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"FFmpeg failed (exit {proc.returncode}): {proc.stderr[-1000:]}")
    return output_mp4


def render_progress_bar_video(
    image_path: Path,
    audio_path: Path,
    output_mp4: Path,
    *,
    width: int = 1920,
    height: int = 1080,
    bar_x: int = 120,
    bar_y: int = 1048,
    bar_w: int = 1680,
    bar_h: int = 4,
    fps: int = 2,
) -> Path:
    """Render a jitter-free rock-steady image with an advancing internal progress bar."""
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError("ffmpeg binary not found in PATH.")

    duration_sec = _wav_duration_seconds(audio_path) or 1.0
    output_mp4.parent.mkdir(parents=True, exist_ok=True)
    filter_complex = (
        f"[0:v]scale={width}:{height}:force_original_aspect_ratio=disable,setsar=1,split[bg][masksrc];"
        f"[bg]drawbox=x={bar_x}:y={bar_y}:w={bar_w}:h={bar_h}:color=white@0.22:t=fill[track];"
        f"[masksrc]crop={bar_x}:{bar_h}:0:{bar_y}[lmask];"
        f"[track][2:v]overlay=x='{bar_x}-{bar_w}+{bar_w}*min(1,t/{duration_sec:.3f})':y={bar_y}:shortest=1[rawbar];"
        f"[rawbar][lmask]overlay=x=0:y={bar_y}[v]"
    )
    cmd = [
        ffmpeg,
        "-y",
        "-loop",
        "1",
        "-r",
        str(fps),
        "-i",
        str(image_path),
        "-i",
        str(audio_path),
        "-f",
        "lavfi",
        "-i",
        f"color=c=0xEAEAE2:s={bar_w}x{bar_h}",
        "-filter_complex",
        filter_complex,
        "-map",
        "[v]",
        "-map",
        "1:a:0",
        "-c:v",
        "libx264",
        "-tune",
        "stillimage",
        "-preset",
        "ultrafast",
        "-crf",
        "23",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        "-b:a",
        "192k",
        "-movflags",
        "+faststart",
        "-shortest",
        "-t",
        f"{duration_sec:.3f}",
        str(output_mp4),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"FFmpeg progress-bar render failed (exit {proc.returncode}): {proc.stderr[-1000:]}")
    return output_mp4


def render_motion_video(
    image_path: Path,
    audio_path: Path,
    output_mp4: Path,
) -> Path:
    """Render a rock-steady wide image with an advancing bottom progress bar."""
    return render_progress_bar_video(image_path, audio_path, output_mp4)


def build_video_bundle(
    tracks: list[TrackInput],
    thumbnail_path: Path,
    output_dir: Path,
    *,
    video_name: str = "archive_mix",
    title: str = "",
    description_header: str = "",
    playlist_name: str = "",
    tags: list[str] | None = None,
    crossfade_seconds: float = 8.0,
    visual_mode: Literal["motion", "static"] = "motion",
) -> BuildResult:
    """Stitch tracks, render MP4, and save YouTube upload metadata JSON alongside it."""
    output_dir.mkdir(parents=True, exist_ok=True)
    master_wav = output_dir / f"{video_name}_master.wav"
    video_mp4 = output_dir / f"{video_name}.mp4"
    metadata_json = output_dir / f"{video_name}_metadata.json"

    _, chapters, duration_sec = stitch_tracks_crossfade(
        tracks,
        master_wav,
        crossfade_seconds=crossfade_seconds,
    )
    if visual_mode == "motion":
        render_motion_video(thumbnail_path, master_wav, video_mp4)
    else:
        render_static_video(thumbnail_path, master_wav, video_mp4)

    header = format_description_header(description_header, duration_sec)
    description = format_chapters_description(chapters, header=header)
    payload = {
        "title": title,
        "description": description,
        "playlist_name": playlist_name,
        "tags": tags or [],
        "duration_seconds": round(duration_sec, 2),
        "thumbnail_path": str(thumbnail_path),
        "video_path": str(video_mp4),
        "chapters": [
            {
                "index": c.index,
                "timestamp": c.timestamp,
                "start_seconds": round(c.start_seconds, 2),
                "title": c.title,
                "prompt": c.prompt,
            }
            for c in chapters
        ],
    }
    metadata_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return BuildResult(
        audio_path=master_wav,
        video_path=video_mp4,
        metadata_path=metadata_json,
        duration_seconds=duration_sec,
        chapters=chapters,
    )
