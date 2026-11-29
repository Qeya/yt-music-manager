"""Generate 9:16 vertical YouTube Shorts from a full mix + wide cat thumbnail."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter, ImageFont
from scipy.io import wavfile

from yt_music_manager.video import (
    TARGET_SAMPLE_RATE,
    _load_wav_stereo_float,
    _normalize_rms,
    _to_pcm16_bytes,
    render_progress_bar_video,
)

SHORT_SIZE = (1080, 1920)


@dataclass(frozen=True)
class ShortResult:
    """Artifacts generated for a YouTube Short funnel video."""

    video_path: Path
    metadata_path: Path
    poster_path: Path
    duration_seconds: float


def _load_font(size: int) -> ImageFont.ImageFont | ImageFont.FreeTypeFont:
    for candidate in (
        "/System/Library/Fonts/SFNSMono.ttf",
        "/System/Library/Fonts/Menlo.ttc",
        "/System/Library/Fonts/Helvetica.ttc",
    ):
        if Path(candidate).exists():
            try:
                return ImageFont.truetype(candidate, size=size)
            except OSError:
                continue
    return ImageFont.load_default()


def extract_short_audio_clip(
    source_wavs: list[Path],
    output_wav: Path,
    *,
    clip_seconds: float = 25.0,
) -> tuple[Path, float]:
    """Select the punchiest ~25s groove segment from source_wavs with smooth fades."""
    if not source_wavs:
        raise ValueError("No source WAV files provided for Short extraction.")

    best_audio: np.ndarray | None = None
    best_rms = -1.0
    target_samples = int(round(clip_seconds * TARGET_SAMPLE_RATE))

    for wav_path in source_wavs[:6]:
        audio = _normalize_rms(_load_wav_stereo_float(wav_path, target_sr=TARGET_SAMPLE_RATE))
        if audio.shape[0] > target_samples:
            # Skip first 4s intro and scan midpoint for a rich groove pocket
            start = min(audio.shape[0] - target_samples, max(0, (audio.shape[0] - target_samples) // 2))
            segment = audio[start : start + target_samples]
        else:
            segment = audio
        rms = float(np.sqrt(np.mean(np.square(segment), dtype=np.float64)))
        if rms > best_rms:
            best_rms = rms
            best_audio = segment

    assert best_audio is not None
    fi = min(int(round(0.8 * TARGET_SAMPLE_RATE)), best_audio.shape[0] // 4)
    fo = min(int(round(1.8 * TARGET_SAMPLE_RATE)), best_audio.shape[0] // 3)
    out = best_audio.copy()
    if fi > 0:
        out[:fi] *= np.sin(np.linspace(0.0, math.pi / 2.0, fi, dtype=np.float32))[:, None]
    if fo > 0:
        out[-fo:] *= np.cos(np.linspace(0.0, math.pi / 2.0, fo, dtype=np.float32))[:, None]

    output_wav.parent.mkdir(parents=True, exist_ok=True)
    pcm = np.frombuffer(_to_pcm16_bytes(out), dtype="<i2").reshape(-1, 2)
    wavfile.write(output_wav, TARGET_SAMPLE_RATE, pcm)
    return output_wav, out.shape[0] / TARGET_SAMPLE_RATE


def format_mix_length_label(seconds: float | None) -> str:
    """Format duration in seconds into a friendly label like '1h', '30m', '1.5h', etc."""
    if seconds is None or seconds <= 0:
        return ""
    minutes = round(seconds / 60.0)
    if 55 <= minutes <= 65:
        return "1h"
    if minutes >= 66:
        hours = minutes / 60.0
        if hours.is_integer():
            return f"{int(hours)}h"
        if abs(minutes - round(hours) * 60) <= 4:
            return f"{int(round(hours))}h"
        half_h = round(hours * 2) / 2
        if abs(minutes - half_h * 60) <= 4:
            return f"{half_h:.1f}h"
        return f"{hours:.1f}h"
    if minutes > 0:
        return f"{int(minutes)}m"
    return ""


def _estimate_source_wavs_duration(wav_paths: list[Path]) -> float | None:
    """Sum duration of source WAV files using wave header inspection."""
    import wave

    total = 0.0
    for p in wav_paths:
        try:
            with wave.open(str(p), "rb") as wf:
                frames = wf.getnframes()
                rate = wf.getframerate()
                if rate > 0:
                    total += frames / float(rate)
        except Exception:
            continue
    return total if total > 0 else None


def render_short_poster(
    thumbnail_path: Path,
    output_path: Path,
    *,
    top_caption: str,
    bottom_caption: str = "full mix on channel",
) -> Path:
    """Compose a 1080x1920 vertical frame: blurred cat backdrop + centered wide cat + minimal captions."""
    w, h = SHORT_SIZE
    with Image.open(thumbnail_path) as im:
        thumb = im.convert("RGB")

    # Blurred darkened vertical backdrop from the cat image
    bg = thumb.resize((w, h), Image.Resampling.LANCZOS).filter(ImageFilter.GaussianBlur(radius=34))
    bg = ImageEnhance.Brightness(bg).enhance(0.42)

    # Center-placed wide cat (keeps the iconic 16:9 squashed ratio intact!)
    fg_h = int(round(w * 9 / 16))  # 608px tall
    fg = thumb.resize((w, fg_h), Image.Resampling.LANCZOS)
    y_top = (h - fg_h) // 2
    bg.paste(fg, (0, y_top))

    draw = ImageDraw.Draw(bg)
    font_size = 38
    font_top = _load_font(font_size)
    while top_caption.strip() and font_size > 22:
        bbox = draw.textbbox((0, 0), top_caption, font=font_top)
        if (bbox[2] - bbox[0]) <= w - 96:
            break
        font_size -= 2
        font_top = _load_font(font_size)
    font_bot = _load_font(28)

    if top_caption.strip():
        bbox = draw.textbbox((0, 0), top_caption, font=font_top)
        tw = bbox[2] - bbox[0]
        draw.text(((w - tw) // 2, y_top - 110), top_caption, font=font_top, fill=(238, 238, 230))

    if bottom_caption.strip():
        bbox = draw.textbbox((0, 0), bottom_caption, font=font_bot)
        bw = bbox[2] - bbox[0]
        draw.text(((w - bw) // 2, y_top + fg_h + 72), bottom_caption, font=font_bot, fill=(195, 195, 185))

    output_path.parent.mkdir(parents=True, exist_ok=True)
    bg.save(output_path, format="JPEG", quality=92)
    return output_path


def build_short_bundle(
    source_wavs: list[Path],
    thumbnail_path: Path,
    shorts_dir: Path,
    *,
    short_name: str,
    title: str,
    full_mix_title: str,
    tags: list[str] | None = None,
    clip_seconds: float = 25.0,
    mix_duration_seconds: float | None = None,
    bottom_caption: str | None = None,
) -> ShortResult:
    """Build a 9:16 vertical Short MP4 (with progress bar) and YouTube upload metadata JSON."""
    shorts_dir.mkdir(parents=True, exist_ok=True)
    poster_path = shorts_dir / f"{short_name}_poster.jpg"
    short_wav = shorts_dir / f"{short_name}.wav"
    short_mp4 = shorts_dir / f"{short_name}.mp4"
    meta_json = shorts_dir / f"{short_name}_metadata.json"

    if mix_duration_seconds is None and source_wavs:
        mix_duration_seconds = _estimate_source_wavs_duration(source_wavs)

    duration_label = format_mix_length_label(mix_duration_seconds)
    mix_label = f"full {duration_label} mix" if duration_label else "full mix"
    bot_caption = bottom_caption if bottom_caption is not None else f"{mix_label} on channel"

    render_short_poster(thumbnail_path, poster_path, top_caption=full_mix_title, bottom_caption=bot_caption)
    _, dur_sec = extract_short_audio_clip(source_wavs, short_wav, clip_seconds=clip_seconds)

    try:
        render_progress_bar_video(
            poster_path,
            short_wav,
            short_mp4,
            width=SHORT_SIZE[0],
            height=SHORT_SIZE[1],
            bar_x=90,
            bar_y=1288,
            bar_w=900,
            bar_h=4,
            fps=15,
        )
    finally:
        if short_wav.exists():
            short_wav.unlink()

    short_tags = list(dict.fromkeys([*(tags or []), "shorts", "background music"]))
    payload = {
        "title": f"{title} #shorts" if "#shorts" not in title.lower() else title,
        "description": f"{mix_label}: {full_mix_title}\n\n#shorts #jazz #elevator",
        "tags": short_tags,
        "duration_seconds": round(dur_sec, 2),
        "video_path": str(short_mp4),
        "thumbnail_path": str(poster_path),
    }
    meta_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return ShortResult(
        video_path=short_mp4,
        metadata_path=meta_json,
        poster_path=poster_path,
        duration_seconds=dur_sec,
    )
