"""Experiment: stretch N unique AI tracks into a longer cohesive lounge mix via subtle analog tape variations.

Instead of generating 150 unrelated 28s fragments, real background/elevator mixes often
reprise musical themes. This script takes a folder of unique generated WAVs and creates
gentle tape-warmth / slight pitch+tempo / low-pass variants so 15-20 min of unique AI music
can cleanly fill 60 minutes without sounding repetitive or robotic.
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
from pathlib import Path

from yt_music_manager.video import TrackInput, build_video_bundle


def create_tape_variant(src_wav: Path, dest_wav: Path, *, mode: str) -> Path:
    """Create a subtle analog variation of a WAV track using FFmpeg audio filters."""
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError("ffmpeg binary not found in PATH.")

    if mode == "warm_tape":
        # Slightly slower (-3% speed & pitch) + gentle warm low-pass filter
        af = "asetrate=32000*0.97,aresample=44100,lowpass=f=4800"
    elif mode == "bright_room":
        # Subtle room echo + gentle high-shelf sheen
        af = "aresample=44100,aecho=0.8:0.88:45:0.18"
    else:
        af = "aresample=44100"

    dest_wav.parent.mkdir(parents=True, exist_ok=True)
    proc = subprocess.run(
        [ffmpeg, "-y", "-i", str(src_wav), "-af", af, str(dest_wav)],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"ffmpeg filter failed: {proc.stderr[-500:]}")
    return dest_wav


def main() -> None:
    parser = argparse.ArgumentParser(description="Build an extended cohesive mix from fewer unique AI clips")
    parser.add_argument("--clips-dir", required=True)
    parser.add_argument("--thumbnail", required=True)
    parser.add_argument("--target-minutes", type=float, default=60.0)
    parser.add_argument("--out-dir", default="experiments/out/motif_remix")
    args = parser.parse_args()

    base_wavs = sorted(Path(args.clips_dir).glob("*.wav"))
    if not base_wavs:
        raise SystemExit(f"No .wav files found in {args.clips_dir}")

    out_dir = Path(args.out_dir)
    var_dir = out_dir / "variants"
    modes = ["original", "warm_tape", "bright_room"]

    tracks: list[TrackInput] = []
    idx = 0
    approx_sec = 0.0
    target_sec = args.target_minutes * 60.0

    while approx_sec < target_sec:
        base = base_wavs[idx % len(base_wavs)]
        mode = modes[(idx // len(base_wavs)) % len(modes)]
        if mode == "original":
            clip_path = base
        else:
            clip_path = var_dir / f"var_{idx + 1:03d}_{mode}.wav"
            if not clip_path.exists():
                create_tape_variant(base, clip_path, mode=mode)
        tracks.append(TrackInput(path=clip_path, title=f"track {idx + 1:02d}"))
        idx += 1
        approx_sec += 24.0  # approximate net length after 4s crossfade

    bundle = build_video_bundle(
        tracks,
        Path(args.thumbnail),
        out_dir,
        video_name="remix_preview",
        title="tape 01",
    )
    print(f"Built {bundle.video_path} ({bundle.duration_seconds:.1f}s, {len(tracks)} tracks from {len(base_wavs)} unique stems)")


if __name__ == "__main__":
    main()
