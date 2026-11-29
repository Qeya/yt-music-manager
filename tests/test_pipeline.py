"""Unit and integration tests for the YT Music Manager pipeline."""

from __future__ import annotations

import json
import math
import shutil
import subprocess
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.io import wavfile

from yt_music_manager.audio import GenerationConfig
from yt_music_manager.cli import _format_title, build_parser
from yt_music_manager.presets import (
    PRESETS,
    format_description_header,
    format_duration_phrase,
    get_preset,
)
from yt_music_manager.shorts import ShortResult, build_short_bundle, format_mix_length_label
from yt_music_manager.symbolic import SongSpec, SymbolicMusicGenerator, compose_song_midi
from yt_music_manager.thumbnails import (
    ThumbnailCandidate,
    build_contact_sheet,
    detect_cat_box,
    has_unwanted_text,
    make_fallback_cat_placeholder,
    next_pool_image,
    pick_from_preview,
    render_thumbnail,
)
from yt_music_manager.video import (
    TrackInput,
    build_video_bundle,
    format_chapters_description,
    format_timestamp,
    stitch_tracks_crossfade,
)
from yt_music_manager.youtube import BRAILLE_BLANK, UploadConfig, build_upload_body, upload_video


def _write_sine_wav(path: Path, freq_hz: float, seconds: float = 4.0, sr: int = 32000) -> Path:
    t = np.linspace(0.0, seconds, int(sr * seconds), endpoint=False, dtype=np.float32)
    wave = 0.25 * np.sin(2.0 * math.pi * freq_hz * t)
    pcm16 = (wave * 32767.0).astype(np.int16)
    path.parent.mkdir(parents=True, exist_ok=True)
    wavfile.write(path, sr, pcm16)
    return path


def test_presets_populated_and_distinct() -> None:
    expected = {"elevator_bossa", "funky_lobby", "late_night_jazz", "lounge_fusion", "ambient_cafe"}
    assert expected.issubset(PRESETS.keys())
    grooves = {p.groove for p in PRESETS.values()}
    assert len(grooves) == 5
    for key, preset in PRESETS.items():
        assert get_preset(key) == preset
        assert preset.vibe_label
        assert preset.description_line
        assert len(preset.liminal_places) >= 3
        assert len(preset.prompts) >= 4
        assert len(preset.tags) >= 4


def test_symbolic_composer_unique_runs_and_midi(tmp_path: Path) -> None:
    preset = get_preset("funky_lobby")
    m1 = compose_song_midi(
        SongSpec(title="track 01", preset=preset, bpm=98.0, key_root=50, lead_program=11, bars=16, seed=111),
        tmp_path / "s1.mid",
    )
    m2 = compose_song_midi(
        SongSpec(title="track 02", preset=preset, bpm=98.0, key_root=50, lead_program=11, bars=16, seed=222),
        tmp_path / "s2.mid",
    )
    assert m1.read_bytes()[:4] == b"MThd"
    assert m1.read_bytes() != m2.read_bytes()

    g1 = SymbolicMusicGenerator()
    g2 = SymbolicMusicGenerator()
    assert g1.base_seed != g2.base_seed
    assert g1.crossfade_seconds == 8.0


def test_thumbnail_stretch_focus_crt_and_ocr_helpers(tmp_path: Path) -> None:
    src = Image.new("RGB", (600, 800), (140, 120, 100))
    wide_src = Image.new("RGB", (1200, 600), (100, 120, 140))
    out_clean = render_thumbnail(src, tmp_path / "clean.jpg", fit_mode="stretch", style="clean")
    out_funny = render_thumbnail(wide_src, tmp_path / "funny.jpg", fit_mode="funny-stretch", style="clean", focus_x=0.8)
    out_crt = render_thumbnail(src, tmp_path / "crt.jpg", fit_mode="cover", style="crt", label="CAM 01")

    for path in (out_clean, out_funny, out_crt):
        with Image.open(path) as im:
            assert im.size == (1920, 1080)

    assert has_unwanted_text("MEME TEXT HERE")
    assert has_unwanted_text("WATERMARK")
    assert not has_unwanted_text("cat")
    assert not has_unwanted_text("")

    raw = tmp_path / "raw.jpg"
    src.save(raw)
    sheet = build_contact_sheet(
        [ThumbnailCandidate(index=1, source="test", url="http://x", raw_path=raw, rendered_path=out_clean, width=600, height=800)],
        tmp_path / "sheet.jpg",
    )
    assert sheet is not None and sheet.exists()


def test_vision_cat_detector_rejects_hidden_box_cat() -> None:
    sample_cat = Path("assets/cat_preview/raw/cat_01.jpg")
    hidden_box = Path("output/tape_01/thumbnail.jpg")
    if sample_cat.exists() and hidden_box.exists():
        ran1, box1 = detect_cat_box(sample_cat)
        ran2, box2 = detect_cat_box(hidden_box)
        if ran1 and ran2:
            assert box1 is not None and box1.area > 0.2
            assert box2 is None


def test_curated_cat_pool_pick_and_pop(tmp_path: Path) -> None:
    preview_raw = tmp_path / "preview" / "raw"
    preview_raw.mkdir(parents=True)
    Image.new("RGB", (400, 500), (200, 100, 50)).save(preview_raw / "cat_01.jpg")
    Image.new("RGB", (400, 500), (50, 100, 200)).save(preview_raw / "cat_03.jpg")

    pool_dir = tmp_path / "pool"
    copied = pick_from_preview(tmp_path / "preview", [1, 3, 99], pool_dir)
    assert len(copied) == 2

    first = next_pool_image(pool_dir)
    second = next_pool_image(pool_dir)
    third = next_pool_image(pool_dir)
    assert first is not None and second is not None and first != second
    assert third is None


def test_stitch_motion_mp4_and_short_funnel(tmp_path: Path) -> None:
    tracks = [
        TrackInput(path=_write_sine_wav(tmp_path / "t1.wav", 220.0, seconds=10.0), title="track 01"),
        TrackInput(path=_write_sine_wav(tmp_path / "t2.wav", 330.0, seconds=10.0), title="track 02"),
        TrackInput(path=_write_sine_wav(tmp_path / "t3.wav", 440.0, seconds=10.0), title="track 03"),
    ]
    master_wav, chapters, duration = stitch_tracks_crossfade(
        tracks,
        tmp_path / "master.wav",
        crossfade_seconds=4.0,
        fade_in_seconds=0.5,
        fade_out_seconds=0.5,
    )
    assert master_wav.exists()
    assert abs(duration - 22.0) < 0.05
    assert [c.timestamp for c in chapters] == ["00:00", "00:06", "00:12"]
    assert format_timestamp(3665) == "1:01:05"
    assert "00:06 track 02" in format_chapters_description(chapters)

    thumb = make_fallback_cat_placeholder(tmp_path / "thumb.jpg")
    preset = get_preset("funky_lobby")
    title = _format_title("tape_01", preset, blank_title=False, custom_title="", place="floor 4")
    assert title == "tape_01 // lobby funk · floor 4"

    bundle = build_video_bundle(
        tracks,
        thumb,
        tmp_path / "out",
        video_name="tape_01",
        title=title,
        description_header=preset.description_line,
        playlist_name=preset.vibe_label,
        tags=list(preset.tags),
        crossfade_seconds=4.0,
        visual_mode="motion",
    )
    assert bundle.video_path.exists() and bundle.video_path.stat().st_size > 1000
    meta = json.loads(bundle.metadata_path.read_text(encoding="utf-8"))
    assert meta["title"] == "tape_01 // lobby funk · floor 4"
    assert meta["description"].startswith(preset.format_description_line(bundle.duration_seconds))
    assert "smooth 70s rhodes, lobby funk & laid-back background groove." in meta["description"]
    assert meta["playlist_name"] == "lobby funk"
    assert len(meta["chapters"]) == 3

    short_res = build_short_bundle(
        [t.path for t in tracks],
        thumb,
        tmp_path / "shorts",
        short_name="tape_01_short",
        title=title,
        full_mix_title=title,
        tags=list(preset.tags),
        clip_seconds=8.0,
        mix_duration_seconds=2700.0,
    )
    assert short_res.video_path.exists() and short_res.poster_path.exists()
    short_meta = json.loads(short_res.metadata_path.read_text(encoding="utf-8"))
    assert "full 45m mix:" in short_meta["description"]
    assert format_mix_length_label(2700) == "45m"
    assert format_mix_length_label(3600) == "1h"
    assert format_mix_length_label(3851) == "1h"
    assert format_mix_length_label(1800) == "30m"
    assert format_mix_length_label(5400) == "1.5h"
    assert format_mix_length_label(7200) == "2h"
    assert format_mix_length_label(None) == ""
    ffprobe = shutil.which("ffprobe")
    if ffprobe:
        probe_main = subprocess.run(
            [ffprobe, "-v", "error", "-show_entries", "format=duration", "-of", "default=nw=1:nk=1", str(bundle.video_path)],
            capture_output=True,
            text=True,
            check=True,
        )
        assert abs(float(probe_main.stdout.strip()) - bundle.duration_seconds) < 0.6

        probe_short = subprocess.run(
            [ffprobe, "-v", "error", "-show_entries", "stream=width,height", "-of", "csv=p=0", str(short_res.video_path)],
            capture_output=True,
            text=True,
            check=True,
        )
        assert "1080,1920" in probe_short.stdout


def test_youtube_dry_run_and_blank_title(tmp_path: Path) -> None:
    fake_video = tmp_path / "mix.mp4"
    fake_video.write_bytes(b"fake-mp4")

    blank_body = build_upload_body(UploadConfig(video_path=fake_video, title=""))
    assert blank_body["snippet"]["title"] == BRAILLE_BLANK

    res = upload_video(
        UploadConfig(
            video_path=fake_video,
            title="tape_01 // lobby funk · floor 4",
            description="1 hour of smooth 70s rhodes",
            tags=("lobby funk",),
            playlist_name="lobby funk",
            privacy_status="private",
        ),
        dry_run=True,
    )
    assert res.dry_run is True
    assert res.video_id is None
    assert res.payload["status"]["privacyStatus"] == "private"


def test_generation_config_and_cli_defaults() -> None:
    cfg = GenerationConfig()
    assert cfg.batch_size == 4
    assert cfg.crossfade_seconds == 8.0

    args = build_parser().parse_args(["run"])
    assert args.backend == "symbolic"
    assert args.preset == "random"
    assert args.fit == "funny-stretch"
    assert args.visual_mode == "motion"
    assert args.crossfade_seconds == 8.0
    assert args.no_short is False


def test_dynamic_duration_formatting() -> None:
    # 1. format_duration_phrase
    assert format_duration_phrase(None) == ""
    assert format_duration_phrase(0) == ""
    assert format_duration_phrase(30) == "30 seconds"
    assert format_duration_phrase(60) == "1 minute"
    assert format_duration_phrase(1800) == "30 minutes"
    assert format_duration_phrase(2700) == "45 minutes"
    assert format_duration_phrase(2813.56) == "47 minutes"
    assert format_duration_phrase(3600) == "1 hour"
    assert format_duration_phrase(3851) == "1 hour"
    assert format_duration_phrase(5400) == "1.5 hours"
    assert format_duration_phrase(7200) == "2 hours"

    # 2. format_description_header
    assert format_description_header("", 2700) == ""
    assert (
        format_description_header("1 hour of warm 1970s rhodes, bossa nova & chill elevator jazz.", 2700)
        == "45 minutes of warm 1970s rhodes, bossa nova & chill elevator jazz."
    )
    assert (
        format_description_header("1h of warm 1970s rhodes", 2700)
        == "45 minutes of warm 1970s rhodes"
    )
    assert (
        format_description_header("{duration} of warm 1970s rhodes", 2700)
        == "45 minutes of warm 1970s rhodes"
    )
    assert (
        format_description_header("1 hour of quiet cafe piano", 3600)
        == "1 hour of quiet cafe piano"
    )
    assert (
        format_description_header("1 hour of quiet cafe piano", 5400)
        == "1.5 hours of quiet cafe piano"
    )
    assert format_description_header("Custom title unchanged", 2700) == "Custom title unchanged"

    # 3. preset.format_description_line
    preset = get_preset("elevator_bossa")
    assert preset.format_description_line(None) == preset.description_line
    assert preset.format_description_line(2700).startswith("45 minutes of warm 1970s rhodes")
    assert preset.format_description_line(3600).startswith("1 hour of warm 1970s rhodes")
    assert preset.format_description_line(5400).startswith("1.5 hours of warm 1970s rhodes")
    assert preset.format_description_line(7200).startswith("2 hours of warm 1970s rhodes")
