"""CLI entrypoint for the automated YouTube music synthesis and publishing pipeline."""

from __future__ import annotations

import argparse
import json
import random
import shutil
from pathlib import Path

from dotenv import load_dotenv

from yt_music_manager.presets import PRESETS, StationPreset, get_preset
from yt_music_manager.shorts import build_short_bundle
from yt_music_manager.symbolic import SymbolicMusicGenerator
from yt_music_manager.thumbnails import fetch_and_prepare_cats, fetch_cat_on_spot, render_thumbnail
from yt_music_manager.video import TrackInput, build_video_bundle
from yt_music_manager.youtube import BRAILLE_BLANK, load_upload_config_from_metadata, upload_video


def _next_tape_id(out_root: Path, dry_run: bool = False) -> str:
    """Return an auto-incremented tape_XX identifier stored under out_root/.tape_counter."""
    counter_file = out_root / ".tape_counter"
    current = 0
    if counter_file.exists():
        try:
            current = int(counter_file.read_text(encoding="utf-8").strip())
        except ValueError:
            current = 0
    nxt = current + 1
    if not dry_run:
        out_root.mkdir(parents=True, exist_ok=True)
        counter_file.write_text(str(nxt), encoding="utf-8")
    return f"tape_{nxt:02d}"


def _resolve_preset_key(requested: str) -> str:
    if requested == "random":
        return random.choice(list(PRESETS))
    return requested


def _format_title(
    stamp: str,
    preset: StationPreset,
    *,
    blank_title: bool,
    custom_title: str,
    include_place: bool = True,
    place: str | None = None,
) -> str:
    if blank_title:
        return BRAILLE_BLANK
    if custom_title:
        return custom_title
    if include_place and preset.liminal_places:
        chosen_place = place or random.choice(preset.liminal_places)
        return f"{stamp} // {preset.vibe_label} · {chosen_place}"
    return f"{stamp} // {preset.vibe_label}"


def _cmd_presets(_args: argparse.Namespace) -> int:
    for key, preset in PRESETS.items():
        print(f"- {key:16s} | vibe: {preset.vibe_label:15s} | {preset.description}")
    return 0


def _cmd_preview_cats(args: argparse.Namespace) -> int:
    work_dir = Path(args.out_dir)
    candidates, sheet_path = fetch_and_prepare_cats(
        work_dir,
        desired_clean=args.count,
        max_fetch=max(args.count * 2, 10),
        provider=args.provider,
        fit_mode=args.fit,
        style=args.style,
        ocr_filter=not args.no_ocr,
    )
    accepted = [c for c in candidates if c.accepted]
    rejected = [c for c in candidates if not c.accepted]
    print(f"Accepted: {len(accepted)} | Rejected: {len(rejected)}")
    for c in candidates:
        status = f"OK -> {c.rendered_path}" if c.accepted else f"SKIP ({c.rejected_reason})"
        print(f"  #{c.index:02d} [{c.source}] {status}")
    if sheet_path:
        print(f"Contact sheet: {sheet_path}")
    return 0 if accepted else 1


def _generate_tracks(
    *,
    backend: str,
    preset_key: str,
    out_dir: Path,
    minutes: float,
    crossfade_seconds: float,
    soundfont: str,
    workers: int,
    seed: int | None,
    clip_seconds: float,
    batch_size: int,
    guidance_scale: float,
    device: str,
) -> list[TrackInput]:
    if backend == "symbolic":
        gen = SymbolicMusicGenerator(
            soundfont_path=Path(soundfont) if soundfont else None,
            crossfade_seconds=crossfade_seconds,
            workers=workers,
            seed=seed,
        )
        print(f"Composing & synthesizing ~{minutes}m using SoundFont: {gen.soundfont_path.name} ...")
        return gen.generate_mix_tracks(
            preset_key,
            out_dir,
            target_minutes=minutes,
            progress_cb=lambda i, n, p, sec: print(f"  [{i}/{n}] {p.name} ({sec:.2f}s)"),
        )

    from yt_music_manager.audio import GenerationConfig, LocalMusicGenerator

    mgen = LocalMusicGenerator(
        GenerationConfig(
            clip_seconds=clip_seconds,
            crossfade_seconds=crossfade_seconds,
            batch_size=batch_size,
            guidance_scale=guidance_scale,
            device=device,
        )
    )
    print(f"Loading {mgen.config.model_id} on device={mgen.device} ...")
    return mgen.generate_mix_tracks(
        preset_key,
        out_dir,
        target_minutes=minutes,
        progress_cb=lambda i, n, p, sec: print(f"  [{i}/{n}] {p.name} ({sec:.1f}s)"),
    )


def _cmd_generate_audio(args: argparse.Namespace) -> int:
    preset_key = _resolve_preset_key(args.preset)
    tracks = _generate_tracks(
        backend=args.backend,
        preset_key=preset_key,
        out_dir=Path(args.out_dir),
        minutes=args.minutes,
        crossfade_seconds=args.crossfade_seconds,
        soundfont=args.soundfont,
        workers=args.workers,
        seed=args.seed,
        clip_seconds=args.clip_seconds,
        batch_size=args.batch_size,
        guidance_scale=args.guidance_scale,
        device=args.device,
    )
    manifest = [{"path": str(t.path), "title": t.title, "prompt": t.prompt} for t in tracks]
    manifest_path = Path(args.out_dir) / "tracks_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Saved {len(tracks)} tracks and manifest: {manifest_path}")
    return 0


def _load_tracks_from_dir(clips_dir: Path) -> list[TrackInput]:
    manifest_path = clips_dir / "tracks_manifest.json"
    if manifest_path.exists():
        raw = json.loads(manifest_path.read_text(encoding="utf-8"))
        return [TrackInput(path=Path(item["path"]), title=item["title"], prompt=item.get("prompt", "")) for item in raw]
    wavs = sorted(clips_dir.glob("*.wav"))
    return [TrackInput(path=p, title=f"track {i:02d}") for i, p in enumerate(wavs, start=1)]


def _cmd_build_video(args: argparse.Namespace) -> int:
    preset = get_preset(args.preset)
    tracks = _load_tracks_from_dir(Path(args.clips_dir))
    if not tracks:
        print(f"No tracks found in {args.clips_dir}")
        return 1

    title = _format_title(
        args.archive_id,
        preset,
        blank_title=args.blank_title,
        custom_title=args.title,
        include_place=not args.no_place,
    )
    bundle = build_video_bundle(
        tracks,
        Path(args.thumbnail),
        Path(args.out_dir),
        video_name=args.archive_id,
        title=title,
        description_header=preset.description_line,
        playlist_name="" if args.no_playlist else preset.vibe_label,
        tags=list(preset.tags),
        crossfade_seconds=args.crossfade_seconds,
        visual_mode=args.visual_mode,
    )
    print(f"Rendered video: {bundle.video_path} ({bundle.duration_seconds:.1f}s)")
    print(f"Metadata JSON: {bundle.metadata_path}")
    return 0


def _cmd_make_short(args: argparse.Namespace) -> int:
    preset = get_preset(args.preset)
    tracks = _load_tracks_from_dir(Path(args.clips_dir))
    if not tracks:
        print(f"No tracks found in {args.clips_dir}")
        return 1
    full_title = args.title or f"{args.archive_id} // {preset.vibe_label}"
    res = build_short_bundle(
        [t.path for t in tracks],
        Path(args.thumbnail),
        Path(args.shorts_dir),
        short_name=f"{args.archive_id}_short",
        title=full_title,
        full_mix_title=full_title,
        tags=list(preset.tags),
        clip_seconds=args.seconds,
        mix_duration_seconds=args.mix_duration,
    )
    print(f"Short ready: {res.video_path} ({res.duration_seconds:.1f}s)")
    print(f"Short metadata: {res.metadata_path}")
    return 0


def _cmd_upload(args: argparse.Namespace) -> int:
    cfg = load_upload_config_from_metadata(
        Path(args.metadata),
        blank_title=args.blank_title,
        empty_description=args.empty_description,
        privacy_status=args.privacy,
        client_secret_path=Path(args.client_secret),
        token_path=Path(args.token),
    )
    result = upload_video(
        cfg,
        dry_run=args.dry_run,
        progress_cb=lambda pct: print(f"  Upload progress: {pct}%"),
    )
    if result.dry_run:
        print("DRY RUN — payload that would be uploaded:")
        print(json.dumps(result.payload, indent=2, ensure_ascii=False))
        return 0

    print(f"Uploaded video: {result.url}")
    if result.playlist_id:
        print(f"Added to playlist ID: {result.playlist_id}")
    if result.thumbnail_warning:
        print(f"Warning: {result.thumbnail_warning}")
    if result.playlist_warning:
        print(f"Warning: {result.playlist_warning}")
    return 0


def _cmd_run(args: argparse.Namespace) -> int:
    preset_key = _resolve_preset_key(args.preset)
    preset = get_preset(preset_key)
    out_root = Path(args.out_dir)
    stamp = args.archive_id or _next_tape_id(out_root, dry_run=args.dry_run)
    run_root = Path(args.work_dir) / stamp
    clips_dir = run_root / "clips"
    out_dir = out_root / stamp
    thumb_path = out_dir / "thumbnail.jpg"

    if args.thumbnail:
        from PIL import Image

        with Image.open(args.thumbnail) as im:
            render_thumbnail(im, thumb_path, fit_mode=args.fit, style=args.style)
        print(f"Step 1/5: Rendered provided thumbnail -> {thumb_path}")
    else:
        print("Step 1/5: Fetching a fresh clearly-visible wide cat on the spot...")
        fetch_cat_on_spot(
            thumb_path,
            provider=args.provider,
            fit_mode=args.fit,
            style=args.style,
            ocr_filter=not args.no_ocr,
        )
        print(f"  Thumbnail ready: {thumb_path}")

    print(f"Step 2/5: Generating ~{args.minutes}m of '{preset.vibe_label}' ({args.backend})...")
    tracks = _generate_tracks(
        backend=args.backend,
        preset_key=preset_key,
        out_dir=clips_dir,
        minutes=args.minutes,
        crossfade_seconds=args.crossfade_seconds,
        soundfont=args.soundfont,
        workers=args.workers,
        seed=args.seed,
        clip_seconds=args.clip_seconds,
        batch_size=args.batch_size,
        guidance_scale=args.guidance_scale,
        device=args.device,
    )

    print(f"Step 3/5: Mastering {args.crossfade_seconds:.0f}s crossfades & rendering ({args.visual_mode} mode)...")
    title = _format_title(
        stamp,
        preset,
        blank_title=args.blank_title,
        custom_title=args.title,
        include_place=not args.no_place,
    )
    bundle = build_video_bundle(
        tracks,
        thumb_path,
        out_dir,
        video_name=stamp,
        title=title,
        description_header=preset.description_line,
        playlist_name="" if args.no_playlist else preset.vibe_label,
        tags=list(preset.tags),
        crossfade_seconds=args.crossfade_seconds,
        visual_mode=args.visual_mode,
    )
    print(f"  Video ready: {bundle.video_path} ({bundle.duration_seconds:.1f}s)")

    short_res = None
    if not args.no_short:
        print("Step 4/5: Building 9:16 YouTube Short funnel...")
        short_res = build_short_bundle(
            [t.path for t in tracks],
            thumb_path,
            Path(args.shorts_dir),
            short_name=f"{stamp}_short",
            title=title,
            full_mix_title=title,
            tags=list(preset.tags),
            mix_duration_seconds=bundle.duration_seconds,
        )
        print(f"  Short ready: {short_res.video_path} ({short_res.duration_seconds:.1f}s)")
    else:
        print("Step 4/5: Short funnel skipped (--no-short).")

    print("Step 5/5: YouTube upload...")
    cfg = load_upload_config_from_metadata(
        bundle.metadata_path,
        blank_title=args.blank_title,
        empty_description=args.empty_description,
        privacy_status=args.privacy,
        client_secret_path=Path(args.client_secret),
        token_path=Path(args.token),
    )
    upload_res = upload_video(
        cfg,
        dry_run=args.dry_run,
        progress_cb=lambda pct: print(f"  Upload progress: {pct}%"),
    )
    if upload_res.dry_run:
        print("  DRY RUN main payload:")
        print(json.dumps(upload_res.payload, indent=2, ensure_ascii=False))
    else:
        print(f"  Uploaded main mix: {upload_res.url}")
        if upload_res.playlist_id:
            print(f"  Added to playlist: {upload_res.playlist_id}")
        if upload_res.thumbnail_warning:
            print(f"  Warning: {upload_res.thumbnail_warning}")
        if upload_res.playlist_warning:
            print(f"  Warning: {upload_res.playlist_warning}")

    if short_res is not None:
        short_cfg = load_upload_config_from_metadata(
            short_res.metadata_path,
            blank_title=args.blank_title,
            empty_description=args.empty_description,
            privacy_status=args.privacy,
            client_secret_path=Path(args.client_secret),
            token_path=Path(args.token),
        )
        short_up = upload_video(
            short_cfg,
            dry_run=args.dry_run,
            progress_cb=lambda pct: print(f"  Short upload progress: {pct}%"),
        )
        if short_up.dry_run:
            print("  DRY RUN short payload:")
            print(json.dumps(short_up.payload, indent=2, ensure_ascii=False))
        else:
            print(f"  Uploaded Short: {short_up.url}")

    if not args.keep_temp and clips_dir.exists():
        shutil.rmtree(clips_dir, ignore_errors=True)
        if bundle.audio_path.exists():
            bundle.audio_path.unlink()

    return 0


def _add_audio_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--backend", choices=["symbolic", "musicgen"], default="symbolic")
    parser.add_argument("--soundfont", default="")
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--clip-seconds", type=float, default=28.0)
    parser.add_argument("--crossfade-seconds", type=float, default=8.0)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--guidance-scale", type=float, default=3.0)
    parser.add_argument("--device", default="auto")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="yt-music-manager",
        description="Automated local music synthesis, FFmpeg mastering, and YouTube Data API v3 publishing pipeline",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_presets = sub.add_parser("presets", help="List available music station moods")
    p_presets.set_defaults(func=_cmd_presets)

    p_cats = sub.add_parser("preview-cats", help="Fetch cat images, filter text/visibility, and render contact sheet")
    p_cats.add_argument("--count", type=int, default=6)
    p_cats.add_argument("--provider", choices=["auto", "pexels", "unsplash", "thecatapi"], default="auto")
    p_cats.add_argument("--fit", choices=["funny-stretch", "stretch", "cover"], default="funny-stretch")
    p_cats.add_argument("--style", choices=["clean", "crt"], default="clean")
    p_cats.add_argument("--no-ocr", action="store_true")
    p_cats.add_argument("--out-dir", default="assets/cat_preview")
    p_cats.set_defaults(func=_cmd_preview_cats)

    p_audio = sub.add_parser("generate-audio", help="Generate unique instrumental tracks for a mood")
    p_audio.add_argument("--preset", default="elevator_bossa")
    p_audio.add_argument("--minutes", type=float, default=1.0)
    _add_audio_args(p_audio)
    p_audio.add_argument("--out-dir", default="temp_clips/manual")
    p_audio.set_defaults(func=_cmd_generate_audio)

    p_video = sub.add_parser("build-video", help="Crossfade WAV clips and render MP4 + metadata")
    p_video.add_argument("--clips-dir", required=True)
    p_video.add_argument("--thumbnail", required=True)
    p_video.add_argument("--preset", default="elevator_bossa")
    p_video.add_argument("--archive-id", default="tape_01")
    p_video.add_argument("--title", default="")
    p_video.add_argument("--no-place", action="store_true")
    p_video.add_argument("--no-playlist", action="store_true")
    p_video.add_argument("--visual-mode", choices=["motion", "static"], default="motion")
    p_video.add_argument("--crossfade-seconds", type=float, default=8.0)
    p_video.add_argument("--blank-title", action="store_true")
    p_video.add_argument("--out-dir", default="output/manual")
    p_video.set_defaults(func=_cmd_build_video)

    p_short = sub.add_parser("make-short", help="Build a 9:16 vertical Short funnel from clips + thumbnail")
    p_short.add_argument("--clips-dir", required=True)
    p_short.add_argument("--thumbnail", required=True)
    p_short.add_argument("--preset", default="elevator_bossa")
    p_short.add_argument("--archive-id", default="tape_01")
    p_short.add_argument("--title", default="")
    p_short.add_argument("--seconds", type=float, default=25.0)
    p_short.add_argument("--mix-duration", type=float, default=None, help="Full mix duration in seconds (auto-detected from clips if omitted)")
    p_short.add_argument("--shorts-dir", default="shorts")
    p_short.set_defaults(func=_cmd_make_short)

    p_up = sub.add_parser("upload", help="Upload a built video bundle to YouTube")
    p_up.add_argument("--metadata", required=True)
    p_up.add_argument("--privacy", choices=["private", "unlisted", "public"], default="private")
    p_up.add_argument("--blank-title", action="store_true")
    p_up.add_argument("--empty-description", action="store_true")
    p_up.add_argument("--client-secret", default="client_secret.json")
    p_up.add_argument("--token", default="token.json")
    p_up.add_argument("--dry-run", action="store_true")
    p_up.set_defaults(func=_cmd_upload)

    p_run = sub.add_parser("run", help="Run the full end-to-end pipeline (mix + short funnel)")
    p_run.add_argument("--preset", default="random")
    p_run.add_argument("--minutes", type=float, default=60.0)
    _add_audio_args(p_run)
    p_run.add_argument("--archive-id", default="")
    p_run.add_argument("--title", default="")
    p_run.add_argument("--no-place", action="store_true")
    p_run.add_argument("--no-playlist", action="store_true")
    p_run.add_argument("--no-short", action="store_true")
    p_run.add_argument("--shorts-dir", default="shorts")
    p_run.add_argument("--visual-mode", choices=["motion", "static"], default="motion")
    p_run.add_argument("--provider", choices=["auto", "pexels", "unsplash", "thecatapi"], default="auto")
    p_run.add_argument("--fit", choices=["funny-stretch", "stretch", "cover"], default="funny-stretch")
    p_run.add_argument("--style", choices=["clean", "crt"], default="clean")
    p_run.add_argument("--no-ocr", action="store_true")
    p_run.add_argument("--thumbnail", default="")
    p_run.add_argument("--blank-title", action="store_true")
    p_run.add_argument("--empty-description", action="store_true")
    p_run.add_argument("--privacy", choices=["private", "unlisted", "public"], default="private")
    p_run.add_argument("--client-secret", default="client_secret.json")
    p_run.add_argument("--token", default="token.json")
    p_run.add_argument("--dry-run", action="store_true")
    p_run.add_argument("--keep-temp", action="store_true")
    p_run.add_argument("--work-dir", default="temp_clips")
    p_run.add_argument("--out-dir", default="output")
    p_run.set_defaults(func=_cmd_run)

    return parser


def main(argv: list[str] | None = None) -> int:
    load_dotenv()
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))
