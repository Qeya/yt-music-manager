"""Cat image fetching, OCR text filtering, stretching, and contact-sheet previews."""

from __future__ import annotations

import io
import json
import os
import random
import re
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import httpx
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter, ImageOps

TARGET_SIZE = (1920, 1080)
ImageStyle = Literal["clean", "crt"]
FitMode = Literal["stretch", "funny-stretch", "cover"]

_CAT_DETECT_SWIFT = """
import Foundation
import Vision

for path in CommandLine.arguments.dropFirst() {
    let url = URL(fileURLWithPath: path)
    let req = VNRecognizeAnimalsRequest()
    let handler = VNImageRequestHandler(url: url, options: [:])
    try? handler.perform([req])
    let cats = (req.results ?? []).filter { $0.labels.contains { $0.identifier == "Cat" } }
    if let best = cats.max(by: { ($0.boundingBox.width * $0.boundingBox.height) < ($1.boundingBox.width * $1.boundingBox.height) }) {
        let conf = best.labels.first(where: { $0.identifier == "Cat" })?.confidence ?? 0
        let b = best.boundingBox
        print("\\(conf) \\(b.origin.x) \\(b.origin.y) \\(b.size.width) \\(b.size.height)")
    } else {
        print("NONE")
    }
}
"""


@dataclass(frozen=True)
class CatBox:
    """Normalized bounding box of a detected cat (top-left origin)."""

    confidence: float
    x: float
    y: float
    width: float
    height: float

    @property
    def center_x(self) -> float:
        return self.x + self.width / 2.0

    @property
    def area(self) -> float:
        return self.width * self.height


def _ensure_cat_detector_binary() -> Path | None:
    """Compile the tiny macOS Vision cat detector binary once if swiftc is available."""
    swiftc = shutil.which("swiftc")
    if swiftc is None:
        return None
    bin_path = Path("assets/.bin/cat_detect")
    if bin_path.exists():
        return bin_path
    src_path = Path("assets/.bin/cat_detect.swift")
    bin_path.parent.mkdir(parents=True, exist_ok=True)
    src_path.write_text(_CAT_DETECT_SWIFT.strip() + "\n", encoding="utf-8")
    proc = subprocess.run([swiftc, str(src_path), "-O", "-o", str(bin_path)], capture_output=True, text=True, check=False)
    if proc.returncode != 0 or not bin_path.exists():
        return None
    return bin_path


def detect_cat_box(image_path: Path) -> tuple[bool, CatBox | None]:
    """Return (detector_ran, CatBox | None) using macOS Vision VNRecognizeAnimalsRequest."""
    bin_path = _ensure_cat_detector_binary()
    if bin_path is None:
        return False, None
    try:
        proc = subprocess.run([str(bin_path), str(image_path)], capture_output=True, text=True, timeout=15, check=False)
    except (OSError, subprocess.TimeoutExpired):
        return False, None
    if proc.returncode != 0:
        return False, None
    line = proc.stdout.strip().splitlines()[-1] if proc.stdout.strip() else "NONE"
    if line == "NONE":
        return True, None
    parts = line.split()
    if len(parts) != 5:
        return True, None
    conf, bx, by_bottom, bw, bh = map(float, parts)
    top_y = max(0.0, 1.0 - (by_bottom + bh))
    return True, CatBox(confidence=conf, x=bx, y=top_y, width=bw, height=bh)


@dataclass
class ThumbnailCandidate:
    """Metadata for a fetched and evaluated cat image candidate."""

    index: int
    source: str
    url: str
    raw_path: Path | None = None
    rendered_path: Path | None = None
    ocr_text: str = ""
    rejected_reason: str | None = None
    width: int = 0
    height: int = 0

    @property
    def accepted(self) -> bool:
        return self.rejected_reason is None and self.rendered_path is not None


def detect_text_tesseract(image_path: Path, *, min_confidence: int = 72) -> str:
    """Run Tesseract OCR (TSV) and return high-confidence words to avoid fur/texture noise."""
    if shutil.which("tesseract") is None:
        return ""
    try:
        proc = subprocess.run(
            ["tesseract", str(image_path), "stdout", "--psm", "11", "tsv"],
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return ""
    if proc.returncode != 0:
        return ""

    words: list[str] = []
    for line in proc.stdout.splitlines()[1:]:
        cols = line.split("\t")
        if len(cols) < 12:
            continue
        conf_str, raw_word = cols[10].strip(), cols[11].strip()
        try:
            conf = float(conf_str)
        except ValueError:
            continue
        if conf < min_confidence:
            continue
        cleaned = re.sub(r"[^A-Za-z0-9]", "", raw_word)
        if len(cleaned) >= 3:
            words.append(cleaned)
    return " ".join(words)


def has_unwanted_text(ocr_text: str, min_words: int = 2, min_single_word_len: int = 5) -> bool:
    """Return True if OCR detected at least two real words or one long unmistakable word."""
    words = [w for w in ocr_text.split() if len(w) >= 3]
    if len(words) >= min_words:
        return True
    return any(len(w) >= min_single_word_len for w in words)


def _fetch_pexels_urls(client: httpx.Client, api_key: str, count: int) -> list[tuple[str, str]]:
    resp = client.get(
        "https://api.pexels.com/v1/search",
        params={
            "query": "funny cat close up staring",
            "per_page": min(count * 2, 40),
            "page": random.randint(1, 6),
            "orientation": "portrait",
        },
        headers={"Authorization": api_key},
    )
    resp.raise_for_status()
    photos = resp.json().get("photos", [])
    random.shuffle(photos)
    return [("pexels", p["src"]["large2x"]) for p in photos if p.get("src", {}).get("large2x")]


def _fetch_unsplash_urls(client: httpx.Client, access_key: str, count: int) -> list[tuple[str, str]]:
    resp = client.get(
        "https://api.unsplash.com/search/photos",
        params={
            "query": "funny cat close up",
            "per_page": min(count * 2, 30),
            "page": random.randint(1, 6),
            "orientation": "portrait",
        },
        headers={"Authorization": f"Client-ID {access_key}"},
    )
    resp.raise_for_status()
    results = resp.json().get("results", [])
    random.shuffle(results)
    return [("unsplash", r["urls"]["regular"]) for r in results if r.get("urls", {}).get("regular")]


def _fetch_thecatapi_urls(client: httpx.Client, count: int) -> list[tuple[str, str]]:
    # Public endpoint returns up to 10 random cat photos per call without an API key
    urls: list[tuple[str, str]] = []
    seen: set[str] = set()
    attempts = max(1, (count + 9) // 10)
    for _ in range(attempts):
        resp = client.get(
            "https://api.thecatapi.com/v1/images/search",
            params={"limit": 10, "mime_types": "jpg,png"},
        )
        resp.raise_for_status()
        for item in resp.json():
            url = item.get("url", "")
            width = item.get("width") or 0
            height = item.get("height") or 0
            if url and url not in seen and (width == 0 or width >= 400) and (height == 0 or height >= 300):
                seen.add(url)
                urls.append(("thecatapi", url))
    return urls


def fetch_candidate_urls(
    count: int = 8,
    provider: Literal["auto", "pexels", "unsplash", "thecatapi"] = "auto",
) -> list[tuple[str, str]]:
    """Fetch candidate cat image URLs from Pexels, Unsplash, or The Cat API."""
    pexels_key = os.getenv("PEXELS_API_KEY", "").strip()
    unsplash_key = os.getenv("UNSPLASH_ACCESS_KEY", "").strip()

    with httpx.Client(timeout=20.0, follow_redirects=True) as client:
        if provider == "pexels" or (provider == "auto" and pexels_key):
            if not pexels_key:
                raise RuntimeError("PEXELS_API_KEY is not set.")
            return _fetch_pexels_urls(client, pexels_key, count)

        if provider == "unsplash" or (provider == "auto" and unsplash_key):
            if not unsplash_key:
                raise RuntimeError("UNSPLASH_ACCESS_KEY is not set.")
            return _fetch_unsplash_urls(client, unsplash_key, count)

        return _fetch_thecatapi_urls(client, count)


def render_thumbnail(
    src_image: Image.Image,
    dest_path: Path,
    *,
    size: tuple[int, int] = TARGET_SIZE,
    fit_mode: FitMode = "funny-stretch",
    style: ImageStyle = "clean",
    label: str = "",
    focus_x: float = 0.5,
) -> Path:
    """Stretch or crop an image to 1920x1080, centering wide crops on focus_x."""
    img = ImageOps.exif_transpose(src_image).convert("RGB")
    if fit_mode == "funny-stretch":
        # Wide stock photos barely distort when stretched to 16:9; trim sides around the cat's
        # horizontal center to <= 1:1 first so every cat gets the wide deadpan look cleanly framed.
        w, h = img.size
        if w > h:
            center_px = int(round(max(0.0, min(1.0, focus_x)) * w))
            left = max(0, min(w - h, center_px - h // 2))
            img = img.crop((left, 0, left + h, h))
        canvas = img.resize(size, Image.Resampling.LANCZOS)
    elif fit_mode == "stretch":
        canvas = img.resize(size, Image.Resampling.LANCZOS)
    else:
        canvas = ImageOps.fit(img, size, method=Image.Resampling.LANCZOS)

    if style == "crt":
        canvas = _apply_crt_style(canvas, label=label)

    dest_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(dest_path, format="JPEG", quality=92)
    return dest_path


def _apply_crt_style(img: Image.Image, label: str = "") -> Image.Image:
    """Apply subtle desaturation, scanlines, vignette, and a minimal corner label."""
    w, h = img.size
    styled = ImageEnhance.Color(img).enhance(0.82)
    styled = ImageEnhance.Contrast(styled).enhance(1.08)

    # Subtle horizontal scanlines
    overlay = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    for y in range(0, h, 4):
        draw.line([(0, y), (w, y)], fill=(0, 0, 0, 28), width=1)

    # Soft vignette mask
    vignette = Image.new("L", (w, h), 255)
    vdraw = ImageDraw.Draw(vignette)
    margin_x, margin_y = int(w * 0.08), int(h * 0.08)
    vdraw.ellipse([margin_x, margin_y, w - margin_x, h - margin_y], fill=0)
    vignette = vignette.filter(ImageFilter.GaussianBlur(radius=min(w, h) // 6))
    dark_layer = Image.new("RGBA", (w, h), (0, 0, 0, 115))
    dark_layer.putalpha(vignette.point(lambda p: int(p * 0.45)))

    composed = Image.alpha_composite(styled.convert("RGBA"), overlay)
    composed = Image.alpha_composite(composed, dark_layer)

    if label:
        ldraw = ImageDraw.Draw(composed)
        ldraw.text((36, h - 54), label, fill=(235, 235, 225, 200))

    return composed.convert("RGB")


def build_contact_sheet(
    candidates: list[ThumbnailCandidate],
    output_path: Path,
    cols: int = 3,
    thumb_w: int = 480,
    thumb_h: int = 270,
) -> Path | None:
    """Render a grid image showing accepted & rejected candidates for visual review."""
    displayable = [c for c in candidates if c.raw_path and c.raw_path.exists()]
    if not displayable:
        return None

    rows = (len(displayable) + cols - 1) // cols
    pad = 16
    banner_h = 36
    sheet_w = cols * thumb_w + (cols + 1) * pad
    sheet_h = rows * (thumb_h + banner_h) + (rows + 1) * pad
    sheet = Image.new("RGB", (sheet_w, sheet_h), (20, 20, 24))
    draw = ImageDraw.Draw(sheet)

    for idx, cand in enumerate(displayable):
        r, c = divmod(idx, cols)
        x = pad + c * (thumb_w + pad)
        y = pad + r * (thumb_h + banner_h + pad)

        preview_src = cand.rendered_path if (cand.rendered_path and cand.rendered_path.exists()) else cand.raw_path
        assert preview_src is not None
        with Image.open(preview_src) as im:
            tile = im.convert("RGB").resize((thumb_w, thumb_h), Image.Resampling.LANCZOS)
        sheet.paste(tile, (x, y))

        if cand.accepted:
            status_color = (90, 210, 120)
            caption = f"#{cand.index} OK ({cand.source}, {cand.width}x{cand.height})"
        else:
            status_color = (235, 95, 95)
            reason = cand.rejected_reason or "rejected"
            caption = f"#{cand.index} SKIP: {reason[:42]}"

        draw.rectangle([x, y + thumb_h, x + thumb_w, y + thumb_h + banner_h], fill=(32, 32, 38))
        draw.text((x + 8, y + thumb_h + 10), caption, fill=status_color)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(output_path, format="JPEG", quality=90)
    return output_path


def _load_seen_urls(path: Path | None) -> list[str]:
    if path is None or not path.exists():
        return []
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return [str(u) for u in data] if isinstance(data, list) else []
    except json.JSONDecodeError:
        return []


def fetch_and_prepare_cats(
    work_dir: Path,
    *,
    desired_clean: int = 6,
    max_fetch: int = 16,
    provider: Literal["auto", "pexels", "unsplash", "thecatapi"] = "auto",
    fit_mode: FitMode = "funny-stretch",
    style: ImageStyle = "clean",
    ocr_filter: bool = True,
    seen_urls_path: Path | None = None,
    build_sheet: bool = True,
) -> tuple[list[ThumbnailCandidate], Path | None]:
    """Download cat candidates, filter text via OCR, render 1920x1080 thumbnails, and build contact sheet."""
    raw_dir = work_dir / "raw"
    rendered_dir = work_dir / "rendered"
    raw_dir.mkdir(parents=True, exist_ok=True)
    rendered_dir.mkdir(parents=True, exist_ok=True)

    seen_list = _load_seen_urls(seen_urls_path)
    seen_set = set(seen_list)
    url_pairs = [pair for pair in fetch_candidate_urls(count=max_fetch, provider=provider) if pair[1] not in seen_set]
    candidates: list[ThumbnailCandidate] = []
    clean_count = 0

    with httpx.Client(timeout=25.0, follow_redirects=True) as client:
        for idx, (source, url) in enumerate(url_pairs[:max_fetch], start=1):
            cand = ThumbnailCandidate(index=idx, source=source, url=url)
            try:
                resp = client.get(url)
                resp.raise_for_status()
                with Image.open(io.BytesIO(resp.content)) as im:
                    im.load()
                    cand.width, cand.height = im.size
                    raw_path = raw_dir / f"cat_{idx:02d}.jpg"
                    ImageOps.exif_transpose(im).convert("RGB").save(raw_path, format="JPEG", quality=94)
                    cand.raw_path = raw_path

                    if cand.width < 400 or cand.height < 250:
                        cand.rejected_reason = f"too small ({cand.width}x{cand.height})"
                        candidates.append(cand)
                        continue

                    if ocr_filter:
                        ocr_text = detect_text_tesseract(raw_path)
                        cand.ocr_text = ocr_text
                        if has_unwanted_text(ocr_text):
                            cand.rejected_reason = f"text: {ocr_text}"
                            candidates.append(cand)
                            continue

                    focus_x = 0.5
                    ran_cat_det, cat_box = detect_cat_box(raw_path)
                    if ran_cat_det:
                        if cat_box is None or cat_box.confidence < 0.40 or cat_box.area < 0.08:
                            cand.rejected_reason = "cat hidden or too small"
                            candidates.append(cand)
                            continue
                        focus_x = cat_box.center_x

                    out_path = rendered_dir / f"thumb_{idx:02d}.jpg"
                    render_thumbnail(
                        im,
                        out_path,
                        fit_mode=fit_mode,
                        style=style,
                        label=f"CAM {idx:02d}" if style == "crt" else "",
                        focus_x=focus_x,
                    )
                    cand.rendered_path = out_path
                    clean_count += 1
                    if seen_urls_path is not None and url not in seen_set:
                        seen_set.add(url)
                        seen_list.append(url)
            except Exception as exc:  # noqa: BLE001 - keep pipeline resilient across external URLs
                cand.rejected_reason = f"error: {type(exc).__name__}"

            candidates.append(cand)
            if clean_count >= desired_clean:
                break

    if seen_urls_path is not None:
        seen_urls_path.parent.mkdir(parents=True, exist_ok=True)
        seen_urls_path.write_text(json.dumps(seen_list[-200:], indent=2), encoding="utf-8")

    sheet_path = build_contact_sheet(candidates, work_dir / "contact_sheet.jpg") if build_sheet else None
    return candidates, sheet_path


def fetch_cat_on_spot(
    dest_path: Path,
    *,
    provider: Literal["auto", "pexels", "unsplash", "thecatapi"] = "auto",
    fit_mode: FitMode = "funny-stretch",
    style: ImageStyle = "clean",
    ocr_filter: bool = True,
    seen_urls_path: Path | None = Path("assets/.seen_cats.json"),
) -> Path:
    """Fetch one fresh, OCR-checked, funny-stretched cat thumbnail on the spot."""
    with tempfile.TemporaryDirectory() as tmp:
        candidates, _ = fetch_and_prepare_cats(
            Path(tmp),
            desired_clean=1,
            max_fetch=12,
            provider=provider,
            fit_mode=fit_mode,
            style=style,
            ocr_filter=ocr_filter,
            seen_urls_path=seen_urls_path,
            build_sheet=False,
        )
        accepted = [c for c in candidates if c.accepted and c.rendered_path is not None]
        if not accepted or accepted[0].rendered_path is None:
            raise RuntimeError("Failed to fetch a clean text-free cat image on the spot.")
        dest_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(accepted[0].rendered_path, dest_path)
    return dest_path


def pick_from_preview(preview_dir: Path, indices: list[int], pool_dir: Path) -> list[Path]:
    """Copy approved raw cat images from a preview folder into the curated pool."""
    raw_dir = preview_dir / "raw"
    pool_dir.mkdir(parents=True, exist_ok=True)
    copied: list[Path] = []
    existing = len(list(pool_dir.glob("cat_*.jpg")))
    for offset, idx in enumerate(indices, start=1):
        src = raw_dir / f"cat_{idx:02d}.jpg"
        if not src.exists():
            continue
        dest = pool_dir / f"cat_{existing + offset:04d}.jpg"
        shutil.copy2(src, dest)
        copied.append(dest)
    return copied


def next_pool_image(pool_dir: Path) -> Path | None:
    """Return the next unused curated cat image from pool_dir, tracking used filenames."""
    import json

    if not pool_dir.exists():
        return None
    candidates = sorted(p for p in pool_dir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
    if not candidates:
        return None

    used_file = pool_dir / ".used.json"
    used: list[str] = []
    if used_file.exists():
        try:
            used = json.loads(used_file.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            used = []

    used_set = set(used)
    unused = [p for p in candidates if p.name not in used_set]
    if not unused:
        return None

    chosen = unused[0]
    used.append(chosen.name)
    used_file.write_text(json.dumps(used, indent=2), encoding="utf-8")
    return chosen


def make_fallback_cat_placeholder(dest_path: Path) -> Path:
    """Create a minimal geometric cat silhouette if offline (used only in tests/offline mode)."""
    img = Image.new("RGB", TARGET_SIZE, (24, 24, 28))
    draw = ImageDraw.Draw(img)
    cx, cy = TARGET_SIZE[0] // 2, TARGET_SIZE[1] // 2
    draw.polygon([(cx - 180, cy - 60), (cx - 140, cy - 260), (cx - 40, cy - 130)], fill=(210, 210, 200))
    draw.polygon([(cx + 180, cy - 60), (cx + 140, cy - 260), (cx + 40, cy - 130)], fill=(210, 210, 200))
    draw.ellipse([cx - 210, cy - 160, cx + 210, cy + 180], fill=(210, 210, 200))
    draw.ellipse([cx - 95, cy - 45, cx - 35, cy + 5], fill=(24, 24, 28))
    draw.ellipse([cx + 35, cy - 45, cx + 95, cy + 5], fill=(24, 24, 28))
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(dest_path, format="JPEG", quality=92)
    return dest_path
