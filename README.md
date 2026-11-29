# YT Music Manager

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.12+-3776AB?style=flat&logo=python&logoColor=white" alt="Python 3.12+" />
  <img src="https://img.shields.io/badge/Audio-FluidSynth_%2B_MusicGen-FF6F00?style=flat" alt="FluidSynth and MusicGen" />
  <img src="https://img.shields.io/badge/Video-FFmpeg-007808?style=flat&logo=ffmpeg&logoColor=white" alt="FFmpeg" />
  <img src="https://img.shields.io/badge/Vision-Apple_Vision_%2B_OCR-111113?style=flat&logo=apple&logoColor=white" alt="Apple Vision and Tesseract OCR" />
  <img src="https://img.shields.io/badge/API-YouTube_Data_v3-FF0000?style=flat&logo=youtube&logoColor=white" alt="YouTube Data API v3" />
  <img src="https://img.shields.io/badge/Tooling-uv-DE5FE9?style=flat&logo=astral&logoColor=white" alt="uv" />
  <a href="https://www.youtube.com/@%E4%B9%87vo"><img src="https://img.shields.io/badge/YouTube-@%E4%B9%87vo-FF0000?style=flat&logo=youtube&logoColor=white" alt="YouTube Channel" /></a>
  <img src="https://img.shields.io/badge/Platform-macOS_(Apple_Silicon)-222222?style=flat&logo=apple&logoColor=white" alt="macOS Apple Silicon" />
  <a href="https://github.com/Qeya/yt-music-manager/actions/workflows/ci.yml"><img src="https://github.com/Qeya/yt-music-manager/actions/workflows/ci.yml/badge.svg" alt="CI" /></a>
</p>

An automated local music generation, media mastering, and YouTube publishing pipeline (`yt-music-manager`) engineered to run end-to-end on consumer hardware (**8 GB Apple Silicon**).

Instead of wrapping slow cloud APIs, the system combines an **algorithmic harmonic Markov + AABA MIDI composer**, **multi-threaded SoundFont synthesis (`FluidSynth`)**, **Apple Vision + Tesseract OCR media filtering**, **$O(1)$-memory streaming PCM16 audio mastering**, **FFmpeg video assembly** (16:9 mixes + 9:16 Shorts), and **YouTube Data API v3 OAuth2 publishing with playlist management**.

> [!TIP]
> **Live Output:** Check out mixes and vertical Short funnels rendered and published end-to-end by this pipeline on the YouTube channel [**@乇vo**](https://www.youtube.com/@%E4%B9%87vo).

---

## Key Engineering Highlights

* **~100x Local Generation Speedup via Architecture Pivot:** Profiled `facebook/musicgen-small` on 8 GB Apple Silicon MPS (`0.46x` real-time at `batch=1`, `1.21x` at `batch=4`—~49–131 min per hour of audio due to sequential autoregressive memory-bandwidth limits) and introduced a symbolic Markov jazz/funk composer + parallel FluidSynth renderer that produces **64+ minutes of unique 44.1 kHz stereo audio in 16.8 seconds** (**76.3s** total including full MP4 render).
* **$O(1)$-RAM Streaming Audio Mastering:** Replaced in-memory array concatenation ($O(N^2)$ copies causing swap thrashing on 8 GB RAM) with a chunk-streaming RMS normalizer and equal-power cosine/sine crossfader (`8s` default) writing PCM16 frames directly to disk.
* **Jitter-Free FFmpeg Progress Overlay:** Replaced integer-rounded `zoompan` motion with a single-pass `scale`/`drawbox`/`crop`/`overlay` filtergraph rendering a smooth bottom progress bar across a 60-minute `1920x1080` video in **~20–35 seconds** (`-tune stillimage -preset ultrafast`).
* **Automated Visual Quality Gates:** Filters fetched thumbnails with **Tesseract TSV OCR** (`--psm 11`, confidence-weighted to ignore fur/texture noise while catching captions/labels) and **Apple Vision (`VNRecognizeAnimalsRequest`)** to reject occluded/missing subjects and center-align wide-aspect framing.
* **Resilient YouTube Publishing & Shorts Cross-Funnel:** Handles OAuth2 token persistence, automatic re-auth on 7-day Testing-mode refresh expiry, resumable chunked uploads, mood-based playlist creation/insertion, auto-generated chapter timestamps, and 9:16 vertical Shorts (`shorts/`).

---

## Visual Pipeline Output

| 16:9 Master Frame (`1920x1080` + Progress Bar) | 9:16 Vertical Short Funnel (`1080x1920`) |
| :---: | :---: |
| ![Master frame with progress bar](docs/screenshots/wide_blep_progress.jpg) | ![Vertical Short funnel poster](docs/screenshots/short_poster.jpg) |

**Automated Candidate Fetch, OCR + Apple Vision Filtering (`preview-cats`):**

![Cat preview contact sheet](docs/screenshots/cat_contact_sheet.jpg)

---

## System Architecture

```text
[Mood Profile]    ──▶ Harmonic Markov + AABA Composer ──▶ FluidSynth (GeneralUser_GS.sf2) + FFmpeg Tape EQ
                                                                        │
[Candidate Fetch] ──▶ Tesseract OCR + Apple Vision Box ──▶ 1920x1080    ├─▶ Streaming O(1) 8s Crossfade
                      (filters text & occluded subjects)  aspect crop   │             │
                                                                        ▼             ▼
                                                              Rock-Steady Frame + Progress Bar Overlay
                                                                                │
                                                          ┌─────────────────────┴──────────────────────┐
                                                          ▼                                            ▼
                                               16:9 Mix MP4 + Chapters                     9:16 Short Funnel (shorts/)
                                                          │                                            │
                                                          └─────────────────────┬──────────────────────┘
                                                                                ▼
                                                               YouTube Data API v3 (OAuth2 + Playlists)
```

---

## Performance Benchmarks (Apple A18 Pro, 8 GB Unified Memory)

Full benchmark scripts (`bench_batching.py`, `motif_remix.py`, `symbolic_jazz.py`) live in [experiments/README.md](experiments/README.md):

| Backend / Configuration | Audio Generated | Wall Time | Throughput | Est. 1h Mix |
| :--- | ---: | ---: | ---: | ---: |
| `musicgen-small` (MPS `fp16`, `batch=1, cfg=3.0`) | 15s | 32.8s | 0.46x RT | ~131 min |
| `musicgen-small` (MPS `fp16`, `batch=4, cfg=3.0`) | 60s | 49.4s | 1.21x RT | ~49 min |
| `musicgen-small` (MPS `fp16`, `batch=4, cfg=1.0`) | 60s | 29.0s | 2.07x RT | ~29 min |
| **Symbolic Composer + FluidSynth (6 threads)** | **64.17 min** | **16.8s** *(audio)* / **76.3s** *(+MP4)* | **229x RT** *(audio)* | **~1.3 min** |

---

## Mood Profiles

Each profile configures distinct groove templates, BPM ranges, chord extensions, instrumentation, and analog low-pass roll-off:

| Key | Label | Instrumentation & Feel |
| :--- | :--- | :--- |
| `elevator_bossa` | `elevator bossa` | Rhodes EP, bossa clave, muted guitar chucks, upright bass, vibes/flute |
| `funky_lobby` | `lobby funk` | Syncopated 70s Rhodes/EP, fingered bass octave pickups, clean guitar pocket |
| `late_night_jazz` | `midnight jazz` | Swung ride, walking upright bass, muted trumpet & tenor sax |
| `lounge_fusion` | `resort fusion` | 80s DX7 EP, warm synth pad, fretless bass, clean chorus guitar |
| `ambient_cafe` | `rainy cafe` | Sparse felt piano/Rhodes, warm pad, quiet upright bass, soft shaker |

---

## Setup

1. Install Python dependencies with `uv`:
   ```bash
   uv sync
   ```
2. Install system tools (macOS Homebrew):
   ```bash
   brew install ffmpeg tesseract fluid-synth
   ```
3. SoundFont: Place `GeneralUser_GS.sf2` at `assets/soundfonts/GeneralUser_GS.sf2` (automatically falls back to macOS `/System/Library/Components/CoreAudio.component/Contents/Resources/gs_instruments.dls` if absent).
4. Optional `.env` keys for Pexels or Unsplash image sourcing (uses The Cat API with zero keys by default):
   ```env
   PEXELS_API_KEY=your_key_here
   UNSPLASH_ACCESS_KEY=your_key_here
   ```
5. Place your Google Cloud OAuth2 `client_secret.json` in the project root (ignored by `.gitignore`).

---

## CLI Usage

Run the full pipeline (60-minute mix + 25s vertical Short funnel, dry run):
```bash
uv run yt-music-manager run --minutes 60 --dry-run
```

Run live and publish both the 1-hour mix (assigned to its mood playlist) and Short funnel as Private:
```bash
uv run yt-music-manager run --preset funky_lobby --minutes 60 --privacy private
```

Additional commands & flags:
- `uv run yt-music-manager presets` — list configured mood profiles
- `uv run yt-music-manager preview-cats --count 12` — generate an OCR + Vision-filtered contact sheet
- `--no-short` — skip the 9:16 Short funnel
- `--no-playlist` — skip YouTube playlist insertion
- `--visual-mode static` — render a static frame without the bottom progress bar
- `--crossfade-seconds 8` — adjust equal-power crossfade duration (default `8.0s`)
- `--backend musicgen` — use batched local `facebook/musicgen-small` instead of symbolic synthesis

---

## Tests

```bash
uv run pytest -v
```
