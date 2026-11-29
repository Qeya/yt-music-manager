# Wanderer Archives (`lol`)

Automated local AI background-music radio station, Vision-verified wide-cat thumbnail pipeline, 9:16 YouTube Shorts funnel, and YouTube Data API v3 uploader for `@wandererarchives`.

Built and benchmarked on an **8 GB Apple Silicon (A18 Pro)** Mac—replacing slow autoregressive waveform generation (~131 min per hour of audio) with a **harmonic Markov + AABA symbolic jazz/funk composer and parallel FluidSynth renderer** that generates and masters a full **60-minute 1080p MP4 in ~1 minute**.

---

## Visual Preview

| 16:9 Mix Frame (Rock-Steady Wide Cat + Progress Bar) | 9:16 YouTube Short Funnel |
| :---: | :---: |
| ![Wide blep cat with progress bar](docs/screenshots/wide_blep_progress.jpg) | ![Vertical Short funnel poster](docs/screenshots/short_poster.jpg) |

**Automated Wide-Cat Fetch & Filtering (`preview-cats` contact sheet):**

![Cat preview contact sheet](docs/screenshots/cat_contact_sheet.jpg)

---

## Architecture

```text
[Station Mood]    ──▶ AI Harmonic Markov + AABA Composer ──▶ FluidSynth (GeneralUser_GS.sf2) + FFmpeg Tape EQ
                                                                            │
[On-the-spot Cat] ──▶ Tesseract TSV OCR + Apple Vision Box ──▶ 1920x1080    ├─▶ Streaming O(1) 8s Crossfade
                      (rejects text & hidden-box cats)        funny-stretch │             │
                                                                            ▼             ▼
                                                                  Rock-Steady Cat + Bottom Progress Bar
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

## Station Moods (`tape_01 // {vibe} · {liminal place}`)

Each mood sets its own groove pattern, BPM range, chordal/lead instruments, bass style, and analog tape EQ:

| Preset Key | Vibe Label | Musical DNA | Example Title |
| :--- | :--- | :--- | :--- |
| `elevator_bossa` | `elevator bossa` | Rhodes, bossa clave, subtle guitar chucks, upright bass, vibes/flute | `tape_01 // elevator bossa · floor 7` |
| `funky_lobby` | `lobby funk` | Syncopated 70s Rhodes/EP, fingered bass octave pickups, clean guitar pocket | `tape_02 // lobby funk · night reception` |
| `late_night_jazz` | `midnight jazz` | Slow swing ride, walking upright bass, muted trumpet & tenor sax | `tape_03 // midnight jazz · 3am lounge` |
| `lounge_fusion` | `resort fusion` | 80s DX7 EP, warm synth pad, fretless bass, clean chorus guitar | `tape_04 // resort fusion · ocean view` |
| `ambient_cafe` | `rainy cafe` | Sparse felt piano/Rhodes, warm pad, quiet upright bass, soft shaker | `tape_05 // rainy cafe · window seat` |

---

## Local Performance Benchmarks (Apple A18 Pro, 8 GB RAM)

Full scripts and analysis live in [experiments/README.md](experiments/README.md):

| Engine | Config | Audio Generated | Wall Time | Est. 1h Mix Time |
| :--- | :--- | ---: | ---: | ---: |
| `facebook/musicgen-small` (MPS `float16`) | `batch=1, cfg=3.0` | 15s | 32.8s | ~131 min |
| `facebook/musicgen-small` (MPS `float16`) | `batch=4, cfg=3.0` | 60s | 49.4s | ~49 min |
| `facebook/musicgen-small` (MPS `float16`) | `batch=4, cfg=1.0` | 60s | 29.0s | ~29 min |
| **Symbolic Composer + FluidSynth (6 threads)** | `GeneralUser_GS.sf2` | **64.17 min** | **16.8s** *(audio)* / **76.3s** *(+MP4)* | **~1.3 min** |

---

## Setup

1. Install Python dependencies via `uv`:
   ```bash
   uv sync
   ```
2. Install system tools (macOS Homebrew):
   ```bash
   brew install ffmpeg tesseract fluid-synth
   ```
3. SoundFont: Place `GeneralUser_GS.sf2` in `assets/soundfonts/GeneralUser_GS.sf2` (automatically falls back to macOS `/System/Library/Components/CoreAudio.component/Contents/Resources/gs_instruments.dls` if absent).
4. Optional `.env` keys for Pexels or Unsplash thumbnails (uses The Cat API with zero keys by default):
   ```env
   PEXELS_API_KEY=your_key_here
   UNSPLASH_ACCESS_KEY=your_key_here
   ```
5. Place your Google Cloud OAuth2 `client_secret.json` in the project root (ignored by `.gitignore`).

---

## Usage

Run a 1-hour mix + 25s vertical Short funnel (random mood, fresh Vision-verified wide cat, dry run):
```bash
uv run lol run --minutes 60 --dry-run
```

Run live and upload both the 1-hour mix (into its mood playlist) and the Short funnel as Private:
```bash
uv run lol run --preset funky_lobby --minutes 60 --privacy private
```

Useful flags & subcommands:
- `uv run lol presets` — list available station moods
- `uv run lol preview-cats --count 12` — generate an OCR + Vision-filtered cat contact sheet
- `--no-short` — skip the 9:16 Short funnel
- `--no-place` — omit the liminal place subtitle (`tape_01 // lobby funk`)
- `--no-playlist` — skip YouTube playlist insertion
- `--visual-mode static` — render a static frame without the bottom progress bar
- `--crossfade-seconds 8` — adjust equal-power crossfade length (default `8.0s`)
- `--blank-title` — uses invisible Braille Pattern Blank (`\u2800`)
- `--backend musicgen` — switch from symbolic+FluidSynth to local `facebook/musicgen-small`

---

## YouTube OAuth Notes

* While your Google Cloud OAuth consent screen is in **Testing** mode, `token.json` expires every **7 days** (`RefreshError`). The CLI detects this automatically and opens your browser to re-authorize; clicking **Publish App** on the consent screen keeps refresh tokens active long-term.
* Verify your YouTube account phone number in **YouTube Studio → Settings → Channel → Feature eligibility** to unlock >15-minute uploads and custom thumbnails via API.

---

## Tests

```bash
uv run pytest -v
```
