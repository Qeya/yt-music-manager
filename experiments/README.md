# Local Performance Experiments

Benchmarks measured on **Apple A18 Pro (8 GB unified memory)** running `facebook/musicgen-small` (`float16`, MPS, 15s clips).

## 1. MPS Batching & CFG Benchmark (`bench_batching.py`)

MusicGen-Small is memory-bandwidth bound at `batch=1`. Generating 4 tracks in parallel (`batch=4`) saturates the GPU much better while staying under 8 GB unified memory:

| Run | Batch Size | Guidance Scale (CFG) | Audio Generated | Wall Time | Throughput | Est. 1h Mix Time |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `b1_cfg3` | 1 | 3.0 | 15s | 32.8s | 0.46x RT | ~131 min |
| `b2_cfg3` | 2 | 3.0 | 30s | 40.5s | 0.74x RT | ~81 min |
| `b4_cfg3` | 4 | 3.0 | 60s | 49.4s | **1.21x RT** | **~49 min** |
| `b4_cfg1` | 4 | 1.0 | 60s | 29.0s | **2.07x RT** | **~29 min** |

* **Takeaway:** Setting `batch_size=4` with `guidance_scale=3.0` (now the default in `yt-music-manager`) speeds up local generation **2.65x** without sacrificing prompt quality (~49 minutes for 60 minutes of 100% unique AI music). Dropping `guidance_scale` to `1.0` hits ~29 minutes, though occasional clips can be quieter or looser on instrumentation.

## 2. Tape-Variation Motif Remix (`motif_remix.py`)

Instead of generating 150 unrelated 28s snippets for a 1-hour mix, you can generate ~15–20 minutes of unique AI tracks (takes **~12–16 min** at `batch=4`) and let `motif_remix.py` weave subtle FFmpeg analog variations (`warm_tape` -3% pitch/speed + low-pass, `bright_room` subtle ambience) into a cohesive 60-minute video:

```bash
uv run python experiments/motif_remix.py --clips-dir temp_clips/bench --thumbnail assets/cat_preview/rendered/thumb_01.jpg --target-minutes 60
```

## 3. AI Symbolic Jazz Composer + FluidSynth (`symbolic_jazz.py`)

Generates 45 unique full-length (~85s) jazz/bossa nova tunes via a harmonic Markov chain (`Imaj9`, `ii9`, `V13`, `V7alt`, tritone sub `bII13`, borrowed `iv9`), voice-led rootless Rhodes voicings, bossa/walking upright bass, sparse vibraphone/trumpet/sax/guitar leads, and brushed drums, rendered via FluidSynth (`GeneralUser_GS.sf2`) + FFmpeg tape EQ:

| SoundFont | Songs | Final Duration | Composition | FluidSynth + Tape FX | Crossfade + MP4 | Total Wall Time |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| macOS `gs_instruments.dls` | 45 | 63.72 min | 0.08s | 14.41s | 93.73s *(pre-stream)* | 108.22s |
| `GeneralUser_GS.sf2` | 45 | **64.17 min** | **0.10s** | **16.71s** | **59.49s** *(streaming)* | **76.29s** |

* **Speedup:** Over **100x faster** than unbatched `musicgen-small` (~131 min -> **16.8s** for audio generation, **76.3s** including full 1080p MP4 crossfade & mux).

## 4. Local vs Cloud GPU VPS

* **Local (`batch=4`):** Free, offline, ~49 min for 1h of 100% unique audio (or ~15 min with `motif_remix.py`).
* **Cloud GPU (e.g. rented T4/L4/A10G VPS):** Running the exact same `yt-music-manager generate-audio` script on a rented NVIDIA GPU (~$0.20–$0.50/hr) typically runs `musicgen-small` at 5x–15x real-time, producing an entire hour in a few minutes if you ever want bulk batch runs.
