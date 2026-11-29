"""Experiment: Sub-1-minute local AI symbolic jazz/bossa composer + FluidSynth + tape mastering.

Generates genuine jazz chord progressions (Markov chain over ii-V-I, turnarounds,
chromatic/tritone substitutions), voice-led Rhodes/electric-piano voicings, walking or
bossa upright bass, sparse melodic improvisation (vibraphone / muted trumpet / nylon guitar /
tenor sax), and brushed drums, then renders via FluidSynth + warm analog tape FFmpeg FX.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import math
import random
import shutil
import struct
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path

from yt_music_manager.video import TrackInput, build_video_bundle


# --- Minimal Standard MIDI File (Type 1) writer with zero external dependencies ---

def _vlq(val: int) -> bytes:
    """Encode an integer as MIDI Variable Length Quantity."""
    out = [val & 0x7F]
    val >>= 7
    while val:
        out.append((val & 0x7F) | 0x80)
        val >>= 7
    return bytes(reversed(out))


class MidiTrackBuilder:
    """Collects (tick, raw_midi_bytes) events and serializes an MTrk chunk."""

    def __init__(self) -> None:
        self.events: list[tuple[int, int, bytes]] = []  # (tick, order, payload)

    def tempo(self, tick: int, bpm: float) -> None:
        us_per_beat = max(200_000, int(round(60_000_000 / bpm)))
        self.events.append((tick, 0, b"\xFF\x51\x03" + us_per_beat.to_bytes(3, "big")))

    def program_change(self, tick: int, channel: int, program: int) -> None:
        self.events.append((tick, 1, bytes([0xC0 | (channel & 0x0F), program & 0x7F])))

    def control_change(self, tick: int, channel: int, cc: int, value: int) -> None:
        self.events.append((tick, 2, bytes([0xB0 | (channel & 0x0F), cc & 0x7F, max(0, min(127, value))])))

    def note(self, start_tick: int, dur_tick: int, channel: int, pitch: int, velocity: int) -> None:
        p = max(0, min(127, pitch))
        v = max(1, min(127, velocity))
        ch = channel & 0x0F
        self.events.append((start_tick, 3, bytes([0x90 | ch, p, v])))
        self.events.append((start_tick + max(1, dur_tick), 1, bytes([0x80 | ch, p, 0])))

    def serialize(self) -> bytes:
        ordered = sorted(self.events, key=lambda e: (e[0], e[1]))
        body = bytearray()
        prev_tick = 0
        for tick, _, payload in ordered:
            delta = max(0, tick - prev_tick)
            body.extend(_vlq(delta))
            body.extend(payload)
            prev_tick = tick
        body.extend(b"\x00\xFF\x2F\x00")  # End of track
        return b"MTrk" + struct.pack(">I", len(body)) + bytes(body)


def write_midi_file(path: Path, tracks: list[MidiTrackBuilder], ppq: int = 480) -> Path:
    """Serialize tracks into a Standard MIDI Type 1 file."""
    header = b"MThd" + struct.pack(">IHHH", 6, 1, len(tracks), ppq)
    chunks = b"".join(t.serialize() for t in tracks)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(header + chunks)
    return path


# --- Symbolic Jazz Harmony & Markov Progression Engine ---

CHORD_INTERVALS: dict[str, tuple[int, ...]] = {
    "maj9": (0, 4, 7, 11, 14),
    "6_9": (0, 4, 7, 9, 14),
    "m9": (0, 3, 7, 10, 14),
    "m11": (0, 3, 7, 10, 14, 17),
    "13": (0, 4, 7, 10, 14, 21),
    "9": (0, 4, 7, 10, 14),
    "7alt": (0, 4, 10, 13, 15),
    "m7b5": (0, 3, 6, 10, 14),
}

# Scale degree (semitone offset from key root, quality)
STATES: dict[str, tuple[int, str]] = {
    "Imaj9": (0, "maj9"),
    "I6_9": (0, "6_9"),
    "vi9": (9, "m9"),
    "VI13": (9, "13"),
    "ii9": (2, "m9"),
    "ii11": (2, "m11"),
    "V13": (7, "13"),
    "V7alt": (7, "7alt"),
    "bII13": (1, "13"),     # Tritone sub for V7
    "iii9": (4, "m9"),
    "IVmaj9": (5, "maj9"),
    "iv9": (5, "m9"),       # Borrowed minor iv (warm nostalgic color)
    "#iv_half": (6, "m7b5"),
}

# Weighted Markov transition table over harmonic functions
TRANSITIONS: dict[str, list[tuple[str, float]]] = {
    "Imaj9": [("vi9", 0.30), ("ii9", 0.25), ("IVmaj9", 0.20), ("iii9", 0.15), ("#iv_half", 0.10)],
    "I6_9": [("vi9", 0.35), ("ii11", 0.30), ("IVmaj9", 0.20), ("VI13", 0.15)],
    "vi9": [("ii9", 0.45), ("ii11", 0.25), ("IVmaj9", 0.15), ("VI13", 0.15)],
    "VI13": [("ii9", 0.65), ("ii11", 0.35)],
    "iii9": [("vi9", 0.45), ("VI13", 0.35), ("bII13", 0.20)],
    "IVmaj9": [("iv9", 0.35), ("V13", 0.30), ("iii9", 0.20), ("#iv_half", 0.15)],
    "iv9": [("Imaj9", 0.40), ("iii9", 0.35), ("bII13", 0.25)],
    "#iv_half": [("iv9", 0.45), ("V13", 0.35), ("iii9", 0.20)],
    "ii9": [("V13", 0.50), ("V7alt", 0.25), ("bII13", 0.25)],
    "ii11": [("V13", 0.55), ("bII13", 0.30), ("V7alt", 0.15)],
    "V13": [("Imaj9", 0.55), ("I6_9", 0.25), ("iii9", 0.20)],
    "V7alt": [("Imaj9", 0.65), ("I6_9", 0.20), ("vi9", 0.15)],
    "bII13": [("Imaj9", 0.70), ("I6_9", 0.30)],
}


@dataclass(frozen=True)
class SongSpec:
    """Parameters defining one generated jazz/bossa tune."""

    title: str
    groove: str          # "bossa" or "swing"
    bpm: float
    key_root: int        # MIDI note 48..59
    lead_program: int    # GM program for melody
    bars: int
    seed: int


def _weighted_choice(rng: random.Random, options: list[tuple[str, float]]) -> str:
    r = rng.random()
    acc = 0.0
    for item, w in options:
        acc += w
        if r <= acc:
            return item
    return options[-1][0]


def generate_chord_sequence(rng: random.Random, bars: int) -> list[str]:
    """Sample a cohesive bar-by-bar jazz progression ending cleanly on tonic."""
    seq = ["Imaj9"]
    for _ in range(bars - 2):
        cur = seq[-1]
        seq.append(_weighted_choice(rng, TRANSITIONS[cur]))
    # Cadence smoothly toward tonic at the end
    seq.append("V13" if seq[-1] not in {"V13", "V7alt", "bII13"} else "Imaj9")
    return seq[:bars]


def voice_lead_chord(key_root: int, state: str, prev_voicing: list[int] | None) -> tuple[int, list[int]]:
    """Build a rootless 4-note Rhodes voicing minimized for voice-leading distance."""
    deg, qual = STATES[state]
    bass_pc = (key_root + deg) % 12
    intervals = CHORD_INTERVALS[qual]
    # Pick 3rd, 5th/13th, 7th, 9th for lush jazz comping
    color_pcs = [(bass_pc + iv) % 12 for iv in intervals[1:5]]

    # Generate candidate octave placements around middle C (53..76)
    candidates: list[list[int]] = []
    center = 64 if prev_voicing is None else sum(prev_voicing) / len(prev_voicing)
    for shift in range(-1, 2):
        voicing: list[int] = []
        for pc in color_pcs:
            note = 60 + pc + (shift * 12)
            while note < 52:
                note += 12
            while note > 77:
                note -= 12
            voicing.append(note)
        voicing.sort()
        candidates.append(voicing)

    if prev_voicing is None:
        best = min(candidates, key=lambda v: abs((sum(v) / len(v)) - center))
    else:
        best = min(
            candidates,
            key=lambda v: sum(abs(a - b) for a, b in zip(v, prev_voicing)),
        )
    bass_midi = 36 + bass_pc
    if bass_midi < 34:
        bass_midi += 12
    return bass_midi, best


def compose_song_midi(spec: SongSpec, midi_path: Path) -> Path:
    """Compose a multi-track humanized MIDI jazz/bossa tune."""
    rng = random.Random(spec.seed)
    ppq = 480
    bar_ticks = 4 * ppq

    t_meta = MidiTrackBuilder()
    t_meta.tempo(0, spec.bpm)

    # Ch 0: Warm Rhodes (GM 4), Ch 1: Acoustic Upright Bass (GM 32), Ch 2: Lead, Ch 9: Brush Kit (40)
    t_rhodes = MidiTrackBuilder()
    t_rhodes.program_change(0, 0, 4)
    t_rhodes.control_change(0, 0, 91, 52)  # Reverb
    t_rhodes.control_change(0, 0, 93, 28)  # Chorus

    t_bass = MidiTrackBuilder()
    t_bass.program_change(0, 1, 32)
    t_bass.control_change(0, 1, 91, 22)

    t_lead = MidiTrackBuilder()
    t_lead.program_change(0, 2, spec.lead_program)
    t_lead.control_change(0, 2, 91, 64)

    t_drums = MidiTrackBuilder()
    t_drums.program_change(0, 9, 40)  # Brush kit
    t_drums.control_change(0, 9, 91, 36)

    progression = generate_chord_sequence(rng, spec.bars)
    prev_voicing: list[int] | None = None
    prev_melody_note: int | None = None

    # Bossa nova rhythmic comping patterns (tick offsets within a 4-beat bar, duration)
    bossa_comp_patterns = [
        [(0, 420), (720, 420), (1200, 420)],
        [(0, 420), (720, 240), (1440, 420)],
        [(240, 360), (960, 420), (1440, 420)],
    ]
    swing_comp_patterns = [
        [(0, 460), (1200, 340)],
        [(320, 300), (960, 460)],
        [(0, 700), (1440, 320)],
    ]

    for bar_idx, state in enumerate(progression):
        bar_start = bar_idx * bar_ticks
        bass_midi, voicing = voice_lead_chord(spec.key_root, state, prev_voicing)
        prev_voicing = voicing

        # 1. Rhodes comping (soft, rolled slightly like real fingers)
        t_rhodes.control_change(bar_start, 0, 64, 110)  # Sustain down
        t_rhodes.control_change(bar_start + bar_ticks - 40, 0, 64, 0)  # Lift cleanly before bar change
        patterns = bossa_comp_patterns if spec.groove == "bossa" else swing_comp_patterns
        comp = rng.choice(patterns)
        for off, dur in comp:
            base_vel = rng.randint(52, 68)
            for idx_n, pitch in enumerate(voicing):
                jitter = rng.randint(-12, 14) + idx_n * 8  # Gentle chord roll
                t_rhodes.note(max(0, bar_start + off + jitter), dur, 0, pitch, base_vel + rng.randint(-5, 5))

        # 2. Upright bass (bossa dotted-quarter pulse OR walking quarter notes)
        fifth = bass_midi + 7 if bass_midi + 7 <= 55 else bass_midi - 5
        if spec.groove == "bossa":
            bass_hits = [(0, 620, bass_midi, 76), (720, 200, fifth, 60), (960, 620, fifth, 70), (1680, 200, bass_midi, 58)]
        else:
            next_state = progression[min(bar_idx + 1, len(progression) - 1)]
            next_deg = STATES[next_state][0]
            next_bass = 36 + ((spec.key_root + next_deg) % 12)
            approach = next_bass - 1 if rng.random() < 0.65 else next_bass + 1
            third = bass_midi + (3 if "m" in STATES[state][1] else 4)
            bass_hits = [
                (0, 440, bass_midi, 78),
                (480, 440, third, 66),
                (960, 440, fifth, 70),
                (1440, 440, approach, 64),
            ]
        for off, dur, pitch, vel in bass_hits:
            t_bass.note(max(0, bar_start + off + rng.randint(-10, 10)), dur, 1, pitch, vel + rng.randint(-4, 4))

        # 3. Sparse lyrical lead melody (breathes every 2-4 bars, avoids robotic note-spam)
        if bar_idx % 4 != 3 or rng.random() < 0.35:
            scale_notes = [n + 12 for n in voicing] + [n for n in voicing]
            phrase_slots = [0, 240, 480, 720, 960, 1200, 1440]
            chosen_slots = sorted(rng.sample(phrase_slots, k=rng.randint(2, 4)))
            for i_s, off in enumerate(chosen_slots):
                if prev_melody_note is None:
                    pitch = rng.choice([n for n in scale_notes if 65 <= n <= 81] or scale_notes)
                else:
                    pitch = min(
                        [n for n in scale_notes if 62 <= n <= 83] or scale_notes,
                        key=lambda n: abs(n - prev_melody_note) + (3 if n == prev_melody_note else 0),
                    )
                prev_melody_note = pitch
                dur = (chosen_slots[i_s + 1] - off - 40) if i_s + 1 < len(chosen_slots) else rng.randint(360, 640)
                vel = rng.randint(58, 76)
                swing_off = off + (35 if (off % 480 == 240 and spec.groove == "swing") else 0)
                t_lead.note(max(0, bar_start + swing_off + rng.randint(-14, 14)), max(160, dur), 2, pitch, vel)

        # 4. Brushed drums (subtle ride/shaker + bossa cross-stick rimshot or swing brush)
        if spec.groove == "bossa":
            # Bossa clave on rimshot (MIDI 37) + gentle hi-hat/shaker (42/82) + soft kick (36)
            for q in range(8):
                t_drums.note(bar_start + q * 240 + rng.randint(-8, 8), 100, 9, 42, 34 if q % 2 == 0 else 24)
            t_drums.note(bar_start, 200, 9, 36, 54)
            t_drums.note(bar_start + 720, 140, 9, 36, 40)
            t_drums.note(bar_start + 960, 200, 9, 36, 50)
            t_drums.note(bar_start + 1680, 140, 9, 36, 38)
            clave_ticks = [0, 360, 720, 1200, 1440] if bar_idx % 2 == 0 else [240, 480, 960, 1320, 1680]
            for ct in clave_ticks:
                t_drums.note(bar_start + ct + rng.randint(-8, 8), 120, 9, 37, rng.randint(38, 48))
        else:
            # Soft jazz swing ride (51) + hi-hat foot on 2 & 4 (44) + subtle brush snare (38)
            for beat in range(4):
                bt = bar_start + beat * 480
                t_drums.note(bt + rng.randint(-6, 8), 140, 9, 51, 44 if beat in (0, 2) else 38)
                if beat in (1, 3):
                    t_drums.note(bt + 320 + rng.randint(-8, 8), 120, 9, 51, 32)  # swung skip note
                    t_drums.note(bt + rng.randint(-6, 6), 120, 9, 44, 36)
                if rng.random() < 0.45:
                    t_drums.note(bt + 160 + rng.randint(-10, 10), 120, 9, 38, rng.randint(24, 34))

    return write_midi_file(midi_path, [t_meta, t_rhodes, t_bass, t_lead, t_drums], ppq=ppq)


def render_midi_warm_wav(midi_path: Path, sf2_path: Path, wav_path: Path) -> Path:
    """Render MIDI with FluidSynth and warm analog tape EQ via FFmpeg."""
    fluidsynth = shutil.which("fluidsynth")
    ffmpeg = shutil.which("ffmpeg")
    if not fluidsynth or not ffmpeg:
        raise RuntimeError("Both fluidsynth and ffmpeg must be installed.")

    raw_wav = wav_path.with_suffix(".raw.wav")
    wav_path.parent.mkdir(parents=True, exist_ok=True)
    proc_fs = subprocess.run(
        [fluidsynth, "-ni", "-q", "-g", "0.75", "-r", "44100", "-F", str(raw_wav), str(sf2_path), str(midi_path)],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc_fs.returncode != 0:
        raise RuntimeError(f"fluidsynth failed: {proc_fs.stderr}")

    # Warm vintage tape roll-off + gentle room reverb glue
    proc_ff = subprocess.run(
        [
            ffmpeg,
            "-y",
            "-i",
            str(raw_wav),
            "-af",
            "highpass=f=45,lowpass=f=8200,acompressor=threshold=-18dB:ratio=2.2:attack=25:release=250",
            str(wav_path),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    if raw_wav.exists():
        raw_wav.unlink()
    if proc_ff.returncode != 0:
        raise RuntimeError(f"ffmpeg tape polish failed: {proc_ff.stderr[-500:]}")
    return wav_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark sub-1-minute AI symbolic jazz generation + MP4 render")
    parser.add_argument("--sf2", required=True, help="Path to SoundFont (.sf2 or .dls)")
    parser.add_argument("--thumbnail", required=True)
    parser.add_argument("--minutes", type=float, default=60.0)
    parser.add_argument("--out-dir", default="experiments/out/symbolic_jazz")
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()

    sf2_path = Path(args.sf2)
    out_dir = Path(args.out_dir)
    midi_dir = out_dir / "midi"
    wav_dir = out_dir / "wav"

    # Rotate through mellow lounge leads: Vibraphone (11), Nylon Guitar (24), Muted Trumpet (59), Tenor Sax (66)
    leads = [11, 24, 59, 66, 4]
    keys = [48, 50, 51, 53, 55, 56, 58]  # C, D, Eb, F, G, Ab, Bb

    t_total = time.perf_counter()

    # Compose ~95s-130s cohesive full songs until target duration is reached
    specs: list[SongSpec] = []
    est_sec = 0.0
    target_sec = args.minutes * 60.0
    idx = 0
    while est_sec < target_sec:
        groove = "bossa" if idx % 2 == 0 else "swing"
        bpm = float(random.Random(1000 + idx).randint(86, 108) if groove == "bossa" else random.Random(1000 + idx).randint(76, 96))
        bars = 32 if target_sec >= 300 else 16
        song_dur = bars * 4.0 * (60.0 / bpm)
        specs.append(
            SongSpec(
                title=f"track {idx + 1:02d}",
                groove=groove,
                bpm=bpm,
                key_root=keys[idx % len(keys)],
                lead_program=leads[idx % len(leads)],
                bars=bars,
                seed=4200 + idx,
            )
        )
        idx += 1
        est_sec += max(10.0, song_dur - 4.0)

    t_comp = time.perf_counter()
    midi_paths = [
        compose_song_midi(spec, midi_dir / f"song_{i + 1:03d}.mid")
        for i, spec in enumerate(specs)
    ]
    comp_elapsed = time.perf_counter() - t_comp

    t_synth = time.perf_counter()
    wav_paths: list[Path] = [wav_dir / f"song_{i + 1:03d}.wav" for i in range(len(specs))]
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        list(pool.map(lambda pair: render_midi_warm_wav(pair[0], sf2_path, pair[1]), zip(midi_paths, wav_paths)))
    synth_elapsed = time.perf_counter() - t_synth

    t_vid = time.perf_counter()
    tracks = [TrackInput(path=w, title=s.title, prompt=f"{s.groove} {s.bpm:.0f}bpm") for w, s in zip(wav_paths, specs)]
    bundle = build_video_bundle(
        tracks,
        Path(args.thumbnail),
        out_dir / "bundle",
        video_name="symbolic_60m",
        title="tape 01",
    )
    vid_elapsed = time.perf_counter() - t_vid
    total_elapsed = time.perf_counter() - t_total

    print(f"Songs composed: {len(specs)} | Audio duration: {bundle.duration_seconds / 60.0:.2f} min")
    print(f"  1. Symbolic composition: {comp_elapsed:.2f}s")
    print(f"  2. FluidSynth + Tape FX ({args.workers} threads): {synth_elapsed:.2f}s")
    print(f"  3. Crossfade + FFmpeg MP4: {vid_elapsed:.2f}s")
    print(f"  TOTAL WALL TIME: {total_elapsed:.2f}s -> {bundle.video_path}")


if __name__ == "__main__":
    main()
