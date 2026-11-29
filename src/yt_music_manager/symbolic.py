"""AI symbolic jazz/funk lounge composer and SoundFont + tape-warmth renderer."""

from __future__ import annotations

import concurrent.futures
import math
import random
import secrets
import shutil
import struct
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from yt_music_manager.presets import StationPreset, get_preset
from yt_music_manager.video import TrackInput

DEFAULT_SOUNDFONT_CANDIDATES: tuple[Path, ...] = (
    Path("assets/soundfonts/GeneralUser_GS.sf2"),
    Path("experiments/out/soundfonts/GeneralUser_GS.sf2"),
    Path("/System/Library/Components/CoreAudio.component/Contents/Resources/gs_instruments.dls"),
)


def resolve_soundfont(explicit: Path | None = None) -> Path:
    """Find the best available SoundFont (.sf2 / .dls) on disk."""
    if explicit is not None:
        if not explicit.exists():
            raise FileNotFoundError(f"SoundFont not found: {explicit}")
        return explicit
    for candidate in DEFAULT_SOUNDFONT_CANDIDATES:
        if candidate.exists():
            return candidate
    raise FileNotFoundError(
        "No SoundFont found. Expected GeneralUser_GS.sf2 in assets/soundfonts/ "
        "or macOS gs_instruments.dls."
    )


# --- Minimal Standard MIDI File (Type 1) writer ---

def _vlq(val: int) -> bytes:
    out = [val & 0x7F]
    val >>= 7
    while val:
        out.append((val & 0x7F) | 0x80)
        val >>= 7
    return bytes(reversed(out))


class MidiTrackBuilder:
    """Collects (tick, raw_midi_bytes) events and serializes an MTrk chunk."""

    def __init__(self) -> None:
        self.events: list[tuple[int, int, bytes]] = []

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
        body.extend(b"\x00\xFF\x2F\x00")
        return b"MTrk" + struct.pack(">I", len(body)) + bytes(body)


def write_midi_file(path: Path, tracks: list[MidiTrackBuilder], ppq: int = 480) -> Path:
    header = b"MThd" + struct.pack(">IHHH", 6, 1, len(tracks), ppq)
    chunks = b"".join(t.serialize() for t in tracks)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(header + chunks)
    return path


# --- Harmonic Markov Engine & Structured AABA Form ---

CHORD_INTERVALS: dict[str, tuple[int, ...]] = {
    "maj9": (0, 4, 7, 11, 14),
    "6_9": (0, 4, 7, 9, 14),
    "m9": (0, 3, 7, 10, 14),
    "m11": (0, 3, 7, 10, 14, 17),
    "13": (0, 4, 7, 10, 14, 21),
    "9sus4": (0, 5, 7, 10, 14),
    "7alt": (0, 4, 10, 13, 15),
    "m7b5": (0, 3, 6, 10, 14),
}

STATES: dict[str, tuple[int, str]] = {
    "Imaj9": (0, "maj9"),
    "I6_9": (0, "6_9"),
    "vi9": (9, "m9"),
    "VI13": (9, "13"),
    "ii9": (2, "m9"),
    "ii11": (2, "m11"),
    "V13": (7, "13"),
    "V9sus": (7, "9sus4"),
    "V7alt": (7, "7alt"),
    "bII13": (1, "13"),
    "iii9": (4, "m9"),
    "IVmaj9": (5, "maj9"),
    "iv9": (5, "m9"),
    "#iv_half": (6, "m7b5"),
    "bVIImaj9": (10, "maj9"),
}

TRANSITIONS: dict[str, list[tuple[str, float]]] = {
    "Imaj9": [("vi9", 0.28), ("ii9", 0.22), ("IVmaj9", 0.20), ("iii9", 0.14), ("bVIImaj9", 0.08), ("#iv_half", 0.08)],
    "I6_9": [("vi9", 0.32), ("ii11", 0.28), ("IVmaj9", 0.22), ("VI13", 0.18)],
    "vi9": [("ii9", 0.42), ("ii11", 0.25), ("IVmaj9", 0.18), ("VI13", 0.15)],
    "VI13": [("ii9", 0.62), ("ii11", 0.38)],
    "iii9": [("vi9", 0.42), ("VI13", 0.35), ("bII13", 0.23)],
    "IVmaj9": [("iv9", 0.32), ("V9sus", 0.28), ("iii9", 0.22), ("#iv_half", 0.18)],
    "iv9": [("Imaj9", 0.38), ("iii9", 0.32), ("bII13", 0.30)],
    "#iv_half": [("iv9", 0.42), ("V13", 0.38), ("iii9", 0.20)],
    "bVIImaj9": [("Imaj9", 0.50), ("V9sus", 0.30), ("ii11", 0.20)],
    "ii9": [("V13", 0.42), ("V9sus", 0.24), ("V7alt", 0.16), ("bII13", 0.18)],
    "ii11": [("V9sus", 0.40), ("V13", 0.35), ("bII13", 0.25)],
    "V13": [("Imaj9", 0.52), ("I6_9", 0.28), ("iii9", 0.20)],
    "V9sus": [("Imaj9", 0.50), ("V13", 0.30), ("I6_9", 0.20)],
    "V7alt": [("Imaj9", 0.62), ("I6_9", 0.22), ("vi9", 0.16)],
    "bII13": [("Imaj9", 0.68), ("I6_9", 0.32)],
}


@dataclass(frozen=True)
class SongSpec:
    """Composition parameters for one generated track."""

    title: str
    preset: StationPreset
    bpm: float
    key_root: int
    lead_program: int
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


def generate_aaba_progression(rng: random.Random, bars: int, groove: str) -> list[str]:
    """Generate a cohesive A-A-B-A jazz progression with mood-specific harmonic color."""
    if bars < 16:
        seq = ["Imaj9"]
        for _ in range(bars - 2):
            seq.append(_weighted_choice(rng, TRANSITIONS[seq[-1]]))
        seq.append("V9sus" if groove in {"pocket_funk", "city_fusion"} else "V13")
        return seq[:bars]

    a_len = 8
    b_len = 8
    # A section starts on tonic (or vi9/ii11 for moody/funky starts)
    start_a = "vi9" if (groove == "swing" and rng.random() < 0.4) else ("ii11" if (groove == "pocket_funk" and rng.random() < 0.35) else "Imaj9")
    a1 = [start_a]
    for _ in range(a_len - 2):
        a1.append(_weighted_choice(rng, TRANSITIONS[a1[-1]]))
    a1.append("V9sus" if groove in {"pocket_funk", "city_fusion"} else "V13")

    # A2 repeats A1's theme but resolves home on I6_9 / Imaj9
    a2 = list(a1[:-2]) + ["ii9", "Imaj9" if rng.random() < 0.6 else "I6_9"]

    # B bridge contrasts around IVmaj9 -> iv9 -> ii11 -> V
    b_sec = ["IVmaj9" if groove != "swing" else "iii9"]
    for _ in range(b_len - 2):
        b_sec.append(_weighted_choice(rng, TRANSITIONS[b_sec[-1]]))
    b_sec.append("V7alt" if groove == "swing" else "V9sus")

    full = a1 + a2 + b_sec + a2
    while len(full) < bars:
        full.extend(a2)
    return full[:bars]


def voice_lead_chord(key_root: int, state: str, prev_voicing: list[int] | None) -> tuple[int, list[int]]:
    """Build a rootless 4-note chord voicing minimized for smooth voice leading."""
    deg, qual = STATES[state]
    bass_pc = (key_root + deg) % 12
    intervals = CHORD_INTERVALS[qual]
    color_pcs = [(bass_pc + iv) % 12 for iv in intervals[1:5]]

    candidates: list[list[int]] = []
    center = 63 if prev_voicing is None else sum(prev_voicing) / len(prev_voicing)
    for shift in range(-1, 2):
        voicing: list[int] = []
        for pc in color_pcs:
            note = 60 + pc + (shift * 12)
            while note < 52:
                note += 12
            while note > 76:
                note -= 12
            voicing.append(note)
        voicing.sort()
        candidates.append(voicing)

    if prev_voicing is None:
        best = min(candidates, key=lambda v: abs((sum(v) / len(v)) - center))
    else:
        best = min(candidates, key=lambda v: sum(abs(a - b) for a, b in zip(v, prev_voicing)))

    bass_midi = 36 + bass_pc
    if bass_midi < 34:
        bass_midi += 12
    return bass_midi, best


def compose_song_midi(spec: SongSpec, midi_path: Path) -> Path:
    """Compose a multi-track humanized MIDI tune tailored to the station mood."""
    rng = random.Random(spec.seed)
    preset = spec.preset
    ppq = 480
    bar_ticks = 4 * ppq

    t_meta = MidiTrackBuilder()
    t_meta.tempo(0, spec.bpm)

    # Ch 0: Main Electric Piano/Piano, Ch 1: Bass, Ch 2: Lead, Ch 3: Pad/Funk Guitar, Ch 9: Drums
    t_comp = MidiTrackBuilder()
    t_comp.program_change(0, 0, preset.comp_program)
    t_comp.control_change(0, 0, 91, 56 if preset.groove != "pocket_funk" else 42)
    t_comp.control_change(0, 0, 93, 34 if preset.groove == "city_fusion" else 24)

    t_bass = MidiTrackBuilder()
    t_bass.program_change(0, 1, preset.bass_program)
    t_bass.control_change(0, 1, 91, 20)

    t_lead = MidiTrackBuilder()
    t_lead.program_change(0, 2, spec.lead_program)
    t_lead.control_change(0, 2, 91, 66)

    t_pad: MidiTrackBuilder | None = None
    if preset.pad_program is not None:
        t_pad = MidiTrackBuilder()
        t_pad.program_change(0, 3, preset.pad_program)
        t_pad.control_change(0, 3, 91, 48)
        t_pad.control_change(0, 3, 93, 32)

    t_drums = MidiTrackBuilder()
    t_drums.program_change(0, 9, preset.drum_program)
    t_drums.control_change(0, 9, 91, 36)

    progression = generate_aaba_progression(rng, spec.bars, preset.groove)
    prev_voicing: list[int] | None = None
    prev_melody_note: int | None = None

    # Groove-specific Rhodes comping rhythms
    comp_bank: dict[str, list[list[tuple[int, int]]]] = {
        "bossa_funk": [
            [(0, 400), (720, 380), (1200, 400), (1800, 180)],
            [(0, 400), (720, 220), (1320, 380)],
            [(240, 340), (960, 400), (1440, 380)],
        ],
        "pocket_funk": [
            [(0, 320), (600, 220), (960, 300), (1560, 260)],
            [(0, 260), (360, 200), (840, 300), (1440, 320)],
            [(240, 240), (720, 300), (1200, 220), (1680, 240)],
        ],
        "city_fusion": [
            [(0, 620), (840, 340), (1440, 400)],
            [(0, 440), (720, 440), (1320, 460)],
        ],
        "swing": [
            [(0, 460), (1200, 340)],
            [(320, 300), (960, 460)],
        ],
        "ambient_cafe": [
            [(0, 1500)],
            [(0, 900), (1200, 620)],
        ],
    }

    for bar_idx, state in enumerate(progression):
        bar_start = bar_idx * bar_ticks
        bass_midi, voicing = voice_lead_chord(spec.key_root, state, prev_voicing)
        prev_voicing = voicing

        # 1. Rhodes / EP comping
        t_comp.control_change(bar_start, 0, 64, 108 if preset.groove != "pocket_funk" else 88)
        t_comp.control_change(bar_start + bar_ticks - 36, 0, 64, 0)
        patterns = comp_bank[preset.groove]
        comp = patterns[(bar_idx // 2 + rng.randint(0, 1)) % len(patterns)]
        for off, dur in comp:
            base_vel = rng.randint(52, 68)
            for idx_n, pitch in enumerate(voicing):
                jitter = rng.randint(-10, 12) + idx_n * 7
                t_comp.note(max(0, bar_start + off + jitter), dur, 0, pitch, base_vel + rng.randint(-5, 5))

        # 2. Optional layer: subtle muted funk guitar "chucks" OR warm pad
        if t_pad is not None and preset.pad_program is not None:
            if preset.pad_program == 27:  # Clean guitar muted offbeat pocket
                if preset.groove == "pocket_funk" or (preset.groove == "bossa_funk" and rng.random() < 0.7):
                    guitar_slots = [240, 720, 1200, 1680] if preset.groove == "pocket_funk" else [720, 1680]
                    for gs in guitar_slots:
                        if rng.random() < 0.85:
                            vel = rng.randint(34, 48)
                            for g_note in voicing[1:3]:
                                t_pad.note(bar_start + gs + rng.randint(-8, 10), 110, 3, g_note, vel)
            else:  # Warm synth pad (long smooth sustain)
                for p_note in voicing[:3]:
                    t_pad.note(bar_start, bar_ticks - 60, 3, p_note, rng.randint(32, 42))

        # 3. Bassline tailored to mood + tasteful funky octave/chromatic pickups
        fifth = bass_midi + 7 if bass_midi + 7 <= 55 else bass_midi - 5
        octave = bass_midi + 12
        next_state = progression[min(bar_idx + 1, len(progression) - 1)]
        next_bass = 36 + ((spec.key_root + STATES[next_state][0]) % 12)
        approach = next_bass - 1 if rng.random() < 0.65 else next_bass + 1

        if preset.groove == "pocket_funk":
            bass_hits = [
                (0, 340, bass_midi, 82),
                (360, 140, bass_midi, 54),
                (720, 220, octave if rng.random() < 0.55 else fifth, 68),
                (960, 320, fifth, 74),
                (1560, 180, approach if rng.random() < 0.7 else octave, 62),
            ]
        elif preset.groove == "bossa_funk":
            bass_hits = [
                (0, 620, bass_midi, 78),
                (720, 200, fifth, 60),
                (960, 560, fifth, 70),
                (1680, 180, approach if (rng.random() < preset.funkiness) else bass_midi, 60),
            ]
        elif preset.groove == "city_fusion":
            bass_hits = [
                (0, 520, bass_midi, 76),
                (600, 240, octave, 62),
                (960, 480, fifth, 70),
                (1680, 200, approach, 60),
            ]
        elif preset.groove == "swing":
            third = bass_midi + (3 if "m" in STATES[state][1] else 4)
            bass_hits = [
                (0, 440, bass_midi, 78),
                (480, 440, third, 66),
                (960, 440, fifth, 70),
                (1440, 440, approach, 64),
            ]
        else:  # ambient_cafe
            bass_hits = [(0, 920, bass_midi, 66), (960, 880, fifth, 56)]

        for off, dur, pitch, vel in bass_hits:
            t_bass.note(max(0, bar_start + off + rng.randint(-10, 10)), dur, 1, pitch, vel + rng.randint(-4, 4))

        # 4. Sparse lyrical lead melody (leaves room to breathe)
        if bar_idx % 4 != 3 or rng.random() < 0.30:
            scale_notes = [n + 12 for n in voicing] + list(voicing)
            slots = [0, 240, 480, 720, 960, 1200, 1440]
            k = rng.randint(1, 3) if preset.groove == "ambient_cafe" else rng.randint(2, 4)
            chosen_slots = sorted(rng.sample(slots, k=k))
            for i_s, off in enumerate(chosen_slots):
                if prev_melody_note is None:
                    pitch = rng.choice([n for n in scale_notes if 65 <= n <= 81] or scale_notes)
                else:
                    pitch = min(
                        [n for n in scale_notes if 62 <= n <= 83] or scale_notes,
                        key=lambda n: abs(n - prev_melody_note) + (3 if n == prev_melody_note else 0),
                    )
                prev_melody_note = pitch
                dur = (chosen_slots[i_s + 1] - off - 40) if i_s + 1 < len(chosen_slots) else rng.randint(360, 680)
                vel = rng.randint(52, 72)
                swing_off = off + (35 if (off % 480 == 240 and preset.groove == "swing") else 0)
                t_lead.note(max(0, bar_start + swing_off + rng.randint(-12, 12)), max(180, dur), 2, pitch, vel)

        # 5. Pocketed drums tailored to mood
        if preset.groove == "pocket_funk":
            # Soft 16th hi-hat groove (42), gentle kick pocket (36), subtle ghosted snare/rim (38/37)
            for s in range(8):
                t_drums.note(bar_start + s * 240 + rng.randint(-6, 8), 90, 9, 42, 40 if s % 2 == 0 else 26)
            for kt, kv in [(0, 58), (600, 44), (960, 52), (1680, 40)]:
                t_drums.note(bar_start + kt + rng.randint(-6, 6), 160, 9, 36, kv)
            for st, sv in [(480, 48), (1440, 50), (840, 26), (1320, 24)]:
                if sv >= 40 or rng.random() < 0.65:
                    t_drums.note(bar_start + st + rng.randint(-8, 8), 110, 9, 38 if sv >= 40 else 37, sv)
        elif preset.groove in {"bossa_funk", "city_fusion"}:
            for q in range(8):
                t_drums.note(bar_start + q * 240 + rng.randint(-8, 8), 95, 9, 42, 34 if q % 2 == 0 else 24)
            for kt, kv in [(0, 54), (720, 40), (960, 50), (1680, 38)]:
                t_drums.note(bar_start + kt, 160, 9, 36, kv)
            clave_ticks = [0, 360, 720, 1200, 1440] if bar_idx % 2 == 0 else [240, 480, 960, 1320, 1680]
            for ct in clave_ticks:
                t_drums.note(bar_start + ct + rng.randint(-8, 8), 110, 9, 37, rng.randint(36, 46))
        elif preset.groove == "swing":
            for beat in range(4):
                bt = bar_start + beat * 480
                t_drums.note(bt + rng.randint(-6, 8), 140, 9, 51, 42 if beat in (0, 2) else 36)
                if beat in (1, 3):
                    t_drums.note(bt + 320 + rng.randint(-8, 8), 120, 9, 51, 30)
                    t_drums.note(bt + rng.randint(-6, 6), 120, 9, 44, 34)
        else:  # ambient_cafe: ultra-subtle brush/shaker breath
            for q in (0, 480, 960, 1440):
                t_drums.note(bar_start + q + rng.randint(-10, 10), 120, 9, 42, rng.randint(18, 26))

    tracks_list = [t_meta, t_comp, t_bass, t_lead]
    if t_pad is not None:
        tracks_list.append(t_pad)
    tracks_list.append(t_drums)
    return write_midi_file(midi_path, tracks_list, ppq=ppq)


def render_midi_warm_wav(
    midi_path: Path,
    sf2_path: Path,
    wav_path: Path,
    *,
    lowpass_hz: int = 8400,
) -> Path:
    """Render MIDI via FluidSynth and apply warm analog tape EQ via FFmpeg."""
    fluidsynth = shutil.which("fluidsynth")
    ffmpeg = shutil.which("ffmpeg")
    if not fluidsynth or not ffmpeg:
        raise RuntimeError("Both 'fluidsynth' and 'ffmpeg' must be installed in PATH.")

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

    af = f"highpass=f=45,lowpass=f={lowpass_hz},acompressor=threshold=-18dB:ratio=2.2:attack=25:release=250"
    proc_ff = subprocess.run(
        [ffmpeg, "-y", "-i", str(raw_wav), "-af", af, str(wav_path)],
        capture_output=True,
        text=True,
        check=False,
    )
    if raw_wav.exists():
        raw_wav.unlink()
    if proc_ff.returncode != 0:
        raise RuntimeError(f"ffmpeg tape polish failed: {proc_ff.stderr[-500:]}")
    return wav_path


class SymbolicMusicGenerator:
    """Sub-1-minute local symbolic jazz/funk composer and SoundFont renderer."""

    def __init__(
        self,
        *,
        soundfont_path: Path | None = None,
        crossfade_seconds: float = 8.0,
        workers: int = 6,
        seed: int | None = None,
    ) -> None:
        self.soundfont_path = resolve_soundfont(soundfont_path)
        self.crossfade_seconds = crossfade_seconds
        self.workers = max(1, workers)
        self.base_seed = seed if seed is not None else secrets.randbits(32)

    def generate_mix_tracks(
        self,
        preset_name: str,
        output_dir: Path,
        *,
        target_minutes: float = 60.0,
        progress_cb: Callable[[int, int, Path, float], None] | None = None,
    ) -> list[TrackInput]:
        """Compose unique songs for preset_name and synthesize WAVs in parallel."""
        preset = get_preset(preset_name)
        target_sec = max(12.0, target_minutes * 60.0)
        rng = random.Random(self.base_seed)

        specs: list[SongSpec] = []
        est_sec = 0.0
        idx = 0
        bars_per_song = 32 if target_sec >= 240 else 16
        # Shuffle keys/leads per run so successive videos don't follow the same order
        keys_pool = list(preset.keys)
        leads_pool = list(preset.lead_programs)
        rng.shuffle(keys_pool)
        rng.shuffle(leads_pool)

        while est_sec < target_sec:
            bpm = float(rng.randint(preset.bpm_range[0], preset.bpm_range[1]))
            song_dur = bars_per_song * 4.0 * (60.0 / bpm)
            specs.append(
                SongSpec(
                    title=f"track {idx + 1:02d}",
                    preset=preset,
                    bpm=bpm,
                    key_root=keys_pool[idx % len(keys_pool)],
                    lead_program=leads_pool[idx % len(leads_pool)],
                    bars=bars_per_song,
                    seed=rng.randint(1, 2**31 - 1),
                )
            )
            idx += 1
            est_sec += max(10.0, song_dur - self.crossfade_seconds)

        midi_dir = output_dir / "midi"
        output_dir.mkdir(parents=True, exist_ok=True)
        midi_paths = [
            compose_song_midi(spec, midi_dir / f"track_{i + 1:03d}.mid")
            for i, spec in enumerate(specs)
        ]
        wav_paths = [output_dir / f"track_{i + 1:03d}.wav" for i in range(len(specs))]

        t0 = time.perf_counter()
        with concurrent.futures.ThreadPoolExecutor(max_workers=self.workers) as pool:
            list(
                pool.map(
                    lambda pair: render_midi_warm_wav(
                        pair[0],
                        self.soundfont_path,
                        pair[1],
                        lowpass_hz=preset.lowpass_hz,
                    ),
                    zip(midi_paths, wav_paths),
                )
            )
        total_synth = time.perf_counter() - t0
        per_track_sec = total_synth / max(1, len(wav_paths))

        tracks: list[TrackInput] = []
        for i, (wav_path, spec) in enumerate(zip(wav_paths, specs), start=1):
            tracks.append(
                TrackInput(
                    path=wav_path,
                    title=spec.title,
                    prompt=f"{preset.vibe_label} | {spec.bpm:.0f}bpm",
                )
            )
            if progress_cb is not None:
                progress_cb(i, len(specs), wav_path, per_track_sec)

        return tracks
