"""Curated station mood profiles with distinct symbolic musical DNA."""

from __future__ import annotations

import re
from dataclasses import dataclass


def format_duration_phrase(seconds: float | None) -> str:
    """Format duration in seconds into a natural English phrase for video descriptions.

    Examples:
        - 2700s -> '45 minutes'
        - 3600s -> '1 hour'
        - 5400s -> '1.5 hours'
        - 7200s -> '2 hours'
        - 60s -> '1 minute'
    """
    if seconds is None or seconds <= 0:
        return ""
    if seconds < 60:
        sec = max(1, int(round(seconds)))
        return f"{sec} second" if sec == 1 else f"{sec} seconds"
    minutes = round(seconds / 60.0)
    if 55 <= minutes <= 65:
        return "1 hour"
    if minutes < 55:
        return f"{int(minutes)} minute" if minutes == 1 else f"{int(minutes)} minutes"
    hours = minutes / 60.0
    if hours.is_integer():
        h = int(hours)
        return f"{h} hour" if h == 1 else f"{h} hours"
    if abs(minutes - round(hours) * 60) <= 4:
        h = int(round(hours))
        return f"{h} hour" if h == 1 else f"{h} hours"
    half_h = round(hours * 2) / 2
    if abs(minutes - half_h * 60) <= 4:
        return f"{half_h:.1f} hours"
    return f"{hours:.1f} hours"


def format_description_header(header: str, duration_seconds: float | None = None) -> str:
    """Format description header by dynamically updating duration placeholders or '1 hour of' prefixes."""
    if not header or not header.strip():
        return ""
    if duration_seconds is None or duration_seconds <= 0:
        return header
    phrase = format_duration_phrase(duration_seconds)
    if not phrase:
        return header

    if "{duration}" in header:
        return header.replace("{duration}", phrase)

    pattern = r"^(?:1\s*(?:hour|hr|h))\s+of\s+"
    if re.search(pattern, header.strip(), flags=re.IGNORECASE):
        leading_ws = len(header) - len(header.lstrip())
        return header[:leading_ws] + re.sub(pattern, f"{phrase} of ", header.lstrip(), count=1, flags=re.IGNORECASE)

    return header


@dataclass(frozen=True)
class StationPreset:
    """Configuration defining both the vibe metadata and symbolic musical DNA of a station."""

    key: str
    display_name: str
    vibe_label: str
    description: str
    description_line: str
    liminal_places: tuple[str, ...]
    groove: str                  # "bossa_funk", "pocket_funk", "swing", "city_fusion", "ambient_cafe"
    bpm_range: tuple[int, int]
    keys: tuple[int, ...]        # MIDI base roots (48..59)
    comp_program: int            # Main chordal instrument (GM)
    pad_program: int | None      # Optional subtle layer (clean guitar / warm pad)
    bass_program: int            # GM bass program
    lead_programs: tuple[int, ...]
    drum_program: int            # GM kit on ch 9 (40 = brush kit, 0 = standard soft)
    lowpass_hz: int              # Tape warmth roll-off
    funkiness: float             # 0.0 (ambient) .. 1.0 (pocket funk)
    prompts: tuple[str, ...]
    tags: tuple[str, ...]

    def format_description_line(self, duration_seconds: float | None = None) -> str:
        """Return the description line formatted with dynamic mix duration."""
        return format_description_header(self.description_line, duration_seconds)


PRESETS: dict[str, StationPreset] = {
    "elevator_bossa": StationPreset(
        key="elevator_bossa",
        display_name="Elevator Bossa",
        vibe_label="elevator bossa",
        description="Warm Rhodes bossa nova with a subtle funky pocket, upright bass, and brushed percussion",
        description_line="1 hour of warm 1970s rhodes, bossa nova & chill elevator jazz.",
        liminal_places=("floor 7", "mall atrium", "lobby b", "service elevator", "terminal 2"),
        groove="bossa_funk",
        bpm_range=(90, 108),
        keys=(48, 50, 51, 53, 55, 56, 58),
        comp_program=4,          # Rhodes Electric Piano
        pad_program=27,          # Subtle clean electric guitar chucks
        bass_program=32,         # Acoustic Upright Bass
        lead_programs=(11, 24, 73, 4),  # Vibraphone, Nylon Guitar, Flute, Rhodes
        drum_program=40,         # Brush kit
        lowpass_hz=8400,
        funkiness=0.45,
        prompts=(
            "smooth 1970s elevator bossa nova, warm Rhodes electric piano, gentle brushed snare, soft upright bass, no vocals",
            "retro shopping mall muzak, clean nylon string acoustic guitar, mellow vibraphone chords, relaxed bossa groove",
            "japanese city lounge instrumental, warm electric piano melody, soft shaker percussion, muted bassline",
            "vintage hotel lobby music, smooth Rhodes chords, gentle flute lead, light bossa nova rhythm",
        ),
        tags=(
            "elevator music",
            "bossa nova",
            "lounge jazz",
            "background music",
            "study music",
            "chill jazz",
        ),
    ),
    "funky_lobby": StationPreset(
        key="funky_lobby",
        display_name="Lobby Funk",
        vibe_label="lobby funk",
        description="Slightly funky 70s Rhodes & Wurlitzer pocket, fingered bass octave pickups, clean guitar stabs",
        description_line="1 hour of smooth 70s rhodes, lobby funk & laid-back background groove.",
        liminal_places=("floor 4", "hotel lobby", "night reception", "waiting room", "b2 parking"),
        groove="pocket_funk",
        bpm_range=(94, 110),
        keys=(48, 50, 52, 53, 55, 57, 58),
        comp_program=4,          # Rhodes Electric Piano
        pad_program=27,          # Clean jazz/funk electric guitar
        bass_program=33,         # Fingered Electric Bass
        lead_programs=(5, 11, 27, 66, 73),  # EP2, Vibes, Clean Guitar, Tenor Sax, Flute
        drum_program=40,         # Brush kit kept pocketed & warm
        lowpass_hz=9600,
        funkiness=0.72,
        prompts=(
            "chill 1970s Japanese elevator funk, warm Rhodes chords, clean guitar syncopation, fingered bass groove, no vocals",
            "laid back lounge funk instrumental, Wurlitzer electric piano, subtle brushed drums, smooth bassline",
            "retro hotel lobby groove, mellow electric guitar and vibraphone, pocketed funk rhythm, relaxed tempo",
            "warm analog jazz funk, Rhodes electric piano, smooth saxophone accents, calm background groove",
        ),
        tags=(
            "lobby funk",
            "jazz funk",
            "chill funk",
            "elevator music",
            "lounge music",
            "background groove",
        ),
    ),
    "late_night_jazz": StationPreset(
        key="late_night_jazz",
        display_name="Midnight Jazz",
        vibe_label="midnight jazz",
        description="Smoky walking upright bass, dark extended voicings, muted trumpet and tenor sax",
        description_line="1 hour of late night smooth jazz, upright bass, muted horn & soft piano.",
        liminal_places=("3am lounge", "rainy corner", "last train", "empty bar", "alley 02"),
        groove="swing",
        bpm_range=(72, 88),
        keys=(48, 50, 51, 53, 56, 58),
        comp_program=4,          # Warm Rhodes / felt piano mood
        pad_program=None,
        bass_program=32,         # Acoustic Upright Bass
        lead_programs=(59, 66, 11, 0),  # Muted Trumpet, Tenor Sax, Vibes, Acoustic Piano
        drum_program=40,         # Brush kit
        lowpass_hz=6800,
        funkiness=0.20,
        prompts=(
            "late night smooth jazz, mellow tenor saxophone, soft felt piano chords, upright bass, brushed drums, no vocals",
            "midnight rain jazz instrumental, muted trumpet melody, warm electric piano, slow walking bass",
            "quiet cocktail lounge piano trio, gentle jazz chord voicings, soft cymbal swells, warm upright bass",
            "noir cafe jazz, mellow acoustic piano and muted horn, gentle brushed rhythm, deep relaxing atmosphere",
        ),
        tags=(
            "midnight jazz",
            "late night jazz",
            "smooth jazz",
            "chill jazz",
            "background jazz",
            "relaxing jazz",
        ),
    ),
    "lounge_fusion": StationPreset(
        key="lounge_fusion",
        display_name="Resort Fusion",
        vibe_label="resort fusion",
        description="80s Japanese resort & weather-channel fusion: DX7 EP, warm pad, fretless bass, clean guitar",
        description_line="1 hour of 80s japanese resort fusion, electric piano & fretless bass.",
        liminal_places=("ocean view", "rooftop 1986", "local forecast", "coastline fm", "suite 404"),
        groove="city_fusion",
        bpm_range=(88, 104),
        keys=(49, 51, 53, 54, 56, 58),
        comp_program=5,          # Chorused / FM Electric Piano 2
        pad_program=89,          # Warm Pad
        bass_program=35,         # Fretless Bass
        lead_programs=(27, 11, 66, 81),  # Clean Guitar, Vibes, Tenor Sax, Soft Lead
        drum_program=40,
        lowpass_hz=9200,
        funkiness=0.58,
        prompts=(
            "smooth 1980s lounge jazz fusion, clean chorus electric guitar, warm DX7 electric piano, fretless bass, instrumental",
            "japanese resort lounge instrumental, silky synth pad, soft electric piano arpeggios, laid back groove",
            "retro weather channel smooth jazz, warm Rhodes and mellow synth pad, gentle bassline, calm nostalgic mood",
            "chill jazz fusion, clean warm guitar lead, lush electric piano chords, soft mid-tempo groove",
        ),
        tags=(
            "resort fusion",
            "jazz fusion",
            "weather channel music",
            "city pop instrumental",
            "mallsoft",
            "lounge music",
        ),
    ),
    "ambient_cafe": StationPreset(
        key="ambient_cafe",
        display_name="Rainy Cafe",
        vibe_label="rainy cafe",
        description="Sparse minimalist Rhodes & felt piano over warm pad, quiet upright bass, gentle brush whisper",
        description_line="1 hour of quiet cafe piano, warm analog pads & gentle study jazz.",
        liminal_places=("window seat", "closing time", "rainy street", "2am study", "corner table"),
        groove="ambient_cafe",
        bpm_range=(68, 82),
        keys=(48, 50, 53, 55, 57),
        comp_program=4,          # Rhodes Electric Piano
        pad_program=89,          # Warm Pad
        bass_program=32,         # Acoustic Upright Bass
        lead_programs=(0, 11, 24),  # Soft Acoustic Piano, Vibraphone, Nylon Guitar
        drum_program=40,
        lowpass_hz=6400,
        funkiness=0.10,
        prompts=(
            "minimalist cafe jazz piano, soft felt upright piano, subtle upright bass notes, warm cozy room tone, instrumental",
            "quiet rainy morning jazz, gentle acoustic guitar fingerpicking, warm Rhodes pad, calm unhurried tempo",
            "peaceful study jazz instrumental, warm piano voicings, soft vibraphone shimmer, very gentle groove",
            "soft ambient cafe lounge, mellow electric piano chords, deep warm bass, calm background listening",
        ),
        tags=(
            "rainy cafe",
            "cafe music",
            "study music",
            "ambient jazz",
            "piano jazz",
            "focus music",
        ),
    ),
}


def get_preset(name: str) -> StationPreset:
    """Return a station preset by key, raising ValueError if unknown."""
    if name not in PRESETS:
        available = ", ".join(sorted(PRESETS))
        raise ValueError(f"Unknown preset '{name}'. Available: {available}")
    return PRESETS[name]
