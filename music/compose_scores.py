#!/usr/bin/env python3
"""Compose 6 original electronic-percussion MIDI scores for Chronos Kinetic Studio.

Style 1 (Cyber-Electronic + Jazz Marimba Percussion):
  1. S1_01_Neon_Marimba_Pulse   (126 BPM, D Dorian / Dm9, ~95s)
  2. S1_02_Chrome_Syncopation   (124 BPM, F Minor Jazz-Fusion 54% swing, ~96s)
  3. S1_03_Voltage_Groove_Suite (128 BPM, C Minor Electro-Jazz, ~97s)

Style 3 (Epic Progressive Minimalist Electronic):
  4. S3_01_Kinetic_Cathedral    (132 BPM, A Minor 3-vs-4 polyrhythm, ~105s)
  5. S3_02_Chronos_Engine       (130 BPM, E Minor clockwork interlocking, ~103s)
  6. S3_03_Solaris_Ascent       (134 BPM, D Minor -> F Major epic modulation, ~104s)
"""
from __future__ import annotations

import json
import math
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import mido

OUT_DIR = Path(__file__).resolve().parent / "scores"
TICKS_PER_BEAT = 480
LEAD_IN_SEC = 0.30
TAIL_SEC = 3.00

# MIDI Channels & GM Programs aligned to Chronos Kinetic Studio instrument rig
CH_MARIMBA = 0       # Prog 12 Marimba        (notes 48..87)
CH_VIBES = 1         # Prog 11 Vibraphone     (notes 53..88) -> also drives MonoRail pitch
CH_BASS = 2          # Prog 33 Finger Bass    (notes 28..55) -> triple_bass
CH_BELLS = 3         # Prog 14 Tubular Bells  (notes 60..79)
CH_PAD = 4           # Prog 89 Warm Pad       (sustained chords)
CH_ARP = 5           # Prog 81 Saw Lead       (electronic pluck/arp)
CH_DRUMS = 9         # Percussion

PROGRAMS = {
    CH_MARIMBA: 12,
    CH_VIBES: 11,
    CH_BASS: 33,
    CH_BELLS: 14,
    CH_PAD: 89,
    CH_ARP: 81,
}

RANGES = {
    CH_MARIMBA: (48, 87),
    CH_VIBES: (53, 88),
    CH_BASS: (28, 55),
    CH_BELLS: (60, 79),
    CH_PAD: (45, 84),
    CH_ARP: (48, 96),
}

# Drum notes
KICK = 36
RIM = 37
SNARE = 38
HANDCLAP = 39
SNARE2 = 40
TOM_LOW_FLOOR = 41
CHH = 42
TOM_HIGH_FLOOR = 43
PHH = 44
TOM_LOW = 45
OHH = 46
TOM_MID = 47
TOM_HIGH = 48
CRASH1 = 49
RIDE = 51
CRASH2 = 57
WOOD_HI = 76
WOOD_LO = 77


def drum_to_instrument(note: int) -> str:
    if note == KICK:
        return "bass_drum"
    if note in (CHH, PHH, OHH):
        return "hihat"
    if note in (CRASH1, CRASH2, RIDE):
        return "cymbal"
    return "drums"


def ch_to_instrument(ch: int, note: int) -> str:
    if ch == CH_MARIMBA:
        return "marimba"
    if ch == CH_VIBES:
        return "vibes"
    if ch == CH_BASS:
        return "triple_bass"
    if ch == CH_BELLS:
        return "tubular_bells"
    if ch == CH_PAD:
        return "synth_pad"
    if ch == CH_ARP:
        return "cyber_arp"
    return drum_to_instrument(note)


@dataclass
class NoteEvt:
    channel: int
    start_beat: float
    dur_beats: float
    pitch: int
    velocity: int


class ScoreBuilder:
    def __init__(
        self,
        name: str,
        title_cn: str,
        style_label: str,
        bpm: float,
        key_name: str,
        summary_cn: str,
        swing_16: float = 0.0,
        seed: int = 42,
    ) -> None:
        self.name = name
        self.title_cn = title_cn
        self.style_label = style_label
        self.bpm = float(bpm)
        self.key_name = key_name
        self.summary_cn = summary_cn
        self.swing_16 = swing_16
        self.rng = random.Random(seed)
        self.notes: list[NoteEvt] = []
        self.sections: list[dict] = []

    def mark_section(self, name: str, bar_start: int, bar_end: int) -> None:
        sec_per_beat = 60.0 / self.bpm
        self.sections.append(
            {
                "name": name,
                "bar_start": bar_start,
                "bar_end": bar_end,
                "start_sec": round(LEAD_IN_SEC + (bar_start * 4.0) * sec_per_beat, 3),
                "end_sec": round(LEAD_IN_SEC + (bar_end * 4.0) * sec_per_beat, 3),
            }
        )

    @staticmethod
    def clamp_pitch(ch: int, pitch: int) -> int:
        if ch == CH_DRUMS:
            return pitch
        lo, hi = RANGES[ch]
        while pitch < lo:
            pitch += 12
        while pitch > hi:
            pitch -= 12
        return max(lo, min(hi, pitch))

    def _apply_swing(self, beat: float) -> float:
        if self.swing_16 <= 0.0:
            return beat
        # Delay odd 16th subdivisions slightly (0.25 -> 0.25 + swing_16)
        eighth_idx = math.floor(beat * 2.0 + 1e-6)
        frac = beat - eighth_idx * 0.5
        if abs(frac - 0.25) < 0.03:
            return beat + self.swing_16
        return beat

    def add(
        self,
        ch: int,
        beat: float,
        dur: float,
        pitch: int,
        vel: int,
        humanize_t: float = 0.005,
        humanize_v: int = 5,
        swing: bool = True,
    ) -> None:
        if beat < 0 or vel <= 0:
            return
        b = self._apply_swing(beat) if swing else beat
        if humanize_t > 0 and ch != CH_DRUMS and ch != CH_BASS:
            b = max(0.0, b + self.rng.uniform(-humanize_t, humanize_t))
        elif humanize_t > 0 and ch in (CH_DRUMS, CH_BASS) and pitch != KICK:
            b = max(0.0, b + self.rng.uniform(-humanize_t * 0.4, humanize_t * 0.4))
        v = vel + (self.rng.randint(-humanize_v, humanize_v) if humanize_v > 0 else 0)
        v = max(18, min(127, v))
        p = self.clamp_pitch(ch, int(pitch))
        self.notes.append(NoteEvt(ch, b, max(0.06, float(dur)), p, v))

    def add_chord(
        self,
        ch: int,
        beat: float,
        dur: float,
        pitches: Iterable[int],
        vel: int,
        strum: float = 0.0,
        humanize_v: int = 4,
    ) -> None:
        for i, p in enumerate(pitches):
            self.add(ch, beat + i * strum, dur, p, vel, humanize_t=0.003, humanize_v=humanize_v)

    def _enforce_marimba_polyphony(self) -> None:
        """Keep simultaneous Marimba notes <= 4 to match 4 mallet strikers cleanly."""
        marimba = [n for n in self.notes if n.channel == CH_MARIMBA]
        others = [n for n in self.notes if n.channel != CH_MARIMBA]
        marimba.sort(key=lambda x: (x.start_beat, -x.velocity))
        active: list[NoteEvt] = []
        kept: list[NoteEvt] = []
        for ev in marimba:
            active = [a for a in active if a.start_beat + min(a.dur_beats, 0.45) > ev.start_beat + 0.01]
            # Avoid exact duplicate same pitch within 0.04 beats
            if any(a.pitch == ev.pitch and abs(a.start_beat - ev.start_beat) < 0.04 for a in kept[-6:]):
                continue
            if len(active) >= 4:
                # Keep highest and lowest voices plus strongest
                active.sort(key=lambda a: a.velocity)
                if ev.velocity > active[0].velocity:
                    rem = active.pop(0)
                    if rem in kept:
                        kept.remove(rem)
                else:
                    continue
            active.append(ev)
            kept.append(ev)
        self.notes = others + kept

    def export(self) -> dict:
        self._enforce_marimba_polyphony()
        tempo_us = mido.bpm2tempo(self.bpm)
        sec_per_beat = 60.0 / self.bpm
        lead_ticks = int(round((LEAD_IN_SEC / sec_per_beat) * TICKS_PER_BEAT))

        mid = mido.MidiFile(type=1, ticks_per_beat=TICKS_PER_BEAT)
        meta_tr = mido.MidiTrack()
        meta_tr.append(mido.MetaMessage("track_name", name=self.name, time=0))
        meta_tr.append(mido.MetaMessage("set_tempo", tempo=tempo_us, time=0))
        meta_tr.append(mido.MetaMessage("time_signature", numerator=4, denominator=4, time=0))
        meta_tr.append(mido.MetaMessage("end_of_track", time=0))
        mid.tracks.append(meta_tr)

        events_out: list[dict] = []
        inst_counts: dict[str, int] = {}

        ch_names = {
            CH_MARIMBA: "marimba",
            CH_VIBES: "vibes",
            CH_BASS: "triple_bass",
            CH_BELLS: "tubular_bells",
            CH_PAD: "synth_pad",
            CH_ARP: "cyber_arp",
            CH_DRUMS: "drums",
        }

        max_end_sec = 0.0
        for ch in (CH_MARIMBA, CH_VIBES, CH_BASS, CH_BELLS, CH_PAD, CH_ARP, CH_DRUMS):
            tr = mido.MidiTrack()
            tr.append(mido.MetaMessage("track_name", name=ch_names[ch], time=0))
            if ch in PROGRAMS:
                tr.append(mido.Message("program_change", channel=ch, program=PROGRAMS[ch], time=0))
            if ch != CH_DRUMS:
                tr.append(mido.Message("control_change", channel=ch, control=7, value=115, time=0))

            ch_notes = [n for n in self.notes if n.channel == ch]
            raw_msgs: list[tuple[int, int, str, int, int]] = []
            for ev in ch_notes:
                t0_tick = lead_ticks + int(round(ev.start_beat * TICKS_PER_BEAT))
                dur_ticks = max(24, int(round(ev.dur_beats * TICKS_PER_BEAT)))
                t1_tick = t0_tick + dur_ticks
                raw_msgs.append((t0_tick, 1, "note_on", ev.pitch, ev.velocity))
                raw_msgs.append((t1_tick, 0, "note_off", ev.pitch, 0))

                t_sec = LEAD_IN_SEC + ev.start_beat * sec_per_beat
                d_sec = ev.dur_beats * sec_per_beat
                max_end_sec = max(max_end_sec, t_sec + d_sec)
                inst = ch_to_instrument(ch, ev.pitch)
                inst_counts[inst] = inst_counts.get(inst, 0) + 1
                events_out.append(
                    {
                        "time": round(t_sec, 4),
                        "frame": int(round(t_sec * 30.0)),
                        "instrument": inst,
                        "midi_note": int(ev.pitch),
                        "velocity": int(ev.velocity),
                        "duration": round(d_sec, 4),
                    }
                )

            raw_msgs.sort(key=lambda x: (x[0], x[1], x[3]))
            prev_tick = 0
            for tick, _ord, kind, pitch, vel in raw_msgs:
                dt = max(0, tick - prev_tick)
                tr.append(mido.Message(kind, channel=ch, note=pitch, velocity=vel, time=dt))
                prev_tick = tick
            tr.append(mido.MetaMessage("end_of_track", time=TICKS_PER_BEAT))
            mid.tracks.append(tr)

        events_out.sort(key=lambda e: (e["time"], e["instrument"], e["midi_note"]))
        total_dur = round(max_end_sec + TAIL_SEC, 3)

        OUT_DIR.mkdir(parents=True, exist_ok=True)
        mid_path = OUT_DIR / f"{self.name}.mid"
        ev_path = OUT_DIR / f"{self.name}.events.json"
        mid.save(mid_path)

        payload = {
            "name": self.name,
            "title": self.title_cn,
            "style": self.style_label,
            "bpm": self.bpm,
            "key": self.key_name,
            "fps": 30.0,
            "frame_count": int(round(total_dur * 30.0)),
            "duration_sec": total_dur,
            "summary": self.summary_cn,
            "sections": self.sections,
            "instruments": sorted(inst_counts.keys()),
            "instrument_counts": dict(sorted(inst_counts.items())),
            "total_events": len(events_out),
            "events": events_out,
        }
        ev_path.write_text(json.dumps(payload, indent=1, ensure_ascii=False))
        return payload


# ---------------------------------------------------------------------------
# Musical helper patterns
# ---------------------------------------------------------------------------

def add_tom_fill(sb: ScoreBuilder, bar_start: float, base_vel: int = 94, style: str = "jazz") -> None:
    if style == "jazz":
        # Syncopated snare/tom cascade in last 2 beats of the bar
        steps = [
            (2.00, SNARE, 0.9), (2.25, TOM_HIGH, 0.85), (2.50, TOM_MID, 0.9),
            (2.75, SNARE, 0.72), (3.00, TOM_MID, 0.92), (3.25, TOM_LOW, 0.96),
            (3.50, TOM_LOW_FLOOR, 1.0), (3.75, SNARE, 1.04),
        ]
    else:
        # Driving cinematic tom build across last 2 beats
        steps = [
            (2.00, TOM_HIGH, 0.86), (2.25, TOM_HIGH, 0.78), (2.50, TOM_MID, 0.90),
            (2.75, TOM_MID, 0.84), (3.00, TOM_LOW, 0.95), (3.25, TOM_LOW, 0.90),
            (3.50, TOM_LOW_FLOOR, 1.0), (3.75, SNARE, 1.05),
        ]
    for off, note, mul in steps:
        sb.add(CH_DRUMS, bar_start + off, 0.2, note, int(base_vel * mul), humanize_v=4)
        if off in (2.5, 3.5):
            sb.add(CH_DRUMS, bar_start + off, 0.2, KICK, int(base_vel * 0.9), humanize_v=2)


def add_electro_jazz_drums(
    sb: ScoreBuilder,
    bar: int,
    energy: int,
    fill: bool = False,
    funky_kick: bool = True,
) -> None:
    b0 = bar * 4.0
    if energy == 0:
        # Light tick/rim groove
        for s in (0, 2, 4, 6, 8, 10, 12, 14):
            sb.add(CH_DRUMS, b0 + s * 0.25, 0.12, CHH, 58 if s % 4 == 0 else 42)
        sb.add(CH_DRUMS, b0 + 1.5, 0.12, RIM, 62)
        sb.add(CH_DRUMS, b0 + 3.0, 0.12, WOOD_HI, 66)
        return

    # Electronic 4-on-floor or funky syncopated kick
    if funky_kick:
        kicks = [0.0, 1.0, 2.0, 2.75, 3.0] if bar % 2 == 0 else [0.0, 0.75, 2.0, 3.0, 3.5]
    else:
        kicks = [0.0, 1.0, 2.0, 3.0]
    for k in kicks:
        sb.add(CH_DRUMS, b0 + k, 0.25, KICK, 110 if k in (0.0, 2.0) else 94, humanize_v=3)

    if not fill:
        # Backbeat snare + jazz ghost notes
        sb.add(CH_DRUMS, b0 + 1.0, 0.22, SNARE, 98 if energy == 1 else 112)
        sb.add(CH_DRUMS, b0 + 3.0, 0.22, SNARE, 102 if energy == 1 else 115)
        for g in (1.75, 2.25, 3.75):
            if (bar + int(g * 4)) % 2 == 0:
                sb.add(CH_DRUMS, b0 + g, 0.12, SNARE, 46 if energy == 1 else 54)
    else:
        sb.add(CH_DRUMS, b0 + 1.0, 0.22, SNARE, 106)
        add_tom_fill(sb, b0, base_vel=96 if energy == 1 else 108, style="jazz")

    # 16th hats with open-hat lift on offbeats + woodblock spice
    for s in range(16):
        if fill and s >= 8:
            continue
        t = b0 + s * 0.25
        if s in (6, 14) and energy >= 2:
            sb.add(CH_DRUMS, t, 0.28, OHH, 78)
        elif s % 4 == 2:
            sb.add(CH_DRUMS, t, 0.15, PHH if energy == 1 else OHH if s == 14 else CHH, 82)
        elif s % 2 == 0:
            sb.add(CH_DRUMS, t, 0.12, RIDE if energy >= 2 else CHH, 68)
        else:
            sb.add(CH_DRUMS, t, 0.10, CHH, 48 + (8 if energy >= 2 else 0))

    if energy >= 2 and not fill and bar % 2 == 1:
        sb.add(CH_DRUMS, b0 + 0.5, 0.1, WOOD_HI, 72)
        sb.add(CH_DRUMS, b0 + 2.25, 0.1, WOOD_LO, 68)


def add_epic_minimal_drums(
    sb: ScoreBuilder,
    bar: int,
    energy: int,
    fill: bool = False,
) -> None:
    """Energy: 0=tick/shaker, 1=4-floor motor, 2=full driving w/ percussion, 3=climax."""
    b0 = bar * 4.0
    if energy == 0:
        for s in range(0, 16, 2):
            sb.add(CH_DRUMS, b0 + s * 0.25, 0.12, CHH, 60 if s % 4 == 0 else 40)
        if bar % 2 == 0:
            sb.add(CH_DRUMS, b0 + 0.0, 0.15, WOOD_LO, 62)
            sb.add(CH_DRUMS, b0 + 1.5, 0.15, WOOD_HI, 56)
        return

    # Tight four-on-the-floor pulse
    for k in (0.0, 1.0, 2.0, 3.0):
        sb.add(CH_DRUMS, b0 + k, 0.28, KICK, 112 if energy >= 2 else 98, humanize_v=2)

    if energy >= 2 and not fill:
        sb.add(CH_DRUMS, b0 + 1.0, 0.25, SNARE2, 92 + energy * 6)
        sb.add(CH_DRUMS, b0 + 3.0, 0.25, SNARE2, 96 + energy * 6)
        if energy >= 3:
            sb.add(CH_DRUMS, b0 + 1.0, 0.20, HANDCLAP, 84)
            sb.add(CH_DRUMS, b0 + 3.0, 0.20, HANDCLAP, 88)
            # Epic low tom pulse on 8ths
            for t_off in (0.5, 1.5, 2.5, 3.25, 3.5):
                sb.add(CH_DRUMS, b0 + t_off, 0.22, TOM_LOW if t_off != 3.5 else TOM_LOW_FLOOR, 76)
    elif fill:
        if energy >= 2:
            sb.add(CH_DRUMS, b0 + 1.0, 0.25, SNARE2, 96)
        add_tom_fill(sb, b0, base_vel=94 + energy * 5, style="epic")

    # Crisp 16th cyber hats / ride shimmer
    for s in range(16):
        if fill and s >= 8:
            continue
        t = b0 + s * 0.25
        if s % 4 == 2:
            sb.add(CH_DRUMS, t, 0.22, OHH if energy >= 2 else CHH, 80 + energy * 4)
        elif s % 2 == 0:
            sb.add(CH_DRUMS, t, 0.12, RIDE if energy >= 3 else CHH, 68)
        else:
            sb.add(CH_DRUMS, t, 0.08, CHH, 46 + energy * 5)


# ---------------------------------------------------------------------------
# Style 1, Track 1: S1_01_Neon_Marimba_Pulse (126 BPM, D Dorian / Dm9, 48 bars)
# ---------------------------------------------------------------------------

def build_s1_01() -> dict:
    sb = ScoreBuilder(
        name="S1_01_Neon_Marimba_Pulse",
        title_cn="霓虹木琴律动 (Neon Marimba Pulse)",
        style_label="Style 1 · 赛博电子 + 爵士马林巴",
        bpm=126.0,
        key_name="D Dorian (Dm9 - G13 - Bbmaj7 - A7alt)",
        summary_cn="126 BPM 四四拍赛博放克律动：D小九和弦马林巴切分旋律与颤音琴爵士对答，中段悬停后管钟与双倍琶音爆发高潮。",
        swing_16=0.0,
        seed=101,
    )

    chords = [
        # (root_bass, pad_notes, vibe_voicing, scale_notes)
        (38, [50, 57, 60, 64], [60, 64, 67, 69], [50, 53, 55, 57, 60, 62, 64, 67, 69, 72, 74]),  # Dm9
        (43, [43, 55, 59, 64], [59, 64, 65, 69], [50, 55, 59, 62, 64, 65, 69, 71, 74, 76]),      # G13
        (34, [46, 53, 57, 62], [57, 60, 62, 65], [46, 50, 53, 57, 60, 62, 65, 69, 74]),          # Bbmaj7
        (33, [45, 52, 55, 61], [55, 61, 64, 67], [45, 49, 52, 55, 58, 61, 64, 67, 73, 76]),      # A7b9/#9
    ]

    sb.mark_section("Intro (霓虹觉醒)", 0, 8)
    sb.mark_section("Groove A (放克木琴主题)", 8, 16)
    sb.mark_section("Interplay B (爵士九和弦对答)", 16, 24)
    sb.mark_section("Breakdown (悬浮蓄能)", 24, 32)
    sb.mark_section("Climax C (全编制爆发)", 32, 44)
    sb.mark_section("Outro (余韵收束)", 44, 48)

    # Motifs in scale indices
    motif_a = [
        (0.0, 0.45, 74, 102), (0.75, 0.35, 77, 94), (1.0, 0.35, 76, 98),
        (1.5, 0.45, 72, 92), (2.0, 0.30, 69, 96), (2.5, 0.35, 72, 88),
        (3.0, 0.30, 74, 104), (3.5, 0.35, 81, 100),
    ]
    motif_b = [
        (0.0, 0.25, 74, 96), (0.25, 0.25, 76, 90), (0.5, 0.4, 79, 104),
        (1.25, 0.3, 77, 92), (1.75, 0.35, 74, 98), (2.25, 0.25, 72, 90),
        (2.5, 0.35, 69, 96), (3.0, 0.25, 72, 92), (3.25, 0.25, 74, 96), (3.75, 0.35, 76, 102),
    ]

    for bar in range(48):
        b0 = bar * 4.0
        root, pad, vibe, scale = chords[bar % 4]

        # Pad on every bar (or 2 bars in intro)
        if bar < 44:
            vel_pad = 64 if bar < 8 else 78 if bar < 24 else 68 if bar < 32 else 90
            sb.add_chord(CH_PAD, b0, 3.92, pad, vel_pad)

        # Cyber Arp 16th groove
        arp_vel = 52 if bar < 8 else 68 if bar < 24 else 58 if bar < 32 else 82
        arp_seq = [pad[0] + 12, pad[2] + 12, pad[3] + 12, pad[1] + 24]
        for s in range(16):
            if bar < 4 and s % 2 == 1:
                continue
            if 24 <= bar < 28 and s % 4 not in (0, 3):
                continue
            n = arp_seq[(s + bar) % len(arp_seq)]
            if s % 4 == 0:
                v = arp_vel + 10
            elif s % 2 == 1:
                v = arp_vel - 14
            else:
                v = arp_vel
            sb.add(CH_ARP, b0 + s * 0.25, 0.18, n, v)

        # Drums
        if 4 <= bar < 8:
            add_electro_jazz_drums(sb, bar, energy=0)
            if bar == 7:
                add_tom_fill(sb, b0, base_vel=86, style="jazz")
        elif 8 <= bar < 16:
            add_electro_jazz_drums(sb, bar, energy=1, fill=(bar == 15))
        elif 16 <= bar < 24:
            add_electro_jazz_drums(sb, bar, energy=2, fill=(bar == 23))
        elif 24 <= bar < 28:
            add_electro_jazz_drums(sb, bar, energy=0)
        elif 28 <= bar < 32:
            # Snare build
            add_electro_jazz_drums(sb, bar, energy=0)
            subdiv = 2 if bar < 30 else 4
            for k in range(4 * subdiv):
                t = b0 + k / subdiv
                v = int(52 + 62 * ((bar - 28 + k / (4 * subdiv)) / 4.0))
                sb.add(CH_DRUMS, t, 0.12, SNARE, v)
                if k % subdiv == 0:
                    sb.add(CH_DRUMS, t, 0.2, KICK, 84)
        elif 32 <= bar < 44:
            add_electro_jazz_drums(sb, bar, energy=2, fill=(bar in (39, 43)))

        if bar in (8, 16, 32, 44):
            sb.add(CH_DRUMS, b0, 1.5, CRASH1 if bar != 32 else CRASH2, 108)

        # Triple Bass
        if 8 <= bar < 24 or 32 <= bar < 44:
            oct_bass = root - 12 if root >= 40 else root
            bass_pat = [
                (0.0, 0.65, oct_bass, 108), (0.75, 0.22, oct_bass + 12, 92),
                (1.5, 0.40, oct_bass + 7, 94), (2.0, 0.45, oct_bass, 104),
                (2.75, 0.22, oct_bass + 10, 90), (3.25, 0.30, oct_bass + 12, 96),
                (3.75, 0.22, oct_bass + 7, 88),
            ]
            for off, d, npitch, nv in bass_pat:
                sb.add(CH_BASS, b0 + off, d, npitch, nv + (8 if bar >= 32 else 0))

        # Marimba & Vibraphone
        if 4 <= bar < 8:
            sb.add_chord(CH_VIBES, b0, 1.8, vibe, 74, strum=0.04)
            sb.add(CH_MARIMBA, b0 + 2.0, 0.4, scale[3], 76)
            sb.add(CH_MARIMBA, b0 + 2.5, 0.4, scale[4], 82)
            sb.add(CH_MARIMBA, b0 + 3.0, 0.6, scale[5], 88)
        elif 8 <= bar < 16:
            pat = motif_a if bar % 2 == 0 else motif_b
            for off, d, p, v in pat:
                p_adj = p if bar % 4 != 2 else p - 2
                sb.add(CH_MARIMBA, b0 + off, d, p_adj, v)
            # Jazz vibes stab on & of 2 and 4
            sb.add_chord(CH_VIBES, b0 + 1.5, 0.9, vibe, 84, strum=0.02)
            if bar % 2 == 1:
                sb.add_chord(CH_VIBES, b0 + 3.5, 0.7, vibe, 78, strum=0.02)
        elif 16 <= bar < 24:
            # Call & response: Marimba plays bars 0,2 / Vibes jazz chords+runs play bars 1,3
            if bar % 2 == 0:
                for off, d, p, v in motif_b:
                    sb.add(CH_MARIMBA, b0 + off, d, p, v + 6)
                sb.add(CH_MARIMBA, b0 + 0.0, 0.45, pad[0], 90)
                sb.add_chord(CH_VIBES, b0 + 2.5, 1.2, vibe, 88, strum=0.03)
            else:
                # Rapid jazz marimba harmonic accompaniment + vibes top melody
                for s in range(0, 16, 2):
                    n = scale[(s + bar * 3) % len(scale)]
                    sb.add(CH_MARIMBA, b0 + s * 0.25, 0.22, n, 82 + (s % 4 == 0) * 14)
                top_mel = [(0.0, 0.6, vibe[3] + 12), (0.75, 0.5, vibe[2] + 12),
                           (1.5, 0.8, vibe[1] + 12), (2.75, 0.6, vibe[3] + 12), (3.5, 0.5, vibe[2] + 12)]
                for off, d, p in top_mel:
                    sb.add(CH_VIBES, b0 + off, d, p, 98)
        elif 24 <= bar < 32:
            # Floating vibes chords + tubular bell accents
            sb.add_chord(CH_VIBES, b0 + 0.0, 2.2, vibe, 76, strum=0.05)
            sb.add_chord(CH_VIBES, b0 + 2.5, 1.4, [v + 12 for v in vibe[:2]], 72, strum=0.03)
            if bar % 2 == 0:
                sb.add(CH_BELLS, b0 + 0.0, 2.8, root + 24, 92)
            if bar >= 28:
                # Ascending marimba crescendo into climax
                for s in range(0, 16, 2):
                    idx = (bar - 28) * 4 + (s // 2)
                    p = scale[idx % len(scale)]
                    sb.add(CH_MARIMBA, b0 + s * 0.25, 0.22, p, 64 + (bar - 28) * 10)
        elif 32 <= bar < 44:
            # Climax: Marimba & Vibes locked in wide energetic jazz-cyber lines + bells on downbeats
            for off, d, p, v in (motif_a if bar % 2 == 0 else motif_b):
                sb.add(CH_MARIMBA, b0 + off, d, p, min(122, v + 12))
                sb.add(CH_MARIMBA, b0 + off, d, p - 12, 86)
                sb.add(CH_VIBES, b0 + off, d + 0.2, p + 12, min(116, v))
            if bar % 2 == 0:
                sb.add_chord(CH_BELLS, b0 + 0.0, 2.4, [root + 24, root + 31], 106, strum=0.02)
            else:
                sb.add(CH_BELLS, b0 + 2.5, 1.8, pad[2] + 12, 98)
        else:
            # Outro
            if bar == 44:
                sb.add(CH_BASS, b0, 2.5, 38, 96)
                sb.add_chord(CH_VIBES, b0, 3.8, [62, 64, 69, 72, 76], 94, strum=0.06)
                sb.add_chord(CH_MARIMBA, b0, 1.2, [50, 57, 62, 69], 96, strum=0.04)
                sb.add_chord(CH_BELLS, b0, 4.0, [62, 69], 104, strum=0.02)
            elif bar == 46:
                sb.add_chord(CH_VIBES, b0, 3.0, [69, 72, 76], 62, strum=0.08)

    return sb.export()


# ---------------------------------------------------------------------------
# Style 1, Track 2: S1_02_Chrome_Syncopation (124 BPM, F Minor Jazz-Fusion 54% swing)
# ---------------------------------------------------------------------------

def build_s1_02() -> dict:
    sb = ScoreBuilder(
        name="S1_02_Chrome_Syncopation",
        title_cn="镀铬切分爵士 (Chrome Syncopation)",
        style_label="Style 1 · 赛博电子 + 爵士马林巴 (Swing)",
        bpm=124.0,
        key_name="F Minor Fusion (Fm11 - DbMaj7#11 - Bbm9 - C7#9)",
        summary_cn="124 BPM 微摇摆(54% Swing)电音爵士：半音阶装饰音马林巴、碎拍切分底鼓与Walking放克贝斯，打造机械灵巧感。",
        swing_16=0.04,
        seed=102,
    )

    chords = [
        (41, [53, 60, 63, 67], [63, 67, 70, 72], [53, 55, 56, 60, 63, 65, 67, 68, 72, 75, 77]),  # Fm11
        (37, [49, 56, 60, 65], [60, 65, 67, 72], [49, 53, 55, 56, 60, 61, 65, 67, 72, 73]),      # DbMaj7#11
        (34, [46, 53, 56, 60], [56, 60, 63, 65], [46, 48, 53, 56, 58, 60, 61, 65, 68, 72]),      # Bbm9
        (36, [48, 55, 58, 64], [58, 64, 67, 75], [48, 51, 55, 58, 61, 64, 67, 70, 75, 76]),      # C7#9
    ]

    sb.mark_section("Intro (摇摆碎拍引入)", 0, 8)
    sb.mark_section("Groove A (Chrome Marimba主题)", 8, 16)
    sb.mark_section("Fusion B (颤音琴爵士Solos)", 16, 24)
    sb.mark_section("Breakdown (C7#9属和弦张力)", 24, 32)
    sb.mark_section("Climax C (全速爵士齐奏)", 32, 44)
    sb.mark_section("Outro (收尾Tag)", 44, 48)

    for bar in range(48):
        b0 = bar * 4.0
        root, pad, vibe, scale = chords[bar % 4]

        if bar < 44:
            sb.add_chord(CH_PAD, b0, 3.85, pad, 62 if bar < 8 else 74 if bar < 32 else 88)

        # Bouncy cyber arp on upbeat syncopations
        if 4 <= bar < 44:
            for s in (2, 3, 6, 7, 10, 11, 14, 15):
                if 24 <= bar < 30 and s in (3, 11):
                    continue
                n = pad[(s // 2 + bar) % len(pad)] + (12 if s % 4 == 2 else 24)
                sb.add(CH_ARP, b0 + s * 0.25, 0.16, n, 60 + (16 if bar >= 32 else 0))

        # Drums (broken beat / funky pocket)
        if bar < 4:
            add_electro_jazz_drums(sb, bar, energy=0)
        elif 4 <= bar < 8:
            add_electro_jazz_drums(sb, bar, energy=1 if bar >= 6 else 0, fill=(bar == 7), funky_kick=True)
        elif 8 <= bar < 16:
            add_electro_jazz_drums(sb, bar, energy=1, fill=(bar == 15), funky_kick=True)
        elif 16 <= bar < 24:
            add_electro_jazz_drums(sb, bar, energy=2, fill=(bar == 23), funky_kick=True)
        elif 24 <= bar < 32:
            # Breakbeat rim + tom anticipation
            sb.add(CH_DRUMS, b0, 0.25, KICK, 84)
            sb.add(CH_DRUMS, b0 + 1.5, 0.2, RIM, 72)
            sb.add(CH_DRUMS, b0 + 2.75, 0.2, RIM, 68)
            for s in range(0, 16, 2):
                sb.add(CH_DRUMS, b0 + s * 0.25, 0.12, CHH, 52 + (bar - 24) * 4)
            if bar == 31:
                add_tom_fill(sb, b0, base_vel=102, style="jazz")
        elif 32 <= bar < 44:
            add_electro_jazz_drums(sb, bar, energy=2, fill=(bar in (39, 43)), funky_kick=True)

        if bar in (8, 16, 32, 44):
            sb.add(CH_DRUMS, b0, 1.6, CRASH1, 106)

        # Walking Slap/Finger Bass
        if 6 <= bar < 24 or 32 <= bar < 44:
            walk = [
                (0.0, 0.70, root, 108), (0.75, 0.22, root + 7, 92),
                (1.5, 0.45, root + 10, 96), (2.25, 0.40, root + 12, 102),
                (2.75, 0.22, root + 11 if bar % 4 == 3 else root + 10, 88),
                (3.25, 0.35, root + 7, 94), (3.75, 0.22, root - 1 if bar % 4 == 3 else root + 5, 90),
            ]
            for off, d, npitch, nv in walk:
                sb.add(CH_BASS, b0 + off, d, npitch, nv + (6 if bar >= 32 else 0))

        # Marimba + Vibes Fusion Lines
        if bar < 8:
            if bar % 2 == 0:
                sb.add_chord(CH_VIBES, b0, 1.5, vibe, 76, strum=0.04)
            sb.add(CH_MARIMBA, b0 + 2.0, 0.35, scale[4], 76)
            sb.add(CH_MARIMBA, b0 + 2.75, 0.35, scale[5], 82)
            sb.add(CH_MARIMBA, b0 + 3.5, 0.35, scale[7], 88)
        elif 8 <= bar < 16:
            # Chromatic grace + syncopated woody marimba groove
            riff = [
                (0.0, 0.25, scale[5], 96), (0.5, 0.20, scale[7] - 1, 78), (0.75, 0.35, scale[7], 102),
                (1.5, 0.30, scale[4], 94), (2.0, 0.25, scale[3], 90), (2.75, 0.35, scale[6], 98),
                (3.25, 0.25, scale[5], 88), (3.75, 0.30, scale[8], 104),
            ]
            for off, d, p, v in riff:
                sb.add(CH_MARIMBA, b0 + off, d, p, v)
            sb.add_chord(CH_VIBES, b0 + 0.75, 0.85, vibe, 86, strum=0.02)
            sb.add_chord(CH_VIBES, b0 + 2.75, 0.75, vibe, 80, strum=0.02)
        elif 16 <= bar < 24:
            # Rapid fusion solo dialogue
            for s in range(0, 16, 2):
                p = scale[(s * 3 + bar * 2) % len(scale)]
                if s % 4 == 0:
                    sb.add(CH_MARIMBA, b0 + s * 0.25, 0.25, p, 96)
                else:
                    sb.add(CH_VIBES, b0 + s * 0.25, 0.35, p + 12, 92)
            if bar % 2 == 0:
                sb.add_chord(CH_MARIMBA, b0 + 1.5, 0.45, pad[:3], 88, strum=0.015)
        elif 24 <= bar < 32:
            # Suspension on Fm -> C7#9 with shimmering vibes arpeggio and tubular bells
            sb.add_chord(CH_VIBES, b0, 2.0, vibe, 78, strum=0.06)
            for s in range(4):
                sb.add(CH_VIBES, b0 + 2.0 + s * 0.5, 0.6, vibe[s % len(vibe)] + 12, 74 + s * 6)
            if bar % 4 == 0:
                sb.add(CH_BELLS, b0, 3.0, 65, 96)
            elif bar % 4 == 3:
                sb.add(CH_BELLS, b0, 2.5, 60, 102)
                sb.add(CH_BELLS, b0 + 2.0, 1.8, 67, 108)
        elif 32 <= bar < 44:
            # Full energetic jazz-cyber climax
            for s in range(16):
                if s in (0, 3, 6, 8, 11, 14, 15):
                    p = scale[(s + bar * 2) % len(scale)]
                    sb.add(CH_MARIMBA, b0 + s * 0.25, 0.24, p, 108 if s in (0, 6, 14) else 94)
            sb.add_chord(CH_VIBES, b0 + 0.0, 1.2, vibe, 100, strum=0.02)
            sb.add_chord(CH_VIBES, b0 + 1.5, 0.9, [x + 12 for x in vibe[:3]], 96, strum=0.02)
            sb.add_chord(CH_VIBES, b0 + 2.75, 0.9, vibe, 92, strum=0.02)
            if bar % 2 == 0:
                sb.add(CH_BELLS, b0 + 0.0, 2.2, root + 24, 106)
            else:
                sb.add(CH_BELLS, b0 + 2.5, 1.6, pad[2] + 12, 98)
        else:
            if bar == 44:
                sb.add(CH_BASS, b0, 2.5, 41, 100)
                sb.add_chord(CH_MARIMBA, b0, 0.9, [53, 60, 63, 67], 102, strum=0.03)
                sb.add_chord(CH_VIBES, b0 + 0.75, 3.2, [63, 67, 70, 72, 77], 96, strum=0.05)
                sb.add(CH_BELLS, b0 + 0.75, 3.8, 65, 108)

    return sb.export()


# ---------------------------------------------------------------------------
# Style 1, Track 3: S1_03_Voltage_Groove_Suite (128 BPM, C Minor Electro-Jazz)
# ---------------------------------------------------------------------------

def build_s1_03() -> dict:
    sb = ScoreBuilder(
        name="S1_03_Voltage_Groove_Suite",
        title_cn="高压电音爵士组曲 (Voltage Groove Suite)",
        style_label="Style 1 · 高速赛博电音 + 爵士马林巴",
        bpm=128.0,
        key_name="C Minor / Eb Major (Cm9 - Abmaj9 - Fm9 - G7alt)",
        summary_cn="128 BPM 高能未来电音爵士：全曲开篇即以紧密16分音符马林巴与FM琶音咬合推进，经Half-time节奏切换后进入管钟加爵士和弦狂飙高潮。",
        swing_16=0.0,
        seed=103,
    )

    chords = [
        (36, [48, 55, 58, 62], [62, 63, 67, 72], [48, 50, 51, 55, 58, 60, 62, 63, 67, 70, 74, 79]),  # Cm9
        (32, [44, 51, 55, 58], [58, 60, 63, 67], [48, 51, 55, 56, 58, 60, 63, 67, 72, 75]),          # Abmaj9
        (41, [53, 56, 60, 63], [60, 63, 65, 68], [48, 51, 53, 56, 60, 63, 65, 67, 72, 75]),          # Fm9
        (31, [43, 50, 53, 59], [59, 62, 65, 68], [47, 50, 53, 55, 59, 62, 65, 68, 71, 74]),          # G7b9
    ]

    sb.mark_section("Intro (电压锁定16分律动)", 0, 8)
    sb.mark_section("Drop A (电音贝斯强驱动)", 8, 20)
    sb.mark_section("Halftime Break (半速爵士呼吸)", 20, 28)
    sb.mark_section("Surge (双倍加速爬升)", 28, 34)
    sb.mark_section("Climax C (C小调华彩大高潮)", 34, 46)
    sb.mark_section("Outro (干脆定音)", 46, 50)

    for bar in range(50):
        b0 = bar * 4.0
        root, pad, vibe, scale = chords[bar % 4]

        if bar < 46:
            sb.add_chord(CH_PAD, b0, 3.85, pad, 66 if bar < 8 else 82 if bar >= 34 else 74)

        # Rapid cyber arp
        if bar < 46:
            for s in range(16):
                if 20 <= bar < 26 and s % 4 not in (0, 2):
                    continue
                p = scale[(s * 2 + bar * 3) % len(scale)] + (12 if s % 4 == 2 else 0)
                sb.add(CH_ARP, b0 + s * 0.25, 0.16, p, 58 if bar < 8 else 78 if bar >= 34 else 68)

        # Drums
        if bar < 8:
            add_electro_jazz_drums(sb, bar, energy=0 if bar < 4 else 1, fill=(bar == 7), funky_kick=False)
        elif 8 <= bar < 20:
            add_electro_jazz_drums(sb, bar, energy=2, fill=(bar in (15, 19)), funky_kick=True)
        elif 20 <= bar < 28:
            # Halftime pocket (snare on beat 2.0)
            sb.add(CH_DRUMS, b0, 0.3, KICK, 108)
            sb.add(CH_DRUMS, b0 + 1.25, 0.2, KICK, 90)
            sb.add(CH_DRUMS, b0 + 2.0, 0.25, SNARE2, 112)
            sb.add(CH_DRUMS, b0 + 2.0, 0.20, HANDCLAP, 88)
            for s in range(0, 16, 2):
                sb.add(CH_DRUMS, b0 + s * 0.25, 0.15, RIDE if s % 4 == 0 else CHH, 68)
            if bar == 27:
                add_tom_fill(sb, b0, base_vel=102, style="jazz")
        elif 28 <= bar < 34:
            # Rising roll
            add_electro_jazz_drums(sb, bar, energy=1, fill=(bar == 33), funky_kick=False)
            for s in range(16):
                v = int(50 + 65 * ((bar - 28 + s / 16.0) / 6.0))
                sb.add(CH_DRUMS, b0 + s * 0.25, 0.12, SNARE if bar >= 31 else CHH, v)
        elif 34 <= bar < 46:
            add_electro_jazz_drums(sb, bar, energy=2, fill=(bar in (39, 45)), funky_kick=True)

        if bar in (8, 20, 34, 46):
            sb.add(CH_DRUMS, b0, 1.6, CRASH2 if bar == 34 else CRASH1, 112)

        # Driving 8th/16th Electro Bass
        if 8 <= bar < 20 or 34 <= bar < 46:
            for s in range(8):
                off = s * 0.5
                p = root if s in (0, 2, 4, 5) else root + 12 if s in (1, 6) else root + 7
                v = 110 if s in (0, 4) else 90
                sb.add(CH_BASS, b0 + off, 0.35, p, v)
        elif 20 <= bar < 28:
            sb.add(CH_BASS, b0, 1.8, root, 102)
            sb.add(CH_BASS, b0 + 2.5, 1.2, root + 7, 90)

        # Marimba + Vibes Cascades
        if bar < 8:
            # Crisp 3-against-4 marimba intro riff
            for s in (0, 3, 6, 8, 11, 14):
                sb.add(CH_MARIMBA, b0 + s * 0.25, 0.25, scale[(s + bar) % len(scale)], 82 + bar * 3)
            if bar >= 4:
                sb.add_chord(CH_VIBES, b0, 1.4, vibe, 82, strum=0.03)
        elif 8 <= bar < 20:
            # Cascading marimba + punchy vibes melody
            for s in range(0, 16, 2):
                p = scale[(s // 2 + (bar % 2) * 3) % len(scale)]
                sb.add(CH_MARIMBA, b0 + s * 0.25, 0.24, p, 102 if s % 4 == 0 else 86)
            if bar % 2 == 0:
                sb.add_chord(CH_VIBES, b0 + 0.0, 0.9, vibe, 96, strum=0.015)
                sb.add_chord(CH_VIBES, b0 + 1.5, 0.9, [x + 12 for x in vibe[:3]], 90, strum=0.015)
            else:
                sb.add(CH_VIBES, b0 + 0.5, 0.8, vibe[3] + 12, 98)
                sb.add(CH_VIBES, b0 + 2.0, 0.8, vibe[2] + 12, 94)
                sb.add(CH_VIBES, b0 + 3.0, 0.8, vibe[1] + 12, 96)
        elif 20 <= bar < 28:
            sb.add_chord(CH_VIBES, b0, 2.5, vibe, 86, strum=0.06)
            for s in (0, 2, 4, 6, 10, 12):
                sb.add(CH_MARIMBA, b0 + s * 0.25, 0.28, scale[(s + 4) % len(scale)], 78)
            if bar % 2 == 0:
                sb.add(CH_BELLS, b0, 2.5, root + 24, 96)
        elif 28 <= bar < 34:
            for s in range(0, 16, 2):
                p = scale[(bar - 28 + s // 2) % len(scale)]
                sb.add(CH_MARIMBA, b0 + s * 0.25, 0.22, p, 78 + (bar - 28) * 6)
                sb.add(CH_VIBES, b0 + s * 0.25, 0.28, p + 12, 74 + (bar - 28) * 6)
        elif 34 <= bar < 46:
            # Climax cascades & tubular bell fanfare
            for s in range(16):
                if s % 2 == 0 or bar % 2 == 1:
                    p = scale[(s + (bar % 4) * 2) % len(scale)]
                    sb.add(CH_MARIMBA, b0 + s * 0.25, 0.22, p, 110 if s % 4 == 0 else 92)
            sb.add_chord(CH_VIBES, b0 + 0.0, 1.0, vibe, 102, strum=0.015)
            sb.add_chord(CH_VIBES, b0 + 2.5, 1.0, [x + 12 for x in vibe[:3]], 96, strum=0.015)
            fanfare = [72, 68, 65, 67] if bar % 2 == 0 else [75, 72, 70, 71]
            sb.add(CH_BELLS, b0 + 0.0, 2.0, fanfare[bar % 4], 108)
            if bar % 4 == 3:
                sb.add(CH_BELLS, b0 + 2.5, 1.5, 74, 102)
        elif bar == 46:
            sb.add(CH_BASS, b0, 2.5, 36, 108)
            sb.add_chord(CH_MARIMBA, b0, 0.9, [48, 55, 60, 67], 108, strum=0.02)
            sb.add_chord(CH_VIBES, b0, 3.6, [60, 62, 67, 72, 75], 102, strum=0.05)
            sb.add_chord(CH_BELLS, b0, 4.0, [60, 67], 112, strum=0.02)

    return sb.export()


# ---------------------------------------------------------------------------
# Style 3, Track 1: S3_01_Kinetic_Cathedral (132 BPM, A Minor Polyrhythmic Build)
# ---------------------------------------------------------------------------

def build_s3_01() -> dict:
    sb = ScoreBuilder(
        name="S3_01_Kinetic_Cathedral",
        title_cn="动能圣殿 (Kinetic Cathedral)",
        style_label="Style 3 · 史诗推进极简电子",
        bpm=132.0,
        key_name="A Minor (Am - Fmaj9 - Cmaj7 - G6)",
        summary_cn="132 BPM 极简主义推进大作：全曲由一组3对4复节奏木琴音型逐层叠加，历经铜管感暖垫、8分贝斯脉冲与史诗管钟齐鸣。",
        swing_16=0.0,
        seed=301,
    )

    chords = [
        # (bass, pad, arp_cell_base, bell_note)
        (33, [57, 64, 69, 72], [69, 76, 72], 69),  # Am
        (29, [53, 60, 64, 69], [65, 72, 69], 65),  # Fmaj9
        (36, [48, 55, 60, 64], [64, 72, 67], 72),  # Cmaj7
        (31, [55, 62, 64, 67], [67, 74, 71], 67),  # G6
    ]

    sb.mark_section("Phase I (3对4单细胞萌发)", 0, 8)
    sb.mark_section("Phase II (颤音琴相位叠加)", 8, 20)
    sb.mark_section("Phase III (史诗鼓组与管钟推进)", 20, 36)
    sb.mark_section("Phase IV (圣殿全编制宏伟高潮)", 36, 52)
    sb.mark_section("Coda (余波收敛)", 52, 56)

    for bar in range(56):
        b0 = bar * 4.0
        root, pad, cell, bell_n = chords[(bar // 2) % 4]

        # Sustained pad grows gradually
        if bar < 52:
            pv = 56 if bar < 8 else 72 if bar < 20 else 86 if bar < 36 else 98
            sb.add_chord(CH_PAD, b0, 3.92, pad, pv)

        # Cyber arp pulses in 16ths with velocity swells
        if 4 <= bar < 52:
            for s in range(16):
                n = cell[(s + bar) % 3] + (12 if s >= 12 else 0)
                v = (50 if bar < 20 else 68 if bar < 36 else 84) + (12 if s % 3 == 0 else -8)
                sb.add(CH_ARP, b0 + s * 0.25, 0.16, n, v)

        # Minimalist Phase I..IV Marimba & Vibes Polyrhythm (3-note cell over 4/4 sixteenths!)
        if bar < 52:
            for s in range(16):
                # 3-step repeating motif over 16th grid creates mesmerizing 3-against-4 shifting accents!
                idx = (bar * 16 + s) % 3
                p = cell[idx]
                m_vel = 68 + min(42, bar) + (14 if idx == 0 else 0)
                sb.add(CH_MARIMBA, b0 + s * 0.25, 0.22, p, m_vel)
                if bar >= 36 and s % 4 == 0:
                    sb.add(CH_MARIMBA, b0 + s * 0.25, 0.35, p - 12, 92)

            if bar >= 8:
                # Vibraphone plays complimentary 4-note cell or upper octave sparkle
                vibe_cell = [cell[2] + 12, cell[1], cell[0] + 12, pad[3]]
                step = 2 if bar < 20 else 1
                for s in range(0, 16, step):
                    if bar < 36 and s % 4 == 3:
                        continue
                    vp = vibe_cell[(s // step + bar) % 4]
                    vv = (64 if bar < 20 else 82 if bar < 36 else 96) + (10 if s % 4 == 0 else -6)
                    sb.add(CH_VIBES, b0 + s * 0.25, 0.30, vp, vv)

        # Motor Bass & Epic Drums
        if 12 <= bar < 52:
            # Driving 8th-note minimalist motor bass
            for e in range(8):
                bp = root + (12 if e in (3, 7) and bar >= 28 else 0)
                bv = (84 if bar < 20 else 98 if bar < 36 else 112) + (10 if e % 2 == 0 else -8)
                sb.add(CH_BASS, b0 + e * 0.5, 0.36, bp, bv)

        if 8 <= bar < 20:
            add_epic_minimal_drums(sb, bar, energy=0 if bar < 12 else 1, fill=(bar == 19))
        elif 20 <= bar < 36:
            add_epic_minimal_drums(sb, bar, energy=2, fill=(bar in (27, 35)))
        elif 36 <= bar < 52:
            add_epic_minimal_drums(sb, bar, energy=3, fill=(bar in (43, 51)))

        if bar in (20, 28, 36, 44, 52):
            sb.add(CH_DRUMS, b0, 1.8, CRASH2 if bar >= 36 else CRASH1, 114)

        # Tubular Bells solemn monumental theme
        if bar >= 20 and bar < 52:
            if bar % 2 == 0:
                sb.add(CH_BELLS, b0, 3.5, bell_n, 98 if bar < 36 else 116)
            elif bar >= 36:
                sb.add(CH_BELLS, b0 + 2.0, 2.0, bell_n + 7 if bell_n + 7 <= 79 else bell_n - 5, 108)

        # Coda
        if bar == 52:
            sb.add(CH_BASS, b0, 3.0, 33, 98)
            sb.add_chord(CH_VIBES, b0, 3.8, [64, 69, 72, 76], 88, strum=0.06)
            sb.add(CH_BELLS, b0, 4.0, 69, 110)
        elif bar in (53, 54):
            for s in (0, 4, 8, 12):
                sb.add(CH_MARIMBA, b0 + s * 0.25, 0.35, [69, 76, 72, 69][s // 4], 68 - (bar - 53) * 18)

    return sb.export()


# ---------------------------------------------------------------------------
# Style 3, Track 2: S3_02_Chronos_Engine (130 BPM, E Minor Clockwork Precision)
# ---------------------------------------------------------------------------

def build_s3_02() -> dict:
    sb = ScoreBuilder(
        name="S3_02_Chronos_Engine",
        title_cn="时计引擎 (Chronos Engine)",
        style_label="Style 3 · 精密齿轮极简电子",
        bpm=130.0,
        key_name="E Minor (Em - D/F# - G - Cmaj7 - Bsus4)",
        summary_cn="130 BPM 齿轮机械律动：木琴打偶拍、颤音琴嵌奇拍形成无缝16分音符对位咬合，配合清脆木鱼与Bsus4悬置大爆发。",
        swing_16=0.0,
        seed=302,
    )

    prog = [
        (40, [52, 59, 64, 67], [64, 67, 71, 76], 64),  # Em
        (38, [50, 57, 62, 66], [66, 69, 74, 78], 66),  # D/F#
        (43, [55, 59, 62, 67], [67, 71, 74, 79], 67),  # G
        (36, [48, 55, 59, 64], [64, 67, 72, 76], 72),  # Cmaj7
        (35, [47, 54, 59, 64], [64, 69, 71, 76], 71),  # Bsus4
        (35, [47, 54, 59, 63], [63, 66, 71, 75], 71),  # B
    ]

    sb.mark_section("Stage 1 (齿轮咬合起步)", 0, 8)
    sb.mark_section("Stage 2 (双向相位推进)", 8, 22)
    sb.mark_section("Stage 3 (Bsus4机械悬停)", 22, 30)
    sb.mark_section("Stage 4 (超频全速运转)", 30, 50)
    sb.mark_section("Stage 5 (机械停泊)", 50, 54)

    for bar in range(54):
        b0 = bar * 4.0
        if 22 <= bar < 30:
            c_idx = 4 if bar < 28 else 5
        else:
            c_idx = (bar // 2) % 4
        root, pad, notes, bell_n = prog[c_idx]

        if bar < 50:
            sb.add_chord(CH_PAD, b0, 3.88, pad, 54 if bar < 8 else 72 if bar < 30 else 90)

        # Interlocking clockwork: Marimba on EVEN 16ths, Vibes on ODD 16ths!
        if bar < 50:
            for s in range(16):
                if s % 2 == 0:
                    p = notes[(s // 2) % 4]
                    mv = (76 if bar < 8 else 92 if bar < 30 else 108) + (10 if s % 4 == 0 else 0)
                    sb.add(CH_MARIMBA, b0 + s * 0.25, 0.20, p, mv)
                else:
                    if bar >= 4:
                        p = notes[((s // 2) + 2) % 4] + (12 if bar >= 30 else 0)
                        vv = 70 if bar < 16 else 86 if bar < 30 else 100
                        sb.add(CH_VIBES, b0 + s * 0.25, 0.24, p, vv)

            # Cyber Arp chimes in during Stage 2 & Stage 4
            if bar >= 8:
                for s in range(0, 16, 2 if bar < 30 else 1):
                    p = pad[s % len(pad)] + (24 if s % 4 == 2 else 12)
                    sb.add(CH_ARP, b0 + s * 0.25, 0.14, p, 56 if bar < 30 else 80)

        # Clockwork woodblock/rim precision ticks
        if bar < 22 or (30 <= bar < 50):
            for s in (0, 3, 6, 10, 12):
                sb.add(CH_DRUMS, b0 + s * 0.25, 0.1, WOOD_HI if s % 2 == 0 else WOOD_LO, 64 + (14 if bar >= 30 else 0))

        # Drums & Bass
        if 8 <= bar < 22:
            add_epic_minimal_drums(sb, bar, energy=1 if bar < 14 else 2, fill=(bar == 21))
        elif 22 <= bar < 30:
            # Suspense build
            sb.add(CH_DRUMS, b0, 0.25, KICK, 90)
            for s in range(0, 16, 4 if bar < 26 else 2 if bar < 28 else 1):
                v = int(52 + 64 * ((bar - 22 + s / 16.0) / 8.0))
                sb.add(CH_DRUMS, b0 + s * 0.25, 0.12, SNARE if bar >= 26 else RIM, v)
        elif 30 <= bar < 50:
            add_epic_minimal_drums(sb, bar, energy=3, fill=(bar in (37, 45, 49)))

        if bar in (8, 14, 30, 38, 50):
            sb.add(CH_DRUMS, b0, 1.6, CRASH1 if bar < 30 else CRASH2, 110)

        if 8 <= bar < 22 or 30 <= bar < 50:
            # Galloping electronic bass pattern
            gal = [0.0, 0.5, 0.75, 1.0, 1.5, 2.0, 2.5, 2.75, 3.0, 3.5]
            for g in gal:
                bp = root if g in (0.0, 1.0, 2.0, 3.0) else root + 12
                bv = 104 if g % 1.0 == 0 else 82
                sb.add(CH_BASS, b0 + g, 0.22, bp, bv + (8 if bar >= 30 else 0))
        elif 22 <= bar < 30:
            sb.add(CH_BASS, b0, 3.5, 35, 92)

        # Tubular bell clockwork chimes
        if 14 <= bar < 22 or 30 <= bar < 50:
            if bar % 2 == 0:
                sb.add(CH_BELLS, b0, 2.8, bell_n, 102 if bar >= 30 else 90)
            if bar >= 30 and bar % 4 == 3:
                sb.add(CH_BELLS, b0 + 2.0, 1.5, 76, 108)
                sb.add(CH_BELLS, b0 + 3.0, 1.5, 74, 106)

        if bar == 50:
            sb.add(CH_BASS, b0, 3.0, 40, 100)
            sb.add_chord(CH_MARIMBA, b0, 1.0, [52, 59, 64, 71], 96, strum=0.03)
            sb.add_chord(CH_VIBES, b0, 3.6, [64, 67, 71, 76], 90, strum=0.05)
            sb.add(CH_BELLS, b0, 4.0, 64, 112)

    return sb.export()


# ---------------------------------------------------------------------------
# Style 3, Track 3: S3_03_Solaris_Ascent (134 BPM, Dm -> F Major Epic Lift)
# ---------------------------------------------------------------------------

def build_s3_03() -> dict:
    sb = ScoreBuilder(
        name="S3_03_Solaris_Ascent",
        title_cn="日轮升华 (Solaris Ascent)",
        style_label="Style 3 · 史诗级升调极简电子",
        bpm=134.0,
        key_name="D Minor -> F Major (Heroic Modulation)",
        summary_cn="134 BPM 明亮史诗旅途：由D小调纯净水晶琶音启程，中段转调升华至阳光F大调，管钟凯旋主题与全音域木琴瀑布迎向高潮。",
        swing_16=0.0,
        seed=303,
    )

    minor_prog = [
        (38, [50, 57, 62, 65], [62, 65, 69, 74], 62),  # Dm
        (34, [46, 53, 58, 62], [62, 65, 70, 74], 70),  # Bb
        (36, [48, 55, 60, 64], [60, 64, 67, 72], 67),  # C
        (33, [45, 52, 57, 60], [60, 64, 69, 72], 69),  # Am
    ]
    mod_prog = [
        (41, [53, 60, 65, 69], [65, 69, 72, 77], 65),  # F
        (36, [52, 60, 64, 67], [64, 67, 72, 76], 72),  # C/E
        (38, [50, 57, 62, 65], [65, 69, 74, 77], 74),  # Dm
        (34, [46, 53, 58, 65], [65, 70, 74, 77], 70),  # Bbadd9
    ]

    sb.mark_section("Dawn (曙光水晶琶音)", 0, 8)
    sb.mark_section("Pulse (小调极简奔跑)", 8, 24)
    sb.mark_section("Transition (A7属转调爬升)", 24, 32)
    sb.mark_section("Apotheosis (F大调凯旋升华)", 32, 52)
    sb.mark_section("Finale (光芒余韵)", 52, 56)

    for bar in range(56):
        b0 = bar * 4.0
        if 24 <= bar < 32:
            if bar < 28:
                root, pad, mel, bell_n = (31, [55, 58, 62, 67], [67, 70, 74, 79], 67)  # Gm
            else:
                root, pad, mel, bell_n = (33, [49, 55, 57, 64], [64, 67, 73, 76], 69)  # A7
        elif bar >= 32:
            root, pad, mel, bell_n = mod_prog[(bar // 2) % 4]
        else:
            root, pad, mel, bell_n = minor_prog[(bar // 2) % 4]

        if bar < 52:
            sb.add_chord(CH_PAD, b0, 3.92, pad, 56 if bar < 8 else 78 if bar < 32 else 96)

        # Sparkling cyber arp
        if bar < 52:
            for s in range(0, 16, 2 if bar < 8 else 1):
                p = mel[(s + bar) % 4] + (12 if s % 4 >= 2 else 0)
                v = 56 if bar < 8 else 68 if bar < 32 else 88
                sb.add(CH_ARP, b0 + s * 0.25, 0.16, p, v)

        # Marimba waterfall & Vibes anthem
        if bar < 8:
            for s in (0, 2, 4, 6, 8, 10, 12, 14):
                sb.add(CH_VIBES, b0 + s * 0.25, 0.45, mel[s // 2 % 4], 66 + (bar * 3))
        elif 8 <= bar < 24:
            for s in range(16):
                p = mel[(s + s // 4) % 4] - (12 if s % 8 == 0 else 0)
                sb.add(CH_MARIMBA, b0 + s * 0.25, 0.22, p, 94 if s % 4 == 0 else 78)
            if bar >= 16:
                sb.add_chord(CH_VIBES, b0, 1.5, mel[:3], 88, strum=0.03)
                sb.add_chord(CH_VIBES, b0 + 2.0, 1.5, [m + 12 for m in mel[:3]], 84, strum=0.03)
        elif 24 <= bar < 32:
            # Crescendo shimmer
            for s in range(0, 16, 2):
                p = mel[(s // 2) % 4]
                v = 66 + (bar - 24) * 6
                sb.add(CH_MARIMBA, b0 + s * 0.25, 0.24, p, v)
                sb.add(CH_VIBES, b0 + s * 0.25, 0.30, p + 12, v)
        elif 32 <= bar < 52:
            # Triumphant F Major marimba cascades + vibes + heroic tubular bells melody!
            for s in range(16):
                p = mel[(s * 3 + bar) % 4] - (12 if s % 4 == 0 else 0)
                sb.add(CH_MARIMBA, b0 + s * 0.25, 0.22, p, 112 if s % 4 == 0 else 92)
            sb.add_chord(CH_VIBES, b0, 1.2, mel, 104, strum=0.02)
            sb.add_chord(CH_VIBES, b0 + 2.0, 1.2, [m + 12 for m in mel[:3]], 98, strum=0.02)
            # Heroic fanfare in bells across 2-bar phrases
            if bar % 2 == 0:
                sb.add(CH_BELLS, b0 + 0.0, 2.2, bell_n, 114)
                sb.add(CH_BELLS, b0 + 2.5, 1.4, mel[1], 106)
            else:
                sb.add(CH_BELLS, b0 + 0.0, 1.8, mel[2], 110)
                sb.add(CH_BELLS, b0 + 2.0, 1.8, mel[3], 108)

        # Bass & Drums
        if 8 <= bar < 24 or 32 <= bar < 52:
            for e in range(8):
                bp = root + (12 if e in (2, 6) and bar >= 32 else 0)
                sb.add(CH_BASS, b0 + e * 0.5, 0.34, bp, 96 if bar < 32 else 112)
        elif 24 <= bar < 32:
            sb.add(CH_BASS, b0, 3.2, root, 90)

        if 4 <= bar < 8:
            add_epic_minimal_drums(sb, bar, energy=0)
        elif 8 <= bar < 24:
            add_epic_minimal_drums(sb, bar, energy=1 if bar < 16 else 2, fill=(bar == 23))
        elif 24 <= bar < 32:
            for s in range(0, 16, 4 if bar < 28 else 2):
                v = int(48 + 68 * ((bar - 24 + s / 16.0) / 8.0))
                sb.add(CH_DRUMS, b0 + s * 0.25, 0.14, SNARE if bar >= 28 else TOM_LOW, v)
            if bar == 31:
                add_tom_fill(sb, b0, base_vel=106, style="epic")
        elif 32 <= bar < 52:
            add_epic_minimal_drums(sb, bar, energy=3, fill=(bar in (39, 47, 51)))

        if bar in (8, 16, 32, 40, 52):
            sb.add(CH_DRUMS, b0, 1.8, CRASH2 if bar >= 32 else CRASH1, 114)

        if bar == 52:
            sb.add(CH_BASS, b0, 3.0, 41, 108)
            sb.add_chord(CH_MARIMBA, b0, 1.2, [53, 60, 65, 69], 106, strum=0.03)
            sb.add_chord(CH_VIBES, b0, 4.0, [65, 69, 72, 77], 102, strum=0.05)
            sb.add_chord(CH_BELLS, b0, 4.0, [65, 72], 116, strum=0.02)

    return sb.export()


def main() -> int:
    builders = [
        build_s1_01,
        build_s1_02,
        build_s1_03,
        build_s3_01,
        build_s3_02,
        build_s3_03,
    ]
    manifest = []
    for fn in builders:
        meta = fn()
        manifest.append({k: v for k, v in meta.items() if k != "events"})
        print(
            f"[compose] {meta['name']:28s} bpm={meta['bpm']:5.1f} dur={meta['duration_sec']:6.2f}s "
            f"events={meta['total_events']:4d} inst={meta['instrument_counts']}"
        )
    (OUT_DIR / "audition_manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False))
    print(f"[compose] DONE: wrote {len(manifest)} scores to {OUT_DIR}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
