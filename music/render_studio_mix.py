#!/usr/bin/env python3
"""Studio multi-stem FluidSynth + vectorized NumPy/SciPy DSP renderer & -14 LUFS masterer."""
from __future__ import annotations

import json
import math
import shutil
import subprocess
import sys
import wave
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import mido
import numpy as np
from scipy import signal

SR = 44100
ROOT = Path(__file__).resolve().parent
SCORES_DIR = ROOT / "scores"
OUT_DIR = ROOT / "out"
STEM_TMP = ROOT / "_tmp_stems"

SF_MELODIC = "/usr/share/sounds/sf3/MuseScore_General_Lite.sf3"
SF_FALLBACK = "/usr/share/sounds/sf2/FluidR3_GM.sf2"


def read_wav_float32(path: Path) -> np.ndarray:
    with wave.open(str(path), "rb") as wf:
        ch = wf.getnchannels()
        sw = wf.getsampwidth()
        n = wf.getnframes()
        raw = wf.readframes(n)
    if sw == 2:
        arr = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    elif sw == 4:
        arr = np.frombuffer(raw, dtype=np.int32).astype(np.float32) / 2147483648.0
    else:
        raise ValueError(f"unsupported sample width {sw} in {path}")
    arr = arr.reshape(-1, ch)
    if ch == 1:
        arr = np.repeat(arr, 2, axis=1)
    return arr


def write_wav_pcm16(path: Path, stereo: np.ndarray) -> None:
    clipped = np.clip(stereo, -0.999, 0.999)
    pcm = (clipped * 32767.0).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(SR)
        wf.writeframes(pcm.tobytes())


def sos_filter(buf: np.ndarray, kind: str, cutoff_hz: float | tuple[float, float], order: int = 2) -> np.ndarray:
    nyq = 0.5 * SR
    if isinstance(cutoff_hz, tuple):
        wn = [cutoff_hz[0] / nyq, cutoff_hz[1] / nyq]
    else:
        wn = min(0.95, max(1e-4, cutoff_hz / nyq))
    sos = signal.butter(order, wn, btype=kind, output="sos")
    return signal.sosfilt(sos, buf, axis=0).astype(np.float32)


def make_hall_ir(rt60_sec: float = 1.65, seed: int = 7) -> np.ndarray:
    """Create a unit-energy, mid-coherent, HF-damped stereo concert-hall impulse response."""
    rng = np.random.default_rng(seed)
    n = int(SR * rt60_sec)
    t = np.arange(n, dtype=np.float32) / SR

    # Early reflections (mostly centered with slight stereo Haas spread)
    er = np.zeros((n, 2), dtype=np.float32)
    er_ms = [13.5, 19.2, 26.8, 35.4, 46.1, 59.0]
    for i, ms in enumerate(er_ms):
        idx = int(SR * ms * 0.001)
        amp = 0.25 * (0.80 ** i)
        if idx + 200 < n:
            if i % 2 == 0:
                er[idx, 0] += amp
                er[idx + int(SR * 0.0022), 1] += amp * 0.85
            else:
                er[idx, 1] += amp
                er[idx + int(SR * 0.0022), 0] += amp * 0.85

    # Diffuse late tail: shared warm mid core + decorrelated HF stereo shimmer
    decay = np.exp(-6.9 * t / rt60_sec)
    onset = np.clip((t - 0.018) / 0.045, 0.0, 1.0)
    shared = rng.standard_normal(n).astype(np.float32)
    diff_l = rng.standard_normal(n).astype(np.float32)
    diff_r = rng.standard_normal(n).astype(np.float32)

    mid_raw = np.stack([shared, shared], axis=1)
    side_raw = np.stack([diff_l, diff_r], axis=1)
    mid_filt = sos_filter(mid_raw, "band", (140.0, 2600.0), order=2) * 0.72
    side_filt = sos_filter(side_raw, "band", (380.0, 4800.0), order=2) * 0.65

    blend = np.exp(-2.8 * t)[:, None]
    diffuse = (mid_filt + side_filt * blend) * (decay * onset)[:, None]
    ir = er + diffuse

    # Strictly normalize by total channel energy sqrt(sum(ir^2)) so convolution is unity-gain
    chan_energy = np.sqrt(np.mean(np.sum(ir ** 2, axis=0)) + 1e-12)
    ir = (ir / chan_energy) * 0.72
    return ir.astype(np.float32)


HALL_IR = make_hall_ir(rt60_sec=1.65)


def apply_hall_reverb(dry_wet_bus: np.ndarray) -> np.ndarray:
    out = np.empty_like(dry_wet_bus)
    out[:, 0] = signal.fftconvolve(dry_wet_bus[:, 0], HALL_IR[:, 0], mode="full")[: len(dry_wet_bus)]
    out[:, 1] = signal.fftconvolve(dry_wet_bus[:, 1], HALL_IR[:, 1], mode="full")[: len(dry_wet_bus)]
    return out.astype(np.float32)


def add_stereo_pingpong(buf: np.ndarray, bpm: float, feedback: float = 0.34, wet: float = 0.28) -> np.ndarray:
    """Dotted-8th stereo ping-pong delay (multi-tap vectorized)."""
    d_beats = 0.75
    d_samp = int(round(SR * d_beats * 60.0 / bpm))
    n = len(buf)
    acc = np.zeros_like(buf)
    filtered = sos_filter(buf, "band", (280.0, 5200.0), order=1)
    for tap in range(1, 5):
        shift = tap * d_samp
        if shift >= n:
            break
        gain = wet * (feedback ** (tap - 1))
        if tap % 2 == 1:
            acc[shift:, 0] += filtered[: n - shift, 1] * gain + filtered[: n - shift, 0] * (gain * 0.35)
            acc[shift:, 1] += filtered[: n - shift, 0] * (gain * 0.25)
        else:
            acc[shift:, 1] += filtered[: n - shift, 0] * gain + filtered[: n - shift, 1] * (gain * 0.35)
            acc[shift:, 0] += filtered[: n - shift, 1] * (gain * 0.25)
    return buf + acc


def render_fluidsynth_stem(mid: mido.MidiFile, ch: int, sf_path: str, stem_mid: Path, stem_wav: Path, target_len: int) -> np.ndarray:
    sub = mido.MidiFile(type=1, ticks_per_beat=mid.ticks_per_beat)
    meta = mido.MidiTrack()
    for msg in mid.tracks[0]:
        if msg.type != "end_of_track":
            meta.append(msg.copy())
    meta.append(mido.MetaMessage("end_of_track", time=0))
    sub.tracks.append(meta)

    found = False
    for tr in mid.tracks[1:]:
        has_ch = any(getattr(m, "channel", None) == ch for m in tr)
        if has_ch:
            sub.tracks.append(tr.copy())
            found = True
    if not found:
        return np.zeros((target_len, 2), dtype=np.float32)

    sub.save(stem_mid)
    subprocess.run(
        [
            "fluidsynth",
            "-ni",
            "-R", "0",
            "-C", "0",
            "-g", "0.90",
            "-r", str(SR),
            "-F", str(stem_wav),
            sf_path,
            str(stem_mid),
        ],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    arr = read_wav_float32(stem_wav)
    out = np.zeros((target_len, 2), dtype=np.float32)
    c = min(len(arr), target_len)
    out[:c] = arr[:c]
    return out


def midi_to_hz(note: int) -> float:
    return 440.0 * (2.0 ** ((note - 69) / 12.0))


def synthesize_electronic_layers(events: list[dict], total_samples: int, bpm: float) -> dict[str, np.ndarray]:
    """Sample-accurate vectorized synthesis for sub/saw bass, supersaw pad, FM arp, and punchy electronic drums."""
    sub_bass = np.zeros((total_samples, 2), dtype=np.float32)
    synth_pad = np.zeros((total_samples, 2), dtype=np.float32)
    cyber_arp = np.zeros((total_samples, 2), dtype=np.float32)
    elec_drums = np.zeros((total_samples, 2), dtype=np.float32)
    duck_env = np.ones(total_samples, dtype=np.float32)

    rng = np.random.default_rng(2025)

    # Pre-synthesize electronic kick & snare kernels
    k_len = int(0.32 * SR)
    kt = np.arange(k_len, dtype=np.float32) / SR
    k_freq = 44.0 + 135.0 * np.exp(-kt / 0.026)
    k_phase = 2.0 * np.pi * np.cumsum(k_freq) / SR
    k_body = np.sin(k_phase) * np.exp(-kt / 0.115) * np.minimum(1.0, kt / 0.002)
    k_click = np.sin(2.0 * np.pi * 1650.0 * kt) * np.exp(-kt / 0.004) * 0.25
    kick_kern = (k_body + k_click).astype(np.float32)

    s_len = int(0.22 * SR)
    st = np.arange(s_len, dtype=np.float32) / SR
    s_tone = np.sin(2.0 * np.pi * (185.0 + 60.0 * np.exp(-st / 0.015)) * st) * np.exp(-st / 0.055)
    s_noise = sos_filter(rng.standard_normal((s_len, 2)).astype(np.float32), "band", (1100.0, 6800.0), order=1)
    snare_kern = np.stack([s_tone * 0.45, s_tone * 0.45], axis=1) + s_noise * (np.exp(-st / 0.085)[:, None] * 0.30)

    # Duck kernel (~165ms smooth release)
    d_len = int(0.24 * SR)
    dt = np.arange(d_len, dtype=np.float32) / SR
    duck_ramp = np.where(dt < 0.004, 1.0 - (dt / 0.004) * 0.48, 1.0 - 0.48 * np.exp(-(dt - 0.004) / 0.085))

    for ev in events:
        t0 = ev["time"]
        dur = ev["duration"]
        inst = ev["instrument"]
        note = ev["midi_note"]
        vel = ev["velocity"] / 127.0
        idx0 = int(round(t0 * SR))
        if idx0 >= total_samples:
            continue

        if inst == "bass_drum":
            c = min(k_len, total_samples - idx0)
            g = 0.58 * vel
            elec_drums[idx0 : idx0 + c, 0] += kick_kern[:c] * g
            elec_drums[idx0 : idx0 + c, 1] += kick_kern[:c] * g
            dc = min(d_len, total_samples - idx0)
            duck_env[idx0 : idx0 + dc] = np.minimum(duck_env[idx0 : idx0 + dc], duck_ramp[:dc])

        elif inst == "drums" and note in (38, 39, 40):
            c = min(s_len, total_samples - idx0)
            g = 0.34 * vel
            elec_drums[idx0 : idx0 + c] += snare_kern[:c] * g

        elif inst == "triple_bass":
            n_samp = min(int((dur + 0.14) * SR), total_samples - idx0)
            tt = np.arange(n_samp, dtype=np.float32) / SR
            f0 = midi_to_hz(note)
            # Tight sub sine + warm 4-harmonic analog filter pluck
            env = np.minimum(1.0, tt / 0.005) * np.exp(-tt / max(0.14, dur * 0.9))
            sub = np.sin(2.0 * np.pi * f0 * tt) * 0.65
            saw = (
                0.35 * np.sin(2.0 * np.pi * 2.0 * f0 * tt) * np.exp(-tt / 0.18)
                + 0.18 * np.sin(2.0 * np.pi * 3.0 * f0 * tt) * np.exp(-tt / 0.12)
                + 0.08 * np.sin(2.0 * np.pi * 4.0 * f0 * tt) * np.exp(-tt / 0.08)
            )
            w = (sub + saw) * env * (0.36 * vel)
            sub_bass[idx0 : idx0 + n_samp, 0] += w
            sub_bass[idx0 : idx0 + n_samp, 1] += w

        elif inst == "synth_pad":
            n_samp = min(int((dur + 0.45) * SR), total_samples - idx0)
            tt = np.arange(n_samp, dtype=np.float32) / SR
            f0 = midi_to_hz(note)
            att = np.minimum(1.0, tt / 0.16)
            rel_start = max(0.05, dur)
            rel = np.where(tt <= rel_start, 1.0, np.exp(-(tt - rel_start) / 0.22))
            env = att * rel
            # Detuned stereo Juno-style chorus oscillator pair
            ph_l = 2.0 * np.pi * (f0 * 0.9965) * tt
            ph_r = 2.0 * np.pi * (f0 * 1.0035) * tt
            wl = (0.7 * np.sin(ph_l) + 0.35 * np.sin(2.0 * ph_l) + 0.14 * np.sin(3.0 * ph_l)) * env
            wr = (0.7 * np.sin(ph_r) + 0.35 * np.sin(2.0 * ph_r) + 0.14 * np.sin(3.0 * ph_r)) * env
            pan = 0.5 + 0.28 * math.sin((note - 60) * 0.4)
            synth_pad[idx0 : idx0 + n_samp, 0] += (wl * (1.0 - pan * 0.3) + wr * 0.25) * (0.13 * vel)
            synth_pad[idx0 : idx0 + n_samp, 1] += (wr * (0.7 + pan * 0.3) + wl * 0.25) * (0.13 * vel)

        elif inst == "cyber_arp":
            n_samp = min(int((dur + 0.18) * SR), total_samples - idx0)
            tt = np.arange(n_samp, dtype=np.float32) / SR
            f0 = midi_to_hz(note)
            # Crisp glassy FM pluck
            mod_idx = 1.8 * np.exp(-tt / 0.035)
            mod = mod_idx * np.sin(2.0 * np.pi * (2.0 * f0) * tt)
            carrier = np.sin(2.0 * np.pi * f0 * tt + mod) + 0.25 * np.sin(2.0 * np.pi * 0.5 * f0 * tt)
            env = np.minimum(1.0, tt / 0.002) * np.exp(-tt / max(0.09, dur * 0.85))
            sig = carrier * env * (0.20 * vel)
            pan = 0.5 + 0.36 * math.sin(t0 * 1.7 + note * 0.25)
            cyber_arp[idx0 : idx0 + n_samp, 0] += sig * math.sqrt(max(0.05, 1.0 - pan))
            cyber_arp[idx0 : idx0 + n_samp, 1] += sig * math.sqrt(max(0.05, pan))

    # Apply kick-triggered sidechain pumping to pad & sub-bass, then wide-filter pad and ping-pong arp
    synth_pad *= duck_env[:, None]
    sub_bass *= (0.35 + 0.65 * duck_env)[:, None]
    synth_pad = sos_filter(synth_pad, "band", (130.0, 5600.0), order=2)
    sub_bass = sos_filter(sub_bass, "band", (32.0, 800.0), order=2)
    cyber_arp = add_stereo_pingpong(cyber_arp, bpm=bpm, feedback=0.35, wet=0.32)

    return {
        "sub_bass": sub_bass,
        "synth_pad": synth_pad,
        "cyber_arp": cyber_arp,
        "elec_drums": elec_drums,
    }


def apply_bus_compression(stereo: np.ndarray) -> np.ndarray:
    """Gentle musical bus glue + constant-gain mastering preserving section dynamics."""
    # Gentle 30ms RMS glue compression only on hot climax peaks so intro->climax contrast stays intact
    mono_sq = np.mean(stereo ** 2, axis=1).astype(np.float32)
    win = int(0.030 * SR)
    b = np.ones(win, dtype=np.float32) / win
    rms = np.sqrt(np.maximum(1e-9, signal.fftconvolve(mono_sq, b, mode="same")))
    thresh = 0.16
    ratio = 2.0
    over = np.maximum(1.0, rms / thresh)
    gain = np.power(over, (1.0 / ratio) - 1.0)
    glued = stereo * gain[:, None]

    # Constant linear normalize so climax hits strong RMS (~ -13..-14 dBFS overall) with -1.0 dBFS peak
    cur_rms = float(np.sqrt(np.mean(glued ** 2))) + 1e-9
    target_rms = 0.21  # ~ -13.5 dBFS overall RMS
    lin_gain = min(target_rms / cur_rms, 3.5)
    scaled = glued * lin_gain

    # Soft-knee limiter above 0.72 so transient peaks land cleanly around -1.0 dBFS (0.89)
    knee = 0.72
    room = 0.18
    mag = np.abs(scaled)
    limited = np.where(mag <= knee, scaled, np.sign(scaled) * (knee + room * np.tanh((mag - knee) / room)))
    peak = float(np.max(np.abs(limited))) + 1e-9
    if peak > 0.891:  # -1.0 dBFS
        limited *= 0.891 / peak
    elif peak < 0.76:  # boost gently to at least -2.4 dBFS if headroom exists
        limited *= min(0.891 / peak, 1.35)
    return np.clip(limited, -0.98, 0.98).astype(np.float32)


def render_track(meta: dict) -> dict:
    name = meta["name"]
    mid_path = SCORES_DIR / f"{name}.mid"
    ev_path = SCORES_DIR / f"{name}.events.json"
    ev_data = json.loads(ev_path.read_text())
    mid = mido.MidiFile(mid_path)

    total_samples = int(math.ceil(meta["duration_sec"] * SR))
    t_dir = STEM_TMP / name
    t_dir.mkdir(parents=True, exist_ok=True)

    # Render acoustic/orchestral percussion & bass stems dry via FluidSynth
    stem_specs = [
        (0, "marimba", SF_MELODIC),
        (1, "vibes", SF_MELODIC),
        (2, "bass_gm", SF_MELODIC),
        (3, "bells", SF_MELODIC),
        (9, "drums_gm", SF_FALLBACK),
    ]
    stems: dict[str, np.ndarray] = {}
    for ch, label, sf in stem_specs:
        stems[label] = render_fluidsynth_stem(
            mid, ch, sf, t_dir / f"{label}.mid", t_dir / f"{label}.wav", total_samples
        )

    # Synthesize sample-accurate electronic layers
    elec = synthesize_electronic_layers(ev_data["events"], total_samples, meta["bpm"])

    # EQ & balance stems
    marimba = sos_filter(stems["marimba"], "high", 95.0, 2) * 1.15
    vibes = sos_filter(stems["vibes"], "high", 150.0, 2) * 0.96
    bells = sos_filter(stems["bells"], "high", 140.0, 2) * 1.05
    drums_gm = sos_filter(stems["drums_gm"], "high", 42.0, 2) * 0.95
    bass_gm = sos_filter(stems["bass_gm"], "band", (65.0, 2200.0), 2) * 0.75

    # Build dry mix + tailored hall reverb send
    dry = (
        marimba
        + vibes
        + bells
        + drums_gm
        + bass_gm
        + elec["sub_bass"] * 0.90
        + elec["synth_pad"] * 0.85
        + elec["cyber_arp"] * 0.92
        + elec["elec_drums"] * 1.05
    )
    reverb_send = (
        marimba * 0.16
        + vibes * 0.34
        + bells * 0.45
        + sos_filter(drums_gm, "high", 220.0, 1) * 0.15
        + elec["synth_pad"] * 0.32
        + elec["cyber_arp"] * 0.24
    )
    wet = apply_hall_reverb(reverb_send)
    master = apply_bus_compression(dry + wet)

    # Smooth 20ms fade-in and 450ms fade-out tail safeguard
    fi = min(int(0.02 * SR), total_samples)
    fo = min(int(0.45 * SR), total_samples)
    master[:fi] *= np.linspace(0.0, 1.0, fi, dtype=np.float32)[:, None]
    master[-fo:] *= np.linspace(1.0, 0.0, fo, dtype=np.float32)[:, None]

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    final_wav = OUT_DIR / f"{name}.wav"
    final_mp3 = OUT_DIR / f"{name}.mp3"
    write_wav_pcm16(final_wav, master)

    subprocess.run(
        [
            "ffmpeg", "-y", "-loglevel", "error", "-i", str(final_wav),
            "-c:a", "libmp3lame", "-b:a", "320k",
            "-metadata", f"title={meta['title']}",
            "-metadata", f"comment={meta['style']} | {meta['bpm']} BPM",
            str(final_mp3),
        ],
        check=True,
    )

    shutil.rmtree(t_dir, ignore_errors=True)
    return {
        "name": name,
        "wav": str(final_wav),
        "mp3": str(final_mp3),
        "wav_mb": round(final_wav.stat().st_size / (1024 * 1024), 2),
        "mp3_mb": round(final_mp3.stat().st_size / (1024 * 1024), 2),
    }


def main() -> int:
    manifest_path = SCORES_DIR / "audition_manifest.json"
    if not manifest_path.exists():
        print("ERROR: run compose_scores.py first", file=sys.stderr)
        return 1
    manifest = json.loads(manifest_path.read_text())
    STEM_TMP.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=3) as pool:
        results = list(pool.map(render_track, manifest))
    shutil.rmtree(STEM_TMP, ignore_errors=True)
    for r in results:
        print(f"[render] OK {r['name']:28s} wav={r['wav_mb']} MiB  mp3={r['mp3_mb']} MiB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
