#!/usr/bin/env python3
"""Stage 5: Build clean-room 1:1 rhythm choreography, synchronized swinging
spotlight heads, 4-wall cyber-rabbit mural pulse, beat-locked cameras, and
runtime assets for Chronos Kinetic Studio -> assets/chronos_original/.

Zero dependencies on copyrighted models/textures/env_maps.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import shutil
import struct
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np


FPS = 30.0
BPM = 130.0
BEAT_SEC = 60.0 / BPM
BAR_SEC = 4.0 * BEAT_SEC
AUDIO_SYNC_OFFSET_SEC = 0.016  # Measured audio transient peak lag in S3_02_Chronos_Engine.wav


def coalesce_events(events: List[Dict[str, Any]], min_gap_sec: float = 0.035) -> List[Dict[str, Any]]:
    """Collapse simultaneous/chorded hits within min_gap_sec into strongest single strike."""
    out: List[Dict[str, Any]] = []
    for e in sorted(events, key=lambda x: float(x["time"])):
        if not out or (float(e["time"]) - float(out[-1]["time"])) >= min_gap_sec:
            out.append(e)
        elif float(e["velocity"]) > float(out[-1]["velocity"]):
            out[-1] = e
    return out


# --------------------------------------------------------------------------- Math & Quaternion Utils
def quat_normalize(q: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(q, axis=-1, keepdims=True)
    fb = np.zeros_like(q)
    fb[..., 3] = 1.0
    return np.where(n > 1e-8, q / np.maximum(n, 1e-8), fb)


def quat_mul_xyzw(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    ax, ay, az, aw = a[0], a[1], a[2], a[3]
    bx, by, bz, bw = b[0], b[1], b[2], b[3]
    return np.array(
        [
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
            aw * bw - ax * bx - ay * by - az * bz,
        ],
        dtype=np.float64,
    )


def axis_angle_quat_xyzw(axis: np.ndarray, angle_rad: float) -> np.ndarray:
    ax = np.asarray(axis, dtype=np.float64)
    n = np.linalg.norm(ax)
    if n < 1e-8 or abs(angle_rad) < 1e-9:
        return np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)
    ax = ax / n
    h = 0.5 * angle_rad
    s = math.sin(h)
    return np.array([ax[0] * s, ax[1] * s, ax[2] * s, math.cos(h)], dtype=np.float64)


def quat_slerp_xyzw(q0: np.ndarray, q1: np.ndarray, t: float) -> np.ndarray:
    a = quat_normalize(q0)
    b = quat_normalize(q1)
    d = float(np.dot(a, b))
    if d < 0.0:
        b = -b
        d = -d
    if d > 0.9995:
        return quat_normalize(a + (b - a) * t)
    th0 = math.acos(min(1.0, max(-1.0, d)))
    th = th0 * t
    st0 = math.sin(th0)
    return quat_normalize((math.cos(th) - d * math.sin(th) / st0) * a + (math.sin(th) / st0) * b)


def quat_xyzw_to_mat3(q: np.ndarray) -> np.ndarray:
    x, y, z, w = quat_normalize(q)
    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z
    return np.array(
        [
            [1.0 - 2.0 * (yy + zz), 2.0 * (xy - wz), 2.0 * (xz + wy)],
            [2.0 * (xy + wz), 1.0 - 2.0 * (xx + zz), 2.0 * (yz - wx)],
            [2.0 * (xz - wy), 2.0 * (yz + wx), 1.0 - 2.0 * (xx + yy)],
        ],
        dtype=np.float64,
    )


def mat3_to_quat_xyzw(R: np.ndarray) -> np.ndarray:
    m00, m01, m02 = R[0, 0], R[0, 1], R[0, 2]
    m10, m11, m12 = R[1, 0], R[1, 1], R[1, 2]
    m20, m21, m22 = R[2, 0], R[2, 1], R[2, 2]
    tr = m00 + m11 + m22
    if tr > 0.0:
        s = math.sqrt(tr + 1.0) * 2.0
        return quat_normalize(np.array([(m21 - m12) / s, (m02 - m20) / s, (m10 - m01) / s, 0.25 * s]))
    elif m00 > m11 and m00 > m22:
        s = math.sqrt(1.0 + m00 - m11 - m22) * 2.0
        return quat_normalize(np.array([0.25 * s, (m01 + m10) / s, (m02 + m20) / s, (m21 - m12) / s]))
    elif m11 > m22:
        s = math.sqrt(1.0 + m11 - m00 - m22) * 2.0
        return quat_normalize(np.array([(m01 + m10) / s, 0.25 * s, (m12 + m21) / s, (m02 - m20) / s]))
    else:
        s = math.sqrt(1.0 + m22 - m00 - m11) * 2.0
        return quat_normalize(np.array([(m02 + m20) / s, (m12 + m21) / s, 0.25 * s, (m10 - m01) / s]))


def look_at_quat_xyzw(pos: np.ndarray, target: np.ndarray, up_hint: np.ndarray | None = None) -> np.ndarray:
    """Right-handed camera/lamp orientation where local -Z points toward target."""
    if up_hint is None:
        up_hint = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    fwd = np.asarray(target, dtype=np.float64) - np.asarray(pos, dtype=np.float64)
    if np.linalg.norm(fwd) < 1e-6:
        fwd = np.array([0.0, 0.0, -1.0], dtype=np.float64)
    else:
        fwd /= np.linalg.norm(fwd)
    z_col = -fwd
    x_col = np.cross(up_hint, z_col)
    if np.linalg.norm(x_col) < 1e-5:
        x_col = np.cross(np.array([0.0, 0.0, 1.0], dtype=np.float64), z_col)
    x_col /= np.linalg.norm(x_col)
    y_col = np.cross(z_col, x_col)
    y_col /= np.linalg.norm(y_col)
    R = np.column_stack([x_col, y_col, z_col])
    return mat3_to_quat_xyzw(R)


def ease_smooth(t: float) -> float:
    t = max(0.0, min(1.0, t))
    return t * t * (3.0 - 2.0 * t)


# --------------------------------------------------------------------------- Ballistic Physics & Pools
class BallPoolAllocator:
    """Order-independent interval allocator ensuring zero ball reuse overlaps."""
    def __init__(self, node_indices: List[int], prefix: str) -> None:
        self.nodes = node_indices
        self.intervals: List[List[Tuple[int, int]]] = [[] for _ in node_indices]
        self.cursor = 0
        self.prefix = prefix
        self.recycled_overlaps = 0

    def alloc(self, f_start: int, f_end: int) -> int:
        n = len(self.nodes)
        for step in range(n):
            idx = (self.cursor + step) % n
            if all(f_end < a or f_start > b for a, b in self.intervals[idx]):
                self.intervals[idx].append((f_start, f_end))
                self.cursor = (idx + 1) % n
                return self.nodes[idx]
        best_idx = 0
        best_ov = 10**9
        for idx in range(n):
            ov = sum(max(0, min(f_end, b) - max(f_start, a) + 1) for a, b in self.intervals[idx])
            if ov < best_ov:
                best_ov = ov
                best_idx = idx
        self.recycled_overlaps += 1
        self.intervals[best_idx].append((f_start, f_end))
        self.cursor = (best_idx + 1) % n
        return self.nodes[best_idx]


def solve_ballistic_segment(
    p0: np.ndarray, p1: np.ndarray, dt_total: float, g_vec: np.ndarray, t_rel: np.ndarray
) -> np.ndarray:
    dt_safe = max(0.05, dt_total)
    v0 = (p1 - p0 - 0.5 * g_vec * (dt_safe * dt_safe)) / dt_safe
    return p0[None, :] + v0[None, :] * t_rel[:, None] + 0.5 * g_vec[None, :] * (t_rel[:, None] ** 2)


def write_ball_arc(
    pos_frames: np.ndarray,
    quat_frames: np.ndarray,
    vis_bits: np.ndarray,
    node_meta: Dict[int, Dict[str, Any]],
    ni: int,
    waypoints: List[Tuple[int, np.ndarray]],
    g_y: float,
    fcnt: int,
    arrival_errors: List[float],
    target_hit_idx: int = 1,
) -> None:
    meta = node_meta[ni]
    di = meta["dyn_idx"]
    g_vec = np.array([0.0, g_y, 0.0], dtype=np.float64)

    f_vis_min = max(0, waypoints[0][0])
    f_vis_max = min(fcnt - 1, waypoints[-1][0])
    if f_vis_max <= f_vis_min:
        return
    vis_bits[meta["vis_id"], f_vis_min : f_vis_max + 1] = True

    for seg in range(len(waypoints) - 1):
        fa, pa = waypoints[seg]
        fb, pb = waypoints[seg + 1]
        if fb <= fa:
            continue
        f_ca = max(0, fa)
        f_cb = min(fcnt - 1, fb)
        if f_cb < f_ca:
            continue
        fs = np.arange(f_ca, f_cb + 1)
        t_rel = (fs - fa) / FPS
        world_p = solve_ballistic_segment(pa, pb, (fb - fa) / FPS, g_vec, t_rel)
        spin_axis = np.cross(np.array([0.0, 1.0, 0.0]), pb - pa)
        if np.linalg.norm(spin_axis) < 1e-4:
            spin_axis = np.array([1.0, 0.0, 0.0])
        for ik, f in enumerate(fs):
            q = axis_angle_quat_xyzw(spin_axis, 8.0 * float(t_rel[ik]))
            pos_frames[f, di] = world_p[ik]
            quat_frames[f, di] = q
            if seg + 1 == target_hit_idx and f == fb:
                arrival_errors.append(float(np.linalg.norm(pos_frames[f, di] - pb)))


def apply_damped_pos_recoil(
    pos_frames: np.ndarray, di: int, f_hit: int, amp_vec: np.ndarray, dur_frames: int = 12, freq_hz: float = 16.0
) -> None:
    fcnt = pos_frames.shape[0]
    for k in range(dur_frames):
        f = f_hit + k
        if 0 <= f < fcnt:
            t = k / FPS
            env = 0.7 if k == 0 else math.exp(-t * 10.0) * math.sin(0.5 * math.pi + 2.0 * math.pi * freq_hz * t)
            pos_frames[f, di] += amp_vec * env


def apply_damped_local_pivot_tilt(
    quat_frames: np.ndarray, di: int, f_hit: int, axis: np.ndarray, max_rad: float, dur_frames: int = 30, freq_hz: float = 4.5
) -> None:
    """Tilt dynamic node purely around its local (0,0,0) pivot (inv_bind = Identity -> zero drift)."""
    fcnt = quat_frames.shape[0]
    for k in range(dur_frames):
        f = f_hit + k
        if 0 <= f < fcnt:
            t = k / FPS
            ang = max_rad * math.exp(-t * 3.8) * math.sin(2.0 * math.pi * freq_hz * t + 0.35)
            dq = axis_angle_quat_xyzw(axis, ang)
            quat_frames[f, di] = quat_normalize(quat_mul_xyzw(dq, quat_frames[f, di]))


# --------------------------------------------------------------------------- Neon Lighting, SpotHeads & Mural Keyframes
def rgb_lerp(c0: List[float], c1: List[float], t: float) -> np.ndarray:
    a = np.asarray(c0, dtype=np.float64)
    b = np.asarray(c1, dtype=np.float64)
    return a + (b - a) * max(0.0, min(1.0, t))


def build_studio_lighting(
    events: List[Dict[str, Any]],
    rig: Dict[str, Any],
    pos_frames: np.ndarray,
    quat_frames: np.ndarray,
    node_meta_by_name: Dict[str, Dict[str, Any]],
    fcnt: int,
) -> Tuple[Dict[str, Any], np.ndarray, Dict[int, List[List[float]]], List[List[float]]]:
    """Create balanced architectural studio lighting + 6 moving neon spots synced to SpotHead_0..5 + mural pulse."""
    frame_times = np.arange(fcnt, dtype=np.float64) / FPS

    pulse_kick = np.zeros(fcnt, dtype=np.float64)
    pulse_snare = np.zeros(fcnt, dtype=np.float64)
    pulse_arp = np.zeros(fcnt, dtype=np.float64)
    pulse_pad = np.zeros(fcnt, dtype=np.float64)
    marimba_key_hits: Dict[int, List[Tuple[int, float]]] = {i: [] for i in range(40)}

    mar_notes = [e["midi_note"] for e in events if e["instrument"] == "marimba"]
    m_min, m_max = (min(mar_notes), max(mar_notes)) if mar_notes else (48, 84)

    for e in events:
        t0 = float(e["time"]) + AUDIO_SYNC_OFFSET_SEC
        f0 = int(round(t0 * FPS))
        vel = float(e["velocity"]) / 127.0
        inst = e["instrument"]
        mn = int(e["midi_note"])

        if inst == "bass_drum":
            for df in range(0, 9):
                if 0 <= f0 + df < fcnt:
                    pulse_kick[f0 + df] = max(pulse_kick[f0 + df], (0.55 + 0.45 * vel) * math.exp(-df / 2.2))
        elif inst in ("drums", "cymbal") and (inst == "cymbal" or mn in (38, 39, 40)):
            for df in range(0, 8):
                if 0 <= f0 + df < fcnt:
                    pulse_snare[f0 + df] = max(pulse_snare[f0 + df], (0.50 + 0.50 * vel) * math.exp(-df / 2.0))
        elif inst in ("cyber_arp", "vibes"):
            for df in range(0, 7):
                if 0 <= f0 + df < fcnt:
                    pulse_arp[f0 + df] = max(pulse_arp[f0 + df], (0.45 + 0.55 * vel) * math.exp(-df / 2.4))
        elif inst == "synth_pad":
            for df in range(0, 36):
                if 0 <= f0 + df < fcnt:
                    pulse_pad[f0 + df] = max(pulse_pad[f0 + df], 0.70 * math.sin(math.pi * df / 36.0))
        elif inst == "marimba":
            frac = (mn - m_min) / max(1, m_max - m_min)
            ki = min(39, max(0, int(round(frac * 39))))
            marimba_key_hits[ki].append((f0, 0.55 + 0.45 * vel))

    lights_out: List[Dict[str, Any]] = []
    light_tracks_list: List[np.ndarray] = []

    def add_light(
        name: str, ltype: str, pos: List[float], direction: List[float], color: List[float],
        energy: float, radius: float = 0.25, size: float = 0.80, size_y: float = 0.80,
        spot_outer: float = 0.65, spot_inner: float = 0.28, track_rgb_e: np.ndarray | None = None,
        dir_keyframes: List[List[Any]] | None = None,
    ) -> None:
        tid = len(light_tracks_list)
        if track_rgb_e is None:
            tr = np.zeros((fcnt, 4), dtype=np.float32)
            tr[:, 0:3] = np.asarray(color, dtype=np.float32)
            tr[:, 3] = float(energy)
        else:
            tr = track_rgb_e.astype(np.float32)
        light_tracks_list.append(tr)
        entry: Dict[str, Any] = {
            "id": len(lights_out),
            "name": name,
            "type": ltype,
            "position": [round(float(x), 4) for x in pos],
            "direction": [round(float(x), 4) for x in direction],
            "up": [0.0, 1.0, 0.0],
            "color": [round(float(x), 4) for x in color],
            "energy": round(float(energy), 3),
            "radius": round(float(radius), 3),
            "size": round(float(size), 3),
            "size_y": round(float(size_y), 3),
            "spot_outer_rad": round(float(spot_outer), 4),
            "spot_inner_rad": round(float(spot_inner), 4),
            "follow_camera": False,
            "animated": True,
            "anim_track_id": tid,
        }
        if dir_keyframes is not None:
            entry["dir_keyframes"] = dir_keyframes
        lights_out.append(entry)

    # A. Restrained Architectural Studio Key & Wash Lights (deep charcoal contrast + vivid neon beams)
    add_light("Studio_Overhead_Key", "AREA", [0.0, 2.95, 0.25], [0.0, -1.0, -0.08], [1.00, 0.94, 0.86], 50.0, size=1.8, size_y=1.4)
    add_light("Studio_Marimba_Wash", "AREA", [-1.65, 2.25, 1.85], [0.22, -0.78, -0.58], [0.92, 0.96, 1.00], 32.0, size=1.1, size_y=0.9)
    add_light("Studio_Drums_Wash", "AREA", [1.55, 2.20, 1.75], [-0.24, -0.76, -0.60], [1.00, 0.92, 0.84], 32.0, size=1.1, size_y=0.9)
    add_light("Studio_North_Wash", "AREA", [0.0, 0.45, -1.55], [0.0, 0.65, -0.76], [0.68, 0.88, 1.00], 18.0, size=2.4, size_y=0.6)
    add_light("Studio_South_Fill", "POINT", [0.0, 2.35, 1.95], [0.0, -1.0, 0.0], [0.85, 0.90, 1.00], 16.0, radius=0.45)
    add_light("Studio_Harp_Accent", "AREA", [-1.55, 2.40, -0.35], [-0.68, -0.68, 0.26], [1.00, 0.80, 0.56], 26.0, size=0.9, size_y=0.9)

    # B. 2 Dedicated Beat-Reactive Drum Flashes (Kick flash right on Giant BD + Snare flash above kit)
    kick_tr = np.zeros((fcnt, 4), dtype=np.float32)
    kick_tr[:, 0:3] = np.array([1.00, 0.78, 0.48], dtype=np.float32)
    kick_tr[:, 3] = (pulse_kick * 45.0).astype(np.float32)
    add_light("Pulse_Kick_Flash", "POINT", [0.82, 0.72, 0.46], [0.0, -1.0, 0.0], [1.00, 0.78, 0.48], 0.0, radius=0.14, track_rgb_e=kick_tr)

    snare_tr = np.zeros((fcnt, 4), dtype=np.float32)
    snare_tr[:, 0:3] = np.array([0.45, 0.92, 1.00], dtype=np.float32)
    snare_tr[:, 3] = (pulse_snare * 40.0).astype(np.float32)
    add_light("Pulse_Snare_Flash", "POINT", [0.55, 1.15, 0.35], [0.0, -1.0, 0.0], [0.45, 0.92, 1.00], 0.0, radius=0.16, track_rgb_e=snare_tr)

    # C. 6 Physical Swinging Multi-Color Neon Spotlights (synced BOTH in lights.json AND SpotHead_0..5 barrel meshes!)
    spot_motion = [
        {"sweep_x": 1.85, "sweep_z": 1.05, "freq_b": 0.50,  "phase": 0.0,  "alt_col": [0.48, 0.45, 1.00], "base_e": 580.0},
        {"sweep_x": 1.80, "sweep_z": 1.00, "freq_b": 0.50,  "phase": 1.57, "alt_col": [1.00, 0.50, 0.22], "base_e": 560.0},
        {"sweep_x": 1.65, "sweep_z": 1.15, "freq_b": 0.333, "phase": 0.8,  "alt_col": [0.16, 0.92, 1.00], "base_e": 540.0},
        {"sweep_x": 1.75, "sweep_z": 1.10, "freq_b": 0.333, "phase": 2.4,  "alt_col": [1.00, 0.22, 0.72], "base_e": 550.0},
        {"sweep_x": 2.15, "sweep_z": 0.95, "freq_b": 0.75,  "phase": 0.4,  "alt_col": [0.18, 0.88, 1.00], "base_e": 540.0},
        {"sweep_x": 1.90, "sweep_z": 1.25, "freq_b": 0.50,  "phase": 3.14, "alt_col": [0.76, 0.32, 1.00], "base_e": 550.0},
    ]

    for si, sp in enumerate(rig["spotlights"]):
        sm = spot_motion[si]
        pos = np.array(sp["pos"], dtype=np.float64)
        base_tgt = np.array(sp["base_target"], dtype=np.float64)
        c0 = sp["color"]
        c1 = sm["alt_col"]
        sh_di = node_meta_by_name[sp["node_name"]]["dyn_idx"]

        tr = np.zeros((fcnt, 4), dtype=np.float32)
        dir_kfs: List[List[float]] = []
        for f in range(fcnt):
            t = frame_times[f]
            # Keep dramatic volumetric laser spotlights active from second 0 and surging on climaxes!
            if t < 14.77:
                stage_g = 0.90
            elif t < 40.62:
                stage_g = 1.05
            elif t < 55.38:
                stage_g = 1.20
            elif t < 92.31:
                stage_g = 1.35
            else:
                stage_g = max(0.45, 1.15 - (t - 92.31) / 5.0)

            beat = t / BEAT_SEC
            ang_p = 2.0 * math.pi * sm["freq_b"] * beat + sm["phase"]
            kick_sway = 0.28 * pulse_kick[f] * math.sin(beat * 0.5 * math.pi + sm["phase"])
            tgt = np.array([
                base_tgt[0] + sm["sweep_x"] * math.sin(ang_p) + kick_sway,
                max(0.15, base_tgt[1] + 0.36 * math.cos(ang_p * 1.5)),
                base_tgt[2] + sm["sweep_z"] * math.cos(ang_p * 0.85),
            ])
            d = tgt - pos
            d /= max(1e-8, float(np.linalg.norm(d)))

            # Rotate physical spotlight barrel mesh cleanly along beam direction d!
            pos_frames[f, sh_di] = pos
            quat_frames[f, sh_di] = look_at_quat_xyzw(pos, pos + d)

            if f % 2 == 0 or f == fcnt - 1:
                dir_kfs.append([float(f), round(float(d[0]), 4), round(float(d[1]), 4), round(float(d[2]), 4)])

            cmix = 0.5 + 0.5 * math.sin(beat * 0.35 * math.pi + sm["phase"])
            col = rgb_lerp(c0, c1, cmix)
            pulse = 1.0 + 0.35 * pulse_kick[f] + 0.25 * pulse_arp[f] + 0.20 * pulse_snare[f]
            tr[f, 0:3] = col.astype(np.float32)
            tr[f, 3] = float(sm["base_e"] * stage_g * pulse)

        add_light(
            sp["name"], "SPOT", sp["pos"], [0.0, -1.0, 0.0], c0,
            sm["base_e"], radius=0.015, spot_outer=0.42, spot_inner=0.16, track_rgb_e=tr, dir_keyframes=dir_kfs,
        )

    # D. Snappy 6-frame Marimba key glow keyframes
    glow_mat_kfs: Dict[int, List[List[float]]] = {}
    for ki in range(40):
        arr = np.zeros(fcnt, dtype=np.float64)
        for f_hit, strength in marimba_key_hits[ki]:
            for df in range(0, 7):
                if 0 <= f_hit + df < fcnt:
                    val = (10.5 * strength) * math.exp(-df / 1.8)
                    if val > arr[f_hit + df]:
                        arr[f_hit + df] = val
        kfs = [[0.0, round(float(arr[0]), 4)]]
        for f in range(1, fcnt):
            v = arr[f]
            if v > 0.01 or arr[f - 1] > 0.01:
                kfs.append([float(f), round(float(v), 4)])
        glow_mat_kfs[ki] = kfs

    # E. Crisp Cyber-Rabbit Mural neon pulse synced to pads + downbeats (sampled every 3f)
    mural_kfs: List[List[float]] = []
    for f in range(0, fcnt, 3):
        t = f / FPS
        base_em = 1.10 if t < 14.77 else (1.25 if t < 55.38 else 1.40)
        v = base_em + 0.22 * pulse_pad[f] + 0.16 * pulse_kick[f]
        mural_kfs.append([float(f), round(float(v), 4)])

    out_lights_json = {
        "world": {
            "bg_color": [0.005, 0.007, 0.014],
            "bg_strength": 0.16,
            "volume_color": [0.85, 0.93, 1.00],
            "volume_density": 0.040,
            "volume_anisotropy": 0.50,
        },
        "lights": lights_out,
    }
    return out_lights_json, np.stack(light_tracks_list, axis=1), glow_mat_kfs, mural_kfs


# --------------------------------------------------------------------------- Beat-Locked Camera Choreography
def build_cameras_bin(rig: Dict[str, Any], out_path: Path, fcnt: int) -> Tuple[List[int], np.ndarray]:
    rmin = np.array(rig["room_bounds"]["min"], dtype=np.float64)
    rmax = np.array(rig["room_bounds"]["max"], dtype=np.float64)
    cam_lo = rmin + np.array([0.24, 0.24, 0.24])
    cam_hi = rmax - np.array([0.24, 0.24, 0.24])

    # 11 Pipe-Dream-Style Discovery -> Grand Orchestra Panorama Shots
    shots = [
        # 1. Bars 0..3 (0.00..7.38s): Marimba Unveiling (intimate low-angle crescent + open U-trough collector)
        (0,  [-0.06, 0.98, 1.56], [-1.14, 0.56,  0.56], [-0.42, 1.06, 1.66], [-1.12, 0.58,  0.54], 41.0, 42.5),
        # 2. Bars 4..7 (7.38..14.77s): HERO MONORAIL TROLLEY CLOSE-UP (clear center-left trackside lane, zero obstruction)
        (4,  [-0.44, 1.98, -0.18], [-0.22, 1.74, -0.98], [-0.36, 2.00, -0.22], [-0.18, 1.76, -0.98], 32.5, 33.5),
        # 3. Bars 8..11 (14.77..22.15s): Drum Matrix & Rotating Turret Reveal (low power drum-side angle)
        (8,  [-0.14, 1.24, 1.58], [ 0.96, 0.84, -0.05], [ 0.36, 1.18, 1.52], [ 0.98, 0.84, -0.05], 42.0, 41.0),
        # 4. Bars 12..15 (22.15..29.54s): Triple Bass Harp & Double-Bounce Towers (looking West!)
        (12, [-0.32, 1.30, 0.86], [-2.22, 0.90, -0.34], [-0.62, 1.38, 1.14], [-2.20, 0.92, -0.32], 43.0, 44.5),
        # 5. Bars 16..21 (29.54..40.62s): Tubular Chime Chandelier + Swinging Overhead Neon Spotlights (upward hero!)
        (16, [-0.12, 1.48, 0.96], [-1.05, 2.02, -0.56], [-0.64, 1.56, 1.20], [-1.02, 2.00, -0.56], 43.0, 45.0),
        # 6. Bars 22..26 (40.62..49.85s): Monorail Trolley Reverse Hero Over-Shoulder (from North side looking across rail & stage)
        (22, [-0.68, 2.10, -1.78], [ 0.05, 1.72, -0.98], [ 0.58, 2.08, -1.76], [-0.08, 1.72, -0.98], 42.0, 44.0),
        # 7. Bars 27..31 (49.85..59.08s): Drum Fill Crescendo & Cymbal Thrash (energetic close-medium on kit)
        (27, [-0.26, 1.48, 1.36], [ 1.04, 0.96, -0.12], [ 0.22, 1.58, 1.58], [ 1.04, 0.98, -0.14], 43.5, 46.0),
        # 8. Bars 32..37 (59.08..70.15s): PANORAMA 1 — Grand Left-Diagonal Full Studio Climax
        (32, [-2.05, 1.88, 2.48], [ 0.08, 1.06, -0.35], [-1.18, 1.84, 2.52], [ 0.05, 1.06, -0.35], 54.0, 55.0),
        # 9. Bars 38..43 (70.15..81.23s): PANORAMA 2 — Grand Right-Diagonal Full Studio Climax
        (38, [ 2.15, 1.86, 2.48], [-0.12, 1.04, -0.35], [ 1.28, 1.82, 2.52], [-0.10, 1.04, -0.35], 55.0, 54.0),
        # 10. Bars 44..47 (81.23..88.62s): PANORAMA 3 — High Crane Stage Overview
        (44, [ 0.08, 2.42, 2.38], [ 0.00, 0.94, -0.32], [-0.88, 2.26, 2.48], [ 0.00, 0.96, -0.32], 56.0, 55.0),
        # 11. Bars 48..53 (88.62..97.45s): PANORAMA 4 — Grand Center Finale Pull-Back
        (48, [-0.20, 1.58, 2.08], [ 0.00, 1.12, -0.45], [ 0.00, 1.94, 2.52], [ 0.00, 1.12, -0.45], 50.0, 56.0),
    ]

    shot_spans = []
    for idx, s in enumerate(shots):
        f_start = max(0, min(fcnt - 1, int(round(s[0] * BAR_SEC * FPS))))
        f_end = fcnt if idx + 1 == len(shots) else max(f_start + 1, min(fcnt, int(round(shots[idx + 1][0] * BAR_SEC * FPS))))
        shot_spans.append((f_start, f_end, s))

    cut_frames = [sp[0] for sp in shot_spans[1:]]
    cam_frames = np.zeros((fcnt, 12), dtype=np.float32)
    cam_pos_arr = np.zeros((fcnt, 3), dtype=np.float64)

    for f_start, f_end, (_, p0, t0, p1, t1, fov0, fov1) in shot_spans:
        p0a = np.clip(np.asarray(p0, dtype=np.float64), cam_lo, cam_hi)
        p1a = np.clip(np.asarray(p1, dtype=np.float64), cam_lo, cam_hi)
        t0a = np.asarray(t0, dtype=np.float64)
        t1a = np.asarray(t1, dtype=np.float64)
        span = max(1, f_end - f_start - 1)
        for f in range(f_start, f_end):
            u = ease_smooth((f - f_start) / span)
            pos = np.clip(p0a + (p1a - p0a) * u, cam_lo, cam_hi)
            tgt = t0a + (t1a - t0a) * u
            fov = fov0 + (fov1 - fov0) * u
            q = look_at_quat_xyzw(pos, tgt)
            focus = max(0.8, float(np.linalg.norm(tgt - pos)))
            cam_pos_arr[f] = pos
            cam_frames[f, 0:3] = pos.astype(np.float32)
            cam_frames[f, 3] = float(fov)
            cam_frames[f, 4:8] = q.astype(np.float32)
            cam_frames[f, 8] = 0.01
            cam_frames[f, 9] = 50.0
            cam_frames[f, 10] = float(focus)
            cam_frames[f, 11] = 4.0

    cuts_off = 64
    frames_off = cuts_off + 4 * len(cut_frames)
    hdr = struct.pack(
        "<7I2Q3f8x", 0x4D434450, 1, 0, fcnt, len(cut_frames), min(8, len(cut_frames)),
        0, cuts_off, frames_off, 42.0, 0.01, 50.0,
    )
    with open(out_path, "wb") as f:
        f.write(hdr)
        if cut_frames:
            f.write(struct.pack(f"<{len(cut_frames)}I", *cut_frames))
        f.write(cam_frames.astype("<f4").tobytes())
    return cut_frames, cam_pos_arr


# --------------------------------------------------------------------------- Main Pipeline
def main() -> None:
    demo_root = Path(__file__).resolve().parents[1]
    work_root = demo_root / "work"

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--rig", type=Path, default=work_root / "chronos_original" / "chronos_rig.json")
    ap.add_argument("--score", type=Path, default=demo_root / "music" / "scores" / "S3_02_Chronos_Engine.events.json")
    ap.add_argument("--wav", type=Path, default=work_root / "chronos_original" / "S3_02_Chronos_Engine.wav")
    ap.add_argument("--look-src", type=Path, default=demo_root / "assets" / "look")
    ap.add_argument("--out-assets", type=Path, default=demo_root / "assets" / "chronos_original")
    args = ap.parse_args()

    rig = json.loads(args.rig.read_text())
    score = json.loads(args.score.read_text())
    mats_base = json.loads((args.out_assets / "materials_base.json").read_text())

    dur_sec = float(score["duration_sec"])
    fcnt = int(math.ceil(dur_sec * FPS)) + 1
    events = score["events"]

    nodes = rig["nodes"]
    ncnt = dcnt = vcnt = len(nodes)
    node_meta = {n["node_idx"]: n for n in nodes}
    node_meta_by_name = {n["name"]: n for n in nodes}
    name_to_node = rig["node_idx_by_name"]

    # Pack PdNodeRest array (192 bytes each: <iiII3fI4f3fI16f64s)
    node_pack = struct.Struct("<iiII3fI4f3fI16f64s")
    assert node_pack.size == 192
    nodes_blob = bytearray()
    for n in nodes:
        nm_b = n["name"].encode("utf-8")[:63].ljust(64, b"\x00")
        nodes_blob.extend(node_pack.pack(
            int(n["parent_idx"]), int(n["dyn_idx"]), 1, 0,
            *n["rest_pos"], 0, *n["rest_quat"], *n["rest_scale"], 0,
            *n["inv_bind"], nm_b,
        ))

    # Initialize TRS & vis arrays across fcnt
    pos_frames = np.zeros((fcnt, dcnt, 3), dtype=np.float64)
    quat_frames = np.zeros((fcnt, dcnt, 4), dtype=np.float64)
    scale_frames = np.ones((fcnt, dcnt, 3), dtype=np.float64)
    for n in nodes:
        di = n["dyn_idx"]
        pos_frames[:, di, :] = n["rest_pos"]
        quat_frames[:, di, :] = n["rest_quat"]
        scale_frames[:, di, :] = n["rest_scale"]

    vis_bits = np.ones((vcnt, fcnt), dtype=bool)
    # Hide pooled balls & monorail carts unless actively animated
    for pkey in ("marimba", "pathvibe", "triple", "perc", "perc_rot", "tbells"):
        for bname in rig["balls"][pkey]:
            vis_bits[node_meta_by_name[bname]["vis_id"], :] = False
    for cm in rig["monorail"]["carts"]:
        vis_bits[node_meta_by_name[cm["cart_node"]]["vis_id"], :] = False
        vis_bits[node_meta_by_name[cm["bar_node"]]["vis_id"], :] = False

    # Ball pools
    pool_marimba = BallPoolAllocator([name_to_node[nm] for nm in rig["balls"]["marimba"]], "Marimba")
    pool_pathvibe = BallPoolAllocator([name_to_node[nm] for nm in rig["balls"]["pathvibe"]], "PathVibe")
    pool_triple = BallPoolAllocator([name_to_node[nm] for nm in rig["balls"]["triple"]], "Triple")
    pool_perc = BallPoolAllocator([name_to_node[nm] for nm in rig["balls"]["perc"]], "Perc")
    pool_perc_rot = BallPoolAllocator([name_to_node[nm] for nm in rig["balls"]["perc_rot"]], "PercRot")
    pool_tbells = BallPoolAllocator([name_to_node[nm] for nm in rig["balls"]["tbells"]], "TBells")

    g_std = float(rig["gravity_y"])
    g_triple = float(rig["triple_gravity_y"])
    arrival_errors: List[float] = []

    # 1. Schedule MARIMBA (low nimble hop + rolling exit inside open U-trough into nearest dark drain funnel)
    marimba_evs = [e for e in events if e["instrument"] == "marimba"]
    m_notes = [e["midi_note"] for e in marimba_evs]
    m_min, m_max = min(m_notes), max(m_notes)
    for e in marimba_evs:
        f_hit = int(round((float(e["time"]) + AUDIO_SYNC_OFFSET_SEC) * FPS))
        frac = (e["midi_note"] - m_min) / max(1, m_max - m_min)
        ki = min(39, max(0, int(round(frac * 39))))
        key = rig["marimba"]["keys"][ki]
        f0, f_trough, f_drain = f_hit - 11, f_hit + 10, f_hit + 16
        bni = pool_marimba.alloc(max(0, f0) - 1, min(fcnt - 1, f_drain) + 1)
        write_ball_arc(pos_frames, quat_frames, vis_bits, node_meta, bni,
                       [(f0, np.array(key["spawn_pos"])), (f_hit, np.array(key["strike_pos"])), (f_trough, np.array(key["exit_pos"]))],
                       g_std, fcnt, arrival_errors)
        # Smooth circular roll inside open U-trough toward nearest return drain bore
        mc = np.array(key["center"], dtype=np.float64)
        ang0 = float(key["key_ang_rad"])
        ang1 = float(key["drain_ang_rad"])
        b_meta = node_meta[bni]
        b_di, b_vid = b_meta["dyn_idx"], b_meta["vis_id"]
        vis_bits[b_vid, max(0, f_trough) : min(fcnt, f_drain + 1)] = True
        for f_r in range(max(0, f_trough + 1), min(fcnt, f_drain + 1)):
            u = (f_r - f_trough) / float(f_drain - f_trough)
            ang = ang0 + (ang1 - ang0) * ease_smooth(u)
            rx = mc[0] + 0.34 * math.cos(ang)
            rz = mc[2] + 0.34 * math.sin(ang)
            if u <= 0.72:
                ry = 0.305 - 0.007 * (u / 0.72)
            else:
                sd = (u - 0.72) / 0.28
                ry = 0.298 - (0.298 - 0.215) * (sd * sd)
            pos_frames[f_r, b_di] = [rx, ry, rz]
            tang = np.array([-math.sin(ang), 0.0, math.cos(ang)], dtype=np.float64) * (1.0 if ang1 >= ang0 else -1.0)
            s_axis = np.cross(np.array([0.0, 1.0, 0.0]), tang)
            if np.linalg.norm(s_axis) < 1e-4:
                s_axis = np.array([1.0, 0.0, 0.0])
            quat_frames[f_r, b_di] = axis_angle_quat_xyzw(s_axis, 10.0 * u)
        k_di = node_meta_by_name[key["node_name"]]["dyn_idx"]
        apply_damped_pos_recoil(pos_frames, k_di, f_hit, np.array([0.0, -0.012, 0.0]), dur_frames=8)

    # 2. Schedule ORBITAL MONORAIL + PATHVIBE (100% 1:1 vibes)
    mr_events = sorted([e for e in events if e["instrument"] == "vibes"], key=lambda x: float(x["time"]))
    pv_notes = [e["midi_note"] for e in mr_events]
    pv_min, pv_max = (min(pv_notes), max(pv_notes)) if pv_notes else (59, 88)
    pv_spawn = np.array(rig["monorail"]["spawn_pos"])
    pv_hit = np.array(rig["monorail"]["strike_pos"])
    pv_exit = np.array(rig["monorail"]["exit_pos"])
    mr_z = float(rig["monorail"].get("mr_z", -0.98))
    arch_y0 = float(rig["monorail"].get("arch_y0", 1.78))
    arch_drop = float(rig["monorail"].get("arch_drop", 0.14))
    half_x = float(rig["monorail"].get("half_x", 2.15))

    cart_busy = [[] for _ in range(60)]
    cart_cursor = 0
    cart_overlaps = 0
    for e in mr_events:
        f_hit = int(round((float(e["time"]) + AUDIO_SYNC_OFFSET_SEC) * FPS))
        b_f0, b_f1 = f_hit - 12, f_hit + 13
        bni = pool_pathvibe.alloc(max(0, b_f0) - 1, min(fcnt - 1, b_f1) + 1)
        write_ball_arc(pos_frames, quat_frames, vis_bits, node_meta, bni,
                       [(b_f0, pv_spawn), (f_hit, pv_hit), (b_f1, pv_exit)],
                       g_std, fcnt, arrival_errors)

        win_pre, win_post = 42, 42
        fa, fb = f_hit - win_pre, f_hit + win_post
        chosen = -1
        for step in range(60):
            idx = (cart_cursor + step) % 60
            if all(fb < a or fa > b for a, b in cart_busy[idx]):
                chosen = idx
                break
        if chosen < 0:
            chosen = cart_cursor % 60
            cart_overlaps += 1
        cart_busy[chosen].append((fa, fb))
        cart_cursor = (chosen + 1) % 60

        cm = rig["monorail"]["carts"][chosen]
        c_meta = node_meta_by_name[cm["cart_node"]]
        b_meta = node_meta_by_name[cm["bar_node"]]
        c_di, b_di = c_meta["dyn_idx"], b_meta["dyn_idx"]
        p_frac = (e["midi_note"] - pv_min) / max(1, pv_max - pv_min)
        bar_scale_z = 1.42 - 0.80 * p_frac  # Lower pitch = longer bar [1.42 .. 0.62]

        for f_s in range(max(0, fa), min(fcnt, fb + 1)):
            u = (f_s - f_hit) / float(win_pre)  # -1..+1 across [-2.05m .. +2.05m]
            x = u * 2.05
            y = arch_y0 - arch_drop * ((x / half_x) ** 2)
            dy_dx = -2.0 * arch_drop * x / (half_x * half_x)
            q_rail = axis_angle_quat_xyzw(np.array([0.0, 0.0, 1.0]), math.atan2(dy_dx, 1.0))

            pos_frames[f_s, c_di] = [x, y, mr_z]
            quat_frames[f_s, c_di] = q_rail
            scale_frames[f_s, c_di] = [1.0, 1.0, 1.0]

            dk = f_s - f_hit
            dip = -0.016 * math.exp(-dk / 3.5) if 0 <= dk < 12 else 0.0
            pos_frames[f_s, b_di] = [x, y + 0.054 + dip, mr_z]
            quat_frames[f_s, b_di] = q_rail
            scale_frames[f_s, b_di] = [1.0, 1.0, bar_scale_z]

            vis_bits[c_meta["vis_id"], f_s] = True
            vis_bits[b_meta["vis_id"], f_s] = True

    # 3. Schedule TRIPLE BASS double-bounce hits
    tb_evs = [e for e in events if e["instrument"] == "triple_bass"]
    tb_bays = rig["triple_bass_bays"]
    tb_notes = [e["midi_note"] for e in tb_evs]
    tb_min, tb_max = (min(tb_notes), max(tb_notes)) if tb_notes else (35, 55)
    for e in tb_evs:
        f_hit1 = int(round((float(e["time"]) + AUDIO_SYNC_OFFSET_SEC) * FPS))
        frac = (e["midi_note"] - tb_min) / max(1, tb_max - tb_min)
        bay = tb_bays[min(len(tb_bays) - 1, max(0, int(round(frac * (len(tb_bays) - 1)))))]
        f_sp, f_hit2, f_ex = f_hit1 - 20, f_hit1 + 12, f_hit1 + 22
        bni = pool_triple.alloc(max(0, f_sp) - 1, min(fcnt - 1, f_ex) + 1)
        write_ball_arc(pos_frames, quat_frames, vis_bits, node_meta, bni,
                       [(f_sp, np.array(bay["spawn_pos"])), (f_hit1, np.array(bay["hit1_slab_pos"])),
                        (f_hit2, np.array(bay["hit2_drum_pos"])), (f_ex, np.array(bay["exit_pos"]))],
                       g_triple, fcnt, arrival_errors, target_hit_idx=1)
        apply_damped_pos_recoil(pos_frames, node_meta_by_name[bay["slab_node"]]["dyn_idx"], f_hit1, np.array([0.005, -0.004, 0.0]), dur_frames=10)
        apply_damped_pos_recoil(pos_frames, node_meta_by_name[bay["drum_node"]]["dyn_idx"], f_hit2, np.array([0.0, -0.008, 0.0]), dur_frames=10)

    # 4. Schedule Drum_Turret 180-deg rotation (+pi/2 woodblock -> -pi/2 open hihat) FIRST, then PERCUSSION hits
    tur_di = node_meta_by_name["Drum_Turret"]["dyn_idx"]
    for f in range(fcnt):
        t = f / FPS
        if t < 14.2:
            ang = 0.5 * math.pi
        elif t < 15.0:
            u = ease_smooth((t - 14.2) / 0.8)
            ang = 0.5 * math.pi * (1.0 - 2.0 * u)
        else:
            ang = -0.5 * math.pi
        quat_frames[f, tur_di] = axis_angle_quat_xyzw(np.array([0.0, 1.0, 0.0]), ang)

    perc_targets = rig["percussion"]["targets"]
    bd_kick = perc_targets["Arm_BD-Heads:b000"]
    snare_tgt = perc_targets["Arm_Tom-Heads02:b001"]
    tom_map = {
        41: perc_targets["Arm_Tom-Heads02:b000"],
        37: perc_targets["Arm_BD-Heads:b001"],
        45: perc_targets["Arm_BD-Heads:b002"],
        47: perc_targets["Arm_BD-Heads:b004"],
        48: perc_targets["Arm_BD-Heads:b005"],
    }
    cym1 = perc_targets["Arm_Cym-Crash01:b000"]
    cym2 = perc_targets["Arm_Cym-Crash02:b000"]
    rot_tgt = perc_targets["Arm_DrumCycle-BaseCyl04:b015"]

    kick_evs = [e for e in events if e["instrument"] == "bass_drum"]
    snare_evs = coalesce_events([e for e in events if e["instrument"] == "drums" and e["midi_note"] in (38, 39, 40)], 0.035)
    tom_evs: List[Dict[str, Any]] = []
    for tn in (37, 41, 45, 47, 48):
        tom_evs.extend(coalesce_events([e for e in events if e["instrument"] == "drums" and e["midi_note"] == tn], 0.035))
    tom_evs.sort(key=lambda x: float(x["time"]))
    crash_evs = coalesce_events([e for e in events if e["instrument"] == "cymbal" and e["midi_note"] in (49, 57)], 0.050)
    ride_evs = coalesce_events([e for e in events if e["instrument"] == "cymbal" and e["midi_note"] == 51], 0.420)
    wb_evs = coalesce_events([e for e in events if e["instrument"] == "drums" and e["midi_note"] in (76, 77) and float(e["time"]) < 14.8], 0.035)
    open_hh_evs = coalesce_events([e for e in events if e["instrument"] == "hihat" and e["midi_note"] == 46 and float(e["time"]) >= 14.8], 0.035)

    all_perc_tagged = (
        [("kick", e) for e in kick_evs]
        + [("snare", e) for e in snare_evs]
        + [("tom", e) for e in tom_evs]
        + [("crash", e) for e in crash_evs]
        + [("ride", e) for e in ride_evs]
        + [("woodblock", e) for e in wb_evs]
        + [("open_hihat", e) for e in open_hh_evs]
    )
    all_perc_tagged.sort(key=lambda x: float(x[1]["time"]))
    perc_counts = {
        "kick_bd": len(kick_evs), "snare": len(snare_evs), "toms": len(tom_evs),
        "crash": len(crash_evs), "ride": len(ride_evs), "woodblock": len(wb_evs), "open_hihat": len(open_hh_evs),
    }

    for kind, e in all_perc_tagged:
        f_hit = int(round((float(e["time"]) + AUDIO_SYNC_OFFSET_SEC) * FPS))
        mn = int(e["midi_note"])
        if kind == "kick":
            tgt, pre, post, pool = bd_kick, 11, 14, pool_perc
            apply_damped_pos_recoil(pos_frames, node_meta_by_name[tgt["node_name"]]["dyn_idx"], f_hit, np.array([0.008, 0.0, -0.028]), dur_frames=14)
        elif kind == "snare":
            tgt, pre, post, pool = snare_tgt, 12, 19, pool_perc
            apply_damped_pos_recoil(pos_frames, node_meta_by_name[tgt["node_name"]]["dyn_idx"], f_hit, np.array([0.0, -0.022, 0.0]), dur_frames=12)
        elif kind == "tom":
            tgt, pre, post, pool = tom_map[mn], 13, 18, pool_perc
            apply_damped_pos_recoil(pos_frames, node_meta_by_name[tgt["node_name"]]["dyn_idx"], f_hit, np.array([0.0, -0.018, 0.0]), dur_frames=12)
        elif kind in ("crash", "ride"):
            tgt = cym1 if kind == "crash" else cym2
            pre, post = (14, 17)
            pool = pool_perc
            c_di = node_meta_by_name[tgt["node_name"]]["dyn_idx"]
            axis = np.array([1.0, 0.0, 0.4]) if kind == "crash" else np.array([0.8, 0.0, -0.5])
            apply_damped_local_pivot_tilt(quat_frames, c_di, f_hit, axis, 0.18 if kind == "crash" else 0.09, dur_frames=36 if kind == "crash" else 32, freq_hz=5.5)
        else:
            tgt, pre, post, pool = rot_tgt, 13, 14, pool_perc_rot
            apply_damped_pos_recoil(pos_frames, tur_di, f_hit, np.array([0.0, -0.008, 0.0]), dur_frames=9)

        f0, f1 = f_hit - pre, f_hit + post
        bni = pool.alloc(max(0, f0) - 1, min(fcnt - 1, f1) + 1)
        b_scale = [1.28, 1.28, 1.28] if kind == "kick" else [1.0, 1.0, 1.0]
        scale_frames[max(0, f0) : min(fcnt, f1 + 1), node_meta[bni]["dyn_idx"]] = b_scale
        write_ball_arc(pos_frames, quat_frames, vis_bits, node_meta, bni,
                       [(f0, np.array(tgt["spawn_pos"])), (f_hit, np.array(tgt["strike_pos"])), (f1, np.array(tgt["exit_pos"]))],
                       g_std, fcnt, arrival_errors)

    # 5. Schedule TUBULAR BELLS hits (pure top-hook pendulum sway around local (0,0,0)!)
    tbell_evs = [e for e in events if e["instrument"] == "tubular_bells"]
    tbells = rig["tubular_bells"]["bells"]
    tbb_notes = [e["midi_note"] for e in tbell_evs]
    tbb_min, tbb_max = (min(tbb_notes), max(tbb_notes)) if tbb_notes else (64, 76)
    for e in tbell_evs:
        f_hit = int(round((float(e["time"]) + AUDIO_SYNC_OFFSET_SEC) * FPS))
        frac = (e["midi_note"] - tbb_min) / max(1, tbb_max - tbb_min)
        bell = tbells[min(len(tbells) - 1, max(0, int(round(frac * (len(tbells) - 1)))))]
        f0, f1 = f_hit - 15, f_hit + 15
        bni = pool_tbells.alloc(max(0, f0) - 1, min(fcnt - 1, f1) + 1)
        write_ball_arc(pos_frames, quat_frames, vis_bits, node_meta, bni,
                       [(f0, np.array(bell["nozzle_pos"])), (f_hit, np.array(bell["strike_pos"])), (f1, np.array(bell["exit_pos"]))],
                       g_std, fcnt, arrival_errors)
        b_di = node_meta_by_name[bell["node_name"]]["dyn_idx"]
        axis = np.cross(np.array([0.0, 1.0, 0.0]), np.array(bell["strike_pos"]) - np.array(bell["nozzle_pos"]))
        apply_damped_local_pivot_tilt(quat_frames, b_di, f_hit, axis, 0.045, dur_frames=42, freq_hz=2.2)

    # 6. Build lighting, spotlight head animations, Marimba glow & Cyber-Rabbit mural pulse
    out_lights_json, light_tracks, glow_mat_kfs, mural_kfs = build_studio_lighting(
        events, rig, pos_frames, quat_frames, node_meta_by_name, fcnt
    )
    (args.out_assets / "lights.json").write_text(json.dumps(out_lights_json, indent=2))

    # Update materials.json (preserve MIT clean textures, add glowing keyframes)
    for m in mats_base["materials"]:
        mm = re.match(r"Marimba-(\d+)-G_glow", m["name"])
        if mm:
            m["emission_keyframes"] = glow_mat_kfs.get(int(mm.group(1)), [[0.0, 0.0]])
            m["emission_strength"] = 0.0
        elif m["name"].startswith("mat_mural_rabbit_"):
            m["emission_keyframes"] = mural_kfs
    (args.out_assets / "materials.json").write_text(json.dumps(mats_base, indent=2))

    # 7. Write cameras.bin
    cut_frames, _ = build_cameras_bin(rig, args.out_assets / "cameras.bin", fcnt)

    # 8. Quantize & write anim.bin
    assert not np.isnan(pos_frames).any() and not np.isnan(quat_frames).any() and not np.isnan(scale_frames).any()
    quat_frames = quat_normalize(quat_frames)
    pos_min = pos_frames.min(axis=0)
    pos_max = pos_frames.max(axis=0)
    pos_scale = np.maximum(pos_max - pos_min, 1e-4)
    sc_min = scale_frames.min(axis=0)
    sc_max = scale_frames.max(axis=0)
    sc_scale = np.maximum(sc_max - sc_min, 1e-4)

    q_pos = np.clip(np.round(((pos_frames - pos_min[None, :, :]) / pos_scale[None, :, :]) * 65534.0 - 32767.0), -32767, 32767).astype(np.int16)
    q_quat = np.clip(np.round(quat_frames * 32767.0), -32767, 32767).astype(np.int16)
    q_sc = np.clip(np.round(((scale_frames - sc_min[None, :, :]) / sc_scale[None, :, :]) * 65534.0 - 32767.0), -32767, 32767).astype(np.int16)
    trs_packed = np.concatenate([q_pos, q_quat, q_sc], axis=2).astype("<i2")

    quant_table = np.zeros((dcnt, 16), dtype="<f4")
    quant_table[:, 0:3] = pos_min.astype(np.float32)
    quant_table[:, 4:7] = pos_scale.astype(np.float32)
    quant_table[:, 8:11] = sc_min.astype(np.float32)
    quant_table[:, 12:15] = sc_scale.astype(np.float32)

    vbpt = (fcnt + 7) // 8
    vis_packed = np.packbits(vis_bits.astype(np.uint8), axis=1, bitorder="little")
    if vis_packed.shape[1] < vbpt:
        vis_packed = np.pad(vis_packed, ((0, 0), (0, vbpt - vis_packed.shape[1])))
    vis_packed = vis_packed[:, :vbpt].copy(order="C")

    lcnt = int(light_tracks.shape[1])
    off_nodes = 128
    off_quant = off_nodes + len(nodes_blob)
    off_trs = off_quant + quant_table.nbytes
    off_vis = off_trs + trs_packed.nbytes
    off_lights = off_vis + vis_packed.nbytes
    anim_hdr = struct.pack(
        "<IIffIIIIIIIII5Q36x",
        0x4E414450, 1, FPS, FPS, 0, fcnt, fcnt, ncnt, dcnt, vcnt, vbpt, lcnt, 0,
        off_nodes, off_quant, off_trs, off_vis, off_lights,
    )
    with open(args.out_assets / "anim.bin", "wb") as f:
        f.write(anim_hdr)
        f.write(nodes_blob)
        f.write(quant_table.tobytes())
        f.write(trs_packed.tobytes())
        f.write(vis_packed.tobytes())
        f.write(light_tracks.astype("<f4").tobytes())

    # 9. Write events.json
    inst_id_map = {
        "marimba": 0, "triple_bass": 1, "vibes": 2, "cyber_arp": 2,
        "drums": 3, "bass_drum": 4, "hihat": 5, "cymbal": 6, "tubular_bells": 7, "synth_pad": 8,
    }
    pd_events = []
    for e in events:
        if e["instrument"] == "synth_pad":
            continue
        t = float(e["time"]) + AUDIO_SYNC_OFFSET_SEC
        pd_events.append({
            "frame": int(round(t * FPS)),
            "time": round(t, 4),
            "instrument_id": inst_id_map.get(e["instrument"], 0),
            "instrument": e["instrument"],
            "intensity": round(float(e["velocity"]) / 127.0, 4),
        })
    (args.out_assets / "events.json").write_text(json.dumps({
        "fps": FPS,
        "frame_count": fcnt,
        "instruments": ["marimba", "triple_bass", "vibes", "drums", "bass_drum", "hihat", "cymbal", "tubular_bells"],
        "events": pd_events,
    }, indent=2))

    # 10. Copy MIT look LUTs & music.wav
    for fn in ("look.json", "look_agx_srgb.cube", "look_filmic_to_0-70_1-03.spi1d", "look_filmic_to_0-85_1-011.spi1d"):
        src = args.look_src / fn
        if src.exists():
            shutil.copy2(src, args.out_assets / fn)
    if args.wav.exists():
        shutil.copy2(args.wav, args.out_assets / "music.wav")

    # 11. Build clean-room manifest.json (ZERO copyrighted filenames or provenance refs!)
    file_entries = {}
    for p in sorted(args.out_assets.iterdir()):
        if p.is_file() and p.name not in ("manifest.json", "materials_base.json"):
            h = hashlib.md5()
            with open(p, "rb") as fp:
                for chunk in iter(lambda: fp.read(1024 * 1024), b""):
                    h.update(chunk)
            file_entries[p.name] = {"bytes": p.stat().st_size, "md5": h.hexdigest()}

    manifest = {
        "schema": "chronos_original_bundle_v1",
        "title": "Chronos Kinetic Studio",
        "source_blend": "chronos_studio.blend (100% clean-room original procedural + Nano Banana textures)",
        "audio_track": "S3_02_Chronos_Engine.wav (original synthesized MIDI performance)",
        "fps": FPS,
        "anim_sample_fps": FPS,
        "anim_sample_count": fcnt,
        "scene_frame_start": 0,
        "scene_frame_end": fcnt - 1,
        "frame_count": fcnt,
        "duration_sec": round(dur_sec, 4),
        "world": out_lights_json["world"],
        "primary_cuts_8": cut_frames[:8],
        "stats": {
            **rig["stats"],
            "lights": len(out_lights_json["lights"]),
            "camera_cuts": len(cut_frames),
            "events": len(pd_events),
        },
        "files": file_entries,
    }
    (args.out_assets / "manifest.json").write_text(json.dumps(manifest, indent=2))

    max_err = max(arrival_errors) if arrival_errors else 0.0
    mean_err = float(np.mean(arrival_errors)) if arrival_errors else 0.0
    print(
        f"[ChronoOrig] Built {args.out_assets} ({fcnt} frames, {dur_sec:.2f}s @ {FPS}fps, {len(pd_events)} events)\n"
        f"[ChronoOrig] Arrival errors: count={len(arrival_errors)}, mean={mean_err:.6f}m, max={max_err:.6f}m\n"
        f"[ChronoOrig] Counts: Marimba={len(marimba_evs)}, Vibes={len(mr_events)}, TripleBass={len(tb_evs)}, TBells={len(tbell_evs)}, Perc={perc_counts}\n"
        f"[ChronoOrig] Pool overlaps: Marimba={pool_marimba.recycled_overlaps}/{len(pool_marimba.nodes)}, "
        f"PathVibe={pool_pathvibe.recycled_overlaps}/{len(pool_pathvibe.nodes)}, MonoRail={cart_overlaps}/60, "
        f"Triple={pool_triple.recycled_overlaps}/{len(pool_triple.nodes)}, Perc={pool_perc.recycled_overlaps}/{len(pool_perc.nodes)}, "
        f"PercRot={pool_perc_rot.recycled_overlaps}/{len(pool_perc_rot.nodes)}, TBells={pool_tbells.recycled_overlaps}/{len(pool_tbells.nodes)}"
    )
    verify_bundle(args.out_assets, rig, fcnt, lcnt)


def verify_bundle(out_dir: Path, rig: Dict[str, Any], fcnt: int, lcnt: int) -> None:
    lj = json.loads((out_dir / "lights.json").read_text())
    rmin = np.array(rig["room_bounds"]["min"])
    rmax = np.array(rig["room_bounds"]["max"])
    lights = lj["lights"]
    for l in lights:
        p = np.array(l["position"])
        assert np.all(p >= rmin - 0.01) and np.all(p <= rmax + 0.01), f"Out-of-room light {l['name']} {p}"
    assert len(lights) <= 64

    cdata = (out_dir / "cameras.bin").read_bytes()
    hdr = struct.unpack_from("<7I2Q3f8x", cdata, 0)
    cpos = np.frombuffer(cdata, dtype=np.float32, count=hdr[3] * 12, offset=hdr[8]).reshape(hdr[3], 12)[:, 0:3]
    assert np.all(cpos >= rmin + 0.16) and np.all(cpos <= rmax - 0.16), "Camera outside room margin"

    adata = (out_dir / "anim.bin").read_bytes()
    ahdr = struct.unpack_from("<IIffIIIIIIIII5Q36x", adata, 0)
    assert ahdr[0] == 0x4E414450 and ahdr[5] == fcnt and ahdr[11] == lcnt
    assert ahdr[17] + ahdr[6] * ahdr[11] * 16 == len(adata), "anim.bin size mismatch"
    print(f"[Verify] PASS | lights={len(lights)}/64, cam_frames={hdr[3]} cuts={hdr[4]} (all inside room), anim.bin={len(adata)/(1024*1024):.1f} MiB")


if __name__ == "__main__":
    main()
