#!/usr/bin/env python3
"""Clean-room PBR texture, 4-wall cyber-rabbit mural, and procedural studio HDRI builder.

Self-contained clean-room PBR texture builder:
- Reads 11 pure AI/clean source JPGs from assets/hd_sources_original/
- Generates 11 base PNGs (512x512 or 1024x512) -> work/chronos_original/base_textures/
- Packs 29 HD PBR mip-ready entries (base slots 0..10 + extra normal/rough slots 14..31,
  fitting strictly inside kShaderSlotCount = 32) -> assets/chronos_original/hd_textures.bin
- Generates 3 procedural studio HDRIs -> assets/chronos_original/env_maps.bin
"""
from __future__ import annotations

import argparse
import os
import struct
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

SCRIPT_DIR = Path(__file__).resolve().parent
DEMO_ROOT = SCRIPT_DIR.parent
REPO_ROOT = DEMO_ROOT

DEFAULT_SRC_DIR = DEMO_ROOT / "assets" / "hd_sources_original"
DEFAULT_OUT_DIR = DEMO_ROOT / "assets" / "chronos_original"
DEFAULT_BASE_DIR = REPO_ROOT / "work" / "chronos_original" / "base_textures"

PDHD_MAGIC = 0x44484450  # 'PDHD'
PDHD_VERSION = 1
KIND_ALBEDO = 0
KIND_NORMAL = 1
KIND_ROUGH = 2


def seamless_blend(arr: np.ndarray, frac_x: float, frac_y: float) -> np.ndarray:
    """Symmetric C0/C1 boundary cross-fade for seamless tiling textures."""
    h, w, _ = arr.shape
    out = arr.astype(np.float32).copy()
    if frac_x > 0.0:
        bx = min(w // 4, max(8, int(w * frac_x)))
        orig = out.copy()
        t = (np.arange(bx, dtype=np.float32) + 0.5) / float(bx)
        w_in = (0.5 + 0.5 * np.sin(0.5 * np.pi * t))[None, :, None]
        out[:, :bx, :] = orig[:, :bx, :] * w_in + orig[:, w - 1 : w - bx - 1 : -1, :] * (1.0 - w_in)
        out[:, w - bx :, :] = (
            orig[:, w - bx :, :] * w_in[:, ::-1, :]
            + orig[:, bx - 1 :: -1, :] * (1.0 - w_in[:, ::-1, :])
        )
    if frac_y > 0.0:
        by = min(h // 4, max(8, int(h * frac_y)))
        orig = out.copy()
        t = (np.arange(by, dtype=np.float32) + 0.5) / float(by)
        w_in = (0.5 + 0.5 * np.sin(0.5 * np.pi * t))[:, None, None]
        out[:by, :, :] = orig[:by, :, :] * w_in + orig[h - 1 : h - by - 1 : -1, :, :] * (1.0 - w_in)
        out[h - by :, :, :] = (
            orig[h - by :, :, :] * w_in[::-1, :, :]
            + orig[by - 1 :: -1, :, :] * (1.0 - w_in[::-1, :, :])
        )
    return np.clip(out, 0.0, 255.0)


def box_blur(img: np.ndarray, radius: int, wrap: bool) -> np.ndarray:
    if radius <= 0:
        return img
    acc = np.zeros_like(img, dtype=np.float32)
    cnt = 0
    for dy in range(-radius, radius + 1):
        for dx in range(-radius, radius + 1):
            if wrap:
                shifted = np.roll(np.roll(img, dy, axis=0), dx, axis=1)
            else:
                shifted = np.pad(img, ((max(0, -dy), max(0, dy)), (max(0, -dx), max(0, dx))), mode="edge")
                y0 = max(0, dy)
                x0 = max(0, dx)
                shifted = shifted[y0 : y0 + img.shape[0], x0 : x0 + img.shape[1]]
            acc += shifted
            cnt += 1
    return acc / float(cnt)


def height_to_normal(height: np.ndarray, strength: float, wrap: bool) -> np.ndarray:
    """Multi-scale tangent-space OpenGL normal map RGBA8."""
    def grad(h_arr: np.ndarray):
        if wrap:
            xm = np.roll(h_arr, 1, axis=1)
            xp = np.roll(h_arr, -1, axis=1)
            ym = np.roll(h_arr, 1, axis=0)
            yp = np.roll(h_arr, -1, axis=0)
        else:
            p = np.pad(h_arr, 1, mode="edge")
            xm, xp = p[1:-1, :-2], p[1:-1, 2:]
            ym, yp = p[:-2, 1:-1], p[2:, 1:-1]
        return (xp - xm) * 0.5, (yp - ym) * 0.5

    gx1, gy1 = grad(height)
    h2 = box_blur(height, 2, wrap)
    gx2, gy2 = grad(h2)
    gx = (gx1 * 0.65 + gx2 * 0.35) * strength
    gy = (gy1 * 0.65 + gy2 * 0.35) * strength
    nz = np.ones_like(gx)
    inv_len = 1.0 / np.sqrt(gx * gx + gy * gy + nz * nz + 1e-8)
    rgba = np.empty((*height.shape, 4), dtype=np.uint8)
    rgba[..., 0] = np.clip((-gx * inv_len * 0.5 + 0.5) * 255.0 + 0.5, 0, 255).astype(np.uint8)
    rgba[..., 1] = np.clip((-gy * inv_len * 0.5 + 0.5) * 255.0 + 0.5, 0, 255).astype(np.uint8)
    rgba[..., 2] = np.clip((nz * inv_len * 0.5 + 0.5) * 255.0 + 0.5, 0, 255).astype(np.uint8)
    rgba[..., 3] = 255
    return rgba


def build_roughness_map(
    luma: np.ndarray, min_mul: float, max_mul: float, invert: bool, size: tuple[int, int]
) -> np.ndarray:
    """Create micro-roughness multiplier map centered cleanly below 1.0."""
    rw, rh = size
    im = Image.fromarray(np.clip(luma * 255.0, 0, 255).astype(np.uint8)).resize(
        (rw, rh), Image.Resampling.LANCZOS
    )
    v = np.asarray(im, dtype=np.float32) / 255.0
    med = float(np.median(v))
    std = max(0.04, float(np.std(v)))
    norm = np.clip(0.5 + (v - med) / (3.0 * std), 0.0, 1.0)
    if invert:
        norm = 1.0 - norm
    mul = min_mul + norm * (max_mul - min_mul)
    g8 = np.clip(mul * 255.0 + 0.5, 1, 255).astype(np.uint8)
    rgba = np.empty((rh, rw, 4), dtype=np.uint8)
    rgba[..., 0] = g8
    rgba[..., 1] = g8
    rgba[..., 2] = g8
    rgba[..., 3] = 255
    return rgba


def apply_procedural_drumhead_finish(arr: np.ndarray) -> np.ndarray:
    """Add radial rim vignette & subtle center stick-wear patina procedurally (zero external refs)."""
    h, w, _ = arr.shape
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    u = (xx + 0.5) / float(w) - 0.5
    v = (yy + 0.5) / float(h) - 0.5
    r = np.sqrt(u * u + v * v) * 2.0  # 0 center, 1 rim
    # Coated mylar cream lift in middle + crisp subtle shadow ring near hoop + gentle stick wear core
    rim_shade = 1.0 - 0.14 * np.clip((r - 0.72) / 0.28, 0.0, 1.0) ** 1.6
    wear = 1.0 - 0.08 * np.exp(-((r / 0.18) ** 2))
    warm = np.array([1.03, 1.01, 0.96], dtype=np.float32)
    out = arr * warm[None, None, :] * (rim_shade * wear)[..., None]
    return np.clip(out, 0.0, 255.0)


def apply_procedural_cymbal_lathe(arr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Synthesize concentric lathing grooves + hammered micro-dimples purely mathematically."""
    h, w, _ = arr.shape
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    u = (xx + 0.5) / float(w) - 0.5
    v = (yy + 0.5) / float(h) - 0.5
    r = np.sqrt(u * u + v * v) * 2.0
    ang = np.arctan2(v, u)

    lathe = 0.5 * np.sin(r * 250.0) + 0.3 * np.sin(r * 610.0 + 0.4) + 0.2 * np.cos(ang * 4.0) * 0.2
    # Deterministic hammered dimples
    dimple = np.sin(r * 48.0 + np.cos(ang * 13.0) * 2.5) * np.cos(ang * 19.0 + r * 32.0)
    grooves = 0.65 * lathe + 0.35 * dimple

    albedo = np.clip(arr * (1.0 + 0.035 * grooves[..., None]), 0.0, 255.0)
    luma = (0.2126 * albedo[..., 0] + 0.7152 * albedo[..., 1] + 0.0722 * albedo[..., 2]) / 255.0
    height = np.clip(0.5 * luma + 0.5 * (0.5 + 0.45 * grooves), 0.0, 1.0)
    return albedo, height


def enhance_mural_contrast(arr: np.ndarray) -> np.ndarray:
    """Keep charcoal wall concrete matte dark while boosting neon rabbit pigment clarity."""
    f = arr.astype(np.float32) / 255.0
    luma = 0.2126 * f[..., 0] + 0.7152 * f[..., 1] + 0.0722 * f[..., 2]
    sat = f.max(axis=2) - f.min(axis=2)
    # Dark neutral concrete pixels: gently crush toward clean charcoal 0.07..0.12
    # Vibrant neon strokes: preserve full luminance so linear sRGB emissive multiplier pops!
    bg_mask = np.clip((0.26 - sat) / 0.18, 0.0, 1.0) * np.clip((0.36 - luma) / 0.22, 0.0, 1.0)
    darkened = f * (1.0 - 0.45 * bg_mask[..., None])
    # Boost vibrant stroke legibility slightly without clipping
    neon_mask = np.clip((sat - 0.14) / 0.25, 0.0, 1.0)
    mean_c = darkened.mean(axis=2, keepdims=True)
    vivid = mean_c + (darkened - mean_c) * (1.0 + 0.22 * neon_mask[..., None])
    return np.clip(vivid * 255.0, 0.0, 255.0)


def build_procedural_env_maps_bin(out_path: Path) -> None:
    """Synthesize 3 pure procedural 512x256 studio HDRIs (RGBA8 sRGB, PENV magic)."""
    w, h = 512, 256
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    phi = (xx + 0.5) / float(w) * 2.0 * np.pi - np.pi  # -pi..pi
    theta = (yy + 0.5) / float(h) * np.pi              # 0 (zenith) .. pi (nadir)
    dx = np.sin(theta) * np.cos(phi)
    dy = np.cos(theta)
    dz = np.sin(theta) * np.sin(phi)

    def make_studio_softboxes() -> bytes:
        # Slot 11: Warm hardwood floor bounce + subtle soft amber/neutral overhead panels
        rgb = np.zeros((h, w, 3), dtype=np.float32)
        sky = np.clip(dy * 0.5 + 0.5, 0.0, 1.0)
        rgb += sky[..., None] * np.array([0.07, 0.08, 0.11]) + (1.0 - sky[..., None]) * np.array([0.11, 0.07, 0.04])
        # Overhead warm softbox + side rim softboxes
        sb1 = np.exp(-((dy - 0.90) ** 2) / 0.015) * np.clip(1.0 - (dx ** 2) * 1.4, 0.0, 1.0)
        sb2 = np.exp(-((dx + 0.85) ** 2 + (dy - 0.35) ** 2) / 0.06)
        sb3 = np.exp(-((dx - 0.85) ** 2 + (dy - 0.35) ** 2) / 0.06)
        rgb += sb1[..., None] * np.array([0.85, 0.80, 0.72])
        rgb += sb2[..., None] * np.array([0.55, 0.68, 0.82])
        rgb += sb3[..., None] * np.array([0.78, 0.58, 0.42])
        srgb = np.clip(np.power(np.clip(rgb, 0.0, 1.0), 1.0 / 2.2) * 255.0 + 0.5, 0, 255).astype(np.uint8)
        rgba = np.dstack([srgb, np.full((h, w), 255, dtype=np.uint8)])
        return rgba.tobytes()

    def make_chrome_strips() -> bytes:
        # Slot 12: High-contrast crisp studio LED strip ceiling for chrome gleam
        rgb = np.full((h, w, 3), np.array([0.03, 0.035, 0.045]), dtype=np.float32)
        floor_b = np.clip(-dy, 0.0, 1.0)
        rgb += floor_b[..., None] * np.array([0.09, 0.06, 0.04])
        for sx in (-0.55, 0.0, 0.55):
            strip = np.exp(-((dx - sx) ** 2) / 0.008) * np.clip((dy - 0.35) * 2.5, 0.0, 1.0)
            rgb += strip[..., None] * np.array([0.92, 0.96, 1.00])
        horizon_ring = np.exp(-((dy - 0.10) ** 2) / 0.004) * 0.28
        rgb += horizon_ring[..., None] * np.array([0.40, 0.72, 0.90])
        srgb = np.clip(np.power(np.clip(rgb, 0.0, 1.0), 1.0 / 2.2) * 255.0 + 0.5, 0, 255).astype(np.uint8)
        rgba = np.dstack([srgb, np.full((h, w), 255, dtype=np.uint8)])
        return rgba.tobytes()

    def make_neon_cyber_studio() -> bytes:
        # Slot 13: Cyber-neon studio tubes (cyan left, violet center, amber-gold right)
        rgb = np.full((h, w, 3), np.array([0.02, 0.025, 0.045]), dtype=np.float32)
        c_tube = np.exp(-((dx + 0.75) ** 2 + (dy - 0.50) ** 2) / 0.04)
        v_tube = np.exp(-((dz + 0.70) ** 2 + (dy - 0.65) ** 2) / 0.05)
        a_tube = np.exp(-((dx - 0.75) ** 2 + (dy - 0.45) ** 2) / 0.04)
        top_grid = (0.5 + 0.5 * np.cos(phi * 6.0)) ** 6 * np.clip(dy - 0.55, 0.0, 1.0) * 1.4
        rgb += c_tube[..., None] * np.array([0.12, 0.85, 0.98])
        rgb += v_tube[..., None] * np.array([0.75, 0.25, 0.95])
        rgb += a_tube[..., None] * np.array([0.98, 0.55, 0.16])
        rgb += top_grid[..., None] * np.array([0.55, 0.78, 0.95])
        srgb = np.clip(np.power(np.clip(rgb, 0.0, 1.0), 1.0 / 2.2) * 255.0 + 0.5, 0, 255).astype(np.uint8)
        rgba = np.dstack([srgb, np.full((h, w), 255, dtype=np.uint8)])
        return rgba.tobytes()

    planes = [make_studio_softboxes(), make_chrome_strips(), make_neon_cyber_studio()]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "wb") as f:
        f.write(struct.pack("<4I", 0x564E4550, len(planes), w, h))
        for p in planes:
            f.write(p)
    print(f"[env_maps] wrote {out_path} ({out_path.stat().st_size} bytes, 3x {w}x{h} procedural studio HDRIs)")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--src-dir", type=Path, default=DEFAULT_SRC_DIR)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--base-dir", type=Path, default=DEFAULT_BASE_DIR)
    ap.add_argument("--preview-out", type=Path, default=None)
    args = ap.parse_args(argv)

    # 11 clean base slots (0..10), env slots 11..13, extra HD normal+rough slots 14..31 (<= 32 total!)
    # (slot, name, filename, hd_wh, base_wh, rough_wh, wrap, bx, by, n_strength, rough_range, rough_inv, mode, want_hd_pbr)
    specs = [
        (0,  "orig_floor_oak",        "orig_floor_oak.jpg",        (2048, 2048), (512, 512),  (1024, 1024), True,  0.04, 0.10, 4.0, (0.80, 1.00), True,  "wood",     True),
        (1,  "orig_wall_acoustic",    "orig_wall_acoustic.jpg",    (2048, 2048), (512, 512),  (1024, 1024), True,  0.04, 0.04, 3.6, (0.76, 1.00), False, "wall",     True),
        (2,  "orig_pipes_brass",      "orig_pipes_brass.jpg",      (1024, 1024), (512, 512),  (1024, 1024), True,  0.08, 0.08, 2.2, (0.74, 1.00), False, "metal",    True),
        (3,  "orig_housing_gunmetal", "orig_housing_gunmetal.jpg", (1024, 1024), (512, 512),  (1024, 1024), True,  0.08, 0.08, 2.0, (0.78, 1.00), False, "metal",    True),
        (4,  "orig_drumhead_skin",    "orig_drumhead_skin.jpg",    (1024, 1024), (512, 512),  (1024, 1024), False, 0.00, 0.00, 2.0, (0.82, 1.00), False, "drumhead", True),
        (5,  "orig_cymbal_bronze",    "orig_cymbal_bronze.jpg",    (1024, 1024), (512, 512),  (1024, 1024), False, 0.00, 0.00, 3.0, (0.72, 1.00), False, "cymbal",   True),
        (6,  "orig_marimba_rosewood", "orig_marimba_rosewood.jpg", (1024, 1024), (512, 512),  (1024, 1024), True,  0.06, 0.08, 2.6, (0.78, 1.00), True,  "wood",     True),
        (7,  "orig_steel_truss",      "orig_steel_truss.jpg",      (1024, 1024), (512, 512),  (1024, 1024), True,  0.08, 0.08, 2.8, (0.74, 1.00), False, "metal",    True),
        (8,  "orig_mural_north",      "orig_mural_rabbit_north.jpg", (2048, 1024), (1024, 512), (1024, 512), False, 0.00, 0.00, 1.6, (0.70, 1.00), True,  "mural",    True),
        (9,  "orig_mural_west",       "orig_mural_rabbit_west.jpg",  (2048, 1024), (1024, 512), (1024, 512), False, 0.00, 0.00, 1.6, (0.70, 1.00), True,  "mural",    False),
        (10, "orig_mural_east",       "orig_mural_rabbit_east.jpg",  (2048, 1024), (1024, 512), (1024, 512), False, 0.00, 0.00, 1.6, (0.70, 1.00), True,  "mural",    False),
    ]

    args.base_dir.mkdir(parents=True, exist_ok=True)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    entries = []
    previews = []

    for slot, name, fn, (hw, hh), (bw, bh), (rw, rh), wrap, bx, by, nstr, rrng, rinv, mode, want_pbr in specs:
        src_path = args.src_dir / fn
        if not src_path.exists():
            print(f"ERROR: missing clean source texture {src_path}", file=sys.stderr)
            return 1
        im = Image.open(src_path).convert("RGB").resize((hw, hh), Image.Resampling.LANCZOS)
        arr = np.asarray(im, dtype=np.float32)

        if wrap:
            arr = seamless_blend(arr, bx, by)
        if mode == "drumhead":
            arr = apply_procedural_drumhead_finish(arr)
        elif mode == "cymbal":
            arr, height = apply_procedural_cymbal_lathe(arr)
        elif mode == "mural":
            arr = enhance_mural_contrast(arr)

        albedo_rgba = np.empty((hh, hw, 4), dtype=np.uint8)
        albedo_rgba[..., :3] = np.clip(arr + 0.5, 0, 255).astype(np.uint8)
        albedo_rgba[..., 3] = 255

        # Write downsampled base texture PNG for meshes.bin embedding
        base_im = Image.fromarray(albedo_rgba, mode="RGBA").resize((bw, bh), Image.Resampling.LANCZOS)
        base_png = args.base_dir / f"slot{slot:02d}_{name}.png"
        base_im.save(base_png)

        entries.append((slot, KIND_ALBEDO, hw, hh, 1, albedo_rgba.tobytes()))

        if want_pbr:
            if mode != "cymbal":
                luma = (0.2126 * arr[..., 0] + 0.7152 * arr[..., 1] + 0.0722 * arr[..., 2]) / 255.0
                height = luma
            else:
                luma = height
            normal_rgba = height_to_normal(height, nstr, wrap)
            rough_rgba = build_roughness_map(luma, rrng[0], rrng[1], rinv, (rw, rh))
            entries.append((slot, KIND_NORMAL, hw, hh, 0, normal_rgba.tobytes()))
            entries.append((slot, KIND_ROUGH, rw, rh, 0, rough_rgba.tobytes()))
            previews.append((name, albedo_rgba, normal_rgba, rough_rgba))
            print(f"  [orig_tex] slot={slot:2d} {name:22s} hd={hw}x{hh}+N+R base={bw}x{bh}")
        else:
            print(f"  [orig_tex] slot={slot:2d} {name:22s} hd={hw}x{hh} base={bw}x{bh} (albedo-only within 32-slot cap)")

    out_bin = args.out_dir / "hd_textures.bin"
    hdr_size = 32
    ent_size = 48
    cur_off = hdr_size + len(entries) * ent_size
    packed_meta = []
    for slot, kind, w, h, srgb, payload in entries:
        nb = len(payload)
        packed_meta.append((slot, kind, w, h, srgb, 0, cur_off, nb, 0))
        cur_off += nb

    with open(out_bin, "wb") as f:
        f.write(struct.pack("<8I", PDHD_MAGIC, PDHD_VERSION, len(entries), 0, 0, 0, 0, 0))
        for meta in packed_meta:
            f.write(struct.pack("<6I3Q", *meta))
        for _, _, _, _, _, payload in entries:
            f.write(payload)
    print(f"[orig_tex] wrote {out_bin} ({out_bin.stat().st_size / (1024*1024):.2f} MiB, {len(entries)} entries)")

    build_procedural_env_maps_bin(args.out_dir / "env_maps.bin")

    if args.preview_out is not None and previews:
        tile = 256
        sheet = Image.new("RGB", (tile * 3, tile * len(previews)), (18, 18, 22))
        draw = ImageDraw.Draw(sheet)
        for r, (name, alb, nrm, rgh) in enumerate(previews):
            y = r * tile
            for c, (img_arr, lbl) in enumerate([(alb, f"{name} Albedo"), (nrm, f"{name} Normal"), (rgh, f"{name} Rough")]):
                im = Image.fromarray(img_arr[..., :3]).resize((tile - 8, tile - 28), Image.Resampling.BICUBIC)
                x = c * tile + 4
                sheet.paste(im, (x, y + 22))
                draw.text((x, y + 4), lbl, fill=(235, 240, 245))
        args.preview_out.parent.mkdir(parents=True, exist_ok=True)
        sheet.save(args.preview_out)
        print(f"[orig_tex] wrote preview sheet {args.preview_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
