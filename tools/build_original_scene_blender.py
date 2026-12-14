#!/usr/bin/env python3
"""Stage 4: Build 100% Clean-Room Original 3D "Chronos Kinetic Studio" in Blender 4.3+
and export chronos_studio.blend, meshes.bin, materials_base.json, and chronos_rig.json.

Zero copyrighted references or external blend dependencies.
Run via:
  blender --background --python tools/build_original_scene_blender.py -- ...
"""
from __future__ import annotations

import argparse
import json
import math
import os
import struct
import sys
from collections import defaultdict
from pathlib import Path

import bmesh
import bpy
from mathutils import Euler, Matrix, Quaternion, Vector


# --------------------------------------------------------------------------- Coordinate & Math Helpers
# Blender Z-up -> Engine Y-up: (bx, by, bz) -> (bx, bz, -by)
# Engine Y-up -> Blender Z-up: (ex, ey, ez) -> (ex, -ez, ey)
def eng_to_bl(p) -> Vector:
    return Vector((float(p[0]), -float(p[2]), float(p[1])))


def eng_dir_to_bl(d) -> Vector:
    return Vector((float(d[0]), -float(d[2]), float(d[1]))).normalized()


C_MAT3 = Matrix(((1.0, 0.0, 0.0), (0.0, 0.0, 1.0), (0.0, -1.0, 0.0)))
C_MAT4 = C_MAT3.to_4x4()


def bl_mat_to_eng_trs(mat_bl: Matrix):
    """Convert Blender world 4x4 matrix to engine Y-up (pos3, quat_xyzw4, scale3)."""
    m_eng = C_MAT4 @ mat_bl @ C_MAT4.inverted()
    loc, rot_q, scl = m_eng.decompose()
    qn = rot_q.normalized()
    return (
        [float(loc.x), float(loc.y), float(loc.z)],
        [float(qn.x), float(qn.y), float(qn.z), float(qn.w)],
        [float(scl.x), float(scl.y), float(scl.z)],
    )


def look_quat_eng(fwd_eng: Vector, up_hint=Vector((0.0, 1.0, 0.0))) -> Quaternion:
    """Right-handed Y-up quaternion whose local -Z or +Z aims along fwd_eng."""
    z = (-fwd_eng).normalized()
    x = up_hint.cross(z)
    if x.length_squared < 1e-8:
        x = Vector((1.0, 0.0, 0.0)).cross(z)
    x.normalize()
    y = z.cross(x).normalized()
    m3 = Matrix(((x.x, y.x, z.x), (x.y, y.y, z.y), (x.z, y.z, z.z)))
    return m3.to_quaternion().normalized()


def euler_zyx_to_bl_rot(yaw_eng_y: float, pitch_eng_x: float = 0.0) -> Matrix:
    """Engine yaw around +Y and pitch around +X expressed as Blender 4x4 rotation."""
    q_y = Quaternion(Vector((0.0, 1.0, 0.0)), yaw_eng_y)
    q_x = Quaternion(Vector((1.0, 0.0, 0.0)), pitch_eng_x)
    m_eng = (q_y @ q_x).to_matrix().to_4x4()
    return C_MAT4.inverted() @ m_eng @ C_MAT4


# --------------------------------------------------------------------------- PNG Reader & Mip Chain
def load_topdown_png_rgba8(png_path: Path):
    """Load PNG via Blender bpy.data.images or pure stdlib zlib/struct PNG decoder?
    Uses PIL installed inside system python, OR pure Blender image flipped top-down!"""
    # Decode PNG using pure Python zlib (zero external site-packages required inside Blender!)
    import zlib

    raw = png_path.read_bytes()
    assert raw[:8] == b"\x89PNG\r\n\x1a\n", f"Not PNG: {png_path}"
    pos = 8
    w = h = bit_depth = color_type = 0
    idat_parts = []
    while pos < len(raw):
        clen, ctype = struct.unpack(">I4s", raw[pos : pos + 8])
        cdata = raw[pos + 8 : pos + 8 + clen]
        pos += 12 + clen
        if ctype == b"IHDR":
            w, h, bit_depth, color_type, comp, filt, interlace = struct.unpack(">IIBBBBB", cdata)
            assert bit_depth == 8 and interlace == 0, f"Unsupported PNG format in {png_path}"
        elif ctype == b"IDAT":
            idat_parts.append(cdata)
        elif ctype == b"IEND":
            break

    bpp = {2: 3, 6: 4, 0: 1, 4: 2}[color_type]
    decompressed = zlib.decompress(b"".join(idat_parts))
    stride = w * bpp
    recon = bytearray(h * stride)

    def paeth(a: int, b: int, c: int) -> int:
        p = a + b - c
        pa, pb, pc = abs(p - a), abs(p - b), abs(p - c)
        return a if pa <= pb and pa <= pc else (b if pb <= pc else c)

    in_off = 0
    for y in range(h):
        ftype = decompressed[in_off]
        in_off += 1
        row_out = y * stride
        prev_out = (y - 1) * stride
        for x in range(stride):
            raw_b = decompressed[in_off + x]
            a = recon[row_out + x - bpp] if x >= bpp else 0
            b = recon[prev_out + x] if y > 0 else 0
            c = recon[prev_out + x - bpp] if (y > 0 and x >= bpp) else 0
            if ftype == 0:
                val = raw_b
            elif ftype == 1:
                val = (raw_b + a) & 0xFF
            elif ftype == 2:
                val = (raw_b + b) & 0xFF
            elif ftype == 3:
                val = (raw_b + ((a + b) >> 1)) & 0xFF
            elif ftype == 4:
                val = (raw_b + paeth(a, b, c)) & 0xFF
            else:
                raise ValueError(f"Bad PNG filter {ftype}")
            recon[row_out + x] = val
        in_off += stride

    if color_type == 6:
        rgba = bytes(recon)
    elif color_type == 2:
        out = bytearray(w * h * 4)
        for i in range(w * h):
            s = i * 3
            d = i * 4
            out[d] = recon[s]
            out[d + 1] = recon[s + 1]
            out[d + 2] = recon[s + 2]
            out[d + 3] = 255
        rgba = bytes(out)
    else:
        raise ValueError(f"Unsupported PNG color_type {color_type}")
    return w, h, rgba


_SRGB_TO_LIN = [
    ((u / 255.0) / 12.92) if (u / 255.0) <= 0.04045 else (((u / 255.0) + 0.055) / 1.055) ** 2.4
    for u in range(256)
]


def linear_to_srgb_u8(x: float) -> int:
    if x <= 0.0:
        return 0
    if x >= 1.0:
        return 255
    s = x * 12.92 if x <= 0.0031308 else (1.055 * (x ** (1.0 / 2.4)) - 0.055)
    return int(round(max(0.0, min(1.0, s)) * 255.0))


def build_mip_chain_rgba8(base_bytes: bytes, w: int, h: int, is_srgb: bool):
    mips = [(w, h, base_bytes)]
    cw, ch, cur = w, h, base_bytes
    while cw > 1 or ch > 1:
        nw = max(1, cw // 2)
        nh = max(1, ch // 2)
        nxt = bytearray(nw * nh * 4)
        for y in range(nh):
            y0 = min(ch - 1, y * 2)
            y1 = min(ch - 1, y * 2 + 1)
            for x in range(nw):
                x0 = min(cw - 1, x * 2)
                x1 = min(cw - 1, x * 2 + 1)
                acc0 = acc1 = acc2 = acc3 = 0.0
                for cx, cy in ((x0, y0), (x1, y0), (x0, y1), (x1, y1)):
                    idx = (cy * cw + cx) * 4
                    if is_srgb:
                        acc0 += _SRGB_TO_LIN[cur[idx]]
                        acc1 += _SRGB_TO_LIN[cur[idx + 1]]
                        acc2 += _SRGB_TO_LIN[cur[idx + 2]]
                    else:
                        acc0 += cur[idx] / 255.0
                        acc1 += cur[idx + 1] / 255.0
                        acc2 += cur[idx + 2] / 255.0
                    acc3 += cur[idx + 3] / 255.0
                oi = (y * nw + x) * 4
                if is_srgb:
                    nxt[oi] = linear_to_srgb_u8(acc0 * 0.25)
                    nxt[oi + 1] = linear_to_srgb_u8(acc1 * 0.25)
                    nxt[oi + 2] = linear_to_srgb_u8(acc2 * 0.25)
                else:
                    nxt[oi] = int(round(max(0.0, min(1.0, acc0 * 0.25)) * 255.0))
                    nxt[oi + 1] = int(round(max(0.0, min(1.0, acc1 * 0.25)) * 255.0))
                    nxt[oi + 2] = int(round(max(0.0, min(1.0, acc2 * 0.25)) * 255.0))
                nxt[oi + 3] = int(round(max(0.0, min(1.0, acc3 * 0.25)) * 255.0))
        cur_b = bytes(nxt)
        mips.append((nw, nh, cur_b))
        cw, ch, cur = nw, nh, cur_b
    return mips


# --------------------------------------------------------------------------- Mesh & BMesh Procedural Builders
def create_mesh_object(name: str, bm: bmesh.types.BMesh, mats, collection, world_mat=None, recalc_normals: bool = True):
    if recalc_normals:
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    mesh = bpy.data.meshes.new(name + "_Mesh")
    bm.to_mesh(mesh)
    bm.free()
    for m in mats:
        mesh.materials.append(m)
    obj = bpy.data.objects.new(name, mesh)
    if world_mat is not None:
        obj.matrix_world = world_mat
    collection.objects.link(obj)
    return obj


def assign_box_uv(bm: bmesh.types.BMesh, uv_layer, scale_u: float = 1.0, scale_v: float = 1.0, flip_eng_v: bool = True):
    """Assign clean planar/box UV projections to all loops in bmesh (Blender coords)."""
    for f in bm.faces:
        n = f.normal
        ax, ay, az = abs(n.x), abs(n.y), abs(n.z)
        for loop in f.loops:
            p = loop.vert.co
            if az >= ax and az >= ay:
                u, v = p.x * scale_u, p.y * scale_v
            elif ax >= ay:
                u, v = p.y * scale_u, p.z * scale_v
            else:
                u, v = p.x * scale_u, p.z * scale_v
            loop[uv_layer].uv = (u, v if flip_eng_v else v)


def add_box(
    bm: bmesh.types.BMesh,
    center_bl: Vector,
    size_bl: tuple[float, float, float],
    rot_bl: Matrix | None = None,
    bevel: float = 0.0,
    bevel_segs: int = 2,
    mat_idx: int = 0,
    uv_scale: float = 1.0,
    smooth: bool = False,
):
    bm_tmp = bmesh.new()
    bmesh.ops.create_cube(bm_tmp, size=1.0)
    bmesh.ops.scale(bm_tmp, vec=Vector(size_bl), verts=bm_tmp.verts)
    if bevel > 0.0:
        bmesh.ops.bevel(
            bm_tmp,
            geom=list(bm_tmp.edges),
            offset=bevel,
            segments=bevel_segs,
            profile=0.5,
            affect="EDGES",
            clamp_overlap=True,
        )
    if rot_bl is not None:
        bmesh.ops.transform(bm_tmp, matrix=rot_bl, verts=bm_tmp.verts)
    bmesh.ops.translate(bm_tmp, vec=center_bl, verts=bm_tmp.verts)
    uv_tmp = bm_tmp.loops.layers.uv.verify()
    bmesh.ops.recalc_face_normals(bm_tmp, faces=bm_tmp.faces)
    assign_box_uv(bm_tmp, uv_tmp, uv_scale, uv_scale)
    for f in bm_tmp.faces:
        f.material_index = mat_idx
        f.smooth = smooth
    _merge_bmesh(bm, bm_tmp)
    bm_tmp.free()


def add_cylinder(
    bm: bmesh.types.BMesh,
    p0_bl: Vector,
    p1_bl: Vector,
    r0: float,
    r1: float | None = None,
    segs: int = 24,
    cap_ends: bool = True,
    mat_idx: int = 0,
    uv_radial_caps: bool = False,
    smooth: bool = True,
):
    if r1 is None:
        r1 = r0
    vec = p1_bl - p0_bl
    length = vec.length
    if length < 1e-6:
        return
    mid = (p0_bl + p1_bl) * 0.5
    rot = vec.to_track_quat("Z", "Y").to_matrix().to_4x4()

    bm_tmp = bmesh.new()
    bmesh.ops.create_cone(
        bm_tmp,
        cap_ends=cap_ends,
        cap_tris=False,
        segments=segs,
        radius1=r0,
        radius2=r1,
        depth=length,
    )
    uv_tmp = bm_tmp.loops.layers.uv.verify()
    rmax = max(r0, r1, 1e-4)
    for f in bm_tmp.faces:
        f.material_index = mat_idx
        is_cap = abs(f.normal.z) > 0.85
        f.smooth = (not is_cap) and smooth
        for loop in f.loops:
            v = loop.vert.co
            if is_cap and uv_radial_caps:
                loop[uv_tmp].uv = (0.5 + 0.48 * (v.x / rmax), 0.5 + 0.48 * (v.y / rmax))
            elif is_cap:
                loop[uv_tmp].uv = (0.5 + 0.45 * (v.x / rmax), 0.5 + 0.45 * (v.y / rmax))
            else:
                ang = (math.atan2(v.y, v.x) / (2.0 * math.pi)) + 0.5
                loop[uv_tmp].uv = (ang * 2.0, (v.z / length) + 0.5)

    bmesh.ops.transform(bm_tmp, matrix=rot, verts=bm_tmp.verts)
    bmesh.ops.translate(bm_tmp, vec=mid, verts=bm_tmp.verts)
    bmesh.ops.recalc_face_normals(bm_tmp, faces=bm_tmp.faces)
    _merge_bmesh(bm, bm_tmp)
    bm_tmp.free()


def add_tube_path(
    bm: bmesh.types.BMesh,
    pts_bl: list[Vector],
    radius: float,
    segs: int = 12,
    mat_idx: int = 0,
):
    """Build smooth continuous swept tube along polyline pts_bl."""
    if len(pts_bl) < 2:
        return
    rings = []
    prev_t = (pts_bl[1] - pts_bl[0]).normalized()
    up = Vector((0.0, 0.0, 1.0)) if abs(prev_t.z) < 0.9 else Vector((1.0, 0.0, 0.0))
    n_vec = prev_t.cross(up).normalized()
    for i, p in enumerate(pts_bl):
        if i == 0:
            t = (pts_bl[1] - pts_bl[0]).normalized()
        elif i == len(pts_bl) - 1:
            t = (pts_bl[-1] - pts_bl[-2]).normalized()
        else:
            t = (pts_bl[i + 1] - pts_bl[i - 1]).normalized()
        n_vec = (n_vec - t * n_vec.dot(t))
        if n_vec.length_squared < 1e-6:
            up2 = Vector((0.0, 0.0, 1.0)) if abs(t.z) < 0.9 else Vector((1.0, 0.0, 0.0))
            n_vec = t.cross(up2)
        n_vec.normalize()
        b_vec = t.cross(n_vec).normalized()
        ring = []
        for s in range(segs):
            a = 2.0 * math.pi * s / segs
            v = bm.verts.new(p + (n_vec * math.cos(a) + b_vec * math.sin(a)) * radius)
            ring.append(v)
        rings.append(ring)

    uv_layer = bm.loops.layers.uv.verify()
    for i in range(len(rings) - 1):
        r0, r1 = rings[i], rings[i + 1]
        for s in range(segs):
            s1 = (s + 1) % segs
            try:
                f = bm.faces.new((r0[s], r0[s1], r1[s1], r1[s]))
                f.material_index = mat_idx
                f.smooth = True
                for li, loop in enumerate(f.loops):
                    u = ((s if li in (0, 3) else s + 1) / float(segs)) * 2.0
                    v = (i if li in (0, 1) else i + 1) * 0.25
                    loop[uv_layer].uv = (u, v)
            except ValueError:
                pass
    # Cap both ends cleanly
    try:
        f0 = bm.faces.new(list(reversed(rings[0])))
        f0.material_index = mat_idx
        f1 = bm.faces.new(rings[-1])
        f1.material_index = mat_idx
    except ValueError:
        pass


def add_open_u_trough(
    bm: bmesh.types.BMesh,
    pts_eng: list[Vector],
    half_w: float = 0.068,
    wall_t: float = 0.008,
    m_outer: int = 0,
    m_lip: int = 0,
    m_inner: int = 0,
):
    """Build an open-top double-walled curved U-channel trough along Engine Y-up arc pts_eng."""
    if len(pts_eng) < 2:
        return
    u_eng = Vector((0.0, 1.0, 0.0))
    hw = half_w
    wt = wall_t
    prof = [
        (-hw, +0.045, m_outer, False),
        (-hw * 0.82, -0.045, m_outer, True),
        (0.0, -0.052, m_outer, True),
        (+hw * 0.82, -0.045, m_outer, True),
        (+hw, +0.045, m_lip, False),
        (+hw - wt, +0.048, m_inner, False),
        (+hw - wt * 1.4, -0.028, m_inner, True),
        (0.0, -0.038, m_inner, True),
        (-hw + wt * 1.4, -0.028, m_inner, True),
        (-hw + wt, +0.048, m_lip, False),
    ]
    bm_tmp = bmesh.new()
    rings = []
    for i, p in enumerate(pts_eng):
        if i == 0:
            t_eng = (pts_eng[1] - pts_eng[0]).normalized()
        elif i == len(pts_eng) - 1:
            t_eng = (pts_eng[-1] - pts_eng[-2]).normalized()
        else:
            t_eng = (pts_eng[i + 1] - pts_eng[i - 1]).normalized()
        r_eng = t_eng.cross(u_eng)
        if r_eng.length_squared < 1e-6:
            r_eng = Vector((1.0, 0.0, 0.0))
        else:
            r_eng.normalize()
        ring = []
        for lat, up, _mat, _sm in prof:
            ring.append(bm_tmp.verts.new(eng_to_bl(p + r_eng * lat + u_eng * up)))
        rings.append(ring)

    uv_tmp = bm_tmp.loops.layers.uv.verify()
    np_pts = len(prof)
    for i in range(len(rings) - 1):
        r0, r1 = rings[i], rings[i + 1]
        v0 = i * 0.20
        v1 = (i + 1) * 0.20
        for k in range(np_pts):
            k1 = (k + 1) % np_pts
            mat_use = prof[k][2]
            sm = prof[k][3]
            try:
                f = bm_tmp.faces.new((r0[k], r0[k1], r1[k1], r1[k]))
                f.material_index = mat_use
                f.smooth = sm
                u0, u1 = k / float(np_pts), (k + 1) / float(np_pts)
                for lp, uv_val in zip(f.loops, ((u0, v0), (u1, v0), (u1, v1), (u0, v1))):
                    lp[uv_tmp].uv = uv_val
            except ValueError:
                pass

    # Cap ONLY the two solid U-wall cross-section ends (4 convex quads each -> top channel remains 100% open!)
    cap_quads = ((0, 9, 8, 1), (1, 8, 7, 2), (2, 7, 6, 3), (3, 6, 5, 4))
    for end_ring, flip in ((rings[0], True), (rings[-1], False)):
        for a, b, c, d in cap_quads:
            vs = (end_ring[d], end_ring[c], end_ring[b], end_ring[a]) if flip else (end_ring[a], end_ring[b], end_ring[c], end_ring[d])
            try:
                fc = bm_tmp.faces.new(vs)
                fc.material_index = m_outer
                fc.smooth = False
            except ValueError:
                pass

    bmesh.ops.recalc_face_normals(bm_tmp, faces=bm_tmp.faces)
    _merge_bmesh(bm, bm_tmp)
    bm_tmp.free()


def add_lathed_cymbal(bm: bmesh.types.BMesh, radius: float, mat_idx: int = 0):
    """Build spun bronze cymbal centered at local (0,0,0) = stand mount sleeve."""
    # Profile radial r in [0.008 .. radius], thickness & bell contour along local +Z (Blender up)
    prof_steps = [
        (0.007, 0.016),
        (0.018, 0.018),
        (0.042, 0.014),
        (0.062, 0.002),
        (0.115, -0.010),
        (0.175, -0.017),
        (radius, -0.022),
    ]
    thick = 0.0022
    segs_ang = 48
    uv_layer = bm.loops.layers.uv.verify()

    top_rings = []
    bot_rings = []
    for r, z in prof_steps:
        rt = []
        rb = []
        for s in range(segs_ang):
            a = 2.0 * math.pi * s / segs_ang
            ca, sa = math.cos(a), math.sin(a)
            rt.append(bm.verts.new(Vector((r * ca, r * sa, z + thick * 0.5))))
            rb.append(bm.verts.new(Vector((r * ca, r * sa, z - thick * 0.5))))
        top_rings.append(rt)
        bot_rings.append(rb)

    def uv_radial(v: Vector):
        return (0.5 + 0.48 * (v.x / radius), 0.5 + 0.48 * (v.y / radius))

    for ri in range(len(prof_steps) - 1):
        for s in range(segs_ang):
            s1 = (s + 1) % segs_ang
            ft = bm.faces.new((top_rings[ri][s], top_rings[ri][s1], top_rings[ri + 1][s1], top_rings[ri + 1][s]))
            ft.material_index = mat_idx
            ft.smooth = True
            for lp in ft.loops:
                lp[uv_layer].uv = uv_radial(lp.vert.co)
            fb = bm.faces.new((bot_rings[ri][s1], bot_rings[ri][s], bot_rings[ri + 1][s], bot_rings[ri + 1][s1]))
            fb.material_index = mat_idx
            fb.smooth = True
            for lp in fb.loops:
                lp[uv_layer].uv = uv_radial(lp.vert.co)

    # Outer rim join
    for s in range(segs_ang):
        s1 = (s + 1) % segs_ang
        fr = bm.faces.new((top_rings[-1][s], top_rings[-1][s1], bot_rings[-1][s1], bot_rings[-1][s]))
        fr.material_index = mat_idx
        fr.smooth = True
        for lp in fr.loops:
            lp[uv_layer].uv = uv_radial(lp.vert.co)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)


def add_lathed_hollow_bell(
    bm: bmesh.types.BMesh,
    neck_bl: Vector,
    mouth_bl: Vector,
    r_neck: float,
    r_mouth: float,
    wall_t: float,
    m_outer: int,
    m_bore: int,
    m_collar: int | None = None,
    segs: int = 14,
):
    """Build true open-mouthed double-walled brass trumpet bell with rolled lip, dark hollow bore, and cooling collar."""
    vec = mouth_bl - neck_bl
    length = vec.length
    if length < 1e-4:
        return
    rot = vec.to_track_quat("Z", "Y").to_matrix().to_4x4()
    xform = Matrix.Translation(neck_bl) @ rot

    wt = max(0.0022, min(wall_t, r_neck * 0.42))
    r_inner_mouth = max(r_neck * 0.55, r_mouth - wt * 1.10)
    r_inner_neck = max(0.003, r_neck - wt * 0.85)
    dr = r_mouth - r_neck

    # Closed continuous revolved profile from outer neck -> flared lip -> rolled rim -> dark receding inner bore.
    prof = [
        (r_neck,                     0.00 * length,           m_outer),
        (r_neck * 1.04,              0.24 * length,           m_outer),
        (r_neck + dr * 0.22,         0.52 * length,           m_outer),
        (r_neck + dr * 0.56,         0.78 * length,           m_outer),
        (r_neck + dr * 0.88,         0.93 * length,           m_outer),
        (r_mouth,                    1.00 * length,           m_outer),
        (r_mouth - wt * 0.25,        1.00 * length + wt*0.55, m_outer),
        (r_inner_mouth,              0.98 * length,           m_bore),
        (max(0.004, r_inner_neck + (r_inner_mouth - r_inner_neck) * 0.42), 0.72 * length, m_bore),
        (r_inner_neck * 0.92,        0.38 * length,           m_bore),
        (max(0.003, r_inner_neck * 0.72), 0.10 * length,      m_bore),
    ]

    bm_tmp = bmesh.new()
    rings = []
    for r_p, z_p, _mat in prof:
        ring = []
        for s in range(segs):
            a = 2.0 * math.pi * s / segs
            ring.append(bm_tmp.verts.new(Vector((r_p * math.cos(a), r_p * math.sin(a), z_p))))
        rings.append(ring)

    uv_tmp = bm_tmp.loops.layers.uv.verify()
    for ri in range(len(prof) - 1):
        mat_use = prof[ri][2] if ri <= 6 else m_bore
        r0, r1 = rings[ri], rings[ri + 1]
        v0_uv = ri / float(len(prof) - 1)
        v1_uv = (ri + 1) / float(len(prof) - 1)
        for s in range(segs):
            s1 = (s + 1) % segs
            try:
                f = bm_tmp.faces.new((r0[s], r0[s1], r1[s1], r1[s]))
                f.material_index = mat_use
                f.smooth = True
                u0, u1 = (s / float(segs)) * 2.0, ((s + 1) / float(segs)) * 2.0
                uvs = ((u0, v0_uv), (u1, v0_uv), (u1, v1_uv), (u0, v1_uv))
                for lp, uv_val in zip(f.loops, uvs):
                    lp[uv_tmp].uv = uv_val
            except ValueError:
                pass

    # Cap deep bore bottom & neck base cleanly (interior bore floor stays dark, mouth stays 100% open!)
    v_neck_c = bm_tmp.verts.new(Vector((0.0, 0.0, 0.0)))
    v_bore_c = bm_tmp.verts.new(Vector((0.0, 0.0, 0.10 * length)))
    for s in range(segs):
        s1 = (s + 1) % segs
        try:
            f0 = bm_tmp.faces.new((rings[0][s1], rings[0][s], v_neck_c))
            f0.material_index = m_outer
            f0.smooth = False
            f1 = bm_tmp.faces.new((rings[-1][s], rings[-1][s1], v_bore_c))
            f1.material_index = m_bore
            f1.smooth = False
        except ValueError:
            pass

    bmesh.ops.recalc_face_normals(bm_tmp, faces=bm_tmp.faces)
    bmesh.ops.transform(bm_tmp, matrix=xform, verts=bm_tmp.verts)
    _merge_bmesh(bm, bm_tmp)
    bm_tmp.free()

    # Machined chrome locking collar & brass rib rings at neck
    d_n = vec.normalized()
    if m_collar is not None:
        add_cylinder(bm, neck_bl - d_n * 0.010, neck_bl + d_n * 0.016, r_neck * 1.32, r_neck * 1.32, segs=segs, mat_idx=m_collar, smooth=False)
    add_cylinder(bm, neck_bl + d_n * (0.28 * length), neck_bl + d_n * (0.34 * length), r_neck * 1.18, r_neck * 1.18, segs=segs, mat_idx=m_outer, smooth=False)


def add_curved_pipe_bezier(
    bm: bmesh.types.BMesh,
    p0_eng: Vector,
    dir0_out_eng: Vector,
    p3_eng: Vector,
    dir3_in_eng: Vector,
    radius: float,
    m_pipe: int,
    m_collar: int | None = None,
    steps: int = 10,
    segs: int = 8,
):
    """Sweep smooth cubic Bezier brass/gunmetal tube in Engine Y-up coordinates."""
    span = (p3_eng - p0_eng).length
    if span < 1e-4:
        return
    h = min(0.32, max(0.06, span * 0.40))
    d0 = dir0_out_eng.normalized() if dir0_out_eng.length > 1e-5 else (p3_eng - p0_eng).normalized()
    d3 = dir3_in_eng.normalized() if dir3_in_eng.length > 1e-5 else (p0_eng - p3_eng).normalized()
    q0 = eng_to_bl(p0_eng)
    q1 = eng_to_bl(p0_eng + d0 * h)
    q2 = eng_to_bl(p3_eng + d3 * h)
    q3 = eng_to_bl(p3_eng)
    pts = []
    for k in range(steps + 1):
        t = k / float(steps)
        mt = 1.0 - t
        pts.append((mt ** 3) * q0 + 3.0 * (mt ** 2) * t * q1 + 3.0 * mt * (t ** 2) * q2 + (t ** 3) * q3)
    add_tube_path(bm, pts, radius, segs=segs, mat_idx=m_pipe)
    if m_collar is not None:
        add_cylinder(bm, q3 - eng_dir_to_bl(d3) * 0.010, q3 + eng_dir_to_bl(d3) * 0.016, radius * 1.45, radius * 1.45, segs=max(10, segs), mat_idx=m_collar, smooth=False)


def add_pneumatic_launcher_pipe(
    bm: bmesh.types.BMesh,
    spawn_eng: Vector,
    strike_eng: Vector,
    anchor_eng: Vector,
    anchor_exit_dir_eng: Vector,
    m_brass: int,
    m_chrome: int,
    m_gun: int,
    m_bore: int,
    flight_sec: float = 0.65,
    r_pipe: float = 0.015,
    r_mouth: float = 0.034,
    bell_len: float = 0.095,
    sleeve_len: float = 0.110,
    segs_bell: int = 12,
    segs_tube: int = 8,
):
    """Build ballistic-aligned hollow flared trumpet muzzle + ribbed gunmetal actuator + curved supply pipe to anchor."""
    # Exact ballistic tangent velocity vector at spawn_eng so spheres launch cleanly out of the hollow bore!
    tf = max(0.25, flight_sec)
    v0 = (strike_eng - spawn_eng) / tf + Vector((0.0, 0.5 * 9.81 * tf, 0.0))
    aim_eng = v0.normalized() if v0.length > 1e-4 else Vector((0.0, 0.5, 0.86))

    mouth_eng = spawn_eng - aim_eng * 0.008
    neck_eng = mouth_eng - aim_eng * bell_len
    breech_eng = neck_eng - aim_eng * sleeve_len

    # Open hollow brass trumpet muzzle
    add_lathed_hollow_bell(
        bm, eng_to_bl(neck_eng), eng_to_bl(mouth_eng),
        r_neck=r_pipe * 1.15, r_mouth=r_mouth, wall_t=0.0038,
        m_outer=m_brass, m_bore=m_bore, m_collar=m_chrome, segs=segs_bell,
    )
    # Dark gunmetal actuator sleeve behind bell + rear chrome breech collar
    add_cylinder(bm, eng_to_bl(breech_eng), eng_to_bl(neck_eng), r_pipe * 1.24, r_pipe * 1.18, segs=segs_bell, mat_idx=m_gun, smooth=True)
    add_cylinder(bm, eng_to_bl(breech_eng - aim_eng * 0.010), eng_to_bl(breech_eng + aim_eng * 0.016), r_pipe * 1.48, r_pipe * 1.48, segs=segs_bell, mat_idx=m_chrome, smooth=False)

    # Smooth curved brass supply pipe into structural manifold / riser anchor
    add_curved_pipe_bezier(
        bm, breech_eng, -aim_eng, anchor_eng, anchor_exit_dir_eng,
        radius=r_pipe, m_pipe=m_brass, m_collar=m_chrome, steps=9, segs=segs_tube,
    )


def add_hollow_catcher_funnel(
    bm: bmesh.types.BMesh,
    exit_eng: Vector,
    drain_anchor_eng: Vector,
    m_gun: int,
    m_brass: int,
    m_chrome: int,
    m_bore: int,
    r_mouth: float = 0.058,
    r_neck: float = 0.020,
    segs_bell: int = 12,
    segs_tube: int = 8,
):
    """Build hollow open-top concave brass-lipped receiver funnel + curved return drain pipe into stage plinth."""
    neck_eng = exit_eng + Vector((0.0, -0.095, 0.0))
    mouth_eng = exit_eng + Vector((0.0, +0.028, 0.0))
    add_lathed_hollow_bell(
        bm, eng_to_bl(neck_eng), eng_to_bl(mouth_eng),
        r_neck=r_neck, r_mouth=r_mouth, wall_t=0.0045,
        m_outer=m_gun, m_bore=m_bore, m_collar=m_brass, segs=segs_bell,
    )
    if drain_anchor_eng is not None:
        add_curved_pipe_bezier(
            bm, neck_eng, Vector((0.0, -1.0, 0.0)),
            drain_anchor_eng, Vector((0.0, 1.0, 0.0)),
            radius=r_neck * 0.78, m_pipe=m_gun, m_collar=m_chrome, steps=7, segs=segs_tube,
        )


def _merge_bmesh(dst: bmesh.types.BMesh, src: bmesh.types.BMesh):
    uv_dst = dst.loops.layers.uv.verify()
    uv_src = src.loops.layers.uv.active
    vmap = {}
    for v in src.verts:
        vmap[v] = dst.verts.new(v.co)
    for f in src.faces:
        try:
            nf = dst.faces.new([vmap[l.vert] for l in f.loops])
            nf.material_index = f.material_index
            nf.smooth = f.smooth
            if uv_src is not None:
                for nl, ol in zip(nf.loops, f.loops):
                    nl[uv_dst].uv = ol[uv_src].uv
        except ValueError:
            pass


def add_quad_in_bl(
    bm: bmesh.types.BMesh,
    p0_eng, p1_eng, p2_eng, p3_eng,
    expected_nrm_eng,
    uv_bl_list,
    mat_idx: int = 0,
):
    """Add exact oriented quad from 4 Engine Y-up corners with explicit inward normal & exact Blender UVs."""
    pts_bl = [eng_to_bl(p) for p in (p0_eng, p1_eng, p2_eng, p3_eng)]
    verts = [bm.verts.new(p) for p in pts_bl]
    f = bm.faces.new(verts)
    f.normal_update()
    exp_bl = eng_dir_to_bl(expected_nrm_eng)
    if f.normal.dot(exp_bl) < 0.0:
        f.normal_flip()
    f.material_index = mat_idx
    f.smooth = False
    uv_layer = bm.loops.layers.uv.verify()
    for lp in f.loops:
        lp[uv_layer].uv = uv_bl_list[verts.index(lp.vert)]


# --------------------------------------------------------------------------- Materials & Base Textures
def make_blender_material(spec: dict, tex_img_map: dict):
    mat = bpy.data.materials.new(spec["name"])
    mat.use_nodes = True
    nt = mat.node_tree
    bsdf = next(n for n in nt.nodes if n.type == "BSDF_PRINCIPLED")
    bsdf.inputs["Base Color"].default_value = (*spec["base_color"], 1.0)
    bsdf.inputs["Metallic"].default_value = spec["metallic"]
    bsdf.inputs["Roughness"].default_value = spec["roughness"]
    bsdf.inputs["IOR"].default_value = spec.get("ior", 1.45)
    if "Emission Color" in bsdf.inputs:
        bsdf.inputs["Emission Color"].default_value = (*spec["emission_color"], 1.0)
    if "Emission Strength" in bsdf.inputs:
        bsdf.inputs["Emission Strength"].default_value = spec["emission_strength"]
    if spec["albedo_tex"] >= 0 and spec["albedo_tex"] in tex_img_map:
        tx = nt.nodes.new("ShaderNodeTexImage")
        tx.image = tex_img_map[spec["albedo_tex"]]
        nt.links.new(tx.outputs["Color"], bsdf.inputs["Base Color"])
        if spec.get("emissive_tex", -1) == spec["albedo_tex"] and "Emission Color" in bsdf.inputs:
            nt.links.new(tx.outputs["Color"], bsdf.inputs["Emission Color"])
    return mat


def compute_tangent_eng(n: Vector, p0: Vector, p1: Vector, p2: Vector, uv0, uv1, uv2):
    dp1 = p1 - p0
    dp2 = p2 - p0
    duv1 = (uv1[0] - uv0[0], uv1[1] - uv0[1])
    duv2 = (uv2[0] - uv0[0], uv2[1] - uv0[1])
    det = duv1[0] * duv2[1] - duv2[0] * duv1[1]
    if abs(det) > 1e-8:
        inv_det = 1.0 / det
        t = (dp1 * duv2[1] - dp2 * duv1[1]) * inv_det
        b = (dp2 * duv1[0] - dp1 * duv2[0]) * inv_det
        t = t - n * n.dot(t)
        if t.length_squared > 1e-10:
            t.normalize()
            sign = -1.0 if n.cross(t).dot(b) < 0.0 else 1.0
            return (float(t.x), float(t.y), float(t.z), float(sign))
    up = Vector((0.0, 0.0, 1.0)) if abs(n.y) > 0.99 else Vector((0.0, 1.0, 0.0))
    t = up.cross(n).normalized()
    return (float(t.x), float(t.y), float(t.z), 1.0)


# --------------------------------------------------------------------------- Main Scene Construction
def main():
    argv = sys.argv
    argv = argv[argv.index("--") + 1 :] if "--" in argv else []
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-tex-dir", type=Path, required=True)
    ap.add_argument("--out-blend", type=Path, required=True)
    ap.add_argument("--out-assets", type=Path, required=True)
    ap.add_argument("--rig-out", type=Path, required=True)
    args = ap.parse_args(argv)

    args.out_blend.parent.mkdir(parents=True, exist_ok=True)
    args.out_assets.mkdir(parents=True, exist_ok=True)
    args.rig_out.parent.mkdir(parents=True, exist_ok=True)

    # Clear default Blender startup scene cleanly
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    col_static = bpy.data.collections.new("Chronos_Studio_Static")
    col_dyn = bpy.data.collections.new("Chronos_Studio_Dynamic")
    scene.collection.children.link(col_static)
    scene.collection.children.link(col_dyn)

    # 1. Load 11 pure original base textures into Blender & binary texture list
    tex_specs = [
        (0,  "slot00_orig_floor_oak.png",        1),
        (1,  "slot01_orig_wall_acoustic.png",    1),
        (2,  "slot02_orig_pipes_brass.png",      1),
        (3,  "slot03_orig_housing_gunmetal.png", 1),
        (4,  "slot04_orig_drumhead_skin.png",    1),
        (5,  "slot05_orig_cymbal_bronze.png",    1),
        (6,  "slot06_orig_marimba_rosewood.png", 1),
        (7,  "slot07_orig_steel_truss.png",      1),
        (8,  "slot08_orig_mural_north.png",      1),
        (9,  "slot09_orig_mural_west.png",       1),
        (10, "slot10_orig_mural_east.png",       1),
    ]
    textures_bin_data = []
    bl_images = {}
    for slot, fname, is_srgb in tex_specs:
        fpath = args.base_tex_dir / fname
        assert fpath.exists(), f"Missing base texture {fpath}"
        w, h, topdown_rgba = load_topdown_png_rgba8(fpath)
        mips = build_mip_chain_rgba8(topdown_rgba, w, h, bool(is_srgb))
        textures_bin_data.append({"name": fpath.stem, "w": w, "h": h, "is_srgb": is_srgb, "mips": mips})
        img_bl = bpy.data.images.load(str(fpath))
        bl_images[slot] = img_bl

    # 2. Define Clean Material Palette (names compatible with compute_room_bounds & accel_struct clearcoat rules)
    mat_specs = [
        # 0: Studio oak floor (room_bounds tag!)
        {"name": "room_floor_oak",         "base_color": [0.95, 0.92, 0.88], "metallic": 0.0,  "roughness": 0.34, "ior": 1.48, "emission_color": [0, 0, 0], "emission_strength": 0.0, "albedo_tex": 0,  "emissive_tex": -1, "env_reflect": False, "double_sided": False},
        # 1: Charcoal aluminum & walnut acoustic walls (room_bounds tag!)
        {"name": "room_wall_acoustic",     "base_color": [0.92, 0.92, 0.94], "metallic": 0.15, "roughness": 0.56, "ior": 1.45, "emission_color": [0, 0, 0], "emission_strength": 0.0, "albedo_tex": 1,  "emissive_tex": -1, "env_reflect": False, "double_sided": False},
        # 2: Industrial steel ceiling (room_bounds tag!)
        {"name": "room_ceiling_steel",     "base_color": [0.65, 0.68, 0.72], "metallic": 0.55, "roughness": 0.44, "ior": 1.50, "emission_color": [0, 0, 0], "emission_strength": 0.0, "albedo_tex": 7,  "emissive_tex": -1, "env_reflect": False, "double_sided": False},
        # 3: Dark gunmetal instrument housings/trusses
        {"name": "Mat_BaseSpec_Gunmetal",  "base_color": [0.46, 0.48, 0.52], "metallic": 0.78, "roughness": 0.28, "ior": 1.50, "emission_color": [0.0, 0.0, 0.0], "emission_strength": 0.0, "albedo_tex": 3, "emissive_tex": -1, "env_reflect": False, "double_sided": True},
        # 4: Mirror chrome rails/lugs/launchers (uses studio chrome HDRI slot 12 gently)
        {"name": "Mat_Chrome_Steel",       "base_color": [0.90, 0.93, 0.96], "metallic": 0.98, "roughness": 0.11, "ior": 1.60, "emission_color": [0.35, 0.40, 0.48], "emission_strength": 0.22, "albedo_tex": -1, "emissive_tex": 12, "env_reflect": True, "double_sided": True},
        # 5: Brushed architectural brass pipes & chimes
        {"name": "Mat_Horn_Brass",         "base_color": [0.96, 0.78, 0.48], "metallic": 0.94, "roughness": 0.19, "ior": 1.50, "emission_color": [0.42, 0.34, 0.22], "emission_strength": 0.18, "albedo_tex": 2, "emissive_tex": 11, "env_reflect": True, "double_sided": True},
        # 6: Smoked walnut architectural slat ribs
        {"name": "Mat_Base_Walnut_Rib",    "base_color": [0.42, 0.26, 0.16], "metallic": 0.0,  "roughness": 0.42, "ior": 1.48, "emission_color": [0, 0, 0], "emission_strength": 0.0, "albedo_tex": 6,  "emissive_tex": -1, "env_reflect": False, "double_sided": True},
        # 7: Lacquered Honduras rosewood Marimba / Woodblock bars
        {"name": "Mat_Marimba_Wood",       "base_color": [0.98, 0.92, 0.88], "metallic": 0.0,  "roughness": 0.28, "ior": 1.50, "emission_color": [0, 0, 0], "emission_strength": 0.0, "albedo_tex": 6,  "emissive_tex": -1, "env_reflect": False, "double_sided": True},
        # 8: Coated Mylar Drumheads (restrained diffuse albedo prevents highlights blowing into Bloom)
        {"name": "Mat_Base_Drumhead",      "base_color": [0.74, 0.71, 0.66], "metallic": 0.0,  "roughness": 0.48, "ior": 1.45, "emission_color": [0, 0, 0], "emission_strength": 0.0, "albedo_tex": 4,  "emissive_tex": -1, "env_reflect": False, "double_sided": True},
        # 9: Lathed Spun-Bronze Cymbals
        {"name": "Mat_Cymbal_Bronze",      "base_color": [0.98, 0.84, 0.56], "metallic": 0.93, "roughness": 0.20, "ior": 1.50, "emission_color": [0.45, 0.38, 0.24], "emission_strength": 0.16, "albedo_tex": 5, "emissive_tex": 13, "env_reflect": True, "double_sided": True},
        # 10: Anodized titanium-rosewood MonoRail Vibe bars
        {"name": "Mat_Chronos_Vibe_Horn","base_color": [0.74, 0.86, 0.98], "metallic": 0.86, "roughness": 0.20, "ior": 1.55, "emission_color": [0.32, 0.48, 0.65], "emission_strength": 0.15, "albedo_tex": -1, "emissive_tex": 13, "env_reflect": True, "double_sided": True},
        # 11: Dark matte acoustic bass trap / truss frame steel
        {"name": "Mat_BaseSpec_TrussSteel","base_color": [0.42, 0.44, 0.48], "metallic": 0.72, "roughness": 0.38, "ior": 1.50, "emission_color": [0, 0, 0], "emission_strength": 0.0, "albedo_tex": 7, "emissive_tex": -1, "env_reflect": False, "double_sided": True},
        # 12: Ball chrome
        {"name": "Mat_Chrome_Ball",        "base_color": [0.94, 0.96, 1.00], "metallic": 0.99, "roughness": 0.06, "ior": 1.60, "emission_color": [0.55, 0.72, 0.95], "emission_strength": 0.32, "albedo_tex": -1, "emissive_tex": 12, "env_reflect": True, "double_sided": True},
        # 13: Ball copper/gold
        {"name": "Mat_Copper_Ball",        "base_color": [0.98, 0.64, 0.36], "metallic": 0.98, "roughness": 0.08, "ior": 1.55, "emission_color": [0.65, 0.42, 0.22], "emission_strength": 0.28, "albedo_tex": -1, "emissive_tex": 11, "env_reflect": True, "double_sided": True},
        # 14: 4-Wall Cyber-Rabbit Murals (deep obsidian charcoal concrete + vivid glowing neon strokes!)
        {"name": "mat_mural_rabbit_north", "base_color": [0.68, 0.68, 0.72], "metallic": 0.02, "roughness": 0.68, "ior": 1.45, "emission_color": [1.0, 1.0, 1.0], "emission_strength": 0.85, "albedo_tex": 8,  "emissive_tex": 8,  "env_reflect": False, "double_sided": False},
        {"name": "mat_mural_rabbit_west",  "base_color": [0.68, 0.68, 0.72], "metallic": 0.02, "roughness": 0.68, "ior": 1.45, "emission_color": [1.0, 1.0, 1.0], "emission_strength": 0.80, "albedo_tex": 9,  "emissive_tex": 9,  "env_reflect": False, "double_sided": False},
        {"name": "mat_mural_rabbit_east",  "base_color": [0.68, 0.68, 0.72], "metallic": 0.02, "roughness": 0.68, "ior": 1.45, "emission_color": [1.0, 1.0, 1.0], "emission_strength": 0.80, "albedo_tex": 10, "emissive_tex": 10, "env_reflect": False, "double_sided": False},
        {"name": "mat_mural_rabbit_south", "base_color": [0.68, 0.68, 0.72], "metallic": 0.02, "roughness": 0.68, "ior": 1.45, "emission_color": [1.0, 1.0, 1.0], "emission_strength": 0.80, "albedo_tex": 8,  "emissive_tex": 8,  "env_reflect": False, "double_sided": False},
        # 18: Spotlight emitter lens bezels (distinct vibrant neon glow per moving-head fixture!)
        {"name": "Mat_SpotLens_Glow",      "base_color": [0.90, 0.96, 1.00], "metallic": 0.0,  "roughness": 0.15, "ior": 1.45, "emission_color": [0.40, 0.88, 1.00], "emission_strength": 3.5, "albedo_tex": -1, "emissive_tex": -1, "env_reflect": False, "double_sided": True},
        {"name": "Mat_Pipe_Bore_Dark",     "base_color": [0.015, 0.015, 0.02], "metallic": 0.10, "roughness": 0.92, "ior": 1.45, "emission_color": [0, 0, 0], "emission_strength": 0.0, "albedo_tex": -1, "emissive_tex": -1, "env_reflect": False, "double_sided": True},
        {"name": "Mat_SpotLens_00",        "base_color": [0.85, 0.98, 1.00], "metallic": 0.0,  "roughness": 0.12, "ior": 1.45, "emission_color": [0.10, 0.92, 1.00], "emission_strength": 4.8, "albedo_tex": -1, "emissive_tex": -1, "env_reflect": False, "double_sided": True},
        {"name": "Mat_SpotLens_01",        "base_color": [1.00, 0.85, 0.94], "metallic": 0.0,  "roughness": 0.12, "ior": 1.45, "emission_color": [1.00, 0.16, 0.68], "emission_strength": 4.8, "albedo_tex": -1, "emissive_tex": -1, "env_reflect": False, "double_sided": True},
        {"name": "Mat_SpotLens_02",        "base_color": [1.00, 0.95, 0.82], "metallic": 0.0,  "roughness": 0.12, "ior": 1.45, "emission_color": [1.00, 0.72, 0.18], "emission_strength": 4.8, "albedo_tex": -1, "emissive_tex": -1, "env_reflect": False, "double_sided": True},
        {"name": "Mat_SpotLens_03",        "base_color": [0.92, 0.85, 1.00], "metallic": 0.0,  "roughness": 0.12, "ior": 1.45, "emission_color": [0.64, 0.24, 1.00], "emission_strength": 4.8, "albedo_tex": -1, "emissive_tex": -1, "env_reflect": False, "double_sided": True},
        {"name": "Mat_SpotLens_04",        "base_color": [0.85, 1.00, 0.92], "metallic": 0.0,  "roughness": 0.12, "ior": 1.45, "emission_color": [0.14, 1.00, 0.62], "emission_strength": 4.8, "albedo_tex": -1, "emissive_tex": -1, "env_reflect": False, "double_sided": True},
        {"name": "Mat_SpotLens_05",        "base_color": [0.85, 0.92, 1.00], "metallic": 0.0,  "roughness": 0.12, "ior": 1.45, "emission_color": [0.22, 0.48, 1.00], "emission_strength": 4.8, "albedo_tex": -1, "emissive_tex": -1, "env_reflect": False, "double_sided": True},
        {"name": "Mat_MonoRail_LED",       "base_color": [0.75, 0.98, 1.00], "metallic": 0.0,  "roughness": 0.14, "ior": 1.45, "emission_color": [0.12, 0.94, 1.00], "emission_strength": 4.2, "albedo_tex": -1, "emissive_tex": -1, "env_reflect": False, "double_sided": True},
    ]
    # 40 individual Marimba neon acrylic glow strips (Marimba-00-G_glow .. Marimba-39-G_glow)
    for ki in range(40):
        t = ki / 39.0
        col = [0.10 + 0.58 * t, 0.92 - 0.62 * t, 1.00]
        mat_specs.append({
            "name": f"Marimba-{ki:02d}-G_glow",
            "base_color": [0.12, 0.14, 0.18],
            "metallic": 0.0,
            "roughness": 0.18,
            "ior": 1.49,
            "emission_color": [round(x, 4) for x in col],
            "emission_strength": 0.0,
            "albedo_tex": -1,
            "emissive_tex": -1,
            "env_reflect": False,
            "double_sided": True,
        })

    bl_mats = [make_blender_material(ms, bl_images) for ms in mat_specs]
    mat_id_by_name = {ms["name"]: i for i, ms in enumerate(mat_specs)}

    # Keep exact list of dynamic node objects: (name, obj, node_metadata)
    dynamic_objs = []
    rig = {
        "schema": "chronos_original_rig_v1",
        "gravity_y": -9.81,
        "triple_gravity_y": -9.81,
        "room_bounds": {"min": [-3.2, 0.0, -2.2], "max": [3.2, 3.2, 2.8]},
        "room_center": [0.0, 1.15, 0.25],
        "spotlights": [],
        "marimba": {"keys": []},
        "monorail": {"track_pts": [], "carts": [], "bars": [], "spawn_pos": None, "strike_pos": None, "exit_pos": None},
        "triple_bass_bays": [],
        "percussion": {"targets": {}, "drumcycle_bones": [], "drumcycle_center": [0.14, 0.78, -0.08]},
        "tubular_bells": {"bells": []},
        "balls": defaultdict(list),
    }

    def reg_dyn(name: str, bm: bmesh.types.BMesh, mats_list, eng_pos, eng_rot_q=Quaternion((1.0, 0.0, 0.0, 0.0)), smooth_unused=True):
        """Create dynamic object in local pivot space and place via C_MAT4^-1 * T * R in Blender."""
        m_eng = Matrix.Translation(Vector(eng_pos)) @ eng_rot_q.to_matrix().to_4x4()
        m_bl = C_MAT4.inverted() @ m_eng @ C_MAT4
        obj = create_mesh_object(name, bm, mats_list, col_dyn, world_mat=m_bl)
        dynamic_objs.append((name, obj))
        return obj

    # =========================================================================
    # 3. STATIC STUDIO ENCLOSURE + 4-WALL CYBER-RABBIT MURALS + TRUSS GANTRY
    # Split by face so PrimaryPass 6-plane frustum culling skips hidden behind-camera walls!
    # =========================================================================
    X0, X1 = -3.2, 3.2
    Y0, Y1 = 0.0, 3.2
    Z0, Z1 = -2.2, 2.8

    m_truss = mat_id_by_name["Mat_BaseSpec_TrussSteel"]
    m_brass = mat_id_by_name["Mat_Horn_Brass"]
    m_chrome = mat_id_by_name["Mat_Chrome_Steel"]
    m_rib = mat_id_by_name["Mat_Base_Walnut_Rib"]
    m_gun = mat_id_by_name["Mat_BaseSpec_Gunmetal"]
    m_bore = mat_id_by_name["Mat_Pipe_Bore_Dark"]

    def add_wall_mural_and_frame(bm_tgt, p_bl_tr, p_bl_tl, p_bl_br, p_bl_bl_c, norm_eng, mat_idx, w_eng, h_eng):
        """Place upright flush mural quad (bl_v=1 top, bl_v=0 bottom -> exported eng_v=0 top, eng_v=1 bottom) + 4-piece steel gallery trim."""
        add_quad_in_bl(
            bm_tgt,
            p_bl_bl_c, p_bl_br, p_bl_tr, p_bl_tl,
            norm_eng,
            [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)],
            mat_idx,
        )
        c_eng = Vector((
            0.25 * (p_bl_bl_c[0] + p_bl_br[0] + p_bl_tr[0] + p_bl_tl[0]),
            0.25 * (p_bl_bl_c[1] + p_bl_br[1] + p_bl_tr[1] + p_bl_tl[1]),
            0.25 * (p_bl_bl_c[2] + p_bl_br[2] + p_bl_tr[2] + p_bl_tl[2]),
        ))
        horiz_dir = (Vector(p_bl_br) - Vector(p_bl_bl_c)).normalized()
        up_dir = Vector((0.0, 1.0, 0.0))
        n_dir = Vector(norm_eng).normalized()
        bar_t = 0.045
        bar_d = 0.028
        for sgn in (-1.0, 1.0):
            bar_c = c_eng + up_dir * (sgn * (h_eng * 0.5 + bar_t * 0.5)) + n_dir * 0.008
            sz_bl = (
                abs(horiz_dir.x) * (w_eng + bar_t * 2) + abs(n_dir.x) * bar_d + 0.01,
                abs(horiz_dir.z) * (w_eng + bar_t * 2) + abs(n_dir.z) * bar_d + 0.01,
                bar_t,
            )
            add_box(bm_tgt, eng_to_bl(bar_c), sz_bl, bevel=0.006, mat_idx=m_gun)
        for sgn in (-1.0, 1.0):
            bar_c = c_eng + horiz_dir * (sgn * (w_eng * 0.5 + bar_t * 0.5)) + n_dir * 0.008
            sz_bl = (
                abs(horiz_dir.x) * bar_t + abs(n_dir.x) * bar_d + 0.01,
                abs(horiz_dir.z) * bar_t + abs(n_dir.z) * bar_d + 0.01,
                h_eng,
            )
            add_box(bm_tgt, eng_to_bl(bar_c), sz_bl, bevel=0.006, mat_idx=m_gun)

    # 3a. Floor + Central stepped performance riser plinth
    bm_floor = bmesh.new()
    add_quad_in_bl(bm_floor, (X0, Y0, Z1), (X1, Y0, Z1), (X1, Y0, Z0), (X0, Y0, Z0), (0, 1, 0),
                   [(0, 0), (3.2, 0), (3.2, 2.5), (0, 2.5)], mat_id_by_name["room_floor_oak"])
    add_box(bm_floor, eng_to_bl((0.0, 0.025, -0.05)), (5.2, 3.4, 0.05), bevel=0.012, mat_idx=m_gun)
    add_box(bm_floor, eng_to_bl((0.0, 0.052, -0.05)), (4.9, 3.1, 0.012), bevel=0.005, mat_idx=m_brass)
    create_mesh_object("Studio_Floor_And_Riser", bm_floor, bl_mats, col_static, recalc_normals=False)

    # 3b. North Wall + North DJ Bunny Mural + Walnut Diffuser Ribs + North Bass Traps
    bm_north = bmesh.new()
    add_quad_in_bl(bm_north, (X0, Y0, Z0), (X1, Y0, Z0), (X1, Y1, Z0), (X0, Y1, Z0), (0, 0, 1),
                   [(0, 0), (3.2, 0), (3.2, 1.6), (0, 1.6)], mat_id_by_name["room_wall_acoustic"])
    add_wall_mural_and_frame(
        bm_north,
        (2.30, 2.63, -2.185), (-2.30, 2.63, -2.185), (2.30, 0.48, -2.185), (-2.30, 0.48, -2.185),
        (0, 0, 1), mat_id_by_name["mat_mural_rabbit_north"], 4.60, 2.15,
    )
    for xs in (-3.02, -2.86, -2.70, -2.54, 2.54, 2.70, 2.86, 3.02):
        add_box(bm_north, eng_to_bl((xs, 1.60, -2.16)), (0.045, 0.045, 3.05), bevel=0.008, mat_idx=m_rib)
    for cx in (-3.11, 3.11):
        add_box(bm_north, eng_to_bl((cx, 1.60, -2.11)), (0.16, 0.16, 3.16), rot_bl=Matrix.Rotation(math.pi / 4.0, 4, "Z"), bevel=0.01, mat_idx=m_truss)
    create_mesh_object("Studio_Wall_North", bm_north, bl_mats, col_static, recalc_normals=False)

    # 3c. South Wall + South Mural + Walnut Diffuser Ribs + South Bass Traps
    bm_south = bmesh.new()
    add_quad_in_bl(bm_south, (X1, Y0, Z1), (X0, Y0, Z1), (X0, Y1, Z1), (X1, Y1, Z1), (0, 0, -1),
                   [(0, 0), (3.2, 0), (3.2, 1.6), (0, 1.6)], mat_id_by_name["room_wall_acoustic"])
    add_wall_mural_and_frame(
        bm_south,
        (-2.30, 2.63, 2.785), (2.30, 2.63, 2.785), (-2.30, 0.48, 2.785), (2.30, 0.48, 2.785),
        (0, 0, -1), mat_id_by_name["mat_mural_rabbit_south"], 4.60, 2.15,
    )
    for xs in (-3.02, -2.86, -2.70, -2.54, 2.54, 2.70, 2.86, 3.02):
        add_box(bm_south, eng_to_bl((xs, 1.60, 2.76)), (0.045, 0.045, 3.05), bevel=0.008, mat_idx=m_rib)
    for cx in (-3.11, 3.11):
        add_box(bm_south, eng_to_bl((cx, 1.60, 2.71)), (0.16, 0.16, 3.16), rot_bl=Matrix.Rotation(math.pi / 4.0, 4, "Z"), bevel=0.01, mat_idx=m_truss)
    create_mesh_object("Studio_Wall_South", bm_south, bl_mats, col_static, recalc_normals=False)

    # 3d. West Wall + West Mecha-Bunny Mural + Walnut Diffuser Ribs
    bm_west = bmesh.new()
    add_quad_in_bl(bm_west, (X0, Y0, Z1), (X0, Y0, Z0), (X0, Y1, Z0), (X0, Y1, Z1), (1, 0, 0),
                   [(0, 0), (2.5, 0), (2.5, 1.6), (0, 1.6)], mat_id_by_name["room_wall_acoustic"])
    add_wall_mural_and_frame(
        bm_west,
        (-3.185, 2.55, -1.55), (-3.185, 2.55, 2.05), (-3.185, 0.75, -1.55), (-3.185, 0.75, 2.05),
        (1, 0, 0), mat_id_by_name["mat_mural_rabbit_west"], 3.60, 1.80,
    )
    for zs in (-2.02, -1.86, -1.72, 2.26, 2.42, 2.58):
        add_box(bm_west, eng_to_bl((-3.16, 1.60, zs)), (0.045, 0.045, 3.05), bevel=0.008, mat_idx=m_rib)
    create_mesh_object("Studio_Wall_West", bm_west, bl_mats, col_static, recalc_normals=False)

    # 3e. East Wall + East Drummer Bunny Mural + Walnut Diffuser Ribs
    bm_east = bmesh.new()
    add_quad_in_bl(bm_east, (X1, Y0, Z0), (X1, Y0, Z1), (X1, Y1, Z1), (X1, Y1, Z0), (-1, 0, 0),
                   [(0, 0), (2.5, 0), (2.5, 1.6), (0, 1.6)], mat_id_by_name["room_wall_acoustic"])
    add_wall_mural_and_frame(
        bm_east,
        (3.185, 2.55, 2.05), (3.185, 2.55, -1.55), (3.185, 0.75, 2.05), (3.185, 0.75, -1.55),
        (-1, 0, 0), mat_id_by_name["mat_mural_rabbit_east"], 3.60, 1.80,
    )
    for zs in (-2.02, -1.86, -1.72, 2.26, 2.42, 2.58):
        add_box(bm_east, eng_to_bl((3.16, 1.60, zs)), (0.045, 0.045, 3.05), bevel=0.008, mat_idx=m_rib)
    create_mesh_object("Studio_Wall_East", bm_east, bl_mats, col_static, recalc_normals=False)

    # 3f. Ceiling + Overhead 3D Open Steel Box-Truss Lighting Gantry (Y=2.76..3.06) + Static Spot Yokes
    bm_arch = bmesh.new()
    add_quad_in_bl(bm_arch, (X0, Y1, Z0), (X1, Y1, Z0), (X1, Y1, Z1), (X0, Y1, Z1), (0, -1, 0),
                   [(0, 0), (3.2, 0), (3.2, 2.5), (0, 2.5)], mat_id_by_name["room_ceiling_steel"])
    for tz in (-1.25, 0.35, 1.65):
        for dy in (2.82, 3.04):
            add_cylinder(bm_arch, eng_to_bl((-2.9, dy, tz - 0.11)), eng_to_bl((2.9, dy, tz - 0.11)), 0.018, mat_idx=m_truss, segs=12)
            add_cylinder(bm_arch, eng_to_bl((-2.9, dy, tz + 0.11)), eng_to_bl((2.9, dy, tz + 0.11)), 0.018, mat_idx=m_truss, segs=12)
        for sx in range(-12, 13):
            x = sx * 0.24
            add_cylinder(bm_arch, eng_to_bl((x, 2.82, tz - 0.11)), eng_to_bl((x, 3.04, tz + 0.11)), 0.010, mat_idx=m_truss, segs=8)
            add_cylinder(bm_arch, eng_to_bl((x, 3.04, tz - 0.11)), eng_to_bl((x, 2.82, tz + 0.11)), 0.010, mat_idx=m_truss, segs=8)

    # 6 Physical Moving-Head Spotlights mounted on trusses (Static yoke + Dynamic tilted barrel with per-fixture neon lens)
    spot_specs = [
        {"name": "Spot_CyberCyan",  "pos": [-2.15, 2.74, -0.95], "color": [0.10, 0.92, 1.00], "base_target": [-1.05, 0.60, 0.55]},
        {"name": "Spot_Magenta",    "pos": [ 2.15, 2.74, -0.95], "color": [1.00, 0.16, 0.68], "base_target": [ 1.00, 0.68, -0.05]},
        {"name": "Spot_LaserGold",  "pos": [-1.50, 2.74,  1.65], "color": [1.00, 0.72, 0.18], "base_target": [-1.15, 0.58, 0.52]},
        {"name": "Spot_NeonViolet", "pos": [ 1.50, 2.74,  1.65], "color": [0.64, 0.24, 1.00], "base_target": [ 0.92, 0.72, 0.05]},
        {"name": "Spot_MintTeal",   "pos": [-0.35, 2.74,  0.35], "color": [0.14, 1.00, 0.62], "base_target": [ 0.00, 1.80, -1.15]},
        {"name": "Spot_ElectricBlue","pos":[ 0.65, 2.74,  0.35], "color": [0.22, 0.48, 1.00], "base_target": [-1.45, 0.92, -0.40]},
    ]
    for si, sp in enumerate(spot_specs):
        p = Vector(sp["pos"])
        # Dynamic spotlight barrel sits strictly BEHIND local (0,0,0) (Y_bl in [-0.16, -0.03] -> Z_eng in [+0.03, +0.16])
        # so the analytical SPOT light at (0,0,0) with radius=0.015 sits 3cm CLEAR in front of the glowing lens (zero self-shadowing!).
        add_box(bm_arch, eng_to_bl((p.x, p.y + 0.08, p.z)), (0.14, 0.14, 0.05), bevel=0.008, mat_idx=m_chrome)
        add_box(bm_arch, eng_to_bl((p.x - 0.09, p.y + 0.03, p.z)), (0.025, 0.04, 0.14), bevel=0.004, mat_idx=m_gun)
        add_box(bm_arch, eng_to_bl((p.x + 0.09, p.y + 0.03, p.z)), (0.025, 0.04, 0.14), bevel=0.004, mat_idx=m_gun)
        bm_sh = bmesh.new()
        add_cylinder(bm_sh, Vector((0, -0.17, 0)), Vector((0, -0.035, 0)), 0.064, 0.076, segs=20, mat_idx=m_gun, smooth=True)
        add_cylinder(bm_sh, Vector((0, -0.06, 0)), Vector((0, -0.032, 0)), 0.080, 0.080, segs=20, mat_idx=m_chrome, smooth=False)
        add_cylinder(bm_sh, Vector((0, -0.040, 0)), Vector((0, -0.030, 0)), 0.062, 0.062, segs=20, mat_idx=mat_id_by_name[f"Mat_SpotLens_{si:02d}"], smooth=False)
        aim_dir = (Vector(sp["base_target"]) - p).normalized()
        q_aim = look_quat_eng(aim_dir)
        reg_dyn(f"SpotHead_{si:02d}", bm_sh, bl_mats, sp["pos"], q_aim)
        rig["spotlights"].append({"idx": si, "node_name": f"SpotHead_{si:02d}", **sp})

    create_mesh_object("Studio_Ceiling_And_Trusses", bm_arch, bl_mats, col_static, recalc_normals=False)

    # =========================================================================
    # 4. INSTRUMENT 1: CONCERT AMPHITHEATER MARIMBA (40 Keys, Resonators & Launchers)
    # =========================================================================
    bm_mar_stat = bmesh.new()
    m_center = Vector((-1.10, 0.56, 0.68))
    m_radius = 0.66
    # Curved horseshoe frame rails & 4 legs on stage riser
    rail_pts_in, rail_pts_out = [], []
    for k in range(44):
        th = math.radians(196.0 + (k / 43.0) * 148.0)
        ca, sa = math.cos(th), math.sin(th)
        rail_pts_in.append(eng_to_bl((m_center.x + (m_radius - 0.11) * ca, 0.525, m_center.z + (m_radius - 0.11) * sa)))
        rail_pts_out.append(eng_to_bl((m_center.x + (m_radius + 0.11) * ca, 0.525, m_center.z + (m_radius + 0.11) * sa)))
    add_tube_path(bm_mar_stat, rail_pts_in, 0.016, segs=12, mat_idx=m_gun)
    add_tube_path(bm_mar_stat, rail_pts_out, 0.016, segs=12, mat_idx=m_gun)
    for leg_deg in (202.0, 245.0, 295.0, 338.0):
        th = math.radians(leg_deg)
        lx = m_center.x + m_radius * math.cos(th)
        lz = m_center.z + m_radius * math.sin(th)
        add_cylinder(bm_mar_stat, eng_to_bl((lx, 0.055, lz)), eng_to_bl((lx, 0.525, lz)), 0.022, 0.018, segs=14, mat_idx=m_chrome)
        add_cylinder(bm_mar_stat, eng_to_bl((lx, 0.055, lz)), eng_to_bl((lx, 0.075, lz)), 0.042, 0.032, segs=16, mat_idx=m_brass, smooth=False)

    # Rear curved brass supply manifold (compact lower profile) & front OPEN U-channel collector trough
    r_man = m_radius + 0.34
    man_pts, catch_pts_eng = [], []
    for k in range(44):
        th = math.radians(196.0 + (k / 43.0) * 148.0)
        ca, sa = math.cos(th), math.sin(th)
        if 1 <= k <= 42:
            man_pts.append(eng_to_bl((m_center.x + r_man * ca, 0.76, m_center.z + r_man * sa)))
        catch_pts_eng.append(Vector((m_center.x + 0.34 * ca, 0.315, m_center.z + 0.34 * sa)))
    add_tube_path(bm_mar_stat, man_pts, 0.025, segs=14, mat_idx=m_gun)
    add_open_u_trough(
        bm_mar_stat, catch_pts_eng, half_w=0.068, wall_t=0.008,
        m_outer=m_gun, m_lip=m_brass, m_inner=m_bore,
    )
    for post_deg in (205.0, 270.0, 335.0):
        th = math.radians(post_deg)
        px = m_center.x + r_man * math.cos(th)
        pz = m_center.z + r_man * math.sin(th)
        add_cylinder(bm_mar_stat, eng_to_bl((px, 0.055, pz)), eng_to_bl((px, 0.76, pz)), 0.021, 0.019, segs=12, mat_idx=m_gun)
        cx = m_center.x + 0.34 * math.cos(th)
        cz = m_center.z + 0.34 * math.sin(th)
        add_cylinder(bm_mar_stat, eng_to_bl((cx, 0.055, cz)), eng_to_bl((cx, 0.270, cz)), 0.018, 0.016, segs=10, mat_idx=m_chrome)

    # 3 visible open dark-bore return drain hoppers inside the trough + curved return pipes feeding back into rear manifold
    drain_angles_deg = (218.0, 270.0, 322.0)
    for da in drain_angles_deg:
        dr_dir = Vector((math.cos(math.radians(da)), 0.0, math.sin(math.radians(da))))
        d_top = m_center + dr_dir * 0.34
        d_mouth = Vector((d_top.x, 0.292, d_top.z))
        d_neck = Vector((d_top.x, 0.145, d_top.z))
        add_lathed_hollow_bell(
            bm_mar_stat, eng_to_bl(d_neck), eng_to_bl(d_mouth),
            r_neck=0.024, r_mouth=0.042, wall_t=0.004,
            m_outer=m_gun, m_bore=m_bore, m_collar=m_brass, segs=12,
        )
        p_under = Vector((m_center.x + dr_dir.x * r_man, 0.115, m_center.z + dr_dir.z * r_man))
        p_man = Vector((m_center.x + dr_dir.x * r_man, 0.76, m_center.z + dr_dir.z * r_man))
        add_curved_pipe_bezier(
            bm_mar_stat, d_neck, Vector((0.0, -1.0, 0.0)), p_under, -dr_dir,
            radius=0.018, m_pipe=m_gun, m_collar=m_chrome, steps=8, segs=8,
        )
        add_curved_pipe_bezier(
            bm_mar_stat, p_under, dr_dir, p_man, Vector((0.0, -1.0, 0.0)),
            radius=0.018, m_pipe=m_gun, m_collar=m_chrome, steps=8, segs=8,
        )

    m_wood = mat_id_by_name["Mat_Marimba_Wood"]
    for ki in range(40):
        frac = ki / 39.0
        th_deg = 200.0 + frac * 140.0
        th = math.radians(th_deg)
        rad_dir = Vector((math.cos(th), 0.0, math.sin(th)))
        key_pos = m_center + rad_dir * m_radius
        bar_len = 0.36 - 0.16 * frac  # longest bass on left, shortest treble on right
        bar_w = 0.030
        bar_h = 0.018

        # Orient key along radial direction (rot around Y so local Y_bl matches radial vector)
        yaw_y = math.atan2(-rad_dir.z, rad_dir.x)
        q_key = Quaternion(Vector((0.0, 1.0, 0.0)), yaw_y)

        # Dynamic key node centered at local (0,0,0): Rosewood bar + glowing neon strip
        bm_k = bmesh.new()
        add_box(bm_k, Vector((0, 0, 0)), (bar_len, bar_w, bar_h), bevel=0.003, mat_idx=m_wood, uv_scale=3.0)
        # Neon glow bezel rail raised cleanly 1.6mm proud along bar centerline (zero z-fighting)
        add_box(bm_k, Vector((0, 0, bar_h * 0.48)), (bar_len * 0.88, bar_w * 0.62, 0.004), bevel=0.001, mat_idx=mat_id_by_name[f"Marimba-{ki:02d}-G_glow"])
        reg_dyn(f"Marimba_Key_{ki:02d}", bm_k, bl_mats, key_pos, q_key)

        # Static Resonator Brass Pipe directly under key
        pipe_len = 0.36 - 0.22 * frac
        add_cylinder(
            bm_mar_stat,
            eng_to_bl((key_pos.x, key_pos.y - 0.03 - pipe_len, key_pos.z)),
            eng_to_bl((key_pos.x, key_pos.y - 0.03, key_pos.z)),
            0.015 - 0.003 * frac, 0.016 - 0.003 * frac, segs=12, mat_idx=m_brass,
        )

        # Compact gooseneck brass pneumatic launcher aimed in low nimble musical arc + rolling U-trough collector
        spawn_pos = m_center + rad_dir * (m_radius + 0.30) + Vector((0.0, 0.26, 0.0))
        strike_pos = key_pos + Vector((0.0, 0.028, 0.0))
        exit_pos = Vector((m_center.x + rad_dir.x * 0.34, 0.305, m_center.z + rad_dir.z * 0.34))
        nearest_da = min(drain_angles_deg, key=lambda d: abs(d - th_deg))
        d_rad = Vector((math.cos(math.radians(nearest_da)), 0.0, math.sin(math.radians(nearest_da))))
        drain_pos = Vector((m_center.x + d_rad.x * 0.34, 0.215, m_center.z + d_rad.z * 0.34))
        manifold_anchor = Vector((m_center.x + rad_dir.x * r_man, 0.76, m_center.z + rad_dir.z * r_man))

        add_pneumatic_launcher_pipe(
            bm_mar_stat, spawn_pos, strike_pos, manifold_anchor, Vector((0.0, 1.0, 0.0)),
            m_brass=m_brass, m_chrome=m_chrome, m_gun=m_gun, m_bore=m_bore,
            flight_sec=11.0 / 30.0, r_pipe=0.010, r_mouth=0.025, bell_len=0.065, sleeve_len=0.072,
            segs_bell=10, segs_tube=7,
        )

        rig["marimba"]["keys"].append({
            "idx": ki,
            "node_name": f"Marimba_Key_{ki:02d}",
            "center": [round(float(x), 5) for x in m_center],
            "key_ang_rad": round(float(th), 6),
            "drain_ang_rad": round(float(math.radians(nearest_da)), 6),
            "spawn_pos": [round(float(x), 5) for x in spawn_pos],
            "strike_pos": [round(float(x), 5) for x in strike_pos],
            "exit_pos": [round(float(x), 5) for x in exit_pos],
            "drain_pos": [round(float(x), 5) for x in drain_pos],
        })

    create_mesh_object("Marimba_Static_Frame_And_Launchers", bm_mar_stat, bl_mats, col_static)

    # =========================================================================
    # 5. INSTRUMENT 2: ORBITAL MONORAIL VIBRAPHONE (Arched Twin Rail + 60 Bold LED Carts & Bars)
    # =========================================================================
    bm_mr_stat = bmesh.new()
    mr_z = -0.98
    mr_half_x = 2.15
    mr_arch_y0 = 1.78
    mr_arch_drop = 0.14

    def monorail_arch_y(x: float) -> float:
        return mr_arch_y0 - mr_arch_drop * ((x / mr_half_x) ** 2)

    rail_front, rail_back = [], []
    for k in range(65):
        s = -1.0 + 2.0 * (k / 64.0)
        x = s * mr_half_x
        y = monorail_arch_y(x)
        rail_front.append(eng_to_bl((x, y, mr_z + 0.062)))
        rail_back.append(eng_to_bl((x, y, mr_z - 0.062)))
        if k % 5 == 0:
            add_cylinder(bm_mr_stat, eng_to_bl((x, y, mr_z - 0.062)), eng_to_bl((x, y, mr_z + 0.062)), 0.009, mat_idx=m_gun, segs=8)
    add_tube_path(bm_mr_stat, rail_front, 0.016, segs=12, mat_idx=m_chrome)
    add_tube_path(bm_mr_stat, rail_back, 0.016, segs=12, mat_idx=m_chrome)
    # 4 heavy architectural steel support pylons anchored into stage & back wall
    for px in (-2.05, -0.82, 0.82, 2.05):
        py = monorail_arch_y(px)
        add_cylinder(bm_mr_stat, eng_to_bl((px, 0.055, mr_z)), eng_to_bl((px, py - 0.025, mr_z)), 0.030, 0.024, segs=16, mat_idx=m_gun)
        add_cylinder(bm_mr_stat, eng_to_bl((px, py - 0.14, -2.18)), eng_to_bl((px, py, mr_z)), 0.019, 0.016, segs=12, mat_idx=m_truss)

    # PathVibe Hero Center Cannon Pedestal & Hollow Rear Flared Collector Funnel
    pv_spawn = Vector((0.0, 1.38, -0.52))
    pv_strike = Vector((0.0, 1.855, -0.98))
    pv_exit = Vector((0.0, 1.30, -1.46))
    add_cylinder(bm_mr_stat, eng_to_bl((0.0, 0.055, -0.34)), eng_to_bl((0.0, 1.08, -0.34)), 0.038, 0.028, segs=16, mat_idx=m_gun)
    add_cylinder(bm_mr_stat, eng_to_bl((-0.075, 0.055, -0.34)), eng_to_bl((0.075, 0.055, -0.34)), 0.032, mat_idx=m_brass, segs=12)
    add_pneumatic_launcher_pipe(
        bm_mr_stat, pv_spawn, pv_strike, Vector((0.0, 1.06, -0.34)), Vector((0.0, 1.0, 0.0)),
        m_brass=m_brass, m_chrome=m_chrome, m_gun=m_gun, m_bore=m_bore,
        flight_sec=12.0 / 30.0, r_pipe=0.022, r_mouth=0.046, bell_len=0.145, sleeve_len=0.165,
        segs_bell=18, segs_tube=12,
    )
    add_hollow_catcher_funnel(
        bm_mr_stat, pv_exit, Vector((0.0, 0.055, -1.50)),
        m_gun=m_gun, m_brass=m_brass, m_chrome=m_chrome, m_bore=m_bore,
        r_mouth=0.074, r_neck=0.026, segs_bell=16, segs_tube=10,
    )
    create_mesh_object("OrbitalVibe_Rail_And_Cannon", bm_mr_stat, bl_mats, col_static)

    # 60 Bold Twin-Bogie Carriages (brass bumpers + glowing cyan LED side rails + large wheels) & Sounding Bars
    m_vibe = mat_id_by_name["Mat_Chronos_Vibe_Horn"]
    m_mr_led = mat_id_by_name["Mat_MonoRail_LED"]
    for ci in range(60):
        bm_c = bmesh.new()
        add_box(bm_c, eng_to_bl((0.0, -0.014, 0.0)), (0.13, 0.145, 0.046), bevel=0.004, mat_idx=m_gun)
        for sx in (-1.0, 1.0):
            add_box(bm_c, eng_to_bl((sx * 0.068, -0.014, 0.0)), (0.012, 0.135, 0.036), bevel=0.002, mat_idx=m_brass)
        for sz in (-1.0, 1.0):
            add_box(bm_c, eng_to_bl((0.0, -0.012, sz * 0.074)), (0.11, 0.008, 0.014), bevel=0.001, mat_idx=m_mr_led)
        for wx in (-0.044, 0.044):
            for wz in (-0.062, 0.062):
                add_cylinder(bm_c, eng_to_bl((wx, 0.0, wz - 0.014)), eng_to_bl((wx, 0.0, wz + 0.014)), 0.024, segs=16, mat_idx=m_chrome)
        reg_dyn(f"MonoRail_Cart_{ci:02d}", bm_c, bl_mats, (0.0, -2.0, -2.0))

        # Bold Sounding Vibraphone Bar with glowing cyan center inlay + twin hanging brass resonators
        bm_b = bmesh.new()
        add_box(bm_b, Vector((0, 0, 0)), (0.072, 0.28, 0.024), bevel=0.003, mat_idx=m_vibe)
        add_box(bm_b, Vector((0.0, 0.0, 0.013)), (0.026, 0.24, 0.005), bevel=0.001, mat_idx=m_mr_led)
        for ry in (-0.055, 0.055):
            add_cylinder(bm_b, Vector((0.0, ry, -0.037)), Vector((0.0, ry, -0.010)), 0.014, 0.014, segs=12, mat_idx=m_brass)
        reg_dyn(f"MonoRail_Bar_{ci:02d}", bm_b, bl_mats, (0.0, -2.0, -2.0))
        rig["monorail"]["carts"].append({"idx": ci, "cart_node": f"MonoRail_Cart_{ci:02d}", "bar_node": f"MonoRail_Bar_{ci:02d}"})

    rig["monorail"]["mr_z"] = mr_z
    rig["monorail"]["arch_y0"] = mr_arch_y0
    rig["monorail"]["arch_drop"] = mr_arch_drop
    rig["monorail"]["half_x"] = mr_half_x
    rig["monorail"]["spawn_pos"] = [round(float(x), 5) for x in pv_spawn]
    rig["monorail"]["strike_pos"] = [round(float(x), 5) for x in pv_strike]
    rig["monorail"]["exit_pos"] = [round(float(x), 5) for x in pv_exit]

    # =========================================================================
    # 6. INSTRUMENT 3: LEFT WING BASS HARP & TWIN-DRUM TOWERS (4 Triple-Bass Bays)
    # =========================================================================
    bm_tb_stat = bmesh.new()
    tb_drumhead = mat_id_by_name["Mat_Base_Drumhead"]
    for bi in range(4):
        bz = -1.05 + bi * 0.44
        bx = -2.46 + bi * 0.04
        bay_yaw = math.radians(-26.0)
        inward = Vector((math.cos(bay_yaw), 0.0, -math.sin(bay_yaw))).normalized()  # pointing toward stage center-front!
        tang_z = Vector((math.sin(bay_yaw), 0.0, math.cos(bay_yaw))).normalized()
        q_bay = Quaternion(Vector((0.0, 1.0, 0.0)), -bay_yaw)
        bay_rot_bl = C_MAT4.inverted() @ q_bay.to_matrix().to_4x4() @ C_MAT4

        # Harp vertical frame tower & 4 gleaming steel bass strings
        base_pt = Vector((bx, 0.055, bz))
        add_cylinder(bm_tb_stat, eng_to_bl(base_pt - tang_z * 0.14), eng_to_bl(base_pt - tang_z * 0.14 + Vector((0, 1.62, 0))), 0.020, 0.016, segs=12, mat_idx=m_gun)
        add_cylinder(bm_tb_stat, eng_to_bl(base_pt + tang_z * 0.14), eng_to_bl(base_pt + tang_z * 0.14 + Vector((0, 1.62, 0))), 0.020, 0.016, segs=12, mat_idx=m_gun)
        add_cylinder(bm_tb_stat, eng_to_bl(base_pt - tang_z * 0.15 + Vector((0, 1.60, 0))), eng_to_bl(base_pt + tang_z * 0.15 + Vector((0, 1.60, 0))), 0.022, segs=12, mat_idx=m_brass)
        for si in range(4):
            s_off = (-0.09 + si * 0.06) * tang_z
            add_cylinder(bm_tb_stat, eng_to_bl(base_pt + s_off + Vector((0, 0.50, 0))), eng_to_bl(base_pt + s_off + Vector((0, 1.60, 0))), 0.0025, segs=8, mat_idx=m_chrome)

        # Angled curved brass gooseneck cannon rising from top harp crossbar + hollow lower catcher funnel
        spawn_p = base_pt + inward * 0.10 + Vector((0.0, 1.56, 0.0))
        slab_center = base_pt + inward * 0.24 + Vector((0.0, 1.08 + bi * 0.03, 0.0))
        drum_center = base_pt + inward * 0.56 + Vector((0.0, 0.36, 0.0))
        exit_p = base_pt + inward * 0.78 + Vector((0.0, 0.16, 0.0))
        hit1_p = slab_center + inward * 0.04 + Vector((0, 0.03, 0))

        add_pneumatic_launcher_pipe(
            bm_tb_stat, spawn_p, hit1_p, base_pt + Vector((0.0, 1.60, 0.0)), inward,
            m_brass=m_brass, m_chrome=m_chrome, m_gun=m_gun, m_bore=m_bore,
            flight_sec=0.66, r_pipe=0.015, r_mouth=0.034, bell_len=0.088, sleeve_len=0.095,
            segs_bell=12, segs_tube=8,
        )
        add_hollow_catcher_funnel(
            bm_tb_stat, exit_p, Vector((exit_p.x, 0.055, exit_p.z)),
            m_gun=m_gun, m_brass=m_brass, m_chrome=m_chrome, m_bore=m_bore,
            r_mouth=0.062, r_neck=0.022, segs_bell=12, segs_tube=8,
        )
        # Drum mounting stand
        add_cylinder(bm_tb_stat, eng_to_bl(Vector((drum_center.x, 0.055, drum_center.z))), eng_to_bl(drum_center - Vector((0, 0.08, 0))), 0.026, 0.022, segs=14, mat_idx=m_chrome)

        # Dynamic Slab_bi & Drum_bi (local (0,0,0) at center)
        bm_sl = bmesh.new()
        add_box(bm_sl, Vector((0, 0, 0)), (0.20, 0.22, 0.026), rot_bl=Matrix.Rotation(math.radians(-30.0), 4, "Y"), bevel=0.004, mat_idx=m_wood)
        reg_dyn(f"Triple_Slab_{bi:02d}", bm_sl, bl_mats, slab_center, q_bay)

        bm_dr = bmesh.new()
        add_cylinder(bm_dr, Vector((0, 0, -0.10)), Vector((0, 0, 0.04)), 0.145, 0.145, segs=28, mat_idx=m_gun, smooth=True)
        add_cylinder(bm_dr, Vector((0, 0, 0.036)), Vector((0, 0, 0.048)), 0.138, 0.138, segs=28, mat_idx=tb_drumhead, uv_radial_caps=True, smooth=False)
        add_cylinder(bm_dr, Vector((0, 0, 0.032)), Vector((0, 0, 0.052)), 0.152, 0.152, segs=28, cap_ends=False, mat_idx=m_chrome, smooth=True)
        for li in range(6):
            a = 2.0 * math.pi * li / 6.0
            add_box(bm_dr, Vector((0.15 * math.cos(a), 0.15 * math.sin(a), -0.02)), (0.016, 0.016, 0.085), bevel=0.002, mat_idx=m_chrome)
        reg_dyn(f"Triple_Drum_{bi:02d}", bm_dr, bl_mats, drum_center, q_bay)

        rig["triple_bass_bays"].append({
            "bay": bi,
            "slab_node": f"Triple_Slab_{bi:02d}",
            "drum_node": f"Triple_Drum_{bi:02d}",
            "spawn_pos": [round(float(x), 5) for x in spawn_p],
            "hit1_slab_pos": [round(float(x), 5) for x in (slab_center + inward * 0.04 + Vector((0, 0.03, 0)))],
            "hit2_drum_pos": [round(float(x), 5) for x in (drum_center + Vector((0, 0.072, 0)))],
            "exit_pos": [round(float(x), 5) for x in exit_p],
        })

    create_mesh_object("TripleBass_Harps_And_Funnels", bm_tb_stat, bl_mats, col_static)

    # =========================================================================
    # 7. INSTRUMENT 4: CENTERPIECE CYBER-ACOUSTIC DRUM MATRIX (Kick + Snare + 5 Toms + 2 Cymbals + Turret)
    # =========================================================================
    bm_dm_stat = bmesh.new()

    # Rear curved Percussion Pneumatic Manifold Arch behind drum kit (anchored cleanly to stage plinth Y=0.055)
    perc_arch_pts = []
    for k in range(25):
        u = k / 24.0
        px = 0.02 + u * 2.02
        pz = -0.68 - 0.16 * math.sin(u * math.pi)
        py = 1.84 + 0.12 * math.sin(u * math.pi)
        perc_arch_pts.append(eng_to_bl((px, py, pz)))
    add_tube_path(bm_dm_stat, perc_arch_pts, 0.028, segs=12, mat_idx=m_gun)
    for ax, az in ((0.08, -0.68), (1.03, -0.84), (2.00, -0.68)):
        add_cylinder(bm_dm_stat, eng_to_bl((ax, 0.055, az)), eng_to_bl((ax, 1.94, az)), 0.024, 0.020, segs=12, mat_idx=m_truss)

    def perc_manifold_anchor(x_eng: float) -> Vector:
        u = max(0.0, min(1.0, (x_eng - 0.02) / 2.02))
        return Vector((0.02 + u * 2.02, 1.84 + 0.12 * math.sin(u * math.pi), -0.68 - 0.16 * math.sin(u * math.pi)))

    def build_drum_unit(
        dyn_name: str,
        rig_key: str,
        center_eng: Vector,
        head_normal_eng: Vector,
        radius: float,
        depth: float,
        lug_count: int,
        spawn_pos_eng: Vector,
        exit_pos_eng: Vector,
        launcher_anchor_eng: Vector,
        launcher_anchor_dir_eng: Vector,
        build_stand_base: bool = True,
        flight_sec: float = 0.44,
        r_pipe: float = 0.017,
        r_mouth: float = 0.038,
    ):
        """Build multi-material detailed drum at local (0,0,0) rotated so local +Y_eng (Blender +Z_bl) faces head_normal_eng!"""
        ny = head_normal_eng.normalized()
        up_ref = Vector((0.0, 1.0, 0.0)) if abs(ny.y) < 0.9 else Vector((0.0, 0.0, 1.0))
        nx = up_ref.cross(ny).normalized()
        nz = nx.cross(ny).normalized()
        q_eng = Matrix(((nx.x, ny.x, nz.x), (nx.y, ny.y, nz.y), (nx.z, ny.z, nz.z))).to_quaternion().normalized()

        bm_d = bmesh.new()
        add_cylinder(bm_d, Vector((0, 0, -depth * 0.5)), Vector((0, 0, depth * 0.5 - 0.01)), radius, radius, segs=32, mat_idx=m_gun, smooth=True)
        add_cylinder(bm_d, Vector((0, 0, depth * 0.5 - 0.01)), Vector((0, 0, depth * 0.5 + 0.004)), radius * 0.96, radius * 0.96, segs=32, mat_idx=tb_drumhead, uv_radial_caps=True, smooth=False)
        for zf in (-depth * 0.5, depth * 0.5):
            add_cylinder(bm_d, Vector((0, 0, zf - 0.014)), Vector((0, 0, zf + 0.012)), radius * 1.04, radius * 1.04, segs=32, cap_ends=False, mat_idx=m_chrome)
        for li in range(lug_count):
            a = 2.0 * math.pi * li / lug_count
            add_box(bm_d, Vector(((radius + 0.012) * math.cos(a), (radius + 0.012) * math.sin(a), 0.0)), (0.018, 0.018, depth * 0.88), bevel=0.003, mat_idx=m_chrome)

        reg_dyn(dyn_name, bm_d, bl_mats, center_eng, q_eng)

        if build_stand_base:
            add_cylinder(bm_dm_stat, eng_to_bl((center_eng.x, 0.055, center_eng.z)), eng_to_bl(center_eng - ny * 0.04), 0.024, 0.020, segs=14, mat_idx=m_chrome)

        strike_p = center_eng + ny * (depth * 0.5 + 0.026)
        add_pneumatic_launcher_pipe(
            bm_dm_stat, spawn_pos_eng, strike_p, launcher_anchor_eng, launcher_anchor_dir_eng,
            m_brass=m_brass, m_chrome=m_chrome, m_gun=m_gun, m_bore=m_bore,
            flight_sec=flight_sec, r_pipe=r_pipe, r_mouth=r_mouth, bell_len=0.115, sleeve_len=0.135,
            segs_bell=14, segs_tube=8,
        )
        add_hollow_catcher_funnel(
            bm_dm_stat, exit_pos_eng, Vector((exit_pos_eng.x, 0.055, exit_pos_eng.z)),
            m_gun=m_gun, m_brass=m_brass, m_chrome=m_chrome, m_bore=m_bore,
            r_mouth=max(0.058, r_mouth * 1.45), r_neck=max(0.022, r_pipe * 1.2), segs_bell=14, segs_tube=8,
        )

        rig["percussion"]["targets"][rig_key] = {
            "node_name": dyn_name,
            "spawn_pos": [round(float(x), 5) for x in spawn_pos_eng],
            "strike_pos": [round(float(x), 5) for x in strike_p],
            "exit_pos": [round(float(x), 5) for x in exit_pos_eng],
            "stand_pivot": [round(float(x), 5) for x in center_eng],
        }

    # 7a. Giant Centerpiece Bass Drum (high-velocity floor-cradled heavy cannon + hollow collector)
    bd_c = Vector((1.05, 0.56, -0.05))
    bd_nrm = Vector((-math.sin(math.radians(22.0)), 0.06, math.cos(math.radians(22.0)))).normalized()
    for sgn in (-1.0, 1.0):
        foot = bd_c + Vector((sgn * 0.26, -0.50, sgn * 0.08))
        add_cylinder(bm_dm_stat, eng_to_bl((foot.x, 0.055, foot.z)), eng_to_bl(bd_c + Vector((sgn * 0.20, -0.18, sgn * 0.06))), 0.022, 0.018, segs=14, mat_idx=m_chrome)
    bd_spawn = bd_c + bd_nrm * 1.18 + Vector((0, -0.06, 0))
    bd_ped = Vector((bd_spawn.x - bd_nrm.x * 0.26, 0.055, bd_spawn.z - bd_nrm.z * 0.26))
    add_cylinder(bm_dm_stat, eng_to_bl(bd_ped), eng_to_bl(Vector((bd_ped.x, 0.40, bd_ped.z))), 0.028, 0.024, segs=14, mat_idx=m_truss)
    build_drum_unit(
        "Drum_Kick_BD", "Arm_BD-Heads:b000", bd_c, bd_nrm, radius=0.34, depth=0.38, lug_count=10,
        spawn_pos_eng=bd_spawn,
        exit_pos_eng=bd_c + bd_nrm * 0.44 + Vector((0, -0.34, 0)),
        launcher_anchor_eng=Vector((bd_ped.x, 0.38, bd_ped.z)),
        launcher_anchor_dir_eng=Vector((0.0, 1.0, 0.0)),
        build_stand_base=False, flight_sec=11.0 / 30.0, r_pipe=0.022, r_mouth=0.048,
    )

    # 7b. Primary Concert Snare (high-arc snap launcher)
    sn_c = Vector((0.46, 0.78, 0.24))
    sn_nrm = Vector((-0.26, 0.90, 0.34)).normalized()
    build_drum_unit(
        "Drum_Snare", "Arm_Tom-Heads02:b001", sn_c, sn_nrm, radius=0.175, depth=0.15, lug_count=8,
        spawn_pos_eng=sn_c + Vector((-0.34, 0.78, -0.46)),
        exit_pos_eng=sn_c + Vector((-0.18, -0.34, 0.30)),
        launcher_anchor_eng=perc_manifold_anchor(sn_c.x - 0.15),
        launcher_anchor_dir_eng=Vector((0.0, 0.3, 0.95)),
        flight_sec=12.0 / 30.0, r_pipe=0.019, r_mouth=0.042,
    )

    # 7c. 5 Stepped Concert Toms arranged in ascending arc behind/above Kick & Snare
    tom_specs = [
        ("Drum_Tom_41", "Arm_Tom-Heads02:b000", Vector((1.68, 0.88, -0.02)), Vector((-0.34, 0.88, 0.32)), 0.165, 0.24),
        ("Drum_Tom_37", "Arm_BD-Heads:b001",     Vector((1.44, 1.06, -0.30)), Vector((-0.24, 0.88, 0.40)), 0.150, 0.21),
        ("Drum_Tom_45", "Arm_BD-Heads:b002",     Vector((1.12, 1.18, -0.44)), Vector((-0.08, 0.88, 0.46)), 0.138, 0.18),
        ("Drum_Tom_47", "Arm_BD-Heads:b004",     Vector((0.80, 1.16, -0.42)), Vector(( 0.04, 0.88, 0.46)), 0.125, 0.16),
        ("Drum_Tom_48", "Arm_BD-Heads:b005",     Vector((0.52, 1.04, -0.28)), Vector(( 0.14, 0.86, 0.48)), 0.115, 0.14),
    ]
    for tname, rkey, tc, tn, trad, tdep in tom_specs:
        add_cylinder(bm_dm_stat, eng_to_bl((tc.x, 0.055, tc.z - 0.18)), eng_to_bl((tc.x, tc.y - 0.05, tc.z - 0.14)), 0.020, 0.018, segs=12, mat_idx=m_gun)
        add_cylinder(bm_dm_stat, eng_to_bl((tc.x, tc.y - 0.05, tc.z - 0.14)), eng_to_bl(tc), 0.015, mat_idx=m_chrome)
        build_drum_unit(
            tname, rkey, tc, tn.normalized(), radius=trad, depth=tdep, lug_count=6,
            spawn_pos_eng=tc + Vector((0.0, 0.72, -0.44)),
            exit_pos_eng=tc + tn.normalized() * 0.26 + Vector((0.0, -0.34, 0.26)),
            launcher_anchor_eng=perc_manifold_anchor(tc.x),
            launcher_anchor_dir_eng=Vector((0.0, 0.3, 0.95)),
            build_stand_base=False, flight_sec=13.0 / 30.0, r_pipe=0.018, r_mouth=0.040,
        )

    # 7d. 2 Lathed Spun-Bronze Cymbals on Tripod Boom Stands (local (0,0,0) = stand sleeve pivot!)
    m_cym = mat_id_by_name["Mat_Cymbal_Bronze"]
    cym_specs = [
        ("Drum_Cym_Crash", "Arm_Cym-Crash01:b000", Vector((0.36, 1.38, -0.24)), 0.24, Vector((0.18, 0.02, 0.14))),
        ("Drum_Cym_Ride",  "Arm_Cym-Crash02:b000", Vector((1.92, 1.28,  0.04)), 0.26, Vector((-0.18, 0.02, 0.14))),
    ]
    for cname, rkey, cc, crad, hit_off in cym_specs:
        bm_cm = bmesh.new()
        add_lathed_cymbal(bm_cm, crad, mat_idx=m_cym)
        add_cylinder(bm_cm, Vector((0, 0, -0.015)), Vector((0, 0, 0.028)), 0.010, 0.008, segs=12, mat_idx=m_chrome)
        reg_dyn(cname, bm_cm, bl_mats, cc)
        add_cylinder(bm_dm_stat, eng_to_bl((cc.x, 0.16, cc.z)), eng_to_bl((cc.x, cc.y - 0.015, cc.z)), 0.018, 0.012, segs=14, mat_idx=m_chrome)
        for ta in range(3):
            a = 2.0 * math.pi * ta / 3.0
            add_cylinder(bm_dm_stat, eng_to_bl((cc.x, 0.22, cc.z)), eng_to_bl((cc.x + 0.18 * math.cos(a), 0.055, cc.z + 0.18 * math.sin(a))), 0.012, segs=10, mat_idx=m_gun)
        sp_c = cc + hit_off + Vector((0.0, 0.56, -0.30))
        st_c = cc + hit_off
        ex_c = cc + hit_off + Vector((0.08, -0.44, 0.24))
        add_pneumatic_launcher_pipe(
            bm_dm_stat, sp_c, st_c, perc_manifold_anchor(sp_c.x), Vector((0.0, 0.4, 0.9)),
            m_brass=m_brass, m_chrome=m_chrome, m_gun=m_gun, m_bore=m_bore,
            flight_sec=14.0 / 30.0, r_pipe=0.016, r_mouth=0.036, bell_len=0.105, sleeve_len=0.115,
            segs_bell=12, segs_tube=8,
        )
        add_hollow_catcher_funnel(
            bm_dm_stat, ex_c, Vector((ex_c.x, 0.055, ex_c.z)),
            m_gun=m_gun, m_brass=m_brass, m_chrome=m_chrome, m_bore=m_bore,
            r_mouth=0.055, r_neck=0.021, segs_bell=12, segs_tube=8,
        )
        rig["percussion"]["targets"][rkey] = {
            "node_name": cname,
            "spawn_pos": [round(float(x), 5) for x in sp_c],
            "strike_pos": [round(float(x), 5) for x in st_c],
            "exit_pos": [round(float(x), 5) for x in ex_c],
            "stand_pivot": [round(float(x), 5) for x in cc],
        }

    # 7e. Rotating Precision Percussion Turret (Woodblock +pi/2 <-> Hi-Hat -pi/2 facing +X striker!)
    turret_c = Vector((0.14, 0.78, -0.08))
    turret_r = 0.20
    add_cylinder(bm_dm_stat, eng_to_bl((turret_c.x, 0.055, turret_c.z)), eng_to_bl((turret_c.x, turret_c.y - 0.03, turret_c.z)), 0.042, 0.026, segs=20, mat_idx=m_gun)
    rot_strike = turret_c + Vector((turret_r, 0.028, 0.0))
    rot_spawn = rot_strike + Vector((0.04, 0.44, -0.22))
    rot_exit = rot_strike + Vector((0.06, -0.34, 0.24))
    add_pneumatic_launcher_pipe(
        bm_dm_stat, rot_spawn, rot_strike, perc_manifold_anchor(rot_spawn.x), Vector((0.0, 0.4, 0.9)),
        m_brass=m_brass, m_chrome=m_chrome, m_gun=m_gun, m_bore=m_bore,
        flight_sec=0.60, r_pipe=0.013, r_mouth=0.030, bell_len=0.088, sleeve_len=0.10,
        segs_bell=12, segs_tube=8,
    )
    add_hollow_catcher_funnel(
        bm_dm_stat, rot_exit, Vector((rot_exit.x, 0.055, rot_exit.z)),
        m_gun=m_gun, m_brass=m_brass, m_chrome=m_chrome, m_bore=m_bore,
        r_mouth=0.050, r_neck=0.020, segs_bell=12, segs_tube=8,
    )

    # Dynamic 4-arm crossbar rotating around turret_c vertical +Y axis (local (0,0,0) at turret_c!)
    bm_tur = bmesh.new()
    add_cylinder(bm_tur, Vector((0, 0, -0.03)), Vector((0, 0, 0.04)), 0.045, 0.045, segs=20, mat_idx=m_brass)
    add_cylinder(bm_tur, eng_to_bl((-turret_r, 0, 0)), eng_to_bl((turret_r, 0, 0)), 0.014, segs=12, mat_idx=m_chrome)
    add_cylinder(bm_tur, eng_to_bl((0, 0, -turret_r)), eng_to_bl((0, 0, turret_r)), 0.014, segs=12, mat_idx=m_chrome)
    # Side counterweights at +/-X
    for sx in (-turret_r, turret_r):
        add_cylinder(bm_tur, eng_to_bl((sx, -0.015, 0)), eng_to_bl((sx, 0.015, 0)), 0.035, 0.035, segs=16, mat_idx=m_gun)
    # Twin Woodblocks on +Z_eng arm (so R_y(+pi/2) @ [0,0,+r] = [+r,0,0] facing striker!)
    add_box(bm_tur, eng_to_bl((0.0, 0.01, turret_r)), (0.095, 0.055, 0.040), bevel=0.004, mat_idx=m_wood)
    add_box(bm_tur, eng_to_bl((0.0, 0.02, turret_r - 0.04)), (0.075, 0.042, 0.034), bevel=0.004, mat_idx=m_wood)
    # Twin Spun-Bronze Hi-Hat Cymbal Pair on -Z_eng arm (so R_y(-pi/2) @ [0,0,-r] = [+r,0,0] facing striker!)
    for hy in (-0.012, 0.014):
        bm_hh = bmesh.new()
        add_lathed_cymbal(bm_hh, 0.115, mat_idx=m_cym)
        bmesh.ops.translate(bm_hh, vec=eng_to_bl((0.0, hy, -turret_r)), verts=bm_hh.verts)
        _merge_bmesh(bm_tur, bm_hh)
        bm_hh.free()

    # Verify exact quaternion rotation math before saving!
    q_wb = Quaternion(Vector((0, 1, 0)), +0.5 * math.pi)
    q_hh = Quaternion(Vector((0, 1, 0)), -0.5 * math.pi)
    assert (q_wb @ Vector((0, 0, turret_r)) - Vector((turret_r, 0, 0))).length < 1e-5
    assert (q_hh @ Vector((0, 0, -turret_r)) - Vector((turret_r, 0, 0))).length < 1e-5

    reg_dyn("Drum_Turret", bm_tur, bl_mats, turret_c)
    rig["percussion"]["drumcycle_bones"] = ["Drum_Turret"]
    rig["percussion"]["targets"]["Arm_DrumCycle-BaseCyl04:b015"] = {
        "node_name": "Drum_Turret",
        "spawn_pos": [round(float(x), 5) for x in rot_spawn],
        "strike_pos": [round(float(x), 5) for x in rot_strike],
        "exit_pos": [round(float(x), 5) for x in rot_exit],
        "stand_pivot": [round(float(x), 5) for x in turret_c],
    }

    create_mesh_object("DrumMatrix_Static_Hardware", bm_dm_stat, bl_mats, col_static)

    # =========================================================================
    # 8. INSTRUMENT 5: SUSPENDED TUBULAR CHIME CHANDELIER (TBells, 10 Chimes)
    # =========================================================================
    bm_tbells_stat = bmesh.new()
    tb_arc_pts = []
    for k in range(21):
        u = k / 20.0
        tx = -1.58 + u * 1.04
        tz = -0.52 - 0.14 * math.sin(u * math.pi)
        tb_arc_pts.append(eng_to_bl((tx, 2.50, tz)))
    add_tube_path(bm_tbells_stat, tb_arc_pts, 0.022, segs=14, mat_idx=m_chrome)
    # Ceiling hanger struts to Y=3.20 ceiling
    for sx in (-1.52, -1.06, -0.60):
        add_cylinder(bm_tbells_stat, eng_to_bl((sx, 2.50, -0.58)), eng_to_bl((sx, 3.20, -0.58)), 0.014, segs=10, mat_idx=m_truss)

    # Overhead brass pneumatic header bar behind chimes & chrome collector rail in front (both anchored cleanly!)
    add_cylinder(bm_tbells_stat, eng_to_bl((-1.60, 2.48, -0.94)), eng_to_bl((-0.52, 2.48, -0.94)), 0.018, mat_idx=m_brass, segs=12)
    add_cylinder(bm_tbells_stat, eng_to_bl((-1.60, 2.02, -0.26)), eng_to_bl((-0.52, 2.02, -0.26)), 0.014, mat_idx=m_chrome, segs=12)
    for sx in (-1.56, -0.56):
        add_cylinder(bm_tbells_stat, eng_to_bl((sx, 2.48, -0.94)), eng_to_bl((sx, 3.20, -0.94)), 0.012, segs=8, mat_idx=m_truss)
        add_cylinder(bm_tbells_stat, eng_to_bl((sx, 2.02, -0.26)), eng_to_bl((sx, 2.50, -0.56)), 0.011, segs=8, mat_idx=m_chrome)

    for bi in range(10):
        u = bi / 9.0
        tx = -1.52 + u * 0.92
        tz = -0.52 - 0.14 * math.sin(u * math.pi)
        pivot_top = Vector((tx, 2.46, tz))
        tube_len = 1.08 - 0.44 * u
        # Curved J-bend brass striker pipe from overhead header & hollow front recovery cup on chrome collector rail
        sp_b = pivot_top + Vector((0.0, -0.10, -0.34))
        st_b = pivot_top + Vector((0.0, -0.18, -0.025))
        ex_b = pivot_top + Vector((0.0, -0.32, +0.30))
        add_pneumatic_launcher_pipe(
            bm_tbells_stat, sp_b, st_b, Vector((tx, 2.48, -0.94)), Vector((0.0, -0.5, 0.86)),
            m_brass=m_brass, m_chrome=m_chrome, m_gun=m_gun, m_bore=m_bore,
            flight_sec=0.50, r_pipe=0.012, r_mouth=0.026, bell_len=0.072, sleeve_len=0.082,
            segs_bell=10, segs_tube=7,
        )
        add_hollow_catcher_funnel(
            bm_tbells_stat, ex_b, Vector((tx, 2.02, -0.26)),
            m_gun=m_gun, m_brass=m_brass, m_chrome=m_chrome, m_bore=m_bore,
            r_mouth=0.044, r_neck=0.016, segs_bell=10, segs_tube=7,
        )

        # Dynamic Chime Tube centered at TOP HOOK (local (0,0,0)), hanging down -Z in Blender!
        bm_ch = bmesh.new()
        add_cylinder(bm_ch, Vector((0, 0, -tube_len)), Vector((0, 0, -0.01)), 0.021, 0.021, segs=18, mat_idx=m_brass)
        add_cylinder(bm_ch, Vector((0, 0, -0.015)), Vector((0, 0, 0.025)), 0.008, 0.008, segs=10, mat_idx=m_chrome)
        reg_dyn(f"TBell_{bi:02d}", bm_ch, bl_mats, pivot_top)

        rig["tubular_bells"]["bells"].append({
            "idx": bi,
            "node_name": f"TBell_{bi:02d}",
            "nozzle_pos": [round(float(x), 5) for x in sp_b],
            "strike_pos": [round(float(x), 5) for x in st_b],
            "exit_pos": [round(float(x), 5) for x in ex_b],
            "top_pivot": [round(float(x), 5) for x in pivot_top],
        })

    create_mesh_object("TBells_Overhead_Frame_And_Nozzles", bm_tbells_stat, bl_mats, col_static)

    # =========================================================================
    # 9. 6 DYNAMIC METAL BALL POOLS (200 instrument-scaled spheres)
    # =========================================================================
    m_b_chrome = mat_id_by_name["Mat_Chrome_Ball"]
    m_b_copper = mat_id_by_name["Mat_Copper_Ball"]
    pool_defs = [
        ("marimba",  "Ball_Marimba",  40, m_b_copper, 0.020),
        ("pathvibe", "Ball_PathVibe", 40, m_b_chrome, 0.025),
        ("triple",   "Ball_Triple",   40, m_b_chrome, 0.025),
        ("perc",     "Ball_Perc",     40, m_b_copper, 0.031),
        ("perc_rot", "Ball_PercRot",  20, m_b_chrome, 0.023),
        ("tbells",   "Ball_TBells",   20, m_b_copper, 0.024),
    ]
    for pkey, prefix, count, bmat, bradius in pool_defs:
        for i in range(count):
            bm_ball = bmesh.new()
            bmesh.ops.create_uvsphere(bm_ball, u_segments=20, v_segments=12, radius=bradius)
            uv_b = bm_ball.loops.layers.uv.verify()
            for f in bm_ball.faces:
                f.material_index = bmat
                f.smooth = True
                for lp in f.loops:
                    v = lp.vert.co
                    lp[uv_b].uv = (math.atan2(v.y, v.x) / (2.0 * math.pi) + 0.5, v.z / (2.0 * bradius) + 0.5)
            bname = f"{prefix}_{i:02d}"
            reg_dyn(bname, bm_ball, bl_mats, (0.0, -2.0, -2.0))
            rig["balls"][pkey].append(bname)

    # =========================================================================
    # 10. PACK & EXPORT meshes.bin, materials_base.json, chronos_studio.blend, chronos_rig.json
    # =========================================================================
    bpy.context.view_layer.update()

    all_nodes_meta = []
    node_idx_by_name = {}
    vis_tracks = []
    dyn_obj_set = {nm: obj for nm, obj in dynamic_objs}

    for di, (nm, obj) in enumerate(dynamic_objs):
        ni = len(all_nodes_meta)
        node_idx_by_name[nm] = ni
        vid = len(vis_tracks)
        vis_tracks.append(nm)
        pos, quat_xyzw, scl = bl_mat_to_eng_trs(obj.matrix_world)
        # Every dynamic mesh is centered at its physical pivot (0,0,0), so inv_bind = Identity!
        inv_bind = [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]
        all_nodes_meta.append({
            "node_idx": ni,
            "dyn_idx": di,
            "parent_idx": -1,
            "vis_id": vid,
            "name": nm,
            "rest_pos": pos,
            "rest_quat": quat_xyzw,
            "rest_scale": scl,
            "inv_bind": inv_bind,
        })

    # Convert meshes into PdVertex, index, PdSubmesh
    all_vertices = []
    all_indices = []
    submeshes = []

    def export_mesh_object(obj, node_idx: int, vis_id: int):
        mesh = obj.data
        mesh.calc_loop_triangles()
        uv_layer = mesh.uv_layers.active.data if mesh.uv_layers.active else None
        # Static: bake C_MAT4 * matrix_world; Dynamic: pure C_MAT4 local space (pivot = 0,0,0)!
        if node_idx < 0:
            mat_to_eng = C_MAT4 @ obj.matrix_world
            nrm_to_eng = mat_to_eng.to_3x3().inverted_safe().transposed()
        else:
            mat_to_eng = C_MAT4
            nrm_to_eng = C_MAT3

        grouped = defaultdict(list)
        for lt in mesh.loop_triangles:
            i0, i1, i2 = lt.vertices[0], lt.vertices[1], lt.vertices[2]
            l0, l1, l2 = lt.loops[0], lt.loops[1], lt.loops[2]
            p0 = mat_to_eng @ mesh.vertices[i0].co
            p1 = mat_to_eng @ mesh.vertices[i1].co
            p2 = mat_to_eng @ mesh.vertices[i2].co
            if (p1 - p0).cross(p2 - p0).length_squared < 1e-18:
                continue
            if lt.use_smooth:
                n0 = (nrm_to_eng @ mesh.vertices[i0].normal).normalized()
                n1 = (nrm_to_eng @ mesh.vertices[i1].normal).normalized()
                n2 = (nrm_to_eng @ mesh.vertices[i2].normal).normalized()
            else:
                fn = (nrm_to_eng @ lt.normal).normalized()
                n0 = n1 = n2 = fn

            if uv_layer:
                # CRITICAL: Flip v -> (1.0 - bl_v) so Blender top (bl_v=1) matches PIL/Vulkan top-down row 0 (v=0)!
                uv0 = (float(uv_layer[l0].uv[0]), 1.0 - float(uv_layer[l0].uv[1]))
                uv1 = (float(uv_layer[l1].uv[0]), 1.0 - float(uv_layer[l1].uv[1]))
                uv2 = (float(uv_layer[l2].uv[0]), 1.0 - float(uv_layer[l2].uv[1]))
            else:
                uv0 = uv1 = uv2 = (0.0, 0.0)
            mat_id = lt.material_index if lt.material_index < len(mat_specs) else 0
            grouped[mat_id].append((p0, p1, p2, n0, n1, n2, uv0, uv1, uv2))

        for mat_id, tlist in grouped.items():
            minfo = mat_specs[mat_id]
            first_vert = len(all_vertices)
            first_idx = len(all_indices)
            vert_map = {}
            bmin = [1e30, 1e30, 1e30]
            bmax = [-1e30, -1e30, -1e30]
            for p0, p1, p2, n0, n1, n2, uv0, uv1, uv2 in tlist:
                gn = (p1 - p0).cross(p2 - p0)
                gn = gn.normalized() if gn.length_squared > 1e-16 else n0
                t4 = compute_tangent_eng(gn, p0, p1, p2, uv0, uv1, uv2)
                for p, n, uv in ((p0, n0, uv0), (p1, n1, uv1), (p2, n2, uv2)):
                    assert not (math.isnan(p.x) or math.isnan(n.x) or math.isnan(t4[0]))
                    for k in range(3):
                        bmin[k] = min(bmin[k], p[k])
                        bmax[k] = max(bmax[k], p[k])
                    key = (
                        round(p.x, 5), round(p.y, 5), round(p.z, 5),
                        round(n.x, 4), round(n.y, 4), round(n.z, 4),
                        round(uv[0], 4), round(uv[1], 4),
                    )
                    vi = vert_map.get(key)
                    if vi is None:
                        vi = len(all_vertices)
                        vert_map[key] = vi
                        all_vertices.append((p.x, p.y, p.z, uv[0], n.x, n.y, n.z, uv[1], t4[0], t4[1], t4[2], t4[3]))
                    all_indices.append(vi)

            flags = (1 if node_idx >= 0 else 0) | (2 if minfo["double_sided"] else 0) | (
                4 if (minfo["emission_strength"] > 0.0 or minfo["name"].startswith("Marimba-") or minfo["name"].startswith("mat_mural_")) else 0
            )
            submeshes.append({
                "first_vertex": first_vert,
                "vertex_count": len(all_vertices) - first_vert,
                "first_index": first_idx,
                "index_count": len(all_indices) - first_idx,
                "material_id": mat_id,
                "node_index": node_idx,
                "vis_track_id": vis_id,
                "flags": flags,
                "bounds_min": bmin,
                "bounds_max": bmax,
            })

    for obj in sorted((o for o in scene.objects if o.type == "MESH"), key=lambda x: x.name):
        if obj.name in node_idx_by_name:
            ni = node_idx_by_name[obj.name]
            export_mesh_object(obj, ni, all_nodes_meta[ni]["vis_id"])
        else:
            export_mesh_object(obj, -1, -1)

    # Pack meshes.bin (PDMS v1)
    header_size = 128
    vert_bytes = len(all_vertices) * 48
    idx_bytes = len(all_indices) * 4
    sub_bytes = len(submeshes) * 64
    tex_hdr_bytes = len(textures_bin_data) * 96
    verts_offset = header_size
    indices_offset = verts_offset + vert_bytes
    submeshes_offset = indices_offset + idx_bytes
    tex_hdrs_offset = submeshes_offset + sub_bytes
    tex_blob_offset = tex_hdrs_offset + tex_hdr_bytes

    tex_blob = bytearray()
    tex_headers = []
    for tx in textures_bin_data:
        rel_off = len(tex_blob)
        tot_b = 0
        for mw, mh, mb in tx["mips"]:
            tex_blob.extend(mb)
            tot_b += len(mb)
        tname = tx["name"].encode("utf-8")[:63].ljust(64, b"\x00")
        tex_headers.append((tname, tx["w"], tx["h"], len(tx["mips"]), tx["is_srgb"], tex_blob_offset + rel_off, tot_b))

    meshes_path = args.out_assets / "meshes.bin"
    with open(meshes_path, "wb") as f:
        hdr = struct.pack(
            "<IIIIIIQQQQQQQQ",
            0x534D4450, 1, len(all_vertices), len(all_indices), len(submeshes), len(textures_bin_data),
            verts_offset, indices_offset, submeshes_offset, tex_hdrs_offset, tex_blob_offset, len(tex_blob), 0, 0,
        )
        f.write(hdr + b"\x00" * (header_size - len(hdr)))
        v_pack = struct.Struct("<12f")
        for v in all_vertices:
            f.write(v_pack.pack(*v))
        f.write(struct.pack(f"<{len(all_indices)}I", *all_indices))
        s_pack = struct.Struct("<IIIIiiiI3fI3fI")
        for s in submeshes:
            f.write(s_pack.pack(
                s["first_vertex"], s["vertex_count"], s["first_index"], s["index_count"],
                s["material_id"], s["node_index"], s["vis_track_id"], s["flags"],
                s["bounds_min"][0], s["bounds_min"][1], s["bounds_min"][2], 0,
                s["bounds_max"][0], s["bounds_max"][1], s["bounds_max"][2], 0,
            ))
        th_pack = struct.Struct("<64sIIIIQQ")
        for th in tex_headers:
            f.write(th_pack.pack(*th))
        f.write(tex_blob)

    # Save materials_base.json
    mats_out = []
    for mid, ms in enumerate(mat_specs):
        mats_out.append({
            "id": mid,
            "name": ms["name"],
            "base_color": ms["base_color"],
            "metallic": ms["metallic"],
            "roughness": ms["roughness"],
            "ior": ms["ior"],
            "transmission": 0.0,
            "emission_color": ms["emission_color"],
            "emission_strength": ms["emission_strength"],
            "alpha_mode": "OPAQUE",
            "alpha_cutoff": 0.5,
            "double_sided": ms["double_sided"],
            "albedo_tex": ms["albedo_tex"],
            "normal_tex": -1,
            "roughness_tex": -1,
            "emissive_tex": ms["emissive_tex"],
            "env_reflect": ms["env_reflect"],
            "emission_keyframes": [],
        })
    (args.out_assets / "materials_base.json").write_text(json.dumps({"materials": mats_out}, indent=2))

    # Save chronos_rig.json
    rig["nodes"] = all_nodes_meta
    rig["node_idx_by_name"] = node_idx_by_name
    rig["vis_tracks"] = vis_tracks
    rig["stats"] = {
        "vertices": len(all_vertices),
        "triangles": len(all_indices) // 3,
        "submeshes": len(submeshes),
        "materials": len(mats_out),
        "textures": len(textures_bin_data),
        "nodes": len(all_nodes_meta),
    }
    args.rig_out.write_text(json.dumps(rig, indent=2))

    # Pack textures inside chronos_studio.blend and save .blend cleanly
    bpy.ops.file.pack_all()
    bpy.ops.wm.save_as_mainfile(filepath=str(args.out_blend))

    print(
        f"[BlenderBuild] Saved {args.out_blend} & {meshes_path} ({meshes_path.stat().st_size/(1024*1024):.2f} MiB)\n"
        f"[BlenderBuild] Stats: verts={len(all_vertices)}, tris={len(all_indices)//3}, submeshes={len(submeshes)}, "
        f"nodes={len(all_nodes_meta)}, mats={len(mats_out)}, base_tex={len(textures_bin_data)}"
    )


if __name__ == "__main__":
    main()
