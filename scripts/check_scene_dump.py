#!/usr/bin/env python3
"""check_scene_dump.py — 内置程序化场景统计的自检（解析 `chronos_engine --headless --dump-scene` 输出）。

用法：
    python3 scripts/check_scene_dump.py [--exe build-linux/chronos_engine] [--dump file]
    ./build-linux/chronos_engine --headless --dump-scene | python3 scripts/check_scene_dump.py

断言（内置程序化场景自检）：
    triangles           >= 10000   （任务书下限 10k；场景设计区间 15k–40k，此处同时校验 <= 40000）
    emissive_triangles  >= 6       （4 块灯板，2 个三角形/块 ⇒ 14）
    mips                >= 10      （1024x1024 完整 mip 链 = 11 级）

附加回归（2026-12-11 起）：
    winding_audit_bad == 0         （构建期审计：平直着色网格的三角形几何法线与顶点法线同向）
    degenerate <= 2% of triangles  （环形接缝的圆环起点侧零面积三角形上限）
    dynamic_motion > 0             （雕塑每帧变换驱动 TLOS update / 运动矢量）
    3 个评测机位 + Halton 抖动
退出码：0 = 全部通过；1 = 有用例失败；2 = 无法运行/解析。
"""
from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys

DEFAULTS = {
    "triangles_min": 10000,
    "triangles_max": 40000,
    "emissive_min": 6,
    "mips_min": 10,
}


def run_dump(exe: str) -> str:
    proc = subprocess.run([exe, "--headless", "--dump-scene"], capture_output=True, text=True)
    if proc.returncode != 0:
        sys.stderr.write(proc.stdout + proc.stderr)
        raise SystemExit(f"dump-scene exited with {proc.returncode}")
    return proc.stdout


def parse(text: str) -> dict:
    out: dict = {}
    patterns = {
        "triangles": r"\[scene\]\s+triangles=(\d+)",
        "emissive_triangles": r"\[scene\]\s+emissive_triangles=(\d+)",
        "mips": r"\[textures\]\s+mips=(\d+)",
        "winding_audit_bad": r"winding_audit_bad=(\d+)",
        "degenerate": r"degenerate=(\d+)",
        "instances": r"\[scene\]\s+instances=(\d+)",
        "dynamic_motion_delta": r"\[scene\]\s+dynamic_motion_delta=([0-9.eE+-]+)",
        "texture_sets": r"\[textures\]\s+sets=(\d+)",
        "lights": r"\[scene\]\s+materials=\d+\s+lights=(\d+)",
    }
    for key, pat in patterns.items():
        m = re.search(pat, text)
        if m:
            out[key] = float(m.group(1)) if key == "dynamic_motion_delta" else int(m.group(1))
    out["cameras"] = [line for line in text.splitlines() if line.startswith("[camera]")]
    return out


def main() -> int:
    here = os.path.dirname(os.path.abspath(__file__))
    default_exe = os.path.join(here, "..", "build-linux", "chronos_engine")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--exe", default=default_exe)
    ap.add_argument("--dump", help="read dump text from file instead of running --exe")
    ap.add_argument("--triangles-min", type=int, default=DEFAULTS["triangles_min"])
    ap.add_argument("--triangles-max", type=int, default=DEFAULTS["triangles_max"])
    ap.add_argument("--emissive-min", type=int, default=DEFAULTS["emissive_min"])
    ap.add_argument("--mips-min", type=int, default=DEFAULTS["mips_min"])
    ap.add_argument("--require-winding-ok", action="store_true", default=True)
    ap.add_argument("--no-winding-check", dest="require_winding_ok", action="store_false")
    args = ap.parse_args()

    if args.dump:
        with open(args.dump, "r", encoding="utf-8") as fh:
            text = fh.read()
    else:
        if not os.path.exists(args.exe):
            sys.stderr.write(f"executable not found: {args.exe}\n")
            return 2
        text = run_dump(args.exe)

    stats = parse(text)
    checks = []

    def check(name: str, ok: bool, detail: str) -> None:
        checks.append((name, ok, detail))

    tri = stats.get("triangles")
    check("triangles >= %d" % args.triangles_min,
          tri is not None and tri >= args.triangles_min, f"triangles={tri}")
    check("triangles <= %d (design band 15k-40k)" % args.triangles_max,
          tri is not None and tri <= args.triangles_max, f"triangles={tri}")
    emi = stats.get("emissive_triangles")
    check("emissive_triangles >= %d" % args.emissive_min,
          emi is not None and emi >= args.emissive_min, f"emissive_triangles={emi}")
    mips = stats.get("mips")
    check("mips >= %d" % args.mips_min, mips is not None and mips >= args.mips_min, f"mips={mips}")
    if args.require_winding_ok:
        wd = stats.get("winding_audit_bad")
        check("winding_audit_bad == 0 (normals match winding)", wd == 0, f"winding_audit_bad={wd}")
        deg = stats.get("degenerate")
        lim = max(1, (tri or 0) // 50)
        check("degenerate <= 2% of triangles", deg is not None and deg <= lim,
              f"degenerate={deg} limit={lim}")
    delta = stats.get("dynamic_motion_delta")
    check("dynamic_motion_delta > 0 (TLAS update)", delta is not None and delta > 0.0,
          f"dynamic_motion_delta={delta}")
    check("camera presets == 3", len(stats.get("cameras", [])) == 3,
          f"cameras={len(stats.get('cameras', []))}")
    sets = stats.get("texture_sets")
    check("texture sets >= 4", sets is not None and sets >= 4, f"texture_sets={sets}")
    lights = stats.get("lights")
    check("lights >= 4", lights is not None and lights >= 4, f"lights={lights}")

    failed = [c for c in checks if not c[1]]
    for name, ok, detail in checks:
        print(f"[{'PASS' if ok else 'FAIL'}] {name:<42s} {detail}")
    summary = (f"summary: triangles={tri} emissive_triangles={emi} mips={mips} "
               f"winding_audit_bad={stats.get('winding_audit_bad')} degenerate={stats.get('degenerate')} "
               f"cameras={len(stats.get('cameras', []))} lights={lights}")
    print(summary)
    if failed:
        print(f"RESULT: FAIL ({len(failed)}/{len(checks)} checks failed)")
        return 1
    print(f"RESULT: PASS ({len(checks)} checks)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
