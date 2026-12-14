#!/usr/bin/env python3
"""Generic local offline path-traced video renderer & muxer for Chronos Engine.

Supports single-stream or dual-stream parallel rendering split at the Shot 7 native
camera cut boundary (frame 1495 / 49.833333333333336s, where TAA resets cleanly),
followed by local FFmpeg encoding (hevc_nvenc or libx264 fallback) with BT.709 color tags.

Example:
  python3 scripts/render_offline_4k.py --res 4k --spp 32 --workers 2 --codec hevc_nvenc
  python3 scripts/render_offline_4k.py --res 1080p --spp 16 --nee 4 --workers 1 --codec libx264
"""
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path


TOTAL_FRAMES = 2925
SHOT7_CUT_FRAME = 1495
SHOT7_CUT_TIME = f"{SHOT7_CUT_FRAME / 30.0:.15f}"


def detect_exe(repo_root: Path, explicit: str | None) -> Path:
    if explicit:
        return Path(explicit)
    cands = [
        repo_root / "chronos_engine.exe",
        repo_root / "chronos_engine",
        repo_root / "build-linux" / "chronos_engine",
        repo_root / "build-mingw" / "chronos_engine.exe",
        repo_root / "build-macos" / "chronos_engine",
    ]
    for c in cands:
        if c.is_file():
            return c
    raise FileNotFoundError("chronos_engine executable not found; pass --exe")


def detect_ffmpeg(explicit: str | None) -> str:
    if explicit:
        return explicit
    found = shutil.which("ffmpeg")
    if found:
        return found
    raise FileNotFoundError("ffmpeg not found in PATH; pass --ffmpeg")


def run_worker(exe: Path, assets_dir: Path, out_dir: Path, res: str, spp: int, nee: int,
               start_time: str, frames: int, log_path: Path) -> subprocess.Popen:
    out_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        str(exe),
        "--backend", "vulkan",
        "--headless",
        "--assets-dir", str(assets_dir),
        "--camera", "cinematic",
        "--res", res,
        "--preset", "high",
        "--render-scale", "1.0",
        "--upscaler", "off",
        "--frame-gen", "off",
        "--spp", str(spp),
        "--nee-samples", str(nee),
        "--perf-opt", "off",
        "--hd-textures", "on",
        "--bloom", "on",
        "--bloom-strength", "0.35",
        "--vol-steps", "6",
        "--hud", "off",
        "--no-music",
        "--loop", "off",
        "--time", start_time,
        "--frames", str(frames),
        "--benchmark",
        "--out-dir", str(out_dir),
    ]
    lf = open(log_path, "w", encoding="utf-8", errors="replace")
    return subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT)


def main() -> int:
    repo_root = Path(__file__).resolve().parents[1]
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--exe", help="Path to chronos_engine binary")
    ap.add_argument("--ffmpeg", help="Path to ffmpeg binary")
    ap.add_argument("--assets-dir", type=Path, default=repo_root / "assets" / "chronos_original")
    ap.add_argument("--res", default="4k", choices=["720p", "1080p", "1440p", "4k"])
    ap.add_argument("--spp", type=int, default=32)
    ap.add_argument("--nee", type=int, default=2)
    ap.add_argument("--workers", type=int, default=2, choices=[1, 2])
    ap.add_argument("--codec", default="hevc_nvenc", choices=["hevc_nvenc", "libx264"])
    ap.add_argument("--work-dir", type=Path, default=repo_root / "out" / "offline_tmp")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--keep-frames", action="store_true")
    args = ap.parse_args()

    exe = detect_exe(repo_root, args.exe)
    ff = detect_ffmpeg(args.ffmpeg)
    out_mp4 = args.out or (repo_root / "out" / f"Chronos_Engine_{args.res}_{args.spp}spp.mp4")
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    wav_path = args.assets_dir / "music.wav"

    frames_dir = args.work_dir / "frames_p1"
    shutil.rmtree(args.work_dir, ignore_errors=True)
    args.work_dir.mkdir(parents=True, exist_ok=True)

    if args.workers == 1:
        p1 = run_worker(exe, args.assets_dir, frames_dir, args.res, args.spp, args.nee,
                        "0", TOTAL_FRAMES, args.work_dir / "render_p1.log")
        if p1.wait() != 0:
            raise SystemExit("Worker 1 failed")
    else:
        frames_p2 = args.work_dir / "frames_p2"
        p1 = run_worker(exe, args.assets_dir, frames_dir, args.res, args.spp, args.nee,
                        "0", SHOT7_CUT_FRAME, args.work_dir / "render_p1.log")
        p2 = run_worker(exe, args.assets_dir, frames_p2, args.res, args.spp, args.nee,
                        SHOT7_CUT_TIME, TOTAL_FRAMES - SHOT7_CUT_FRAME, args.work_dir / "render_p2.log")
        rc1, rc2 = p1.wait(), p2.wait()
        if rc1 != 0 or rc2 != 0:
            raise SystemExit(f"Dual render failed: rc1={rc1} rc2={rc2}")
        for i in range(TOTAL_FRAMES - SHOT7_CUT_FRAME):
            os.replace(frames_p2 / f"frame_{i:04d}.ppm", frames_dir / f"frame_{SHOT7_CUT_FRAME + i:04d}.ppm")
        shutil.rmtree(frames_p2, ignore_errors=True)

    common = [
        ff, "-y", "-hide_banner",
        "-framerate", "30", "-start_number", "0",
        "-i", str(frames_dir / "frame_%04d.ppm"),
        "-i", str(wav_path),
        "-map", "0:v:0", "-map", "1:a:0",
        "-vf", "scale=out_color_matrix=bt709:out_range=tv,format=yuv420p",
    ]
    if args.codec == "hevc_nvenc":
        vcodec = [
            "-c:v", "hevc_nvenc", "-preset", "p7", "-tune", "hq",
            "-rc", "vbr", "-cq", "16", "-b:v", "0",
            "-multipass", "fullres", "-rc-lookahead", "32",
            "-spatial-aq", "1", "-temporal-aq", "1",
            "-profile:v", "main", "-tag:v", "hvc1",
            "-bsf:v", "hevc_metadata=colour_primaries=1:transfer_characteristics=1:matrix_coefficients=1",
        ]
    else:
        vcodec = [
            "-c:v", "libx264", "-crf", "15", "-preset", "slow",
            "-profile:v", "high", "-level", "4.1",
            "-bsf:v", "h264_metadata=colour_primaries=1:transfer_characteristics=1:matrix_coefficients=1",
        ]
    tail = [
        "-pix_fmt", "yuv420p", "-color_range", "tv",
        "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709",
        "-c:a", "aac", "-b:a", "320k", "-ar", "44100", "-ac", "2",
        "-movflags", "+faststart",
        str(out_mp4),
    ]
    subprocess.run(common + vcodec + tail, check=True)
    if not args.keep_frames:
        shutil.rmtree(args.work_dir, ignore_errors=True)
    print(f"[offline] Done -> {out_mp4}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
