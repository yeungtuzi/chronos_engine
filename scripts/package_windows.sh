#!/usr/bin/env bash
# ---------------------------------------------------------------------------
# package_windows.sh — MinGW-w64 cross-build & bundle Chronos Engine (Win64)
# ---------------------------------------------------------------------------
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

JOBS="${JOBS:-$(nproc 2>/dev/null || echo 4)}"
DO_BUILD=1
VERSION="1.0.0"
while getopts ":j:hn" opt; do
  case "$opt" in
    j) JOBS="$OPTARG" ;;
    n) DO_BUILD=0 ;;
    h) printf 'usage: %s [-j N] [-n]\n' "$0"; exit 0 ;;
    *) printf 'usage: %s [-j N] [-n]\n' "$0" >&2; exit 2 ;;
  esac
done

BUILD="$ROOT/build-mingw"
DIST="$ROOT/dist"
PKG_NAME="chronos-engine-windows-x86_64"
PKG="$DIST/$PKG_NAME"
ZIP="$DIST/chronos-engine-v${VERSION}-windows-x86_64.zip"
TOOLCHAIN="$ROOT/cmake/mingw-w64-x86_64.cmake"
EXE="$BUILD/chronos_engine.exe"

log() { printf '[win-pack] %s\n' "$*"; }
die() { printf '[win-pack] ERROR: %s\n' "$*" >&2; exit 1; }
human() {
  if [ -d "$1" ]; then du -sh "$1" | cut -f1
  elif [ -f "$1" ]; then numfmt --to=iec --format='%.1f' "$(stat -c %s "$1")" 2>/dev/null || stat -c %s "$1"
  else printf '-'; fi
}

command -v cmake   >/dev/null 2>&1 || die "cmake not found"
command -v python3 >/dev/null 2>&1 || die "python3 not found"
[ -f "$TOOLCHAIN" ] || die "toolchain missing: $TOOLCHAIN"

if [ "$DO_BUILD" = 1 ]; then
  log "step 1/4  cross-build build-mingw (-j$JOBS)"
  if [ ! -f "$BUILD/CMakeCache.txt" ]; then
    cmake -S "$ROOT" -B "$BUILD" -DCMAKE_TOOLCHAIN_FILE="$TOOLCHAIN" || die "cmake configure failed"
  else
    log "        CMakeCache present -> incremental build"
  fi
  cmake --build "$BUILD" -j "$JOBS" || die "cmake --build failed"
fi
[ -s "$EXE" ] || die "executable missing/empty: $EXE"

shopt -s nullglob
SPV=( "$BUILD"/shaders/*.spv )
[ "${#SPV[@]}" -gt 0 ] || die "no shaders/*.spv under $BUILD/shaders"
[ -f "$ROOT/assets/chronos_original/manifest.json" ] \
  || die "missing assets/chronos_original/manifest.json"

log "step 2/4  assemble $PKG"
rm -rf "$PKG"
mkdir -p "$PKG/assets" "$PKG/shaders" "$PKG/configs"
cp "$EXE" "$PKG/chronos_engine.exe"
cp -R "$ROOT/assets/chronos_original" "$PKG/assets/"
if [ -d "$ROOT/assets/look" ]; then cp -R "$ROOT/assets/look" "$PKG/assets/"; fi
for f in "${SPV[@]}"; do
  [ "$(basename "$f")" = "placeholder.spv" ] && continue
  cp "$f" "$PKG/shaders/"
done
[ -f "$PKG/shaders/pathtrace.comp.spv" ] || die "real pathtrace.comp.spv missing (ensure glslc/glslangValidator is in PATH)"
[ -f "$PKG/shaders/pathtrace_bvh.comp.spv" ] || die "real pathtrace_bvh.comp.spv missing"
cp "$ROOT/configs/presets.json" "$PKG/configs/presets.json"
cp "$ROOT/LICENSE" "$PKG/LICENSE"
cp "$ROOT/THIRD_PARTY_NOTICES.md" "$PKG/THIRD_PARTY_NOTICES.md"

command -v x86_64-w64-mingw32-objdump >/dev/null 2>&1 || die "x86_64-w64-mingw32-objdump not found"
mingw_find_dll() {
  local d
  for d in /usr/lib/gcc/x86_64-w64-mingw32/*-posix /usr/lib/gcc/x86_64-w64-mingw32/* /usr/x86_64-w64-mingw32/lib; do
    if [ -f "$d/$1" ]; then printf '%s' "$d/$1"; return 0; fi
  done
  return 0
}
mingw_dll_deps() {
  x86_64-w64-mingw32-objdump -p "$1" 2>/dev/null | awk '/DLL Name:/{print $3}' | sort -u | grep '^lib' || true
}
declare -A SEEN_DLL=()
declare -a DLLQ=()
while read -r d; do DLLQ+=("$d"); done < <(x86_64-w64-mingw32-objdump -p "$EXE" | awk '/DLL Name:/{print $3}' | sort -u)
[ "${#DLLQ[@]}" -gt 0 ] || die "objdump reported no DLL imports"
while [ "${#DLLQ[@]}" -gt 0 ]; do
  dll="${DLLQ[0]}"; DLLQ=("${DLLQ[@]:1}")
  case "$dll" in lib*) ;; *) continue ;; esac
  if [ -n "${SEEN_DLL[$dll]:-}" ]; then continue; fi
  SEEN_DLL["$dll"]=1
  found="$(mingw_find_dll "$dll")"
  [ -n "$found" ] || die "runtime DLL not found in MinGW sysroot: $dll"
  cp "$found" "$PKG/"
  log "        bundle $dll ($(human "$found"))"
  while read -r dep; do
    if [ -z "${SEEN_DLL[$dep]:-}" ]; then DLLQ+=("$dep"); fi
  done < <(mingw_dll_deps "$found")
done

cat > "$PKG/run.bat" <<'BAT'
@echo off
rem ========================================================================
rem  Chronos Kinetic Studio (1080p High + FSR Quality + 2x FrameGen)
rem ========================================================================
setlocal EnableExtensions
cd /d "%~dp0"

echo ========================================================================
echo  Chronos Engine (1080p High / FSR Quality / 2x FG / Vulkan PT)
echo  Controls:
echo    [1/2/3] Preset   [F2] Res (720p/1080p/1440p/4K)   [G] FSR/TAAU
echo    [I] 2x FrameGen  [O] HDR/SDR                      [H] HUD
echo    [Left-Drag] Orbit  [Wheel] Zoom  [R] Cine Cam     [L] Loop  [ESC] Quit
echo ========================================================================
echo.

"%~dp0chronos_engine.exe" --backend vulkan --assets-dir assets\chronos_original --camera cinematic --res 1080p --preset high --upscaler fsr --upscaler-quality quality --frame-gen 2x --hd-textures on --bloom on --bloom-strength 0.35 --vol-steps 6 --loop on --hud on %*
set "RC=%ERRORLEVEL%"

if not "%RC%"=="0" (
  echo.
  echo [ERROR] chronos_engine.exe exited with code %RC%.
  pause
)
endlocal & exit /b %RC%
BAT

cat > "$PKG/run_4k_fsr.bat" <<'BAT'
@echo off
rem ========================================================================
rem  Chronos Kinetic Studio (4K High + FSR Performance + 2x FrameGen)
rem ========================================================================
setlocal EnableExtensions
cd /d "%~dp0"
"%~dp0chronos_engine.exe" --backend vulkan --assets-dir assets\chronos_original --camera cinematic --res 4k --preset high --upscaler fsr --upscaler-quality perf --frame-gen 2x --hd-textures on --bloom on --bloom-strength 0.35 --vol-steps 6 --loop on --hud on %*
set "RC=%ERRORLEVEL%"
if not "%RC%"=="0" pause
endlocal & exit /b %RC%
BAT

cat > "$PKG/run_hdr.bat" <<'BAT'
@echo off
rem ========================================================================
rem  Chronos Kinetic Studio (1080p High HDR10 + FSR Quality + 2x FrameGen)
rem ========================================================================
setlocal EnableExtensions
cd /d "%~dp0"
"%~dp0chronos_engine.exe" --backend vulkan --assets-dir assets\chronos_original --camera cinematic --res 1080p --preset high --upscaler fsr --upscaler-quality quality --frame-gen 2x --hdr --hd-textures on --bloom on --bloom-strength 0.35 --vol-steps 6 --loop on --hud on %*
set "RC=%ERRORLEVEL%"
if not "%RC%"=="0" pause
endlocal & exit /b %RC%
BAT

cat > "$PKG/benchmark.bat" <<'BBAT'
@echo off
setlocal EnableExtensions
cd /d "%~dp0"
if not exist bench_results mkdir bench_results

if not "%~1"=="" goto :single

echo [bench] Running 7-profile Vulkan GPU benchmark suite (outputs in bench_results\)...
for %%P in (1080p_high 1440p_ultra 4k_fsr_perf 4k_fsr_quality 4k_taau_quality 4k_hdr_fsr_quality 4k_ultra) do (
  echo.
  echo === Profile: %%P ===
  "%~dp0chronos_engine.exe" --backend vulkan --assets-dir assets\chronos_original --benchmark --no-music --frames 90 --bench-profile %%P --json-out "bench_results\%%P.json"
)

where powershell >nul 2>nul
if not errorlevel 1 (
  echo.
  echo === Benchmark Summary ===
  powershell -NoProfile -Command "Get-ChildItem bench_results\*.json | ForEach-Object { $j = Get-Content $_.FullName -Raw | ConvertFrom-Json; [PSCustomObject]@{ Profile=$j.bench_profile; Res=\"$($j.output_width)x$($j.output_height)\"; In=\"$($j.internal_width)x$($j.internal_height)\"; Upscaler=$j.upscaler_active; Color=$j.color_mode_active; SPP=$j.spp; Bnc=$j.bounces; FPS=$j.avg_fps; ms=$j.avg_frame_ms; MRays=$j.estimated_mrays_per_sec } } | Format-Table -AutoSize"
)
pause
goto :eof

:single
set "PROF=%~1"
shift
"%~dp0chronos_engine.exe" --backend vulkan --assets-dir assets\chronos_original --benchmark --no-music --frames 90 --bench-profile %PROF% --json-out "bench_results\%PROF%.json" %1 %2 %3 %4 %5 %6 %7 %8 %9
BBAT

BUILD_DATE="$(date -u '+%Y-%m-%d %H:%M UTC')"
cat > "$PKG/README.txt" <<TXT
================================================================
 Chronos Engine v${VERSION} — Cross-Vendor Vulkan Path Tracer (Windows x64)
================================================================
Packaged: $BUILD_DATE
License : MIT (see LICENSE and THIRD_PARTY_NOTICES.md)

1. QUICK START
   - Double-click run.bat        (1080p High + FSR Quality + 2x FrameGen + Audio)
   - Double-click run_4k_fsr.bat (4K High + FSR Performance + 2x FrameGen)
   - Double-click run_hdr.bat    (1080p High + HDR10 PQ + FSR Quality + 2x FrameGen)
   - Double-click benchmark.bat  (7-tier stress benchmark suite -> bench_results\)

2. REQUIREMENTS
   - Windows 10/11 x64
   - Vulkan 1.2/1.3 GPU driver (NVIDIA / AMD / Intel / Moore Threads MTT)
   - Optional HDR display for HDR10 ST.2084 PQ / scRGB output

3. CONTROLS
   1 / 2 / 3    Quality preset low / medium / high
   F2           Cycle render resolution (720p -> 1080p -> 1440p -> 4K)
                (Resizing or maximizing window stretches via GPU)
   G            Cycle upscaler: off -> fsr -> taau
   I            Toggle Vulkan compute 2x Frame Generation
   O            Toggle HDR / SDR output
   Mouse drag   Orbit camera around studio center; wheel: zoom; right-drag: pan
   L / R / H    Toggle playback loop / Reset cinematic camera / Toggle HUD
   F1 / ESC     Toggle deferred-forward pipeline / Quit
TXT

log "step 3/4  zip -> $ZIP"
rm -f "$ZIP"
python3 - "$PKG" "$ZIP" <<'PY'
import os, sys, zipfile
src, out = sys.argv[1], sys.argv[2]
top = os.path.basename(os.path.normpath(src))
entries = []
for root, dirs, files in os.walk(src):
    dirs.sort()
    for fn in sorted(files):
        if fn == ".DS_Store":
            continue
        full = os.path.join(root, fn)
        rel = os.path.relpath(full, src).replace(os.sep, "/")
        entries.append((f"{top}/{rel}", full))
entries.sort()
with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as zf:
    for rel, full in entries:
        zf.write(full, rel)
print(f"[win-pack] zip entries: {len(entries)}")
PY
[ -s "$ZIP" ] || die "zip missing: $ZIP"

log "step 4/4  DONE zip=$ZIP ($(human "$ZIP")) pkg=$PKG ($(human "$PKG"))"
