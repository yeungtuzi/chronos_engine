#!/usr/bin/env bash
# ---------------------------------------------------------------------------
# package_linux.sh — Build & bundle Chronos Engine for Linux x86_64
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

BUILD="$ROOT/build-linux"
DIST="$ROOT/dist"
PKG_NAME="chronos-engine-linux-x86_64"
PKG="$DIST/$PKG_NAME"
ZIP="$DIST/chronos-engine-v${VERSION}-linux-x86_64.zip"
EXE="$BUILD/chronos_engine"

log() { printf '[linux-pack] %s\n' "$*"; }
die() { printf '[linux-pack] ERROR: %s\n' "$*" >&2; exit 1; }
human() {
  if [ -d "$1" ]; then du -sh "$1" | cut -f1
  elif [ -f "$1" ]; then numfmt --to=iec --format='%.1f' "$(stat -c %s "$1")" 2>/dev/null || stat -c %s "$1"
  else printf '-'; fi
}

command -v cmake   >/dev/null 2>&1 || die "cmake not found"
command -v python3 >/dev/null 2>&1 || die "python3 not found"

if [ "$DO_BUILD" = 1 ]; then
  log "step 1/4  build build-linux (-j$JOBS)"
  if [ ! -f "$BUILD/CMakeCache.txt" ]; then
    cmake -S "$ROOT" -B "$BUILD" -DCMAKE_BUILD_TYPE=Release || die "cmake configure failed"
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
cp "$EXE" "$PKG/chronos_engine"
chmod +x "$PKG/chronos_engine"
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

cat > "$PKG/run.sh" <<'SH'
#!/usr/bin/env bash
set -u
cd "$(dirname "$0")" || exit 1
./chronos_engine --backend auto --assets-dir assets/chronos_original --camera cinematic \
  --res 1080p --preset high --upscaler fsr --upscaler-quality quality --frame-gen 2x \
  --hd-textures on --bloom on --bloom-strength 0.35 --vol-steps 6 --loop on --hud on "$@" 2>&1 | tee run.log
exit "${PIPESTATUS[0]}"
SH
chmod +x "$PKG/run.sh"

cat > "$PKG/benchmark.sh" <<'BENCH'
#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p bench_results
if [ "${1:-}" != "" ]; then
  PROF="$1"; shift
  exec ./chronos_engine --backend vulkan --assets-dir assets/chronos_original --benchmark --no-music \
    --frames 90 --bench-profile "$PROF" --json-out "bench_results/${PROF}.json" "$@"
fi
for p in 1080p_high 1440p_ultra 4k_fsr_perf 4k_fsr_quality 4k_taau_quality 4k_hdr_fsr_quality 4k_ultra; do
  echo "=== Profile: $p ==="
  ./chronos_engine --backend vulkan --assets-dir assets/chronos_original --benchmark --no-music \
    --frames 90 --bench-profile "$p" --json-out "bench_results/${p}.json"
done
BENCH
chmod +x "$PKG/benchmark.sh"

BUILD_DATE="$(date -u '+%Y-%m-%d %H:%M UTC')"
cat > "$PKG/README.txt" <<TXT
================================================================
 Chronos Engine v${VERSION} — Cross-Vendor Vulkan Path Tracer (Linux x64)
================================================================
Packaged: $BUILD_DATE
License : MIT (see LICENSE and THIRD_PARTY_NOTICES.md)

1. QUICK START
   ./run.sh
   Examples:
     ./run.sh --res 4k --upscaler fsr --upscaler-quality perf --frame-gen 2x
     ./benchmark.sh

2. REQUIREMENTS
   - Linux x86_64 + X11 (libX11)
   - Vulkan 1.2/1.3 driver (libvulkan.so.1; NVIDIA / AMD / Intel / MTT)
   - ALSA or OSS audio output (falls back cleanly if headless/muted)

3. CONTROLS
   1 / 2 / 3   Quality preset (low / medium / high)
   F2          Cycle render resolution (720p / 1080p / 1440p / 4K)
   G           Cycle upscaler (off / fsr / taau)
   I           Toggle Vulkan compute 2x Frame Generation
   O           Toggle HDR / SDR output
   Drag/Wheel  Orbit camera around studio center / zoom
   L / R / H   Toggle loop / Reset camera / Toggle HUD
   F1 / ESC    Toggle deferred-forward pipeline / Quit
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
print(f"[linux-pack] zip entries: {len(entries)}")
PY
[ -s "$ZIP" ] || die "zip missing: $ZIP"

log "step 4/4  DONE zip=$ZIP ($(human "$ZIP")) pkg=$PKG ($(human "$PKG"))"
