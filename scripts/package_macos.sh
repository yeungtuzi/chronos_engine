#!/usr/bin/env bash
# ---------------------------------------------------------------------------
# package_macos.sh — Build & bundle self-contained macOS Apple Silicon package
# ---------------------------------------------------------------------------
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

VERSION="1.0.0"
DEST="$HOME/chronos-engine"
ZIP_OUT=""
while [ "$#" -gt 0 ]; do
  case "$1" in
    --zip) ZIP_OUT="${2:?--zip requires path}"; shift 2 ;;
    -h|--help) printf 'usage: %s [DEST_DIR] [--zip OUT.zip]\n' "$0"; exit 0 ;;
    *) DEST="$1"; shift ;;
  esac
done

BUILD="$ROOT/build-macos"
JOBS="${JOBS:-$(sysctl -n hw.ncpu 2>/dev/null || nproc 2>/dev/null || echo 4)}"
DO_BUILD="${DO_BUILD:-1}"

log() { printf '[mac-pack] %s\n' "$*"; }
die() { printf '[mac-pack] ERROR: %s\n' "$*" >&2; exit 1; }

if [ "$DO_BUILD" = "1" ]; then
  log "step 1/3  configure & build release binary (-j$JOBS)"
  cmake -S "$ROOT" -B "$BUILD" -DCMAKE_BUILD_TYPE=Release || die "cmake configure failed"
  cmake --build "$BUILD" -j "$JOBS" || die "cmake build failed"
fi

EXE="$BUILD/chronos_engine"
[ -x "$EXE" ] || die "missing executable: $EXE"

shopt -s nullglob
SPVS=( "$BUILD"/shaders/*.spv )
[ "${#SPVS[@]}" -gt 0 ] || die "no .spv shaders under $BUILD/shaders"
[ -f "$ROOT/assets/chronos_original/manifest.json" ] || die "missing assets/chronos_original/manifest.json"

log "step 2/3  assemble $DEST"
rm -rf "$DEST"
mkdir -p "$DEST/assets" "$DEST/shaders" "$DEST/configs" "$DEST/lib" "$DEST/icd"

cp "$EXE" "$DEST/chronos_engine"
chmod +x "$DEST/chronos_engine"
for f in "${SPVS[@]}"; do
  [ "$(basename "$f")" = "placeholder.spv" ] && continue
  cp "$f" "$DEST/shaders/"
done
[ -f "$DEST/shaders/pathtrace.comp.spv" ] || die "real pathtrace.comp.spv missing (placeholder-only build is not runnable)"

cp "$ROOT/configs/presets.json" "$DEST/configs/presets.json"
cp -R "$ROOT/assets/chronos_original" "$DEST/assets/"
if [ -d "$ROOT/assets/look" ]; then cp -R "$ROOT/assets/look" "$DEST/assets/"; fi
cp "$ROOT/LICENSE" "$DEST/LICENSE"
cp "$ROOT/THIRD_PARTY_NOTICES.md" "$DEST/THIRD_PARTY_NOTICES.md"

VULK_DYLIB=""
for p in /opt/homebrew/lib/libvulkan.1.dylib /usr/local/lib/libvulkan.1.dylib; do
  if [ -f "$p" ]; then VULK_DYLIB="$p"; break; fi
done
[ -n "$VULK_DYLIB" ] || die "libvulkan.1.dylib not found"
cp -L "$VULK_DYLIB" "$DEST/lib/libvulkan.1.dylib"
ln -sf "libvulkan.1.dylib" "$DEST/lib/libvulkan.dylib"

MVK_DYLIB=""
for p in /opt/homebrew/lib/libMoltenVK.dylib /usr/local/lib/libMoltenVK.dylib; do
  if [ -f "$p" ]; then MVK_DYLIB="$p"; break; fi
done
[ -n "$MVK_DYLIB" ] || die "libMoltenVK.dylib not found"
cp -L "$MVK_DYLIB" "$DEST/lib/libMoltenVK.dylib"

cat > "$DEST/icd/MoltenVK_icd.json" <<'JSON'
{
    "file_format_version" : "1.0.0",
    "ICD": {
        "library_path": "../lib/libMoltenVK.dylib",
        "api_version" : "1.4.0",
        "is_portability_driver" : true
    }
}
JSON

cat > "$DEST/run.sh" <<'SH'
#!/usr/bin/env bash
set -euo pipefail
DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$DIR"
export DYLD_LIBRARY_PATH="$DIR/lib${DYLD_LIBRARY_PATH:+:$DYLD_LIBRARY_PATH}"
export VK_DRIVER_FILES="$DIR/icd/MoltenVK_icd.json"
export VK_ICD_FILENAMES="$DIR/icd/MoltenVK_icd.json"
exec "$DIR/chronos_engine" --backend vulkan --assets-dir assets/chronos_original \
  --camera cinematic --res 1080p --preset medium --upscaler fsr --upscaler-quality quality \
  --frame-gen 2x --hd-textures on --bloom on --bloom-strength 0.35 --vol-steps 6 \
  --loop on --hud on "$@"
SH
chmod +x "$DEST/run.sh"

cat > "$DEST/run.command" <<'CMD'
#!/usr/bin/env bash
cd "$(dirname "$0")"
exec ./run.sh
CMD
chmod +x "$DEST/run.command"

cat > "$DEST/benchmark.sh" <<'BENCH'
#!/usr/bin/env bash
set -euo pipefail
DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$DIR"
export DYLD_LIBRARY_PATH="$DIR/lib${DYLD_LIBRARY_PATH:+:$DYLD_LIBRARY_PATH}"
export VK_DRIVER_FILES="$DIR/icd/MoltenVK_icd.json"
export VK_ICD_FILENAMES="$DIR/icd/MoltenVK_icd.json"
mkdir -p "$DIR/bench_results"
for prof in 1080p_high 4k_fsr_perf 4k_fsr_fg; do
  echo "=== $prof ==="
  "$DIR/chronos_engine" --backend vulkan --assets-dir assets/chronos_original --headless --no-music --hud off \
    --frames 90 --bench-profile "$prof" --benchmark \
    --json-out "$DIR/bench_results/${prof}.json" "$@"
done
BENCH
chmod +x "$DEST/benchmark.sh"

cat > "$DEST/README.txt" <<TXT
================================================================
 Chronos Engine v${VERSION} — Vulkan Path Tracer (macOS Apple Silicon)
================================================================
Cross-vendor Vulkan 1.2/1.4 via MoltenVK + Cocoa CAMetalLayer.
License: MIT (see LICENSE and THIRD_PARTY_NOTICES.md)

Quick Start:
  - Finder double-click : run.command
  - Terminal            : ./run.sh [--preset low|medium|high] [--frame-gen 2x]
  - Benchmark           : ./benchmark.sh

Controls:
  1 / 2 / 3   Quality preset low / medium / high
  F2          Cycle render resolution (720p / 1080p / 1440p / 4K)
  G           Cycle upscaler (off / fsr / taau)
  I           Toggle Vulkan compute 2x Frame Generation
  O           Toggle HDR / SDR output
  Drag/Wheel  Orbit camera around studio center / zoom
  L / R / H   Playback loop / Reset camera / Toggle HUD
  F1 / ESC    Toggle deferred-forward pipeline / Quit
TXT

if [ -n "$ZIP_OUT" ]; then
  mkdir -p "$(dirname "$ZIP_OUT")"
  rm -f "$ZIP_OUT"
  (cd "$(dirname "$DEST")" && zip -ry "$ZIP_OUT" "$(basename "$DEST")" -x '*.DS_Store' '*/.DS_Store')
  log "zip created: $ZIP_OUT"
fi

log "step 3/3  done ($DEST)"
du -sh "$DEST"
