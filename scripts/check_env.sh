#!/usr/bin/env bash
# Chronos Engine 环境探测脚本：Linux 原生 + MinGW 交叉工具链 + 着色器编译器 + Vulkan 运行时。
# 输出：build/env_report.txt；除 cmake/宿主编译器完全缺失外恒返回 0。
set -u
PROJ="$(cd "$(dirname "$0")/.." && pwd)"
REPORT="$PROJ/build/env_report.txt"
mkdir -p "$PROJ/build"
: > "$REPORT"
log() { printf '%s\n' "$*" | tee -a "$REPORT"; }
have() { command -v "$1" >/dev/null 2>&1; }
ver_ge() { # ver_ge A B -> true if A >= B (点分数字)
  [ "$(printf '%s\n%s\n' "$2" "$1" | sort -V | head -1)" = "$2" ]
}

log "# chronos_engine env_report"
log "host: $(uname -srm)  date: $(date -Is)"
log ""

# --- 1. cmake >= 3.20 ---
if have cmake; then
  CV="$(cmake --version | head -1 | awk '{print $3}')"
  if ver_ge "$CV" "3.20"; then
    log "[OK]   cmake $CV (>= 3.20)"
  else
    log "[FAIL] cmake $CV < 3.20"
  fi
else
  log "[FAIL] cmake 不在 PATH"
fi

# --- 2. C++20 宿主编译器 ---
CXX20_OK=0
for c in g++ clang++; do
  if have "$c"; then
    V="$($c --version | head -1)"
    if echo 'static_assert(__cplusplus >= 202002L); int main(){}' \
        | "$c" -std=c++20 -x c++ -fsyntax-only - 2>/dev/null; then
      log "[OK]   $c: $V — C++20 (-fsyntax-only) 通过"
      CXX20_OK=1
    else
      log "[WARN] $c: $V — C++20 语法检查未通过"
    fi
  fi
done
[ "$CXX20_OK" = 1 ] || log "[FAIL] 无可用 C++20 宿主编译器"

# --- 3. 着色器编译器（glslc 优先，glslangValidator 次之） ---
SHADER_CXX=""
if have glslc; then
  SHADER_CXX="glslc"; log "[OK]   glslc $(glslc --version | head -1)"
elif have glslangValidator; then
  SHADER_CXX="glslangValidator"; log "[OK]   glslangValidator $(glslangValidator --version | head -1)"
else
  log "[MISS] glslc 与 glslangValidator 均不在 PATH — 等待 T 补装 glslc"
  log "       回退方案：CMake compile_shaders 目标写占位 SPIR-V（纯 CMake，无需外部工具）"
  log "       apt 可装（本机未执行安装）：sudo apt-get install -y glslc"
  if have apt-cache; then
    C_GLSLC="$(apt-cache policy glslc 2>/dev/null | sed -n 's/^\s*Candidate:\s*//p' | head -1)"
    C_GT="$(apt-cache policy glslang-tools 2>/dev/null | sed -n 's/^\s*Candidate:\s*//p' | head -1)"
    log "       apt 候选版本：glslc=${C_GLSLC:-无}  glslang-tools(glslangValidator)=${C_GT:-无}"
  fi
fi

# --- 4. MinGW 交叉工具链 ---
for t in x86_64-w64-mingw32-g++ x86_64-w64-mingw32-g++-posix \
         x86_64-w64-mingw32-gcc x86_64-w64-mingw32-windres; do
  if have "$t"; then
    log "[OK]   $t: $("$t" --version 2>/dev/null | head -1)"
  else
    log "[MISS] $t 不在 PATH"
  fi
done
if have x86_64-w64-mingw32-g++; then
  log "       默认 g++ target：$(x86_64-w64-mingw32-g++ -dumpmachine 2>/dev/null)，线程模型：$(x86_64-w64-mingw32-g++ -v 2>&1 | grep -o '\-\-enable.threads=[a-z0-9]*' | head -1)"
  log "       工具链文件 cmake/mingw-w64-x86_64.cmake 优先选 g++-posix，缺失时回退 g++(win32)。"
fi

# --- 5. pkg-config / git ---
have pkg-config && log "[OK]   pkg-config $(pkg-config --version)" || log "[MISS] pkg-config"
have git && log "[OK]   git $(git --version | awk '{print $3}')" || log "[MISS] git"

# --- 6. 窗口系统头文件 ---
[ -f /usr/include/X11/Xlib.h ] \
  && log "[OK]   X11 头文件：/usr/include/X11/Xlib.h" \
  || log "[MISS] X11 头文件 /usr/include/X11/Xlib.h（apt: libx11-dev）"
for pc in x11 xcursor wayland-client glfw3; do
  if have pkg-config && pkg-config --exists "$pc" 2>/dev/null; then
    log "[OK]   pkg-config $pc $(pkg-config --modversion "$pc")"
  else
    log "[MISS] pkg-config $pc 不存在"
  fi
done

# --- 7. Vulkan headers / loader / ICD ---
if [ -f /usr/include/vulkan/vulkan.h ]; then
  HV="$(grep -m1 '#define VK_HEADER_VERSION ' /usr/include/vulkan/vulkan_core.h 2>/dev/null | awk '{print $3}')"
  log "[OK]   Vulkan headers：/usr/include/vulkan/vulkan.h (VK_HEADER_VERSION=${HV:-?})"
else
  log "[MISS] Vulkan headers /usr/include/vulkan/vulkan.h（apt: libvulkan-dev）"
fi
ldconfig -p 2>/dev/null | grep -q 'libvulkan.so.1 ' \
  && log "[OK]   libvulkan.so.1：$(ldconfig -p | grep -m1 'libvulkan.so.1 ' | sed 's/.*=> //')" \
  || log "[MISS] libvulkan.so.1 不在 ldconfig 缓存"
ICD_FOUND=0
for d in /usr/share/vulkan/icd.d /etc/vulkan/icd.d /usr/local/share/vulkan/icd.d; do
  if [ -d "$d" ] && [ -n "$(ls -A "$d" 2>/dev/null)" ]; then
    log "[OK]   ICD 目录 $d：$(ls "$d" | tr '\n' ' ')"
    ICD_FOUND=1
  fi
done
if [ "$ICD_FOUND" = 0 ]; then
  log "[MISS] 无 ICD json（/usr|etc|local /share/vulkan/icd.d 均空或缺失）"
  if find /usr/lib -name 'libvulkan_lavapipe.so*' 2>/dev/null | grep -q .; then
    log "       lavapipe 库存在但无 json 清单"
  else
    log "       lavapipe 未安装（apt: mesa-vulkan-drivers vulkan-tools；本机未执行安装）"
  fi
fi

# --- 8. third_party 依赖形态 ---
TP="$PROJ/third_party"
[ -f "$TP/volk/CMakeLists.txt" ] \
  && log "[OK]   third_party/volk 已就位（git clone --depth 1，运行时 dlopen libvulkan）" \
  || log "[MISS] third_party/volk（回退：git clone --depth 1 https://github.com/zeux/volk.git third_party/volk）"
[ -f "$TP/vulkan-headers/include/vulkan/vulkan.h" ] \
  && log "[OK]   third_party/vulkan-headers 已就位（系统 headers 缺失时的交叉回退）" \
  || log "[NOTE] third_party/vulkan-headers 未放置（系统 /usr/include/vulkan 存在时非必需）"
[ -f "$TP/prebuilt/placeholder.spv" ] \
  && log "[OK]   third_party/prebuilt/placeholder.spv（compile_shaders 占位产物）" \
  || log "[MISS] third_party/prebuilt/placeholder.spv"
for h in vma.h stb_image.h; do
  find "$TP" -name "$h" 2>/dev/null | grep -q . \
    && log "[OK]   third_party/$h" \
    || log "[NOTE] $h 未放置（T1 桩代码不需要；后续任务按需引入单头文件）"
done

log ""
log "# 汇总：shader 编译器=${SHADER_CXX:-无(占位方案)}；C++20 宿主编译器 $([ "$CXX20_OK" = 1 ] && echo OK || echo FAIL)"
log "# 待补装（记录不执行）：glslc、mesa-vulkan-drivers(vulkaninfo/lavapipe)、libx11-dev 若缺"
exit 0
