# 可选交叉工具链：MinGW-w64 x86_64（Windows 端）。
# 用法（在仓库根目录执行；注意 CMake 对
# CMAKE_TOOLCHAIN_FILE 的相对路径按构建目录解析，故此处用绝对路径）：
#   cmake -S vk_pt_demo -B vk_pt_demo/build-mingw \
#         -DCMAKE_TOOLCHAIN_FILE="$PWD/vk_pt_demo/cmake/mingw-w64-x86_64.cmake"
#   cmake --build vk_pt_demo/build-mingw
#
# 声明规则：优先 x86_64-w64-mingw32-g++-posix（pthread 语义，std::thread 可用）；
# 仅当 posix 版缺失时回退默认 x86_64-w64-mingw32-g++（本机默认线程模型为 win32，
# 由 -v 输出中的 --enable-threads=win32 确认）。二者皆缺失则 REQUIRED 报错。
#
# 链接策略：Vulkan 入口经 Volk 运行时 dlopen libvulkan.so.1 / LoadLibrary("vulkan-1.dll")，
# 因此交叉端不需要 Windows Vulkan SDK 的 vulkan-1.lib 导入库。

set(CMAKE_SYSTEM_NAME Windows)
set(CMAKE_SYSTEM_PROCESSOR x86_64)

set(_VKPT_MINGW_PREFIX "x86_64-w64-mingw32")

find_program(_VKPT_MINGW_CXX
  NAMES "${_VKPT_MINGW_PREFIX}-g++-posix" "${_VKPT_MINGW_PREFIX}-g++"
  DOC   "MinGW-w64 C++ compiler (posix preferred, win32 fallback)"
  REQUIRED)
find_program(_VKPT_MINGW_CC
  NAMES "${_VKPT_MINGW_PREFIX}-gcc"
  REQUIRED)
find_program(_VKPT_MINGW_RC
  NAMES "${_VKPT_MINGW_PREFIX}-windres"
  DOC   "Windows resource compiler (.rc)")

set(CMAKE_C_COMPILER   "${_VKPT_MINGW_CC}")
set(CMAKE_CXX_COMPILER "${_VKPT_MINGW_CXX}")
if(_VKPT_MINGW_RC)
  set(CMAKE_RC_COMPILER "${_VKPT_MINGW_RC}")
endif()

# 交叉端只允许在 sysroot/MinGW 前缀内查找库与头文件；程序（宿主工具）不限制。
set(CMAKE_FIND_ROOT_PATH "/usr/${_VKPT_MINGW_PREFIX}")
set(CMAKE_FIND_ROOT_PATH_MODE_PROGRAM NEVER)
set(CMAKE_FIND_ROOT_PATH_MODE_LIBRARY ONLY)
set(CMAKE_FIND_ROOT_PATH_MODE_INCLUDE ONLY)
set(CMAKE_FIND_ROOT_PATH_MODE_PACKAGE ONLY)

# 与顶层 CMakeLists.txt 保持一致的标准（toolchain 先于 project() 生效）。
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

message(STATUS "[vk_pt_demo] MinGW toolchain: CXX=${CMAKE_CXX_COMPILER}"
               " RC=${CMAKE_RC_COMPILER}")
