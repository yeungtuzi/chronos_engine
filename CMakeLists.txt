# Chronos Engine — Cross-vendor Vulkan 1.2/1.3 real-time path tracer & kinetic studio
# 技术路线：Vulkan-Headers + Volk（运行时 dlopen libvulkan.so.1 / vulkan-1.dll）
#           + Win32 / Xlib / Cocoa CAMetalLayer 原生窗口 + CMake 统一构建。
cmake_minimum_required(VERSION 3.20)
project(chronos_engine
  LANGUAGES C CXX            # C：third_party/volk/volk.c 需要
  VERSION 1.0.0)
if(APPLE)
  enable_language(OBJCXX)
endif()

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT CMAKE_CONFIGURATION_TYPES AND NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
  message(STATUS "[vk_pt_demo] CMAKE_BUILD_TYPE not set, defaulting to Release")
endif()

# 离屏冒烟：编译宏（运行参数 --headless 由 main.cpp 解析，二者并存）。
option(VK_PT_DEMO_HEADLESS "Pre-define VKPT_HEADLESS_DEFAULT (headless smoke default)" OFF)
if(VK_PT_DEMO_HEADLESS)
  add_compile_definitions(VKPT_HEADLESS_DEFAULT)
endif()

# ---------------------------------------------------------------- Vulkan 加载
# Vulkan headers：系统 /usr/include 优先；缺失（典型为 MinGW sysroot）时回退
# third_party/vulkan-headers（git clone --depth 1，见 third_party/README.md）。
set(VKPT_THIRD_PARTY "${CMAKE_CURRENT_SOURCE_DIR}/third_party")
find_path(VULKAN_INCLUDE_DIR
  NAMES vulkan/vulkan.h
  HINTS "/opt/homebrew/include" "/usr/local/include"
  DOC "Vulkan headers (vulkan/vulkan.h)")
if(NOT VULKAN_INCLUDE_DIR
   AND EXISTS "${VKPT_THIRD_PARTY}/vulkan-headers/include/vulkan/vulkan.h")
  set(VULKAN_INCLUDE_DIR "${VKPT_THIRD_PARTY}/vulkan-headers/include")
  # volk 的 VOLK_PULL_IN_VULKAN 走 "${VULKAN_HEADERS_INSTALL_DIR}/include"。
  set(VULKAN_HEADERS_INSTALL_DIR "${VKPT_THIRD_PARTY}/vulkan-headers")
  message(STATUS "[vk_pt_demo] 系统 Vulkan headers 缺失，使用 third_party/vulkan-headers")
endif()
if(NOT VULKAN_INCLUDE_DIR)
  message(FATAL_ERROR "vulkan/vulkan.h not found (apt: libvulkan-dev / Vulkan-Headers)")
endif()

# Volk 平台宏必须在 add_subdirectory(volk) 前强制设置，确保 vkCreateXlibSurfaceKHR /
# vkCreateWin32SurfaceKHR 被编入 volk.c 并暴露给上层。
if(WIN32)
  set(_VKPT_PLATFORM_DEFINE "VK_USE_PLATFORM_WIN32_KHR")
elseif(APPLE)
  set(_VKPT_PLATFORM_DEFINE "VK_USE_PLATFORM_METAL_EXT")
else()
  set(_VKPT_PLATFORM_DEFINE "VK_USE_PLATFORM_XLIB_KHR")
endif()
set(VOLK_STATIC_DEFINES "${_VKPT_PLATFORM_DEFINE}" CACHE STRING "Volk platform defines" FORCE)

# 优先 Volk（third_party/volk，git clone --depth 1；见 third_party/README.md）。
# Volk 缺失时回退系统 libvulkan.so 直链（仅 Linux 端可用；交叉端必须有 Vulkan headers）。
if(EXISTS "${VKPT_THIRD_PARTY}/volk/CMakeLists.txt")
  add_subdirectory("${VKPT_THIRD_PARTY}/volk")
  set(VKPT_USE_VOLK ON)
else()
  message(STATUS "[vk_pt_demo] third_party/volk 缺失，回退系统 vulkan loader 直链")
endif()

set(VKPT_SOURCES
  src/main.cpp
  src/core/quality_preset.cpp
  src/cpu/bvh.cpp
  src/cpu/builtin_scene.cpp
  src/cpu/cpu_renderer.cpp
  src/vk/context.cpp
  src/vk/swapchain.cpp
  src/vk/buffer_image.cpp
  # T4：程序化场景 / PBR 贴图库 / 相机（纯 CPU、无 Vulkan 依赖，CPU 参考后端 T4b 同样复用）
  src/scene/scene.cpp
  src/scene/procedural_textures.cpp
  src/scene/camera.cpp
  # T4c：Pipe Dream 离线同源资产加载器与交互控制层
  src/scene/pd_asset.cpp
  src/scene/pd_interaction.cpp
  # T5：BLAS/TLAS + Compute-BVH 回退 + Deferred/Forward PrimaryPass + PathTrace Pass
  src/render/accel_struct.cpp
  src/render/primary_pass.cpp
  src/render/pt_pass.cpp
  src/render/post_pass.cpp
  src/render/taa_pass.cpp
  src/audio/music.cpp
  # T9：零外部字体依赖 HUD + 实时交互层（Timeline / CameraController），两条后端共用
  src/ui/hud_pass.cpp
  src/ui/hud_vk.cpp
  src/ui/camera_controller.cpp
)
if(WIN32)
  list(APPEND VKPT_SOURCES src/platform/window_win32.cpp)
elseif(APPLE)
  list(APPEND VKPT_SOURCES src/platform/window_macos.mm)
  set_source_files_properties(src/platform/window_macos.mm PROPERTIES COMPILE_OPTIONS "-fobjc-arc")
else()
  list(APPEND VKPT_SOURCES src/platform/window_linux.cpp)
endif()

add_executable(chronos_engine ${VKPT_SOURCES})
target_include_directories(chronos_engine PRIVATE
  "${CMAKE_CURRENT_SOURCE_DIR}/src"
  "${VULKAN_INCLUDE_DIR}"
)
target_compile_features(chronos_engine PRIVATE cxx_std_20)


# 运行目录下的 configs/presets.json 缺失时回退到源码树（编译期路径注入）。
target_compile_definitions(chronos_engine PRIVATE
  VKPT_SOURCE_PRESETS_JSON="${CMAKE_CURRENT_SOURCE_DIR}/configs/presets.json"
  VKPT_SOURCE_ASSETS_DIR="${CMAKE_CURRENT_SOURCE_DIR}/assets/chronos_original"
  VKPT_SHADER_DIR="${CMAKE_CURRENT_BINARY_DIR}/shaders")
file(COPY "${CMAKE_CURRENT_SOURCE_DIR}/configs"
     DESTINATION "${CMAKE_CURRENT_BINARY_DIR}")

if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
  target_compile_options(chronos_engine PRIVATE -Wall -Wextra -Wno-missing-field-initializers)
endif()

if(VKPT_USE_VOLK)
  target_link_libraries(chronos_engine PRIVATE volk::volk)
  target_compile_definitions(chronos_engine PRIVATE VKPT_USE_VOLK)
else()
  find_library(VULKAN_LIBRARY NAMES vulkan REQUIRED)
  target_link_libraries(chronos_engine PRIVATE "${VULKAN_LIBRARY}")
  target_compile_definitions(chronos_engine PRIVATE "${_VKPT_PLATFORM_DEFINE}")
endif()

find_package(Threads REQUIRED)
target_link_libraries(chronos_engine PRIVATE Threads::Threads)
if(WIN32)
  target_link_libraries(chronos_engine PRIVATE winmm)  # music.cpp waveOut push
endif()

# ---------------------------------------------------------------- 平台窗口
if(WIN32)
  # Win32 原生窗口；Vulkan 入口经 Volk LoadLibrary("vulkan-1.dll")，不链 vulkan-1.lib。
  target_link_libraries(chronos_engine PRIVATE user32 gdi32)
elseif(APPLE)
  target_link_libraries(chronos_engine PRIVATE
    "-framework Cocoa"
    "-framework QuartzCore"
    "-framework AudioToolbox")
  target_link_options(chronos_engine PRIVATE
    "-Wl,-rpath,@executable_path"
    "-Wl,-rpath,@executable_path/lib"
    "-Wl,-rpath,/opt/homebrew/lib")
else()
  find_package(X11 REQUIRED)   # Linux 端优先原生 Xlib（最小依赖，不用 GLFW）
  target_link_libraries(chronos_engine PRIVATE X11::X11)
endif()

# ---------------------------------------------------------------- 着色器编译
# GLSL -> SPIR-V 构建期编译，自定义 target `compile_shaders`。
# glslangValidator 使用 -V --target-env vulkan1.2；glslc 同等传递 --target-env=vulkan1.2。
find_program(GLSLC glslc
  HINTS "/opt/homebrew/bin" "/usr/local/bin")
find_program(GLSLANG_VALIDATOR glslangValidator
  HINTS "$ENV{VULKAN_SDK}/bin" "/opt/homebrew/bin" "/usr/local/bin")
file(GLOB VKPT_GLSL_SOURCES CONFIGURE_DEPENDS
     "${CMAKE_CURRENT_SOURCE_DIR}/shaders/*.vert"
     "${CMAKE_CURRENT_SOURCE_DIR}/shaders/*.frag"
     "${CMAKE_CURRENT_SOURCE_DIR}/shaders/*.comp"
     "${CMAKE_CURRENT_SOURCE_DIR}/shaders/*.glsl")
file(GLOB VKPT_GLSL_INCLUDES CONFIGURE_DEPENDS
     "${CMAKE_CURRENT_SOURCE_DIR}/shaders/include/*.glsl")

if(VKPT_GLSL_SOURCES AND (GLSLC OR GLSLANG_VALIDATOR))
  file(MAKE_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/shaders")
  set(VKPT_SPV_DEPS)
  foreach(_src IN LISTS VKPT_GLSL_SOURCES)
    get_filename_component(_fname "${_src}" NAME)
    set(_out "${CMAKE_CURRENT_BINARY_DIR}/shaders/${_fname}.spv")
    if(GLSLANG_VALIDATOR)
      add_custom_command(OUTPUT "${_out}"
        COMMAND "${GLSLANG_VALIDATOR}" -V --target-env vulkan1.2
                "-I${CMAKE_CURRENT_SOURCE_DIR}/shaders"
                "${_src}" -o "${_out}"
        DEPENDS "${_src}" ${VKPT_GLSL_INCLUDES} VERBATIM)
    else()
      add_custom_command(OUTPUT "${_out}"
        COMMAND "${GLSLC}" --target-env=vulkan1.2
                "-I${CMAKE_CURRENT_SOURCE_DIR}/shaders"
                "${_src}" -o "${_out}"
        DEPENDS "${_src}" ${VKPT_GLSL_INCLUDES} VERBATIM)
    endif()
    list(APPEND VKPT_SPV_DEPS "${_out}")
  endforeach()
  # Compute-BVH 回退变体（USE_HW_RAY_QUERY=0）
  if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/shaders/pathtrace.comp")
    set(_pt_src "${CMAKE_CURRENT_SOURCE_DIR}/shaders/pathtrace.comp")
    set(_pt_bvh_out "${CMAKE_CURRENT_BINARY_DIR}/shaders/pathtrace_bvh.comp.spv")
    if(GLSLANG_VALIDATOR)
      add_custom_command(OUTPUT "${_pt_bvh_out}"
        COMMAND "${GLSLANG_VALIDATOR}" -V --target-env vulkan1.2 -DUSE_HW_RAY_QUERY=0
                "-I${CMAKE_CURRENT_SOURCE_DIR}/shaders"
                "${_pt_src}" -o "${_pt_bvh_out}"
        DEPENDS "${_pt_src}" ${VKPT_GLSL_INCLUDES} VERBATIM)
    else()
      add_custom_command(OUTPUT "${_pt_bvh_out}"
        COMMAND "${GLSLC}" --target-env=vulkan1.2 -DUSE_HW_RAY_QUERY=0
                "-I${CMAKE_CURRENT_SOURCE_DIR}/shaders"
                "${_pt_src}" -o "${_pt_bvh_out}"
        DEPENDS "${_pt_src}" ${VKPT_GLSL_INCLUDES} VERBATIM)
    endif()
    list(APPEND VKPT_SPV_DEPS "${_pt_bvh_out}")
  endif()
  add_custom_target(compile_shaders DEPENDS ${VKPT_SPV_DEPS})
elseif(EXISTS "${VKPT_THIRD_PARTY}/prebuilt/placeholder.spv")
  # 占位方案 A（预提交 .spv）：header-only SPIR-V 模块（magic/version/
  # generator/bound/schema + OpCapability Shader + OpMemoryModel Logical/Simple），
  # 40 字节二进制，构建期仅 copy，无外部工具。
  message(STATUS "[vk_pt_demo] glslc/glslangValidator 均缺失 -> compile_shaders 用预提交占位 SPIR-V（等待 T 补装 glslc）")
  add_custom_target(compile_shaders
    COMMAND "${CMAKE_COMMAND}" -E make_directory "${CMAKE_CURRENT_BINARY_DIR}/shaders"
    COMMAND "${CMAKE_COMMAND}" -E copy_if_different
            "${VKPT_THIRD_PARTY}/prebuilt/placeholder.spv"
            "${CMAKE_CURRENT_BINARY_DIR}/shaders/placeholder.spv"
    COMMAND "${CMAKE_COMMAND}" -E echo
            "[compile_shaders] placeholder.spv copied (no GLSL sources / no shader compiler)"
    BYPRODUCTS "${CMAKE_CURRENT_BINARY_DIR}/shaders/placeholder.spv"
    VERBATIM)
else()
  # 占位方案 B（纯 CMake 兜底）：预提交文件也缺失时写文本说明。
  message(STATUS "[vk_pt_demo] 无 shader 编译器且无预提交 .spv -> 写文本占位说明")
  file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/placeholder.txt"
       "placeholder: glslc/glslangValidator missing; awaiting T to install glslc\n")
  add_custom_target(compile_shaders
    COMMAND "${CMAKE_COMMAND}" -E make_directory "${CMAKE_CURRENT_BINARY_DIR}/shaders"
    COMMAND "${CMAKE_COMMAND}" -E copy_if_different
            "${CMAKE_CURRENT_BINARY_DIR}/placeholder.txt"
            "${CMAKE_CURRENT_BINARY_DIR}/shaders/placeholder.txt"
    BYPRODUCTS "${CMAKE_CURRENT_BINARY_DIR}/shaders/placeholder.txt"
    VERBATIM)
endif()

add_dependencies(chronos_engine compile_shaders)
