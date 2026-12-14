# third_party/

零重依赖策略：能系统装的用系统（Vulkan headers、libvulkan loader），
装不了的以单文件/浅克隆放这里。

## 已就位

| 路径 | 来源 | 用途 |
|---|---|---|
| `volk/` | `git clone --depth 1 https://github.com/zeux/volk.git`（2026-12-11） | Vulkan loader 包装：Linux `dlopen("libvulkan.so.1")`、Windows `LoadLibrary("vulkan-1.dll")`，交叉端因此不需要 Windows Vulkan SDK 的 `vulkan-1.lib` |
| `vulkan-headers/` | `git clone --depth 1 https://github.com/KhronosGroup/Vulkan-Headers.git`（2026-12-11） | 系统 Vulkan headers 缺失时的回退（MinGW sysroot 无 /usr/x86_64-w64-mingw32/include/vulkan）；CMakeLists 先 find_path 系统头，再落此处并置 `VULKAN_HEADERS_INSTALL_DIR` 供 volk 使用 |
| `prebuilt/placeholder.spv` | 手工提交（40 字节 header-only SPIR-V） | glslc/glslangValidator 均缺失时 `compile_shaders` 的占位产物 |

复现命令（若上述目录丢失）：

```bash
git clone --depth 1 https://github.com/zeux/volk.git vk_pt_demo/third_party/volk
git clone --depth 1 https://github.com/KhronosGroup/Vulkan-Headers.git vk_pt_demo/third_party/vulkan-headers
```

## 未就位（按需引入，T1 桩代码不需要）

- `VMA`（vhma / VmaAllocator）：后续显存分配任务引入单头文件版。
- `stb_image.h`：点云/贴图加载任务引入。

## 着色器

`shaders/*.glsl` 由顶层 `compile_shaders` target 编译为 SPIR-V；
glslc / glslangValidator 均缺失时该 target 拷贝本目录 `prebuilt/placeholder.spv`
（40 字节 header-only SPIR-V：magic/version/generator/bound/schema +
OpCapability Shader + OpMemoryModel Logical/Simple），等待补装 glslc 后
有真实 .glsl 源即自动切回真实编译。
