# Chronos Engine — 跨厂商 Vulkan 实时路径追踪音画交响引擎

**Chronos Engine** 是一个 100% 原创、无任何第三方版权资产依赖的跨厂商 **Vulkan 1.2/1.3 实时路径追踪**（Path Tracing）与音乐物理律动演示项目，配套原创电子打击乐曲 **《S3_02 Chronos Engine》**（130 BPM / E 小调 / 97.5 秒）、全程序化 Blender 物理舞台、Nano Banana 定制 PBR 材质与赛博壁画，以及基于同一光追核心的双路离线 4K 32 SPP 制片流水线。

> **免版权独立发布（Clean-Room Open Source）**
> 本仓库源码、GLSL 着色器、MIDI 作曲与混音工程、Blender 建模/物理编排脚本、11 张 Nano Banana PBR 源贴图及 AgX LUT 均为原创或遵循宽松开源协议，可在遵循 [LICENSE](LICENSE)（MIT）与 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) 的前提下自由构建、运行与再分发。

---

## 视频预览（4K 32 SPP Showcase）

[![Chronos Engine — Watch 4K 32-SPP Path-Traced Showcase](docs/video_preview_card.jpg)](https://youtu.be/mvzCVVOcUIQ)

*▲ 点击上方预览卡片直达 **4K（3840×2160）32 SPP** 同源引擎渲染全片（因 GitHub Markdown 会自动过滤外部 `<iframe>` 嵌入式播放器，此处采用高清缩略图卡片跳转）。*

- **International (YouTube 4K)**：<https://youtu.be/mvzCVVOcUIQ>
- **中国大陆观看（Bilibili）**：<https://www.bilibili.com/video/BV1BaCDzvEb8>
- **离线 4K 32 SPP HEVC 原片下载**：[GitHub Release `v1.0.0`](https://github.com/yeungtuzi/chronos_engine/releases/tag/v1.0.0)

---

## Release `v1.0.0` 开箱即用发布物

前往本仓库 **[Releases (`v1.0.0`)](https://github.com/yeungtuzi/chronos_engine/releases/tag/v1.0.0)** 即可直接下载已预先烘焙好全部场景、贴图与音乐的可执行包与 4K 成片：

| 文件名 | 内容与适用环境 |
|---|---|
| **`Chronos_Engine_4K_32spp_HEVC.mp4`** | **4K（3840×2160）32 SPP 离线高画质成片**（BT.709 H.265 `hvc1` @ 20 Mbps + AAC 320k，RTX 4070 Ti 双路 2.1 小时出片） |
| **`chronos-engine-v1.0.0-windows-x86_64.zip`** | Windows 10/11 x64 开箱即用包（含 `chronos_engine.exe`、MinGW 运行时 DLL、`assets/chronos_original/` 与一键启动脚本） |
| **`chronos-engine-v1.0.0-linux-x86_64.zip`** | Linux x86_64 开箱即用包（X11 + `volk` 动态加载 `libvulkan.so.1`，含 `run.sh` / `benchmark.sh`） |
| **`chronos-engine-v1.0.0-macos-arm64.zip`** | macOS Apple Silicon `arm64` 开箱即用包（Cocoa `CAMetalLayer` + 内嵌 `MoltenVK` + CoreAudio，双击 `run.command` 启动） |
| **`SHA256SUMS.txt`** | 上述全部发布物的 SHA-256 校验值 |

---

## 核心技术特性

- **纯正跨厂商 Vulkan 1.2/1.3 架构（零专有 SDK）**：
  - 通过 `volk` 运行时动态加载驱动入口，绝不链接 NVIDIA/厂商专有扩展（适用于 **NVIDIA / AMD / Intel / Moore Threads MTT / Apple Silicon MoltenVK**）。
  - 优先启用硬件光追 **`VK_KHR_ray_query`**；当驱动不支持硬件光追时，自动无缝回退自研 **Compute-BVH2** 光线求交内核。
- **物理光追渲染管线**：
  - 混合 Deferred Primary G-Buffer（支持 6 面视锥裁剪）+ Multi-Bounce NEE/MIS 路径追踪 + 主视线体积雾散射（6 步双瓣散射）。
  - 内置空域降噪（À-Trous 小波滤波）+ 后色调映射 **Catmull-Rom TAA** + **FXAA 3.11** + Blender OCIO **AgX** 3D LUT 电影级色调映射与 Bloom 辉光。
- **性能扩展与跨厂商超分/插帧**：
  - 内置 **AMD FSR 1.0**（EASU + RCAS）与 **TAAU** 通用计算升频（`--dlss` 参数自动优雅回退至 Vulkan TAAU）。
  - 自研跨厂商 **Vulkan Compute 2× 光流/重投影中点帧生成（Frame Generation）**。
  - **渲染分辨率与窗口解耦**：自由拖拽或最大化窗口仅由 GPU 端拉伸显示，渲染内部分辨率严格锁定，仅通过快捷键 `F2` 或启动参数修改。
  - **HDR10 PQ / scRGB 输出**：支持 SDR / HDR 热切换（快捷键 `O`），并支持 `--dump-hdr` 导出 32 位 `.hdr`。
- **绝对音频主时钟同步与物理编排**：
  - 音频播放作为无条件主时钟（Windows WASAPI/waveOut + `steady_clock` 锁相环亚毫秒插值、Linux ALSA/OSS、macOS CoreAudio），视频自动追帧不卡音。
  - 马林巴（含开放 U 型回收滑槽与回流泄流管）、单轨高速霓虹小车（双转向架发光 LED 条）、架子鼓（动态随力度增径与高弹抛物线）、悬吊管钟、颤音琴与 6 盏随节拍摆动的射灯 1:1 严格锁定 MIDI 瞬态。

---

## 实测性能参考（RTX 4070 Ti）

| 模式 / 档位 | 输出分辨率 | 渲染比例 | 上采样 / 帧生成 | 实测帧率 / 耗时 |
|---|---|---|---|---|
| 实时预览推荐（`run.bat`） | 1920×1080 | 0.67 | FSR Quality + 2× FG | **173.8 FPS** |
| 实时 4K 流畅模式（`run_4k_fsr.bat`） | 3840×2160 | 0.50 | FSR Perf + 2× FG | **85.5 FPS** |
| 实时 1080p HDR10（`run_hdr.bat`） | 1920×1080 | 0.67 | FSR Quality + 2× FG | **179.0 FPS** |
| 离线高质量 1080p（`16 SPP, 4 NEE`） | 1920×1080 | 1.00 | 原生关闭超分与 FG | GPU ~192 ms/帧 |
| 离线母版 4K（`32 SPP, 2 NEE` 双路并行） | 3840×2160 | 1.00 | 原生关闭超分与 FG | **双路 ~2.1 小时** + 105s NVENC |

---

## 交互快捷键与常用启动参数

- **`1` / `2` / `3`**：切换质量预设 `Low` / `Medium` / `High`
- **`F2`**：循环切换内部分辨率（`720p` → `1080p` → `1440p` → `4K`）
- **`G`**：循环切换升频模式（`Off` → `FSR` → `TAAU`）
- **`I`**：开关 Vulkan Compute **2× 帧生成**
- **`O`**：切换 **HDR / SDR** 输出
- **`鼠标左键拖拽 / 滚轮 / 右键拖拽`**：以工作室中心为轴安全环绕旋转 / 缩放 / 平移（带防穿墙硬边界）
- **`L` / `R` / `H` / `F1` / `ESC`**：循环开关 / 恢复电影机位 / 开关 HUD / 切换 Deferred·Forward / 退出

---

## 从源码构建与资产复现

> Git 源码仓体积精简；运行所需的 `assets/chronos_original/`（其中 29 组 1K/2K Mipmap PBR 合并包 `hd_textures.bin` 为 179 MiB，超过 GitHub 单文件 100 MiB 上限）已随 **Release 压缩包**附带，也可使用下述脚本在本地从零生成。

### 1. 克隆并构建可执行文件

```bash
git clone --recursive https://github.com/yeungtuzi/chronos_engine.git
cd chronos_engine
```

- **Linux 原生打包（GCC + CMake + `glslc`/`glslangValidator` + `libx11-dev`）**：
  ```bash
  ./scripts/package_linux.sh
  ```
- **Windows MinGW-w64 交叉编译打包（`x86_64-w64-mingw32-g++-posix`）**：
  ```bash
  ./scripts/package_windows.sh
  ```
- **macOS Apple Silicon 原生打包（CMake + MoltenVK）**：
  ```bash
  ./scripts/package_macos.sh ~/chronos-engine --zip dist/chronos-engine-v1.0.0-macos-arm64.zip
  ```

### 2. 本地从零复现资产与离线 4K 渲染（可选）

```bash
# 1) 合成原创 MIDI 配乐 WAV（依赖 fluidsynth、mido、numpy、scipy）
python3 music/render_studio_mix.py

# 2) 构建 29 组 PBR HD 贴图包与程序化环境贴图
python3 tools/build_original_textures.py

# 3) 使用 Blender 4.3+ 程序化建场（乐器、开放 U 型槽、舞台与 4 面赛博兔壁画）
blender --background --python tools/build_original_scene_blender.py -- \
  --base-tex-dir work/chronos_original/base_textures \
  --out-blend work/chronos_original/chronos_studio.blend \
  --out-assets assets/chronos_original \
  --rig-out work/chronos_original/chronos_rig.json

# 4) 1:1 节拍物理弹道与摆动射灯/镜头编排
python3 tools/choreograph_original.py \
  --wav music/out/S3_02_Chronos_Engine.wav

# 5) 通用本地 4K 32 SPP 离线渲染与封装
python3 scripts/render_offline_4k.py --res 4k --spp 32 --workers 2 --codec hevc_nvenc
```

---

## 致谢与许可

- 代码与原创制作工具遵循 **[MIT License](LICENSE)**。
- 使用 [volk](https://github.com/zeux/volk) 动态加载 Vulkan，[Vulkan-Headers](https://github.com/KhronosGroup/Vulkan-Headers) 与 [MoltenVK](https://github.com/KhronosGroup/MoltenVK) 提供标准跨平台接口，色彩管道基于 Blender OpenColorIO / AgX（MIT）。详见 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。
