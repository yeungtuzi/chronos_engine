# Third-Party Notices & Original Asset Provenance

All original C++ source code, Vulkan compute/fragment/vertex shaders, procedural Blender geometry builders, choreography scripts, and MIDI composition scripts in this repository are original works licensed under the [MIT License](LICENSE).

## Open-Source Dependencies

| Component | Location | License | Notes |
|---|---|---|---|
| **volk** | `third_party/volk` (submodule, `https://github.com/zeux/volk.git`) | MIT | Dynamic Vulkan meta-loader (`Arseny Kapoulkine`). |
| **Vulkan-Headers** | `third_party/vulkan-headers` (submodule, `https://github.com/KhronosGroup/Vulkan-Headers.git`) | Apache-2.0 OR MIT | Official Khronos Group C/C++ Vulkan headers. |
| **AgX & Filmic OCIO Color LUTs** | `assets/look/` (`look_agx_srgb.cube`, `*.spi1d`, baked LUT) | MIT | Derived from Blender / Troy Sobotka / EaryChow OpenColorIO AgX mathematical color transforms. |
| **Vulkan-Loader** (`libvulkan.1.dylib`) & **MoltenVK** (`libMoltenVK.dylib`) | Bundled in `chronos-engine-v*-macos-arm64.zip` (`lib/`) | Apache-2.0 | Khronos Group & Brenwill Workshop Vulkan portability layer on Apple Metal. |
| **MinGW-w64 / GCC Runtime DLLs** (`libstdc++-6.dll`, `libgcc_s_seh-1.dll`, `libwinpthread-1.dll`) | Bundled in `chronos-engine-v*-windows-x86_64.zip` | GPL-3.0-with-GCC-exception (3.1) / MIT-style (`winpthread`) | Standard GCC runtime libraries built with `x86_64-w64-mingw32-g++-posix`, redistributable under GCC Runtime Library Exception 3.1. |

## Original Media & Textures

- **Musical Score & Studio Mix (`music/`)**: `S3_02_Chronos_Engine` (`130 BPM`, E Minor, `97.45s`) is an original algorithmic MIDI composition authored in `music/compose_scores.py` and rendered via FluidSynth (using open-source SoundFonts `MuseScore_General_Lite.sf3` / `FluidR3_GM.sf2`) + custom DSP mastering (`music/render_studio_mix.py`).
- **PBR Textures & Cyber-Rabbit Murals (`assets/hd_sources_original/`)**: All 11 source textures (anodized aluminum, brass, bronze cymbal, drumhead leather, rosewood, oak floor, acoustic studio wall, steel truss, and 3 cyber-rabbit murals) were freshly generated from original prompts using Google DeepMind Nano Banana (`Gemini` / Google One Ultra subscription) and seamlessly processed in `tools/build_original_textures.py`.
- **3D Kinetic Studio & Choreography (`tools/`)**: Built purely procedurally in Blender 4.5 (`tools/build_original_scene_blender.py`) and ballistically choreographed 1:1 to MIDI transients (`tools/choreograph_original.py`), using zero external copyrighted models, animations, HDRIs, or audio files.
