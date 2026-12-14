#include "core/quality_preset.hpp"
#include "shared/look.hpp"
#include "cpu/builtin_scene.hpp"
#include "cpu/cpu_renderer.hpp"
#include "platform/window.hpp"
#include "render/accel_struct.hpp"
#include "render/primary_pass.hpp"
#include "render/pt_pass.hpp"
#include "render/post_pass.hpp"
#include "render/taa_pass.hpp"
#include "audio/music.hpp"
#include "scene/camera.hpp"
#include "scene/pd_asset.hpp"
#include "scene/pd_interaction.hpp"
#include "scene/procedural_textures.hpp"
#include "scene/scene.hpp"
#include "shared/sky.hpp"
#include "ui/camera_controller.hpp"
#include "ui/hud_pass.hpp"
#include "ui/hud_vk.hpp"
#include "ui/timeline.hpp"
#include "vk/buffer_image.hpp"
#include "vk/context.hpp"
#include "vk/swapchain.hpp"

#include <array>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <string>
#include <thread>

#ifndef VKPT_DEFAULT_PRESETS_JSON
#define VKPT_DEFAULT_PRESETS_JSON "configs/presets.json"  // 运行目录相对路径兜底
#endif
#ifndef VKPT_SOURCE_PRESETS_JSON
#define VKPT_SOURCE_PRESETS_JSON ""  // CMake 注入的源码树路径（编译期）
#endif

namespace {

enum class BackendKind : uint8_t { Cpu = 0, Vulkan = 1, Auto = 2 };
enum class SceneMode : uint8_t { Pipedream = 0, Builtin = 1 };

struct AppArgs {
  bool headless = false;
  bool has_frames_arg = false;
  uint64_t frames = 0;
  uint32_t width = 0;   // 0 = 未显式给出（T3：默认 1920x1080，来自 presets runtime，缺省 1920x1080）
  uint32_t height = 0;
  uint32_t window_width = 0;   // 0 = 初始与渲染输出一致；设值后独立于渲染分辨率（GPU 拉伸显示）
  uint32_t window_height = 0;
  bool has_window_res = false;
  bool vsync = false;
  bool force_compute_bvh = false;
  bool validation_override = false;
  bool validation_value = false;
  std::string dump_ppm;
  std::string dump_times;     // --dump-times "0,18,..."：headless 单次长跑按时刻抽帧写 ppm
  std::string cam_sweep_out;  // --cam-sweep-out <dir>：在 6 个极端 user 机位出图校验不出房
  bool cam_test = false;      // --cam-test：合成输入序列验证 orbit 轴心/界（不渲染）
  // ---- T3 质量预设 ----
  bool dump_presets = false;
  bool dump_presets_json = false;  // --dump-presets=json
  vkpt::core::QualityLevel preset = vkpt::core::QualityLevel::Medium;  // 默认启动档位 Medium
  bool preset_explicit = false;
  vkpt::core::PipelineKind pipeline = vkpt::core::PipelineKind::Deferred;
  std::string presets_path;        // --presets <path>；空 = 自动探测
  bool presets_path_explicit = false;
  // ---- T4b CPU 参考后端 ----
  BackendKind backend = BackendKind::Cpu;
  std::string out_dir;
  bool denoise_enabled = true;
  bool no_music = false;
  bool json_out = false;
  std::string json_out_path;
  uint32_t threads = 0;
  // ---- T4 场景/贴图/相机 ----
  bool dump_scene = false;
  bool clock_check = false;   // --dump-scene：打印场景统计后退出（不进 Vulkan/CPU 渲染）
  // ---- T4c Pipe Dream 资产与时间轴/机位 ----
  SceneMode scene_mode = SceneMode::Pipedream;
  std::string assets_dir;
  vkpt::scene::CameraController::Mode camera_mode = vkpt::scene::CameraController::Mode::Cinematic;
  double start_time_sec = 0.0;
  // 显示变换的线性域标定系数：烘焙 AgX LUT 的输入是场景线性辐射，离线/实时的 0.36 EV
  // 偏差用这个标量吸收（--set look_gain=1.33）。必须乘在线性域、进 LUT 之前。
  float look_gain = 1.33f;
  float probe_weight = 0.0f;  // --set probe_weight=<f>（默认 0 关偏色探针）
  float vol_scale = 1.0f;     // --set vol_scale=<f>（体积散射倍率）
  // ---- T9 HUD / benchmark / 实时交互 ----
  bool hud = true;                    // 默认开；--hud off 关闭
  bool hud_explicit = false;
  bool benchmark = false;             // --benchmark：跑完 N 帧后输出结构化 JSON
  bool loop_playback = true;          // L 键初始态（成片循环）
  vkpt::ui::CameraControllerConfig camera_cfg{};
  // ---- Benchmark / Fidelity / Upscaler / HDR Extensions ----
  std::string bench_profile;
  bool preset_is_ultra = false;
  bool has_width = false;
  bool has_height = false;
  bool has_pipeline = false;
  std::optional<float> render_scale_ov;
  std::optional<uint32_t> spp_ov;
  std::optional<uint32_t> bounces_ov;
  std::optional<uint32_t> nee_samples_ov;
  std::optional<uint32_t> vol_steps_ov;
  std::optional<uint32_t> taa_history_ov;
  std::optional<uint32_t> atrous_ov;
  std::optional<float> aniso_ov;
  std::optional<float> mip_bias_ov;
  std::optional<bool> hd_textures_ov;
  std::optional<bool> bloom_ov;
  std::optional<float> bloom_strength_ov;
  std::optional<float> bloom_threshold_ov;
  std::optional<bool> dof_ov;
  std::optional<float> dof_fstop_ov;
  std::optional<float> dof_focus_ov;
  std::optional<bool> ca_ov;
  std::optional<float> ca_strength_ov;
  std::optional<bool> clearcoat_ov;
  std::optional<float> clearcoat_scale_ov;
  std::optional<bool> detail_bump_ov;
  std::optional<float> detail_strength_ov;
  std::optional<vkpt::core::UpscalerMode> upscaler_ov;
  std::string upscaler_requested = "off";
  std::optional<float> upscaler_quality_scale_ov;
  std::string upscaler_quality_name = "native";
  std::optional<float> sharpness_ov;
  vkpt::ColorMode color_mode = vkpt::ColorMode::Sdr;
  bool has_color_mode = false;
  float hdr_peak_nits = 1000.0f;
  float hdr_paper_white_nits = 203.0f;
  std::string dump_hdr;
  std::optional<bool> perf_opt_ov;
  std::optional<bool> frustum_cull_ov;
  std::optional<bool> aa_ov;
  bool frame_gen_2x = false;
  bool has_frame_gen_flag = false;
};

void print_usage() {
  std::printf(
      "usage: chronos_engine [options]\n"
      "  --backend <cpu|vulkan|auto>  Rendering backend (default cpu)\n"
      "  --headless                   Run offscreen without opening a window\n"
      "  --frames <N>                 Exit after N frames (default 5 in headless, 1 in cpu, 0=loop)\n"
      "  --res <720p|1080p|1440p|4k|WxH>  Render output resolution shortcut\n"
      "  --width <W> / --height <H>   Render output width & height (default 1920x1080)\n"
      "  --window-res <720p|1080p|1440p|4k|WxH>  Initial window/swapchain size (GPU stretches render res)\n"
      "  --render-scale <0.25..2.0>   Internal resolution scale (<1 upscaled, >1 SSAA)\n"
      "  --preset <low|medium|high|ultra>  Quality preset at startup (default medium)\n"
          "  --bench-profile <name>       1080p_high | 1440p_ultra | 4k_fsr_perf | 4k_fsr_fg | 4k_fsr_quality |\n"
      "                               4k_taau_quality | 4k_hdr_fsr_quality | 4k_ultra | 4k_extreme\n"
      "  --pipeline <deferred|forward>  Primary shading pipeline (default deferred)\n"
      "  --spp <1..64> / --bounces <0..12> / --nee-samples <1..8> / --vol-steps <1..8>\n"
      "  --taa-history <1..64> / --atrous <0..6> / --denoise <on|off>\n"
      "  --aniso <1..16> / --mip-bias <-2..2> / --hd-textures <on|off>\n"
      "  --tex-quality <low|medium|high|ultra>\n"
      "  --bloom <on|off> [--bloom-strength F --bloom-threshold F]\n"
      "  --dof <on|off> [--dof-fstop F --dof-focus M] / --ca <on|off> [--ca-strength F]\n"
      "  --clearcoat <on|off> [--clearcoat-scale F] / --detail-bump <on|off> [--detail-strength F]\n"
      "  --upscaler <off|fsr|taau|dlss>  (--fsr / --taau; --dlss falls back cleanly to Vulkan TAAU)\n"
      "  --upscaler-quality <ultra_perf|perf|balanced|quality|ultra_quality|native|ssaa150|ssaa200>\n"
      "  --sharpness <0..1>           RCAS sharpening strength\n"
      "  --perf-opt <on|off>          Adaptive LOD & shader perf optimizations (default on)\n"
      "  --frustum-cull <on|off>      Primary G-Buffer 6-plane frustum culling (default on)\n"
      "  --aa <on|off>                Post-tonemap Catmull-Rom TAA + FXAA 3.11 (default on)\n"
      "  --frame-gen <off|2x>         Cross-vendor Vulkan compute midpoint frame gen (default off)\n"
      "  --color-mode <sdr|hdr|auto>  (--hdr / --sdr; standard Vulkan HDR10 PQ / scRGB)\n"
      "  --hdr-peak-nits <200..4000>  --hdr-paper-white <80..500>\n"
      "  --dump-ppm <path>            Write final offscreen frame as PPM (tonemapped preview in HDR)\n"
      "  --dump-hdr <path>            Write final offscreen frame as 32-bit Radiance .hdr\n"
      "  --out-dir <dir> / --no-music / --vsync / --validation / --no-validation / --force-compute-bvh\n"
      "  --presets <path> / --dump-presets[=json] / --dump-scene / --clock-check / --cam-test\n"
      "  --scene <chronos|builtin> / --assets-dir <path> / --camera <cinematic|user>\n"
      "  --time <sec> / --loop <on|off> / --hud <on|off> / --benchmark [--json-out FILE]\n"
      "  --help                       Show this help\n"
      "controls: [1/2/3] preset  [F2] resolution (720p/1080p/1440p/4K)  [G] upscaler  [I] frame-gen\n"
      "          [O] HDR/SDR  [Left-drag] orbit  [Wheel] zoom  [R] cine cam  [L] loop  [H] HUD  [F1] pipeline  [ESC] quit\n");
}

bool parse_float_arg(const char* s, float& out) {
  if (!s || *s == '\0') return false;
  char* end = nullptr;
  const float v = std::strtof(s, &end);
  if (!end || *end != '\0' || !std::isfinite(v)) return false;
  out = v;
  return true;
}

bool parse_on_off(const char* s, bool& out) {
  return vkpt::ui::hud_enabled_from_string(s ? s : "", &out);
}

bool parse_resolution_arg(const std::string& s, uint32_t& out_w, uint32_t& out_h) {
  if (s == "720p") { out_w = 1280; out_h = 720; return true; }
  if (s == "1080p") { out_w = 1920; out_h = 1080; return true; }
  if (s == "1440p" || s == "2k") { out_w = 2560; out_h = 1440; return true; }
  if (s == "4k" || s == "2160p") { out_w = 3840; out_h = 2160; return true; }
  const size_t sep = s.find_first_of("xX*,");
  if (sep == std::string::npos) return false;
  uint32_t w = 0, h = 0;
  char* end1 = nullptr;
  char* end2 = nullptr;
  const unsigned long uw = std::strtoul(s.substr(0, sep).c_str(), &end1, 10);
  const unsigned long uh = std::strtoul(s.substr(sep + 1).c_str(), &end2, 10);
  if (!end1 || *end1 != '\0' || !end2 || *end2 != '\0' || uw == 0 || uh == 0 ||
      uw > 16384 || uh > 16384) {
    return false;
  }
  w = static_cast<uint32_t>(uw);
  h = static_cast<uint32_t>(uh);
  out_w = w;
  out_h = h;
  return true;
}

bool parse_upscaler_quality_arg(const std::string& s, float& out_scale, std::string& out_name) {
  if (s == "ultra_perf" || s == "ultra_performance") { out_scale = 0.33f; out_name = "ultra_perf"; return true; }
  if (s == "perf" || s == "performance") { out_scale = 0.50f; out_name = "perf"; return true; }
  if (s == "balanced") { out_scale = 0.58f; out_name = "balanced"; return true; }
  if (s == "quality") { out_scale = 0.67f; out_name = "quality"; return true; }
  if (s == "ultra_quality") { out_scale = 0.77f; out_name = "ultra_quality"; return true; }
  if (s == "native" || s == "dlaa") { out_scale = 1.00f; out_name = s; return true; }
  if (s == "ssaa150") { out_scale = 1.50f; out_name = "ssaa150"; return true; }
  if (s == "ssaa200") { out_scale = 2.00f; out_name = "ssaa200"; return true; }
  return false;
}

bool parse_u32(const char* s, uint32_t& out) {
  if (!s || *s == '\0') return false;
  char* end = nullptr;
  const unsigned long v = std::strtoul(s, &end, 10);
  if (!end || *end != '\0') return false;
  out = static_cast<uint32_t>(v);
  return true;
}

bool parse_u64(const char* s, uint64_t& out) {
  if (!s || *s == '\0') return false;
  char* end = nullptr;
  const unsigned long long v = std::strtoull(s, &end, 10);
  if (!end || *end != '\0') return false;
  out = static_cast<uint64_t>(v);
  return true;
}

bool parse_args(int argc, char** argv, AppArgs& args) {
#ifdef VKPT_HEADLESS_DEFAULT
  args.headless = true;
#endif
  for (int i = 1; i < argc; ++i) {
    const char* a = argv[i];
    if (std::strcmp(a, "--headless") == 0) {
      args.headless = true;
    } else if (std::strcmp(a, "--frames") == 0 && i + 1 < argc) {
      if (!parse_u64(argv[++i], args.frames)) return false;
      args.has_frames_arg = true;
    } else if (std::strcmp(a, "--width") == 0 && i + 1 < argc) {
      if (!parse_u32(argv[++i], args.width) || args.width == 0) return false;
      args.has_width = true;
    } else if (std::strcmp(a, "--height") == 0 && i + 1 < argc) {
      if (!parse_u32(argv[++i], args.height) || args.height == 0) return false;
      args.has_height = true;
    } else if (std::strcmp(a, "--res") == 0 && i + 1 < argc) {
      if (!parse_resolution_arg(argv[++i], args.width, args.height)) {
        std::fprintf(stderr, "--res invalid value '%s'\n", argv[i]);
        return false;
      }
      args.has_width = true;
      args.has_height = true;
    } else if (std::strcmp(a, "--window-res") == 0 && i + 1 < argc) {
      if (!parse_resolution_arg(argv[++i], args.window_width, args.window_height)) {
        std::fprintf(stderr, "--window-res invalid value '%s'\n", argv[i]);
        return false;
      }
      args.has_window_res = true;
    } else if (std::strcmp(a, "--render-scale") == 0 && i + 1 < argc) {
      float v = 1.0f;
      if (!parse_float_arg(argv[++i], v) || v < 0.25f || v > 2.0f) {
        std::fprintf(stderr, "--render-scale expects [0.25..2.0], got '%s'\n", argv[i]);
        return false;
      }
      args.render_scale_ov = v;
    } else if (std::strcmp(a, "--vsync") == 0) {
      args.vsync = true;
    } else if (std::strcmp(a, "--validation") == 0) {
      args.validation_override = true;
      args.validation_value = true;
    } else if (std::strcmp(a, "--no-validation") == 0) {
      args.validation_override = true;
      args.validation_value = false;
    } else if (std::strcmp(a, "--force-compute-bvh") == 0) {
      args.force_compute_bvh = true;
    } else if (std::strcmp(a, "--dump-ppm") == 0 && i + 1 < argc) {
      args.dump_ppm = argv[++i];
    } else if (std::strcmp(a, "--dump-hdr") == 0 && i + 1 < argc) {
      args.dump_hdr = argv[++i];
    } else if (std::strcmp(a, "--dump-times") == 0 && i + 1 < argc) {
      args.dump_times = argv[++i];
    } else if (std::strcmp(a, "--cam-sweep-out") == 0 && i + 1 < argc) {
      args.cam_sweep_out = argv[++i];
    } else if (std::strcmp(a, "--cam-test") == 0) {
      args.cam_test = true;
    } else if (std::strcmp(a, "--preset") == 0 && i + 1 < argc) {
      const char* ps = argv[++i];
      if (std::strcmp(ps, "ultra") == 0) {
        args.preset = vkpt::core::QualityLevel::High;
        args.preset_explicit = true;
        args.preset_is_ultra = true;
      } else {
        const auto lvl = vkpt::core::parse_quality_level(ps);
        if (!lvl) {
          std::fprintf(stderr, "--preset expects low|medium|high|ultra, got '%s'\n", ps);
          return false;
        }
        args.preset = *lvl;
        args.preset_explicit = true;
      }
    } else if (std::strcmp(a, "--bench-profile") == 0 && i + 1 < argc) {
      args.bench_profile = argv[++i];
    } else if (std::strcmp(a, "--pipeline") == 0 && i + 1 < argc) {
      const auto kind = vkpt::core::parse_pipeline_kind(argv[++i]);
      if (!kind) {
        std::fprintf(stderr, "--pipeline expects deferred|forward, got '%s'\n", argv[i]);
        return false;
      }
      args.pipeline = *kind;
      args.has_pipeline = true;
    } else if (std::strcmp(a, "--spp") == 0 && i + 1 < argc) {
      uint32_t v = 0;
      if (!parse_u32(argv[++i], v) || v == 0 || v > 64) return false;
      args.spp_ov = v;
    } else if (std::strcmp(a, "--bounces") == 0 && i + 1 < argc) {
      uint32_t v = 0;
      if (!parse_u32(argv[++i], v) || v > 12) return false;
      args.bounces_ov = v;
    } else if (std::strcmp(a, "--nee-samples") == 0 && i + 1 < argc) {
      uint32_t v = 0;
      if (!parse_u32(argv[++i], v) || v == 0 || v > 8) return false;
      args.nee_samples_ov = v;
    } else if (std::strcmp(a, "--vol-steps") == 0 && i + 1 < argc) {
      uint32_t v = 0;
      if (!parse_u32(argv[++i], v) || v == 0 || v > 8) return false;
      args.vol_steps_ov = v;
    } else if (std::strcmp(a, "--vol-scale") == 0 && i + 1 < argc) {
      float v = 1.0f;
      if (!parse_float_arg(argv[++i], v) || v < 0.0f || v > 5.0f) return false;
      args.vol_scale = v;
    } else if (std::strcmp(a, "--taa-history") == 0 && i + 1 < argc) {
      uint32_t v = 0;
      if (!parse_u32(argv[++i], v) || v > 64) return false;
      args.taa_history_ov = v;
    } else if (std::strcmp(a, "--atrous") == 0 && i + 1 < argc) {
      uint32_t v = 0;
      if (!parse_u32(argv[++i], v) || v > 6) return false;
      args.atrous_ov = v;
    } else if (std::strcmp(a, "--aniso") == 0 && i + 1 < argc) {
      float v = 8.0f;
      if (!parse_float_arg(argv[++i], v) || v < 1.0f || v > 16.0f) return false;
      args.aniso_ov = v;
    } else if (std::strcmp(a, "--mip-bias") == 0 && i + 1 < argc) {
      float v = 0.0f;
      if (!parse_float_arg(argv[++i], v) || v < -4.0f || v > 4.0f) return false;
      args.mip_bias_ov = v;
    } else if (std::strcmp(a, "--hd-textures") == 0 && i + 1 < argc) {
      bool b = false;
      if (!parse_on_off(argv[++i], b)) return false;
      args.hd_textures_ov = b;
    } else if (std::strcmp(a, "--tex-quality") == 0 && i + 1 < argc) {
      const char* tq = argv[++i];
      if (std::strcmp(tq, "low") == 0) {
        args.aniso_ov = 2.0f; args.mip_bias_ov = 1.0f; args.hd_textures_ov = false;
      } else if (std::strcmp(tq, "medium") == 0) {
        args.aniso_ov = 8.0f; args.mip_bias_ov = 0.0f; args.hd_textures_ov = false;
      } else if (std::strcmp(tq, "high") == 0) {
        args.aniso_ov = 16.0f; args.mip_bias_ov = -0.5f; args.hd_textures_ov = true;
      } else if (std::strcmp(tq, "ultra") == 0) {
        args.aniso_ov = 16.0f; args.mip_bias_ov = -1.0f; args.hd_textures_ov = true;
        args.detail_bump_ov = true;
      } else {
        std::fprintf(stderr, "--tex-quality expects low|medium|high|ultra, got '%s'\n", tq);
        return false;
      }
    } else if (std::strcmp(a, "--bloom") == 0 && i + 1 < argc) {
      bool b = false;
      if (!parse_on_off(argv[++i], b)) return false;
      args.bloom_ov = b;
    } else if (std::strcmp(a, "--bloom-strength") == 0 && i + 1 < argc) {
      float v = 0.65f;
      if (!parse_float_arg(argv[++i], v) || v < 0.0f || v > 4.0f) return false;
      args.bloom_strength_ov = v;
    } else if (std::strcmp(a, "--bloom-threshold") == 0 && i + 1 < argc) {
      float v = 0.85f;
      if (!parse_float_arg(argv[++i], v) || v < 0.0f || v > 10.0f) return false;
      args.bloom_threshold_ov = v;
    } else if (std::strcmp(a, "--dof") == 0 && i + 1 < argc) {
      bool b = false;
      if (!parse_on_off(argv[++i], b)) return false;
      args.dof_ov = b;
    } else if (std::strcmp(a, "--dof-fstop") == 0 && i + 1 < argc) {
      float v = 4.0f;
      if (!parse_float_arg(argv[++i], v) || v < 0.5f || v > 32.0f) return false;
      args.dof_fstop_ov = v;
    } else if (std::strcmp(a, "--dof-focus") == 0 && i + 1 < argc) {
      float v = 2.5f;
      if (!parse_float_arg(argv[++i], v) || v < 0.2f || v > 30.0f) return false;
      args.dof_focus_ov = v;
    } else if (std::strcmp(a, "--ca") == 0 && i + 1 < argc) {
      bool b = false;
      if (!parse_on_off(argv[++i], b)) return false;
      args.ca_ov = b;
    } else if (std::strcmp(a, "--ca-strength") == 0 && i + 1 < argc) {
      float v = 0.0025f;
      if (!parse_float_arg(argv[++i], v) || v < 0.0f || v > 0.02f) return false;
      args.ca_strength_ov = v;
    } else if (std::strcmp(a, "--clearcoat") == 0 && i + 1 < argc) {
      bool b = false;
      if (!parse_on_off(argv[++i], b)) return false;
      args.clearcoat_ov = b;
    } else if (std::strcmp(a, "--clearcoat-scale") == 0 && i + 1 < argc) {
      float v = 1.0f;
      if (!parse_float_arg(argv[++i], v) || v < 0.0f || v > 2.0f) return false;
      args.clearcoat_scale_ov = v;
    } else if (std::strcmp(a, "--detail-bump") == 0 && i + 1 < argc) {
      bool b = false;
      if (!parse_on_off(argv[++i], b)) return false;
      args.detail_bump_ov = b;
    } else if (std::strcmp(a, "--detail-strength") == 0 && i + 1 < argc) {
      float v = 1.0f;
      if (!parse_float_arg(argv[++i], v) || v < 0.0f || v > 2.0f) return false;
      args.detail_strength_ov = v;
    } else if (std::strcmp(a, "--upscaler") == 0 && i + 1 < argc) {
      const char* u = argv[++i];
      if (std::strcmp(u, "dlss") == 0) {
        std::fprintf(stderr,
                     "[upscaler] DLSS requested, but this build uses vendor-neutral standard "
                     "Vulkan (MTT/cross-vendor target; zero NVIDIA NGX/DLSS) -> using Vulkan TAAU+RCAS\n");
        args.upscaler_requested = "dlss";
        args.upscaler_ov = vkpt::core::UpscalerMode::Taau;
      } else if (const auto um = vkpt::core::parse_upscaler_mode(u)) {
        args.upscaler_requested = vkpt::core::to_string(*um);
        args.upscaler_ov = *um;
      } else {
        std::fprintf(stderr, "--upscaler expects off|fsr|taau|dlss, got '%s'\n", u);
        return false;
      }
    } else if (std::strcmp(a, "--fsr") == 0) {
      args.upscaler_requested = "fsr";
      args.upscaler_ov = vkpt::core::UpscalerMode::Fsr;
    } else if (std::strcmp(a, "--taau") == 0) {
      args.upscaler_requested = "taau";
      args.upscaler_ov = vkpt::core::UpscalerMode::Taau;
    } else if (std::strcmp(a, "--dlss") == 0) {
      std::fprintf(stderr,
                   "[upscaler] DLSS requested, but this build uses vendor-neutral standard "
                   "Vulkan (MTT/cross-vendor target; zero NVIDIA NGX/DLSS) -> using Vulkan TAAU+RCAS\n");
      args.upscaler_requested = "dlss";
      args.upscaler_ov = vkpt::core::UpscalerMode::Taau;
    } else if (std::strcmp(a, "--upscaler-quality") == 0 && i + 1 < argc) {
      float sc = 1.0f;
      std::string qn;
      if (!parse_upscaler_quality_arg(argv[++i], sc, qn)) {
        std::fprintf(stderr, "--upscaler-quality invalid value '%s'\n", argv[i]);
        return false;
      }
      args.upscaler_quality_scale_ov = sc;
      args.upscaler_quality_name = qn;
    } else if (std::strcmp(a, "--sharpness") == 0 && i + 1 < argc) {
      float v = 0.0f;
      if (!parse_float_arg(argv[++i], v) || v < 0.0f || v > 1.0f) return false;
      args.sharpness_ov = v;
    } else if (std::strcmp(a, "--perf-opt") == 0 && i + 1 < argc) {
      bool b = true;
      if (!parse_on_off(argv[++i], b)) return false;
      args.perf_opt_ov = b;
    } else if (std::strcmp(a, "--frustum-cull") == 0 && i + 1 < argc) {
      bool b = true;
      if (!parse_on_off(argv[++i], b)) return false;
      args.frustum_cull_ov = b;
    } else if (std::strcmp(a, "--aa") == 0 && i + 1 < argc) {
      bool b = true;
      if (!parse_on_off(argv[++i], b)) return false;
      args.aa_ov = b;
    } else if (std::strcmp(a, "--frame-gen") == 0 && i + 1 < argc) {
      const char* fg = argv[++i];
      if (std::strcmp(fg, "2x") == 0 || std::strcmp(fg, "on") == 0) {
        args.frame_gen_2x = true;
        args.has_frame_gen_flag = true;
      } else if (std::strcmp(fg, "off") == 0) {
        args.frame_gen_2x = false;
        args.has_frame_gen_flag = true;
      } else {
        std::fprintf(stderr, "--frame-gen expects off|2x, got '%s'\n", fg);
        return false;
      }
    } else if (std::strcmp(a, "--color-mode") == 0 && i + 1 < argc) {
      const char* cm = argv[++i];
      if (std::strcmp(cm, "sdr") == 0) args.color_mode = vkpt::ColorMode::Sdr;
      else if (std::strcmp(cm, "hdr") == 0) args.color_mode = vkpt::ColorMode::Hdr;
      else if (std::strcmp(cm, "auto") == 0) args.color_mode = vkpt::ColorMode::Auto;
      else {
        std::fprintf(stderr, "--color-mode expects sdr|hdr|auto, got '%s'\n", cm);
        return false;
      }
      args.has_color_mode = true;
    } else if (std::strcmp(a, "--hdr") == 0) {
      args.color_mode = vkpt::ColorMode::Hdr;
      args.has_color_mode = true;
    } else if (std::strcmp(a, "--sdr") == 0) {
      args.color_mode = vkpt::ColorMode::Sdr;
      args.has_color_mode = true;
    } else if (std::strcmp(a, "--hdr-peak-nits") == 0 && i + 1 < argc) {
      float v = 1000.0f;
      if (!parse_float_arg(argv[++i], v) || v < 200.0f || v > 4000.0f) return false;
      args.hdr_peak_nits = v;
    } else if (std::strcmp(a, "--hdr-paper-white") == 0 && i + 1 < argc) {
      float v = 203.0f;
      if (!parse_float_arg(argv[++i], v) || v < 80.0f || v > 500.0f) return false;
      args.hdr_paper_white_nits = v;
    } else if (std::strcmp(a, "--presets") == 0 && i + 1 < argc) {
      args.presets_path = argv[++i];
      args.presets_path_explicit = true;
    } else if (std::strcmp(a, "--dump-presets") == 0) {
      args.dump_presets = true;
    } else if (std::strcmp(a, "--dump-presets=json") == 0) {
      args.dump_presets = true;
      args.dump_presets_json = true;
    } else if (std::strcmp(a, "--dump-scene") == 0) {
      args.dump_scene = true;
    } else if (std::strcmp(a, "--clock-check") == 0) {
      // 时间对齐诊断：节点/灯光轨道与相机轨道、events.json 的时间偏移（不进渲染）。
      args.clock_check = true;
    } else if (std::strcmp(a, "--scene") == 0 && i + 1 < argc) {
      const char* sc = argv[++i];
      if (std::strcmp(sc, "chronos") == 0 || std::strcmp(sc, "pipedream") == 0) {
        args.scene_mode = SceneMode::Pipedream;
      } else if (std::strcmp(sc, "builtin") == 0) {
        args.scene_mode = SceneMode::Builtin;
      } else {
        std::fprintf(stderr, "--scene expects chronos|builtin, got '%s'\n", sc);
        return false;
      }
    } else if (std::strcmp(a, "--assets-dir") == 0 && i + 1 < argc) {
      args.assets_dir = argv[++i];
    } else if (std::strcmp(a, "--camera") == 0 && i + 1 < argc) {
      const char* cm = argv[++i];
      if (std::strcmp(cm, "cinematic") == 0) {
        args.camera_mode = vkpt::scene::CameraController::Mode::Cinematic;
      } else if (std::strcmp(cm, "user") == 0 || std::strcmp(cm, "free") == 0) {
        args.camera_mode = vkpt::scene::CameraController::Mode::User;
      } else {
        std::fprintf(stderr, "--camera expects cinematic|user|free, got '%s'\n", cm);
        return false;
      }
    } else if (std::strcmp(a, "--time") == 0 && i + 1 < argc) {
      char* end = nullptr;
      const double tv = std::strtod(argv[++i], &end);
      if (!end || *end != '\0' || !std::isfinite(tv) || tv < 0.0) {
        std::fprintf(stderr, "--time expects non-negative seconds, got '%s'\n", argv[i]);
        return false;
      }
      args.start_time_sec = tv;
    } else if (std::strcmp(a, "--set") == 0 && i + 1 < argc) {
      const std::string kv = argv[++i];
      const size_t eq = kv.find('=');
      if (eq == std::string::npos) {
        std::fprintf(stderr, "--set expects key=value, got '%s'\n", kv.c_str());
        return false;
      }
      const std::string key = kv.substr(0, eq);
      const std::string val = kv.substr(eq + 1);
      if (key == "look_gain" || key == "probe_weight" || key == "vol_scale") {
        char* end = nullptr;
        const float g = std::strtof(val.c_str(), &end);
        const bool ok = end && *end == '\0' && std::isfinite(g) &&
                        (key == "look_gain" ? g > 0.0f : g >= 0.0f);
        if (!ok) {
          std::fprintf(stderr, "--set %s invalid value '%s'\n", key.c_str(), val.c_str());
          return false;
        }
        if (key == "look_gain") args.look_gain = g;
        else if (key == "probe_weight") args.probe_weight = g;
        else args.vol_scale = g;
      } else {
        std::fprintf(stderr, "--set unknown key '%s' (known: look_gain, probe_weight, vol_scale)\n",
                     key.c_str());
        return false;
      }
    } else if (std::strcmp(a, "--loop") == 0 && i + 1 < argc) {
      const char* lp = argv[++i];
      if (std::strcmp(lp, "on") == 0) {
        args.loop_playback = true;
      } else if (std::strcmp(lp, "off") == 0) {
        args.loop_playback = false;
      } else {
        std::fprintf(stderr, "--loop expects on|off, got '%s'\n", lp);
        return false;
      }
    } else if (std::strcmp(a, "--hud") == 0 && i + 1 < argc) {
      bool v = true;
      if (!vkpt::ui::hud_enabled_from_string(argv[++i], &v)) {
        std::fprintf(stderr, "--hud expects on|off, got '%s'\n", argv[i]);
        return false;
      }
      args.hud = v;
      args.hud_explicit = true;
    } else if (std::strcmp(a, "--benchmark") == 0) {
      args.benchmark = true;
    } else if (std::strcmp(a, "--backend") == 0 && i + 1 < argc) {
      const char* b = argv[++i];
      if (std::strcmp(b, "cpu") == 0) {
        args.backend = BackendKind::Cpu;
      } else if (std::strcmp(b, "vulkan") == 0) {
        args.backend = BackendKind::Vulkan;
      } else if (std::strcmp(b, "auto") == 0) {
        args.backend = BackendKind::Auto;
      } else {
        std::fprintf(stderr, "--backend expects cpu|vulkan|auto, got '%s'\n", b);
        return false;
      }
    } else if (std::strcmp(a, "--out-dir") == 0 && i + 1 < argc) {
      args.out_dir = argv[++i];
    } else if (std::strcmp(a, "--denoise") == 0 && i + 1 < argc) {
      const char* d = argv[++i];
      if (std::strcmp(d, "on") == 0) {
        args.denoise_enabled = true;
      } else if (std::strcmp(d, "off") == 0) {
        args.denoise_enabled = false;
      } else {
        std::fprintf(stderr, "--denoise expects on|off, got '%s'\n", d);
        return false;
      }
    } else if (std::strcmp(a, "--no-music") == 0) {
      args.no_music = true;
    } else if (std::strcmp(a, "--no-denoise") == 0) {
      args.denoise_enabled = false;
    } else if (std::strcmp(a, "--json-out") == 0) {
      args.json_out = true;
      if (i + 1 < argc && argv[i + 1][0] != '-') {
        args.json_out_path = argv[++i];
      }
    } else if (std::strcmp(a, "--threads") == 0 && i + 1 < argc) {
      if (!parse_u32(argv[++i], args.threads)) return false;
    } else if (std::strcmp(a, "--help") == 0) {
      print_usage();
      std::exit(0);
    } else {
      std::fprintf(stderr, "unknown or incomplete argument: %s\n", a);
      return false;
    }
  }
  if (args.headless && !args.has_frames_arg) {
    args.frames = 5;
  }
  if (args.benchmark) {
    // benchmark 是机械测量模式：离屏、无 HUD 叠加（HUD 顶点构建不计入 GPU pass），
    // 除非用户显式 --hud on。
    args.headless = true;
    if (!args.hud_explicit) args.hud = false;
    if (!args.has_frames_arg) args.frames = 300;
    if (!args.json_out_path.empty()) args.json_out = true;
  }
  if (args.headless) {
    args.no_music = true;
  }
  if (args.json_out && !args.json_out_path.empty()) args.json_out = true;
  return true;
}

// 首个存在的外部 preset 文件：--presets 显式路径 > 运行目录 configs/presets.json >
// 编译期源码树路径。都不存在则只用内置表（单 exe 可独立运行）。
std::string resolve_presets_path(const AppArgs& args, bool* explicit_given) {
  namespace fs = std::filesystem;
  std::error_code ec;
  *explicit_given = args.presets_path_explicit;
  if (args.presets_path_explicit) return args.presets_path;
  if (fs::exists(VKPT_DEFAULT_PRESETS_JSON, ec)) return VKPT_DEFAULT_PRESETS_JSON;
  const std::string src{VKPT_SOURCE_PRESETS_JSON};
  if (!src.empty() && fs::exists(src, ec)) return src;
  return {};
}

bool write_text_file(const std::string& path, const std::string& text) {
  std::error_code ec;
  const auto parent = std::filesystem::path(path).parent_path();
  if (!parent.empty()) std::filesystem::create_directories(parent, ec);
  std::ofstream out(path, std::ios::binary);
  if (!out) return false;
  out << text;
  return static_cast<bool>(out);
}

// ---- --clock-check：时间对齐诊断（见 PdAsset::event_correlation 与音画时间轴对齐校验）。
// 输出可被 scripts/check_clock.py 机械解析：best_shift_frames / best_score / score_at_zero。
int run_clock_check(const AppArgs& args) {
  std::printf("vk_pt_demo clock check\n");
  const std::string dir = vkpt::scene::resolve_pipedream_assets_dir(args.assets_dir);
  if (dir.empty()) {
    std::printf("[clock-check] assets=missing\n");
    return 1;
  }
  vkpt::scene::PdAsset asset;
  std::string err;
  if (!asset.load(dir, &err)) {
    std::printf("[clock-check] load_failed=%s\n", err.c_str());
    return 1;
  }
  const auto ca = asset.event_correlation(0.0f, asset.duration_sec(), 16.0f);
  std::printf("[clock-check] assets=%s nodes=%u samples=%u camera_frames=%u events=%zu\n",
              dir.c_str(), asset.anim().dynamic_node_count(), asset.anim().sample_count(),
              asset.camera_track().frame_count(), asset.events().size());
  std::printf("[clock-check] best_shift_frames=%.2f best_score=%.4f score_at_zero=%.4f "
              "fps=%.3f scene_frame_start=%u\n",
              ca.best_shift_frames, ca.best_score, ca.score_at_zero, asset.fps(),
              asset.anim().scene_frame_start());
  // 诊断 2：节点轨道是否随时间变化（累计行程），以及子网格可见性是否变化（vis 轨道）。
  {
    const auto travel = asset.node_travel_all(0.0f, asset.duration_sec());
    const auto rad = asset.node_radius_all(0.0f);
    size_t moving = 0, far_moving = 0;
    float max_travel = 0.0f;
    for (size_t i = 0; i < travel.size(); ++i) {
      if (travel[i] > 1e-4f) {
        ++moving;
        max_travel = std::max(max_travel, travel[i]);
        if (rad[i] > 1.0f) ++far_moving;
      }
    }
    const auto vis0 = asset.submesh_visibility(0u);
    const auto vism = asset.submesh_visibility(asset.frame_count() / 2u);
    size_t vis_diff = 0;
    for (size_t i = 0; i < vis0.size(); ++i) vis_diff += (vis0[i] != vism[i]) ? 1u : 0u;
    std::printf("[clock-check] nodes_moving=%zu/%zu nodes_moving_far(>1m from mean)=%zu "
                "max_travel=%.3fm vis_diff(first,mid)=%zu/%zu\n",
                moving, travel.size(), far_moving, max_travel, vis_diff, vis0.size());
    std::printf("[diag-json] travel=");
    for (size_t i = 0; i < travel.size(); ++i) std::printf("%s%.4f", i ? "," : "", travel[i]);
    if (const char* sub_out = std::getenv("PD_DUMP_SUBMESHES")) {
      std::string js = "{\"submeshes\": [";
      for (uint32_t i = 0; i < asset.submesh_count(); ++i) {
        const vkpt::scene::PdSubmesh& sm = asset.submeshes()[i];
        char b[512];
        std::snprintf(b, sizeof(b),
                      "%s{\"i\":%u,\"mat\":%u,\"node\":%d,\"vis\":%d,\"flags\":%u,"
                      "\"tri\":%u,\"verts\":%u,\"min\":[%.4f,%.4f,%.4f],\"max\":[%.4f,%.4f,%.4f]}",
                      i ? "," : "", i, sm.material_id, sm.node_index, sm.vis_track_id, sm.flags,
                      sm.index_count / 3u, sm.vertex_count, sm.bounds_min[0], sm.bounds_min[1],
                      sm.bounds_min[2], sm.bounds_max[0], sm.bounds_max[1], sm.bounds_max[2]);
        js += b;
      }
      js += "]}\n";
      if (write_text_file(sub_out, js)) std::printf("[clock-check] wrote submesh dump to %s\n", sub_out);
    }
    std::printf("\n[diag-json] radius=");
    for (size_t i = 0; i < rad.size(); ++i) std::printf("%s%.4f", i ? "," : "", rad[i]);
    std::printf("\n");
    if (const char* dirp = std::getenv("PD_CLOCK_DUMP")) {
      const float fps = asset.fps();
      const uint32_t frames = static_cast<uint32_t>(asset.duration_sec() * fps);
      std::string js = "{\"fps\": ";
      {
        char b[64];
        std::snprintf(b, sizeof(b), "%.3f, \"frames\": %u, \"far\": [", fps, frames);
        js += b;
      }
      for (size_t i = 0; i < rad.size(); ++i) {
        char b[16];
        std::snprintf(b, sizeof(b), "%s%d", i ? "," : "", rad[i] > 1.0f ? 1 : 0);
        js += b;
      }
      js += "], \"xy\": [";
      bool first_val = true;
      for (uint32_t f = 0; f < frames; ++f) {
        for (size_t i = 0; i < rad.size(); ++i) {
          if (rad[i] <= 1.0f) continue;
          const vkpt::scene::PdTrs t =
              asset.anim().sample_trs(static_cast<uint32_t>(i), static_cast<float>(f));
          char b[64];
          std::snprintf(b, sizeof(b), "%.4f,%.4f", t.pos.x, t.pos.z);
          if (!first_val) js += ',';
          js += b;
          first_val = false;
        }
      }
      js += "]}\n";
      if (write_text_file(dirp, js)) std::printf("[clock-check] wrote node track dump to %s\n", dirp);
    }
  }
  if (args.json_out_path.empty()) {
    std::printf("[clock-check] done\n");
    return 0;
  }
  // --json-out：把两条分桶序列落盘，供 scripts/check_clock.py 复算偏移。
  const auto series = std::getenv("PD_CLOCK_FAR") ? asset.correlation_series_far(0.0f, asset.duration_sec(), 1.0f)
                                                  : asset.correlation_series(0.0f, asset.duration_sec());
  const size_t bins = series.size() / 2u;
  std::string js = "{\"fps\": ";
  {
    char buf[256];
    std::snprintf(buf, sizeof(buf), "%.4f, \"bins\": %zu, \"best_shift_frames\": %.2f, "
                  "\"best_score\": %.5f, \"score_at_zero\": %.5f, \"motion\": [",
                  asset.fps(), bins, ca.best_shift_frames, ca.best_score, ca.score_at_zero);
    js += buf;
  }
  for (size_t i = 0; i < bins; ++i) {
    char buf[24];
    std::snprintf(buf, sizeof(buf), "%s%.4f", i ? "," : "", series[i]);
    js += buf;
  }
  js += "], \"events\": [";
  for (size_t i = 0; i < bins; ++i) {
    char buf[24];
    std::snprintf(buf, sizeof(buf), "%s%.3f", i ? "," : "", series[bins + i]);
    js += buf;
  }
  js += "]}\n";
  if (write_text_file(args.json_out_path, js)) {
    std::printf("[clock-check] wrote series JSON to %s\n", args.json_out_path.c_str());
  }
  std::printf("[clock-check] done\n");
  return 0;
}

// ---- T4：--dump-scene。打印可被 scripts/check_scene_dump.py 机械解析的统计行。
//   triangles=           场景三角面总数（indices/3）
//   emissive_triangles=  发光三角面数（NEE 列表长度；4 块灯板）
//   mips=                PBR 贴图库的 mip 层级数（1024 基底 ⇒ 11）
int run_dump_scene(const AppArgs& args, const vkpt::core::QualityPresetManager& presets) {
  std::printf("vk_pt_demo scene dump (T4)\n");

  // 1) 几何：确定性程序化场景
  vkpt::scene::SceneData scene;
  if (!scene.build()) {
    std::fprintf(stderr, "[dump-scene] scene.build() failed\n");
    return 1;
  }
  const uint32_t tris = scene.triangle_count();
  // 柱/拱实例（含内部曲面，绕序统计时跳过「包围盒中心」判据）。
  std::printf("[load] dump_scene=1 triangles=%u\n", tris);
  // 绕序/法线一致性：scene.build() 在 finalize 阶段做同一判据的带过滤审计
  // （跳过共享顶点网格与单面壁），结果 winding_audit_bad 必须为 0。
  // degenerate：环形接缝上的零面积三角形（球经度环起点），NEE/求交自动忽略。
  uint32_t degenerate = 0;
  for (const auto& in : scene.instances) {
    for (uint32_t p = 0; p < in.index_count / 3u; ++p) {
      const uint32_t b = in.first_index + p * 3u;
      const auto& va = scene.vertices[scene.indices[b]];
      const auto& vb = scene.vertices[scene.indices[b + 1]];
      const auto& vc = scene.vertices[scene.indices[b + 2]];
      const vkpt::scene::Vec3 A{va.px, va.py, va.pz}, B{vb.px, vb.py, vb.pz},
          C{vc.px, vc.py, vc.pz};
      if (vkpt::scene::length(vkpt::scene::cross(B - A, C - A)) < 1e-9f) ++degenerate;
    }
  }
  std::printf("[scene] triangles=%u\n", tris);
  std::printf("[scene] vertices=%zu\n", scene.vertices.size());
  std::printf("[scene] emissive_triangles=%u\n", scene.emissive_triangle_count());
  // ccw_triangles：独立绕序判据（应为 0）；winding_bad：三角形几何法线与顶点法线反向
  // （球/圆柱等曲面用平滑顶点法线，局部会是负号，属预期）；degenerate：零面积三角形（环形接缝）。
  std::printf("[scene] open_instances=%zu thin_instances=%zu\n", scene.open_instances.size(),
              scene.thin_instances.size());
  std::printf("[scene] degenerate=%u\n", degenerate);
  std::printf("[scene] winding_audit_bad=%u (build-time audit: shared-vertex & flat-wall meshes "
              "excluded)\n",
              scene.nonconforming_triangles());
  std::printf("[scene] instances=%zu (static=%u dynamic=%zu) meshes=%zu static_meshes=%zu\n",
              scene.instances.size(), scene.static_instance_count,
              scene.instances.size() - scene.static_instance_count, scene.meshes.size(),
              scene.static_meshes.size());
  std::printf("[scene] materials=%zu lights=%u\n", scene.materials.size(), scene.light_count());
  std::printf("[scene] vertex_bytes=%zu index_bytes=%zu instance_bytes=%zu emissive_bytes=%zu\n",
              scene.vertex_bytes(), scene.index_bytes(),
              scene.instances.size() * vkpt::scene::kInstanceBytes,
              scene.emissive_triangles.size() * vkpt::scene::kEmissiveTriangleBytes);
  std::printf("[scene] bounds_min=(%.2f %.2f %.2f) bounds_max=(%.2f %.2f %.2f)\n",
              scene.bounds_min.x, scene.bounds_min.y, scene.bounds_min.z, scene.bounds_max.x,
              scene.bounds_max.y, scene.bounds_max.z);

  // 动态 TLAS：推进 2 帧，导出运动矢量（上一帧变换 != 当前帧变换）
  const float* t0 = scene.dynamic_transform();
  float cur[12];
  if (t0) std::memcpy(cur, t0, sizeof(cur));
  scene.update(1.0 / 60.0);
  const float* t1 = scene.dynamic_transform();
  float motion = 0.0f;
  if (t0 && t1) {
    for (int k = 0; k < 12; ++k) motion = std::max(motion, std::fabs(cur[k] - t1[k]));
  }
  std::printf("[scene] dynamic_motion_delta=%.6f (sculpture instance=%u)\n", motion,
              scene.sculpture_instance());
  // 3 个评测机位
  vkpt::scene::Camera cam;
  cam.init();
  cam.set_render_extent(args.width ? args.width : 1920, args.height ? args.height : 1080);
  for (size_t i = 0; i < vkpt::scene::kCameraPresetCount; ++i) {
    cam.set_preset(i);
    cam.update(nullptr, 0.0f);
    const auto pos = cam.position();
    std::printf("[camera] %u name=%s pos=(%.2f %.2f %.2f) yaw=%.1f pitch=%.1f focal=%.1fmm "
                "fstop=%.1f lens_r=%.4fm focus=%.2fm jitter=(%.3f %.3f)\n",
                static_cast<unsigned>(i),
                std::string(vkpt::scene::camera_presets()[i].name).c_str(), pos.x, pos.y, pos.z,
                cam.yaw() * 180.0 / static_cast<double>(vkpt::scene::kPi),
                cam.pitch() * 180.0 / static_cast<double>(vkpt::scene::kPi), cam.focal_length_mm(),
                cam.aperture_f_stop(), cam.lens_radius_m(), cam.focus_distance_m(),
                cam.jitter_px().x, cam.jitter_px().y);
  }

  // 2) 贴图：≥4 套 1024x1024 PBR 贴图 + 完整 mip 链（约 48 MiB / 1 秒，默认每档构建一次）
  vkpt::scene::TextureLibrary lib;
  std::string err;
  const bool want_textures = true;
  if (want_textures && !lib.build(vkpt::scene::TextureLibraryOptions{}, &err)) {
    std::fprintf(stderr, "[dump-scene] texture library build failed: %s\n", err.c_str());
    return 1;
  }
  const uint32_t mips = lib.mips();
  uint32_t texture_count = 0;
  for (size_t i = 0; i < lib.set_count(); ++i) {
    const auto& set = lib.set(i);
    for (const vkpt::scene::Texture2D* t :
         {&set.albedo, &set.roughness, &set.normal, &set.ao}) {
      if (t->mip_count > 0) ++texture_count;
    }
  }
  // 贴图 mip 层级数（scripts/check_scene_dump.py 解析这一行）
  std::printf("[textures] mips=%u\n", mips);
  std::printf("[textures] sets=%zu textures=%u size=%u base_size=%ux%u total_mib=%.1f\n",
              lib.set_count(), texture_count, lib.size(), lib.size(), lib.size(),
              static_cast<double>(lib.total_bytes()) / (1024.0 * 1024.0));
  for (size_t i = 0; i < lib.set_count(); ++i) {
    const auto& set = lib.set(i);
    std::printf("[textures] set=%zu name=%s albedo_mips=%u rough_mips=%u normal_mips=%u\n", i,
                std::string(set.name).c_str(), set.albedo.mip_count, set.roughness.mip_count,
                set.normal.mip_count);
  }

  const auto& p = presets.current();
  std::printf("[dump-scene] preset=%s render=%ux%u internal=%ux%u summary: triangles=%u "
              "emissive_triangles=%u mips=%u\n",
              vkpt::core::to_string(presets.level()), p.width, p.height,
              p.internal_extent().width, p.internal_extent().height, tris,
              scene.emissive_triangle_count(), mips);
  return 0;
}

// ---- T9：结构化 bench 统计（CPU 与 Vulkan 两条后端共用同一 JSON 形状）
struct BenchStats {
  std::string backend;
  std::string pipeline;
  std::string preset;
  std::string bench_profile = "default";
  std::string device;
  std::string rt;
  uint32_t frames = 0;
  uint32_t real_frames = 0;
  uint32_t interpolated_frames = 0;
  std::string frame_gen = "off";
  bool perf_opt = true;
  bool frustum_cull = true;
  bool aa_enabled = true;
  uint32_t output_w = 0;
  uint32_t output_h = 0;
  uint32_t window_w = 0;
  uint32_t window_h = 0;
  uint32_t internal_w = 0;
  uint32_t internal_h = 0;
  float render_scale = 1.0f;
  uint32_t spp = 0;
  uint32_t bounces = 0;
  uint32_t nee_samples = 2;
  uint32_t vol_steps = 1;
  uint32_t taa_history = 16;
  bool denoise = true;
  bool bloom = false;
  bool dof = false;
  bool chromatic_aberration = false;
  bool clearcoat = false;
  bool detail_bump = false;
  bool hd_textures = false;
  float mip_bias = 0.0f;
  float max_anisotropy = 8.0f;
  std::string upscaler_requested = "off";
  std::string upscaler_active = "off";
  std::string upscaler_quality = "native";
  float sharpness = 0.0f;
  std::string color_mode_requested = "sdr";
  std::string color_mode_active = "sdr";
  std::string swapchain_colorspace = "SDR-UNORM-sRGB";
  float hdr_peak_nits = 1000.0f;
  float hdr_paper_white_nits = 203.0f;
  double hdr_measured_peak_nits = 0.0;
  double hdr_measured_mean_nits = 0.0;
  double hdr_pct_above_sdr = 0.0;
  vkpt::DeviceCapabilities caps{};
  vkpt::ui::FrameStats stats{};
  std::array<double, static_cast<size_t>(vkpt::GpuStage::Count)> stage_sum_ms{};
  bool gpu_timestamps = false;
  uint64_t nan_pixels = 0;
  double image_mean = 0.0;
  double image_variance = 0.0;
  double laplacian_variance = 0.0;
  double bvh_build_ms = 0.0;
  double scene_triangles = 0.0;
};

std::string bench_to_json(const BenchStats& b) {
  const double n = b.frames > 0 ? static_cast<double>(b.frames) : 1.0;
  const double mean_ms = b.stats.mean_ms();
  const double avg_fps = mean_ms > 1e-9 ? 1000.0 / mean_ms : 0.0;
  const uint32_t eff_real = (b.real_frames > 0u) ? b.real_frames : b.frames;
  const double real_fps = avg_fps * (static_cast<double>(eff_real) / n);
  auto stage = [&](vkpt::GpuStage st) {
    return b.stage_sum_ms[static_cast<size_t>(st)] / n;
  };
  const double rays_per_pixel =
      (b.pipeline == "forward" ? static_cast<double>(b.spp) : 1.0) +
      static_cast<double>(b.spp) *
          (static_cast<double>(b.bounces) * 2.0 + static_cast<double>(b.nee_samples) + 1.0) +
      static_cast<double>(b.vol_steps);
  const double mrays_per_sec =
      (mean_ms > 1e-6)
          ? (static_cast<double>(b.internal_w) * static_cast<double>(b.internal_h) * rays_per_pixel) /
                (mean_ms * 1e3)
          : 0.0;

  char api_ver[32];
  std::snprintf(api_ver, sizeof(api_ver), "%u.%u.%u",
                VK_VERSION_MAJOR(b.caps.api_version),
                VK_VERSION_MINOR(b.caps.api_version),
                VK_VERSION_PATCH(b.caps.api_version));

  char buf[8192];
  std::snprintf(
      buf, sizeof(buf),
      "{\n"
      "  \"schema\": \"vk_pt_demo.bench.v1\",\n"
      "  \"backend\": \"%s\",\n"
      "  \"pipeline\": \"%s\",\n"
      "  \"preset\": \"%s\",\n"
      "  \"bench_profile\": \"%s\",\n"
      "  \"device\": \"%s\",\n"
      "  \"rt_mode\": \"%s\",\n"
      "  \"frames\": %u,\n"
      "  \"real_frames\": %u,\n"
      "  \"interpolated_frames\": %u,\n"
      "  \"frame_gen\": \"%s\",\n"
      "  \"avg_fps\": %.3f,\n"
      "  \"real_fps\": %.3f,\n"
      "  \"avg_frame_ms\": %.4f,\n"
      "  \"p99_frame_ms\": %.4f,\n"
      "  \"min_frame_ms\": %.4f,\n"
      "  \"max_frame_ms\": %.4f,\n"
      "  \"one_percent_low_fps\": %.3f,\n"
      "  \"estimated_mrays_per_sec\": %.2f,\n"
      "  \"output_width\": %u,\n"
      "  \"output_height\": %u,\n"
      "  \"window_width\": %u,\n"
      "  \"window_height\": %u,\n"
      "  \"internal_width\": %u,\n"
      "  \"internal_height\": %u,\n"
      "  \"render_scale\": %.3f,\n"
      "  \"spp\": %u,\n"
      "  \"bounces\": %u,\n"
      "  \"nee_samples\": %u,\n"
      "  \"vol_steps\": %u,\n"
      "  \"taa_history\": %u,\n"
      "  \"denoise\": %s,\n"
      "  \"perf_opt\": %s,\n"
      "  \"frustum_cull\": %s,\n"
      "  \"aa_enabled\": %s,\n"
      "  \"bloom\": %s,\n"
      "  \"dof\": %s,\n"
      "  \"chromatic_aberration\": %s,\n"
      "  \"clearcoat\": %s,\n"
      "  \"detail_bump\": %s,\n"
      "  \"hd_textures\": %s,\n"
      "  \"mip_bias\": %.3f,\n"
      "  \"max_anisotropy\": %.1f,\n"
      "  \"upscaler_requested\": \"%s\",\n"
      "  \"upscaler_active\": \"%s\",\n"
      "  \"upscaler_quality\": \"%s\",\n"
      "  \"sharpness\": %.3f,\n"
      "  \"color_mode_requested\": \"%s\",\n"
      "  \"color_mode_active\": \"%s\",\n"
      "  \"swapchain_colorspace\": \"%s\",\n"
      "  \"hdr_peak_nits\": %.1f,\n"
      "  \"hdr_paper_white_nits\": %.1f,\n"
      "  \"hdr_measured_peak_nits\": %.2f,\n"
      "  \"hdr_measured_mean_nits\": %.2f,\n"
      "  \"hdr_pct_above_sdr\": %.3f,\n"
      "  \"gpu_timestamps\": %s,\n"
      "  \"gpu_stage_ms\": {\n"
      "    \"primary\": %.4f,\n"
      "    \"pathtrace\": %.4f,\n"
      "    \"denoise\": %.4f,\n"
      "    \"post\": %.4f,\n"
      "    \"hud\": %.4f\n"
      "  },\n"
      "  \"vulkan_features\": {\n"
      "    \"api_version\": \"%s\",\n"
      "    \"hw_ray_query\": %s,\n"
      "    \"dynamic_rendering\": %s,\n"
      "    \"synchronization2\": %s,\n"
      "    \"maintenance4\": %s,\n"
      "    \"shader_float16\": %s,\n"
      "    \"storage_16bit\": %s,\n"
      "    \"subgroup_size\": %u,\n"
      "    \"descriptor_indexing\": %s,\n"
      "    \"buffer_device_address\": %s,\n"
      "    \"timeline_semaphore\": %s,\n"
      "    \"sampler_anisotropy\": %s,\n"
      "    \"swapchain_colorspace\": %s,\n"
      "    \"hdr_metadata\": %s\n"
      "  },\n"
      "  \"scene_triangles\": %.0f,\n"
      "  \"bvh_build_ms\": %.3f,\n"
      "  \"image_mean\": %.4f,\n"
      "  \"image_variance\": %.4f,\n"
      "  \"laplacian_variance\": %.4f,\n"
      "  \"nan_pixels\": %llu\n"
      "}\n",
      b.backend.c_str(), b.pipeline.c_str(), b.preset.c_str(), b.bench_profile.c_str(),
      b.device.c_str(), b.rt.c_str(), b.frames, eff_real, b.interpolated_frames,
      b.frame_gen.c_str(), avg_fps, real_fps, mean_ms, b.stats.percentile_ms(0.99),
      b.stats.min_ms(), b.stats.max_ms(), b.stats.one_percent_low_fps(), mrays_per_sec,
      b.output_w, b.output_h,
      (b.window_w > 0u) ? b.window_w : b.output_w,
      (b.window_h > 0u) ? b.window_h : b.output_h,
      b.internal_w, b.internal_h, static_cast<double>(b.render_scale),
      b.spp, b.bounces, b.nee_samples, b.vol_steps, b.taa_history,
      b.denoise ? "true" : "false", b.perf_opt ? "true" : "false",
      b.frustum_cull ? "true" : "false", b.aa_enabled ? "true" : "false",
      b.bloom ? "true" : "false", b.dof ? "true" : "false",
      b.chromatic_aberration ? "true" : "false", b.clearcoat ? "true" : "false",
      b.detail_bump ? "true" : "false", b.hd_textures ? "true" : "false",
      static_cast<double>(b.mip_bias), static_cast<double>(b.max_anisotropy),
      b.upscaler_requested.c_str(), b.upscaler_active.c_str(), b.upscaler_quality.c_str(),
      static_cast<double>(b.sharpness), b.color_mode_requested.c_str(),
      b.color_mode_active.c_str(), b.swapchain_colorspace.c_str(),
      static_cast<double>(b.hdr_peak_nits), static_cast<double>(b.hdr_paper_white_nits),
      b.hdr_measured_peak_nits, b.hdr_measured_mean_nits, b.hdr_pct_above_sdr,
      b.gpu_timestamps ? "true" : "false", stage(vkpt::GpuStage::Primary),
      stage(vkpt::GpuStage::PathTrace), stage(vkpt::GpuStage::Denoise),
      stage(vkpt::GpuStage::Post), stage(vkpt::GpuStage::Hud), api_ver,
      b.caps.has_hw_rt ? "true" : "false", b.caps.has_dynamic_rendering ? "true" : "false",
      b.caps.has_synchronization2 ? "true" : "false", b.caps.has_maintenance4 ? "true" : "false",
      b.caps.has_shader_float16 ? "true" : "false", b.caps.has_storage_16bit ? "true" : "false",
      b.caps.subgroup_size, b.caps.has_descriptor_indexing ? "true" : "false",
      b.caps.has_buffer_device_address ? "true" : "false",
      b.caps.has_timeline_semaphore ? "true" : "false",
      b.caps.has_sampler_anisotropy ? "true" : "false",
      b.caps.has_swapchain_colorspace ? "true" : "false",
      b.caps.has_hdr_metadata ? "true" : "false",
      b.scene_triangles, b.bvh_build_ms, b.image_mean, b.image_variance, b.laplacian_variance,
      static_cast<unsigned long long>(b.nan_pixels));
  return std::string(buf);
}


vkpt::ui::CameraController camera_ctl;

uint64_t history_frames(const vkpt::ui::FrameStats& st) { return st.frames(); }

int run_cam_test(const AppArgs& args) {
  const std::string resolved_dir = vkpt::scene::resolve_pipedream_assets_dir(args.assets_dir);
  vkpt::scene::PdAsset asset;
  std::string err;
  if (resolved_dir.empty() || !asset.load(resolved_dir, &err)) {
    std::fprintf(stderr, "[camtest] failed to load pipedream assets: %s\n", err.c_str());
    return 1;
  }
  vkpt::scene::Vec3 room_lo{}, room_hi{};
  asset.compute_room_bounds(room_lo, room_hi);
  const vkpt::scene::Vec3 ctr{0.5f * (room_lo.x + room_hi.x), 0.5f * (room_lo.y + room_hi.y),
                              0.5f * (room_lo.z + room_hi.z)};
  std::printf("[camtest] room=[%.3f..%.3f, %.3f..%.3f, %.3f..%.3f] center=(%.3f %.3f %.3f)\n",
              room_lo.x, room_hi.x, room_lo.y, room_hi.y, room_lo.z, room_hi.z,
              ctr.x, ctr.y, ctr.z);

  const double start_times[] = {0.0, 122.5, 198.0};
  int outs = 0;
  int near_outs = 0;
  float max_pivot_drift = 0.0f;

  auto check_inside = [&](const vkpt::scene::Vec3& p, float margin, int* cnt) {
    const bool ok = p.x >= room_lo.x + margin - 1e-3f && p.x <= room_hi.x - margin + 1e-3f &&
                    p.y >= room_lo.y + margin - 1e-3f && p.y <= room_hi.y - margin + 1e-3f &&
                    p.z >= room_lo.z + margin - 1e-3f && p.z <= room_hi.z - margin + 1e-3f;
    if (!ok) ++(*cnt);
    return ok;
  };

  for (double t0 : start_times) {
    vkpt::scene::Timeline tl;
    tl.init(t0, true, asset.duration_sec(), asset.fps(), asset.frame_count());
    vkpt::scene::CameraController cam;
    cam.init(vkpt::scene::CameraController::Mode::Cinematic, asset.camera_track(), tl.frame_f(),
             1920, 1080);
    cam.set_room_bounds(room_lo, room_hi);

    // Phase 1: left-drag full 360+ yaw & extreme + / - pitch (pivot must stay locked to scene center!)
    for (int step = 0; step < 80; ++step) {
      vkpt::InputState in{};
      in.mouse_left_down = true;
      in.left_drag_dx = 35.0;
      in.left_drag_dy = (step < 30) ? 45.0 : (step < 65 ? -45.0 : 0.0);
      if (step == 0 || step == 35 || step == 70) in.scroll_delta = (step == 0) ? -8.0 : 8.0;
      cam.process_input(in);
      cam.update(asset.camera_track(), tl.frame_f(), 0.05f);

      const vkpt::scene::Vec3 oc = cam.orbit_center();
      const float drift = vkpt::scene::length(oc - ctr);
      max_pivot_drift = std::max(max_pivot_drift, drift);

      const vkpt::scene::Vec3 p = cam.cam_pos();
      const bool pin = check_inside(p, vkpt::scene::CameraController::kRoomMarginM, &outs);

      const float half_h = std::tan(0.5f * vkpt::scene::deg2rad(cam.fov_y_deg()));
      const float half_w = half_h * (1920.0f / 1080.0f);
      const float np = cam.near_plane();
      bool all_near_ok = true;
      for (int sx : {-1, 1}) {
        for (int sy : {-1, 1}) {
          const vkpt::scene::Vec3 corner =
              p + cam.forward() * np + cam.right() * (sx * half_w * np) + cam.up() * (sy * half_h * np);
          if (!check_inside(corner, 0.04f, &near_outs)) all_near_ok = false;
        }
      }
      if (step % 20 == 0 || !pin || !all_near_ok) {
        std::printf("[camtest] t0=%.1f orb#%02d pos=(%.2f %.2f %.2f) ctr=(%.2f %.2f %.2f) "
                    "drift=%.4f in=%d near_in=%d\n",
                    t0, step, p.x, p.y, p.z, oc.x, oc.y, oc.z, drift, pin ? 1 : 0,
                    all_near_ok ? 1 : 0);
      }
    }

    // Phase 2: extreme right-drag panning
    for (int step = 0; step < 30; ++step) {
      vkpt::InputState in{};
      in.mouse_right_down = true;
      in.mouse_dx = (step < 15) ? 60.0 : -60.0;
      in.mouse_dy = (step < 15) ? 40.0 : -40.0;
      cam.process_input(in);
      cam.update(asset.camera_track(), tl.frame_f(), 0.05f);
      check_inside(cam.cam_pos(), vkpt::scene::CameraController::kRoomMarginM, &outs);
      const float half_h = std::tan(0.5f * vkpt::scene::deg2rad(cam.fov_y_deg()));
      const float half_w = half_h * (1920.0f / 1080.0f);
      const float np = cam.near_plane();
      for (int sx : {-1, 1}) {
        for (int sy : {-1, 1}) {
          const vkpt::scene::Vec3 corner =
              cam.cam_pos() + cam.forward() * np + cam.right() * (sx * half_w * np) +
              cam.up() * (sy * half_h * np);
          check_inside(corner, 0.04f, &near_outs);
        }
      }
    }
  }

  std::printf("[camtest] outs=%d near_outs=%d max_pivot_drift=%.6f\n",
              outs, near_outs, max_pivot_drift);
  return (outs == 0 && near_outs == 0 && max_pivot_drift < 1e-3f) ? 0 : 1;
}

int run_cpu_backend(const AppArgs& args, vkpt::core::QualityPresetManager& presets) {
  using Clock = std::chrono::steady_clock;
  const auto bench_t0 = Clock::now();
  const auto& p = presets.current();
  const auto ie = p.internal_extent();
  const uint64_t total_frames = args.has_frames_arg ? std::max<uint64_t>(1, args.frames) : 1;

  std::setvbuf(stdout, nullptr, _IOLBF, 0);  // 行缓冲：崩溃/管道断点时保留已打印日志
  std::printf("[backend] active=cpu-reference (C++20 software path tracer) pipeline=%s\n",
              vkpt::core::to_string(p.pipeline));

  vkpt::scene::PdAsset pd_asset;
  bool use_pipedream = false;
  std::string pd_fallback_reason;
  if (args.scene_mode == SceneMode::Pipedream) {
    const std::string resolved_dir = vkpt::scene::resolve_pipedream_assets_dir(args.assets_dir);
    if (resolved_dir.empty()) {
      pd_fallback_reason = "pipedream asset directory not found";
    } else if (!pd_asset.load(resolved_dir, &pd_fallback_reason)) {
      pd_fallback_reason = "pd_asset load failed: " + pd_fallback_reason;
    } else {
      use_pipedream = true;
    }
    if (!use_pipedream) {
      std::printf("[scene] fallback to builtin (%s)\n", pd_fallback_reason.c_str());
    }
  }

  vkpt::shared::SceneData scene;
  vkpt::scene::Timeline pd_timeline;
  vkpt::scene::CameraController pd_cam;
  vkpt::scene::QualitySwitch pd_qswitch(&presets);

  if (use_pipedream) {
    vkpt::scene::Vec3 room_lo{}, room_hi{};
    pd_asset.compute_room_bounds(room_lo, room_hi);
    pd_timeline.init(args.start_time_sec, args.loop_playback, pd_asset.duration_sec(),
                     pd_asset.fps(), pd_asset.frame_count());
    pd_cam.init(args.camera_mode, pd_asset.camera_track(), pd_timeline.frame_f(),
                ie.width, ie.height);
    pd_cam.set_room_bounds(room_lo, room_hi);
    pd_asset.build_cpu_scene(pd_timeline.frame_f(), pd_cam.to_shared_camera(), scene, true);
    std::printf(
        "[scene] pipedream loaded from %s: triangles=%zu emissive=%zu textures=%zu lights=%zu "
        "time=%.3fs frame=%.1f camera=%s\n",
        pd_asset.asset_dir().c_str(), scene.triangles.size(), scene.emissive_triangles.size(),
        scene.textures.size(), scene.lights.size(), pd_timeline.time_sec(), pd_timeline.frame_f(),
        pd_cam.mode() == vkpt::scene::CameraController::Mode::Cinematic ? "cinematic" : "user");
  } else {
    scene = vkpt::cpu::build_builtin_room_scene();
    std::printf("[scene] builtin room loaded: triangles=%zu emissive_triangles=%zu textures=%zu\n",
                scene.triangles.size(), scene.emissive_triangles.size(), scene.textures.size());
  }

  vkpt::cpu::CpuRenderOptions opts{};
  opts.denoise_enabled = args.denoise_enabled;
  opts.num_threads = args.threads;
  opts.out_dir = args.out_dir;
  opts.dump_ppm = args.dump_ppm;

  // ---- T9：实时交互层 / HUD
  vkpt::scene::Camera camera;
  camera.init();
  camera.set_render_extent(ie.width, ie.height);
  camera_ctl.init(vkpt::scene::camera_presets()[0], args.camera_cfg);
  vkpt::ui::Timeline timeline;
  timeline.init(vkpt::ui::kPdTotalSeconds, args.loop_playback);
  vkpt::ui::FrameStats stats;
  vkpt::ui::HudPass hud;

  bool hud_visible = args.hud;
  const std::string hud_warn = use_pipedream ? std::string{} : pd_fallback_reason;
  vkpt::ui::HudRuntime hud_rt{};

  if (hud_visible) {
    opts.hud_overlay = [&](uint8_t* rgb8, uint32_t w, uint32_t h, uint32_t stride,
                           const vkpt::cpu::HudOverlayContext& hctx) {
      if (!hud_visible) return;
      const auto& cur_p = presets.current();
      hud_rt.history_ms = stats.window();
      hud_rt.p99_frame_ms = stats.percentile_ms(0.99);
      vkpt::ui::fill_hud_runtime(hud_rt, presets, "CPU reference path tracer (no Vulkan device)",
                                 "cpu-reference", vkpt::core::to_string(cur_p.pipeline), stats,
                                 args.denoise_enabled && cur_p.atrous_iterations > 0u, hud_visible);
      if (use_pipedream) {
        hud_rt.timeline_s = pd_timeline.time_sec();
        hud_rt.timeline_total_s = pd_asset.duration_sec();
        hud_rt.loop_playback = pd_timeline.loop_enabled();
        hud_rt.camera_mode = (pd_cam.mode() == vkpt::scene::CameraController::Mode::User);
      } else {
        hud_rt.timeline_s = timeline.time();
        hud_rt.timeline_total_s = timeline.total();
        hud_rt.loop_playback = timeline.loop();
        hud_rt.camera_mode = camera_ctl.user_owned();
      }
      hud_rt.warn = hud_warn;
      if (hctx.frame) {
        hud_rt.stage_pathtrace_ms = hctx.frame->pathtrace_ms;
        hud_rt.stage_denoise_ms = hctx.frame->denoise_ms;
        hud_rt.stage_post_ms = hctx.frame->post_ms;
        hud_rt.stage_io_ms = hctx.frame->io_ms;
      }
      // 1080p 用 2x（16x24 px 字形，截图可读），小视口退 1x。
      const uint32_t scale = (w >= 960 && h >= 540) ? 2u : 1u;
      hud.rasterize(rgb8, w, h, stride, hud_rt, scale);
    };
  }

  vkpt::cpu::CpuRenderer renderer;
  renderer.init(scene, p, presets.level(), opts);
  vkpt::shared::CameraParams prev_pd_cam = pd_cam.to_shared_camera();
  if (use_pipedream) {
    // 离线成片观感（AgX + AgX - Medium High Contrast + 曝光 + 编码增益）：参数与 LUT 来自
    // assets/pipedream/look.json（见 shared/look.hpp）。缺失时保留旧 ACES 行为。
    vkpt::shared::Look look;
    look.init_from(pd_asset.look());
    renderer.set_look(look);
    renderer.set_look_gain(args.look_gain);
    std::printf("[look] %s exposure=%+.2fEV gain=%.2f:%.2f:%.2f lut=%u^3 look_mix=%.2f%s\n",
                look.is_agx() ? "agx" : "aces", look.gpu().exposure_scale > 0 ? std::log2(look.gpu().exposure_scale) : 0.0f,
                look.gpu().encode_gain[0], look.gpu().encode_gain[1], look.gpu().encode_gain[2],
                static_cast<unsigned>(pd_asset.look().agx_cube.size), pd_asset.look().look_mix,
                pd_asset.look().loaded ? "" : " (look.json missing -> legacy ACES)");
  }
  if (use_pipedream) {
    renderer.set_camera(pd_cam.to_shared_camera());
  }
  std::printf(
      "[cpu] initialized: preset=%s internal=%ux%u output=%ux%u spp=%u bounces=%u "
      "denoise=%s(atrous=%u) threads=%u bvh_build=%.2f ms\n",
      vkpt::core::to_string(presets.level()), renderer.internal_width(),
      renderer.internal_height(), renderer.output_width(), renderer.output_height(), p.spp,
      p.max_bounces, (args.denoise_enabled && p.atrous_iterations > 0) ? "on" : "off",
      args.denoise_enabled ? p.atrous_iterations : 0u, renderer.thread_count(),
      renderer.bvh_build_ms());
  std::fflush(stdout);

  BenchStats bench{};
  bench.backend = "cpu-reference";
  bench.pipeline = vkpt::core::to_string(p.pipeline);
  bench.preset = vkpt::core::to_string(presets.level());
  bench.device = "CPU reference path tracer (no Vulkan device)";
  bench.rt = "Compute-BVH-Fallback";
  bench.output_w = renderer.output_width();
  bench.output_h = renderer.output_height();
  bench.internal_w = renderer.internal_width();
  bench.internal_h = renderer.internal_height();
  bench.spp = p.spp;
  bench.bounces = p.max_bounces;
  bench.denoise = args.denoise_enabled && p.atrous_iterations > 0u;
  bench.bvh_build_ms = renderer.bvh_build_ms();
  bench.scene_triangles = static_cast<double>(scene.triangles.size());

  for (uint64_t f = 0; f < total_frames; ++f) {
    if (use_pipedream) {
      if (f == 0u) prev_pd_cam = pd_cam.to_shared_camera();
      if (f > 0u) {
        pd_timeline.advance(1.0 / 30.0);
        pd_cam.update(pd_asset.camera_track(), pd_timeline.frame_f(), 1.0f / 30.0f);
        pd_asset.set_prev_camera(prev_pd_cam);
        pd_asset.update_cpu_scene(pd_timeline.frame_f(), pd_cam.to_shared_camera(), scene);
        prev_pd_cam = pd_cam.to_shared_camera();
        renderer.update_scene(scene);
        renderer.set_camera(pd_cam.to_shared_camera());
        if (pd_cam.cut_occurred()) {
          renderer.reset_history();
        }
      }
      if (pd_qswitch.apply_cpu(renderer)) {
        const auto cur_ie = presets.current().internal_extent();
        pd_cam.set_render_extent(cur_ie.width, cur_ie.height);
      }
    } else {
      // 时间轴推进（builtin 路径保持原 T9 行为不回归）。
      timeline.advance(1.0 / 60.0);
      vkpt::scene::CameraPose shot = vkpt::scene::camera_presets()[timeline.shot_index()];
      const auto cam_out = camera_ctl.update(shot, vkpt::InputState{}, 1.0 / 60.0);
      vkpt::scene::CameraPose pose = shot;
      pose.yaw = cam_out.yaw;
      pose.pitch = cam_out.pitch;
      camera.update_pose(pose, cam_out.fov_deg, false, 1.0f / 60.0f);
    }

    if (const char* sweep = std::getenv("PD_EXP_SWEEP")) {
      const vkpt::shared::Look look_base = renderer.look();
      std::printf("[exp-sweep] base ready=%d exposure_scale=%.3f look_mix=%.3f shaper_min=%.3f\n",
                  look_base.ready() ? 1 : 0, look_base.gpu().exposure_scale,
                  look_base.gpu().look_mix, look_base.gpu().shaper_min);
      // 曝光/增益扫描：每个采样点渲一帧，输出整帧均值与固定点亮度（README 记录判据）。
      std::string tag = sweep;
      std::vector<std::pair<float, float>> pts;
      size_t p0 = 0;
      while (p0 < tag.size()) {
        const size_t p1 = tag.find(';', p0);
        const std::string item = tag.substr(p0, p1 == std::string::npos ? std::string::npos : p1 - p0);
        const size_t comma = item.find(',');
        if (comma != std::string::npos) {
          pts.emplace_back(std::strtof(item.substr(0, comma).c_str(), nullptr),
                           std::strtof(item.substr(comma + 1).c_str(), nullptr));
        }
        if (p1 == std::string::npos) break;
        p0 = p1 + 1;
      }
      for (const auto& pt : pts) {
        renderer.reset_history();  // 每个采样点从干净历史开始（否则标定受上一帧累积污染）
        renderer.set_look(look_base);
        renderer.mutable_look().set_calibration(pt.first, pt.second);
        const int iters_backup = renderer.atrous_iterations();
        renderer.set_atrous_iterations(std::atoi(std::getenv("PD_EXP_SWEEP_ITERS") ? std::getenv("PD_EXP_SWEEP_ITERS") : "3"));
        const auto rs = renderer.render_frame(0);
        if (const char* smc_dir = std::getenv("PD_SMC")) {
          std::filesystem::create_directories(smc_dir);
          char tag[64];
          std::snprintf(tag, sizeof(tag), "/hdr_ev%+.1f_s%.0f.bin", pt.first, pt.second);
          renderer.dump_debug_hdr(std::string(smc_dir) + tag);
        }
        renderer.set_atrous_iterations(iters_backup);
        std::printf("[exp-step] ev=%+.2f scale=%.2f hdr=(%.4f %.4f %.4f) agx=(%.3f %.3f %.3f) Y=%.4f\n",
                    pt.first, pt.second, rs.hdr_mean[0], rs.hdr_mean[1], rs.hdr_mean[2],
                    rs.agx_mean[0], rs.agx_mean[1], rs.agx_mean[2], rs.mean_luminance_linear);

        if (std::getenv("PD_P5")) {
          // p5 锚点：LUT 输入就是场景线性辐射（曝光已烘进 LUT），所以这里以 linear_gain=1 调用。
          const float xs[] = {0.05f, 0.1f, 0.2f, 0.3f, 0.5f, 1.0f, 2.0f, 3.0f, 5.0f, 8.0f};
          const float ref[] = {0.0541f, 0.1098f, 0.1922f, 0.2594f, 0.3686f, 0.5455f,
                               0.6980f, 0.7700f, 0.8435f, 0.8980f};
          const bool has_ref[] = {true, true, true, true, true, true, true, true, true, false};
          auto lk = renderer.mutable_look();
          float max_err = 0.0f;
          for (int i = 0; i < 10; ++i) {
            const auto got = lk.apply({xs[i], xs[i], xs[i]}, 1.0f);
            const float err = std::fabs(got.x - ref[i]) / ref[i] * 100.0f;
            if (has_ref[i]) max_err = std::max(max_err, err);
            std::printf("[p5] linear=%.2f -> %.4f (ref %.4f%s) err=%.2f%%\n", xs[i], got.x,
                        ref[i], has_ref[i] ? "" : ", no trusted reference", err);
          }
          std::printf("[p5] max_err(excluding 8.0)=%.2f%%\n", max_err);
        }
        if (const char* hdr_out = std::getenv("PD_HDR_OUT")) {
          renderer.dump_debug_hdr(hdr_out);  // 未 tone-map 的显示线性 HDR 落盘（结构/色彩对比用）
        }
        if (const char* smc = std::getenv("PD_SMC")) {
          // 开放环标定：把未 tone-map 的显示线性 HDR 落盘（hdr_*.bin），由离线脚本套 AgX 评估。
          std::filesystem::create_directories(smc);
          char tag[96];
          std::snprintf(tag, sizeof(tag), "%s/hdr_ev%+.1f_s%.0f.bin", smc, pt.first, pt.second);
          renderer.dump_debug_hdr(tag);
        } else
        std::printf("[exp-sweep] ev=%+.2f scale=%.2f mean=%.2f var=%.2f probe_srgb=(%.3f %.3f %.3f) probe_hdr=(%.4f %.4f %.4f)\n",
                    pt.first, pt.second, rs.image_mean, rs.image_variance, rs.srgb_tonemap_mean[0],
                    rs.srgb_tonemap_mean[1], rs.srgb_tonemap_mean[2], rs.hdr_mean[0], rs.hdr_mean[1],
                    rs.hdr_mean[2]);
      }
      std::fflush(stdout);
      return 0;
    }
    const auto r = renderer.render_frame(f);
    stats.add(r.total_ms);
    bench.stats.add(r.total_ms);
    bench.stage_sum_ms[static_cast<size_t>(vkpt::GpuStage::PathTrace)] += r.pathtrace_ms;
    bench.stage_sum_ms[static_cast<size_t>(vkpt::GpuStage::Denoise)] += r.denoise_ms;
    bench.stage_sum_ms[static_cast<size_t>(vkpt::GpuStage::Post)] += r.post_ms;
    bench.stage_sum_ms[static_cast<size_t>(vkpt::GpuStage::Hud)] += r.hud_ms;
    bench.nan_pixels += r.nan_pixels;
    bench.image_mean = r.image_mean;
    bench.image_variance = r.image_variance;
    bench.laplacian_variance = r.laplacian_variance;
    std::printf(
        "[frame %llu] total=%.2f ms hud=%.2f ms [PathTrace=%.2f Denoise=%.2f Post=%.2f IO=%.2f] "
        "mean=%.2f var=%.2f lap_var=%.2f nan=%llu%s\n",
        static_cast<unsigned long long>(r.frame_index), r.total_ms, r.hud_ms, r.pathtrace_ms,
        r.denoise_ms,
        r.post_ms, r.io_ms, r.image_mean, r.image_variance, r.laplacian_variance,
        static_cast<unsigned long long>(r.nan_pixels),
        r.ppm_path.empty() ? "" : (" -> " + r.ppm_path).c_str());
    if (std::getenv("PD_PROBE")) {
      std::printf("[probe %llu] hdr=(%.4f %.4f %.4f) agx=(%.4f %.4f %.4f) srgb=(%.4f %.4f %.4f) "
                  "aces=(%.4f %.4f %.4f) Y=%.5f\n",
                  static_cast<unsigned long long>(r.frame_index), r.hdr_mean[0], r.hdr_mean[1],
                  r.hdr_mean[2], r.agx_mean[0], r.agx_mean[1], r.agx_mean[2],
                  r.srgb_tonemap_mean[0], r.srgb_tonemap_mean[1], r.srgb_tonemap_mean[2],
                  r.srgb_aces_mean[0], r.srgb_aces_mean[1], r.srgb_aces_mean[2],
                  r.mean_luminance_linear);
    }
    std::fflush(stdout);
  }

  if (!args.dump_ppm.empty() && total_frames > 0) {
    if (renderer.write_ppm(args.dump_ppm)) {
      std::printf("[output] wrote PPM frame to %s\n", args.dump_ppm.c_str());
    } else {
      std::fprintf(stderr, "[output] failed to write PPM frame to %s\n", args.dump_ppm.c_str());
    }
  }

  const auto summary = renderer.build_summary();
  const std::string json_str = summary.to_json();
  std::printf("%s\n", json_str.c_str());

  if (args.benchmark) {
    bench.frames = static_cast<uint32_t>(history_frames(stats));
    const auto bench_t1 = Clock::now();
    const double wall_s = std::chrono::duration<double>(bench_t1 - bench_t0).count();
    const std::string bj = bench_to_json(bench);
    const std::string summary_str = summary.to_json();
    std::fflush(stdout);
    std::printf("[bench] backend=%s preset=%s pipeline=%s frames=%u wall=%.3f s\n",
                bench.backend.c_str(), bench.preset.c_str(), bench.pipeline.c_str(), bench.frames,
                wall_s);
    std::printf("%s", bj.c_str());
    if (!args.json_out_path.empty()) {
      // 与 T4b 兼容：仍是合法 JSON 对象；顶层含 avg_fps/avg_frame_ms/p99_frame_ms/preset/
      // pipeline/gpu_stage_ms（T9），同时保留 CpuRunSummary 的 stage_ms / 图像统计字段（T4b）。
      std::string merged = bj;
      const size_t close_pos = merged.rfind('}');
      if (close_pos != std::string::npos) merged.resize(close_pos);
      if (!merged.empty() && merged.back() == '\n') merged.pop_back();
      merged += ",\n  \"cpu_summary\": ";
      std::string nested = summary_str;
      for (char& c : nested) {
        if (c == '\n') c = ' ';
      }
      merged += nested + "\n}\n";
      if (write_text_file(args.json_out_path, merged)) {
        std::printf("[output] wrote benchmark JSON to %s\n", args.json_out_path.c_str());
      } else {
        std::fprintf(stderr, "[output] failed to write benchmark JSON to %s\n",
                     args.json_out_path.c_str());
        return 1;
      }
    }
    std::fflush(stdout);
    return 0;
  }

  if (args.json_out && !args.json_out_path.empty()) {
    std::error_code ec;
    const auto parent = std::filesystem::path(args.json_out_path).parent_path();
    if (!parent.empty()) std::filesystem::create_directories(parent, ec);
    std::ofstream out(args.json_out_path, std::ios::binary);
    if (out) {
      out << json_str << "\n";
      std::printf("[output] wrote JSON summary to %s\n", args.json_out_path.c_str());
    } else {
      std::fprintf(stderr, "[output] failed to write JSON summary to %s\n",
                   args.json_out_path.c_str());
    }
  }

  (void)ie;
  std::printf("[shutdown] cpu backend rendered %llu frames cleanly, exit 0\n",
              static_cast<unsigned long long>(total_frames));
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  AppArgs args{};
  if (!parse_args(argc, argv, args)) {
    print_usage();
    return 2;
  }

  // ---- T3：质量预设。------ 必须在 Vulkan/窗口初始化之前完成（--dump-presets 短路）。
  vkpt::core::QualityPresetManager presets;
  presets.init(args.preset);
  {
    bool explicit_given = false;
    const std::string path = resolve_presets_path(args, &explicit_given);
    std::error_code ec;
    const bool path_exists = !path.empty() && std::filesystem::exists(path, ec);
    if (explicit_given && !path_exists) {
      std::fprintf(stderr, "[presets] --presets file not found: %s\n", path.c_str());
      return 2;
    }
    if (path_exists) {
      std::string err;
      const auto report = presets.load_json_file(path, &err);
      if (!report) {
        // 文件存在但非法：直接失败，不静默降级为内置表。
        std::fprintf(stderr, "[presets] load failed: %s\n", err.c_str());
        return 2;
      }
      if (!args.dump_presets_json) std::printf("[presets] %s\n", report->c_str());
    }
  }
  if (args.preset_explicit) {
    presets.set_level(args.preset);
  }
  if (args.has_width && args.has_height) {
    presets.set_output_extent(args.width, args.height);
  } else if (args.has_width) {
    presets.set_output_extent(args.width, presets.current().height);
  } else if (args.has_height) {
    presets.set_output_extent(presets.current().width, args.height);
  }
  if (args.has_pipeline) {
    presets.set_pipeline(args.pipeline);
  }

  if (args.dump_presets) {
    if (args.dump_presets_json) {
      std::printf("%s\n", presets.to_json(true).c_str());
    } else {
      const auto& p = presets.current();
      const auto ie = p.internal_extent();
      std::printf("[presets] active=%s render=%ux%u internal=%ux%u pipeline=%s\n",
                  vkpt::core::to_string(presets.level()), p.width, p.height, ie.width, ie.height,
                  vkpt::core::to_string(p.pipeline));
      std::printf("[presets] budget anchor: RTX 4070 Ti 1920x1080 @ 60fps = 16.67 ms\n");
      std::printf("%s", presets.to_text_table().c_str());
      std::printf("%s\n", presets.to_json(true).c_str());
    }
    return 0;  // 不进入窗口 / Vulkan 初始化
  }

  // Apply --bench-profile / --preset ultra and explicit CLI quality/upscaler/HDR overrides
  {
    vkpt::core::QualityPreset custom = presets.current();
    std::string active_profile = args.bench_profile;
    if (active_profile.empty() && args.preset_is_ultra) {
      active_profile = "1440p_ultra";
    }
    if (!active_profile.empty()) {
      if (active_profile == "1080p_high") {
        custom.width = 1920; custom.height = 1080; custom.render_scale = 1.0f;
        custom.spp = 2; custom.max_bounces = 5; custom.nee_samples = 2; custom.vol_steps = 1;
        custom.atrous_iterations = 4; custom.max_anisotropy = 16.0f; custom.mip_bias = -0.5f;
        custom.bloom = true; custom.hd_textures = false;
      } else if (active_profile == "1440p_ultra") {
        custom.width = 2560; custom.height = 1440; custom.render_scale = 1.0f;
        custom.spp = 4; custom.max_bounces = 6; custom.nee_samples = 4; custom.vol_steps = 3;
        custom.atrous_iterations = 4; custom.max_anisotropy = 16.0f; custom.mip_bias = -0.75f;
        custom.hd_textures = true; custom.bloom = true; custom.clearcoat = true;
        custom.detail_bump = true; custom.chromatic_aberration = true;
      } else if (active_profile == "4k_fsr_perf" || active_profile == "4k_fsr_fg") {
        custom.width = 3840; custom.height = 2160; custom.render_scale = 0.50f;
        custom.upscaler = vkpt::core::UpscalerMode::Fsr; custom.sharpness = 0.75f;
        custom.spp = 2; custom.max_bounces = 5; custom.nee_samples = 3; custom.vol_steps = 2;
        custom.atrous_iterations = 4; custom.max_anisotropy = 16.0f; custom.mip_bias = -0.5f;
        custom.hd_textures = true; custom.bloom = true; custom.clearcoat = true;
        custom.detail_bump = true;
        if (active_profile == "4k_fsr_fg" && !args.has_frame_gen_flag) {
          args.frame_gen_2x = true;
        }
      } else if (active_profile == "4k_fsr_quality") {
        custom.width = 3840; custom.height = 2160; custom.render_scale = 0.67f;
        custom.upscaler = vkpt::core::UpscalerMode::Fsr; custom.sharpness = 0.75f;
        custom.spp = 2; custom.max_bounces = 6; custom.nee_samples = 4; custom.vol_steps = 3;
        custom.atrous_iterations = 4; custom.max_anisotropy = 16.0f; custom.mip_bias = -0.75f;
        custom.hd_textures = true; custom.bloom = true; custom.clearcoat = true;
        custom.detail_bump = true; custom.chromatic_aberration = true;
      } else if (active_profile == "4k_taau_quality") {
        custom.width = 3840; custom.height = 2160; custom.render_scale = 0.67f;
        custom.upscaler = vkpt::core::UpscalerMode::Taau; custom.sharpness = 0.65f;
        custom.spp = 2; custom.max_bounces = 6; custom.nee_samples = 4; custom.vol_steps = 3;
        custom.atrous_iterations = 4; custom.max_anisotropy = 16.0f; custom.mip_bias = -0.75f;
        custom.hd_textures = true; custom.bloom = true; custom.clearcoat = true;
        custom.detail_bump = true; custom.chromatic_aberration = true;
      } else if (active_profile == "4k_hdr_fsr_quality") {
        custom.width = 3840; custom.height = 2160; custom.render_scale = 0.67f;
        custom.upscaler = vkpt::core::UpscalerMode::Fsr; custom.sharpness = 0.75f;
        custom.spp = 2; custom.max_bounces = 6; custom.nee_samples = 4; custom.vol_steps = 3;
        custom.atrous_iterations = 4; custom.max_anisotropy = 16.0f; custom.mip_bias = -0.75f;
        custom.hd_textures = true; custom.bloom = true; custom.clearcoat = true;
        custom.detail_bump = true; custom.chromatic_aberration = true;
        if (!args.has_color_mode) args.color_mode = vkpt::ColorMode::Hdr;
      } else if (active_profile == "4k_ultra") {
        custom.width = 3840; custom.height = 2160; custom.render_scale = 1.0f;
        custom.spp = 4; custom.max_bounces = 8; custom.nee_samples = 4; custom.vol_steps = 4;
        custom.atrous_iterations = 4; custom.max_anisotropy = 16.0f; custom.mip_bias = -1.0f;
        custom.hd_textures = true; custom.bloom = true; custom.clearcoat = true;
        custom.detail_bump = true; custom.chromatic_aberration = true;
      } else if (active_profile == "4k_extreme") {
        custom.width = 3840; custom.height = 2160; custom.render_scale = 1.0f;
        custom.pipeline = vkpt::core::PipelineKind::Forward;
        custom.spp = 4; custom.max_bounces = 10; custom.nee_samples = 6; custom.vol_steps = 6;
        custom.atrous_iterations = 4; custom.max_anisotropy = 16.0f; custom.mip_bias = -1.0f;
        custom.hd_textures = true; custom.bloom = true; custom.dof = true;
        custom.clearcoat = true; custom.detail_bump = true; custom.chromatic_aberration = true;
      } else {
        std::fprintf(stderr, "unknown --bench-profile '%s'\n", active_profile.c_str());
        return 2;
      }
      if (args.upscaler_requested == "off" &&
          custom.upscaler != vkpt::core::UpscalerMode::Off) {
        args.upscaler_requested = vkpt::core::to_string(custom.upscaler);
      }
    }
    if (args.has_width) custom.width = args.width;
    if (args.has_height) custom.height = args.height;
    if (args.has_pipeline) custom.pipeline = args.pipeline;
    if (args.upscaler_quality_scale_ov) custom.render_scale = *args.upscaler_quality_scale_ov;
    if (args.render_scale_ov) custom.render_scale = *args.render_scale_ov;
    if (args.spp_ov) custom.spp = *args.spp_ov;
    if (args.bounces_ov) custom.max_bounces = *args.bounces_ov;
    if (args.nee_samples_ov) custom.nee_samples = *args.nee_samples_ov;
    if (args.vol_steps_ov) custom.vol_steps = *args.vol_steps_ov;
    if (args.taa_history_ov) custom.taa_history_frames = *args.taa_history_ov;
    if (args.atrous_ov) custom.atrous_iterations = *args.atrous_ov;
    if (args.aniso_ov) custom.max_anisotropy = *args.aniso_ov;
    if (args.mip_bias_ov) custom.mip_bias = *args.mip_bias_ov;
    if (args.hd_textures_ov) custom.hd_textures = *args.hd_textures_ov;
    if (args.bloom_ov) custom.bloom = *args.bloom_ov;
    if (args.bloom_strength_ov) custom.bloom_strength = *args.bloom_strength_ov;
    if (args.bloom_threshold_ov) custom.bloom_threshold = *args.bloom_threshold_ov;
    if (args.dof_ov) custom.dof = *args.dof_ov;
    if (args.dof_fstop_ov) custom.dof_fstop_override = *args.dof_fstop_ov;
    if (args.dof_focus_ov) custom.dof_focus_override = *args.dof_focus_ov;
    if (args.ca_ov) custom.chromatic_aberration = *args.ca_ov;
    if (args.ca_strength_ov) custom.ca_strength = *args.ca_strength_ov;
    if (args.clearcoat_ov) custom.clearcoat = *args.clearcoat_ov;
    if (args.clearcoat_scale_ov) custom.clearcoat_scale = *args.clearcoat_scale_ov;
    if (args.detail_bump_ov) custom.detail_bump = *args.detail_bump_ov;
    if (args.detail_strength_ov) custom.detail_strength = *args.detail_strength_ov;
    if (args.upscaler_ov) custom.upscaler = *args.upscaler_ov;
    if (args.perf_opt_ov) {
      custom.perf_opt = *args.perf_opt_ov;
      if (!args.frustum_cull_ov) custom.frustum_cull = *args.perf_opt_ov;
    }
    if (args.frustum_cull_ov) custom.frustum_cull = *args.frustum_cull_ov;
    if (args.aa_ov) custom.aa_enabled = *args.aa_ov;
    if (args.sharpness_ov) {
      custom.sharpness = *args.sharpness_ov;
    } else if (args.upscaler_ov && *args.upscaler_ov != vkpt::core::UpscalerMode::Off &&
               custom.sharpness <= 1e-4f) {
      custom.sharpness = (*args.upscaler_ov == vkpt::core::UpscalerMode::Fsr) ? 0.75f : 0.65f;
    }
    presets.apply_custom_preset(custom);
  }
  args.width = presets.current().width;
  args.height = presets.current().height;

  if (args.dump_scene) {
    args.width = args.width ? args.width : presets.current().width;
    args.height = args.height ? args.height : presets.current().height;
    return run_dump_scene(args, presets);
  }

  if (args.clock_check) {
    return run_clock_check(args);
  }

  if (args.cam_test) {
    return run_cam_test(args);
  }

  std::printf("vk_pt_demo (T2 core) — Vulkan header %u.%u.%u, %s %ux%u\n",
              VK_VERSION_MAJOR(VK_HEADER_VERSION_COMPLETE),
              VK_VERSION_MINOR(VK_HEADER_VERSION_COMPLETE),
              VK_VERSION_PATCH(VK_HEADER_VERSION_COMPLETE),
              args.headless ? "headless" : "windowed",
              args.width,
              args.height);
  {
    const auto& p = presets.current();
    const auto ie = p.internal_extent();
    std::printf(
        "[presets] active=%s render_scale=%.2f internal=%ux%u spp=%u bounces=%u nee=%u vol=%u "
        "mip_bias=%+.2f aniso=%.0f atrous=%u bloom=%d dof=%d ca=%d cc=%d bump=%d hd_tex=%d "
        "upscaler=%s(req=%s,sharp=%.2f) color=%s pipeline=%s\n",
        vkpt::core::to_string(presets.level()), static_cast<double>(p.render_scale), ie.width, ie.height,
        p.spp, p.max_bounces, p.nee_samples, p.vol_steps,
        static_cast<double>(p.mip_bias), static_cast<double>(p.max_anisotropy),
        p.atrous_iterations, p.bloom ? 1 : 0, p.dof ? 1 : 0, p.chromatic_aberration ? 1 : 0,
        p.clearcoat ? 1 : 0, p.detail_bump ? 1 : 0, p.hd_textures ? 1 : 0,
        vkpt::core::to_string(p.upscaler), args.upscaler_requested.c_str(),
        static_cast<double>(p.sharpness), vkpt::color_mode_name(args.color_mode),
        vkpt::core::to_string(p.pipeline));
    std::printf("[presets] initial dirty flags: %s\n",
                vkpt::core::dirty_flags_to_string(presets.consume_dirty()).c_str());
  }

  if (args.backend == BackendKind::Cpu) {
    return run_cpu_backend(args, presets);
  }

  vkpt::Window window;
  vkpt::WindowConfig win_cfg{};
  win_cfg.width = args.has_window_res ? args.window_width : args.width;
  win_cfg.height = args.has_window_res ? args.window_height : args.height;
  win_cfg.title = "Chronos Engine — Vulkan Path Tracer";
  win_cfg.headless = args.headless;
  if (!window.init(win_cfg)) {
    std::fprintf(stderr, "[main] window.init failed\n");
    return 1;
  }
  if (window.is_headless() && !args.headless) {
    args.headless = true;
    if (!args.has_frames_arg) args.frames = 5;
  }

  vkpt::Context ctx;
  vkpt::ContextConfig ctx_cfg{};
  ctx_cfg.app_name = "Chronos Engine";
  ctx_cfg.headless = window.is_headless();
  ctx_cfg.force_compute_bvh = args.force_compute_bvh;
  ctx_cfg.allow_no_device_fallback = true;
  if (args.validation_override) {
    ctx_cfg.enable_validation = args.validation_value;
  }
  if (!ctx.init(ctx_cfg, &window)) {
    std::fprintf(stderr, "[main] vkpt::Context::init failed\n");
    window.destroy();
    return 1;
  }

  if (args.backend == BackendKind::Auto && ctx.is_fallback()) {
    std::printf(
        "[backend] Vulkan device unavailable (%s, null-device fallback) -> falling back to CPU "
        "reference backend\n",
        ctx.caps().device_name.c_str());
    ctx.destroy();
    window.destroy();
    return run_cpu_backend(args, presets);
  }

  std::printf("[backend] active=%s | pipeline=%s | rt=%s\n",
              ctx.is_fallback() ? "vulkan-null-device-fallback"
                                : (ctx.is_headless() ? "vulkan-headless" : "vulkan-windowed"),
              vkpt::core::to_string(presets.current().pipeline),
              ctx.caps().has_hw_rt ? "HW-RayQuery" : "Compute-BVH-Fallback");
  std::printf("[device] active=%s | mode=%s | rt=%s\n",
              ctx.caps().device_name.c_str(),
              ctx.is_fallback() ? "fallback-null-device" : (ctx.is_headless() ? "headless-vk" : "windowed-vk"),
              ctx.caps().has_hw_rt ? "HW-RayQuery" : "Compute-BVH-Fallback");

  vkpt::Swapchain swapchain;
  vkpt::SwapchainConfig sc_cfg{};
  sc_cfg.width = window.width();
  sc_cfg.height = window.height();
  sc_cfg.vsync = args.vsync;
  sc_cfg.headless = ctx.is_headless();
  sc_cfg.color_mode = args.color_mode;
  sc_cfg.hdr_peak_nits = args.hdr_peak_nits;
  sc_cfg.hdr_paper_white_nits = args.hdr_paper_white_nits;
  if (!swapchain.init(ctx, sc_cfg)) {
    std::fprintf(stderr, "[main] vkpt::Swapchain::init failed\n");
    ctx.destroy();
    window.destroy();
    return 1;
  }

  vkpt::scene::PdAsset pd_asset;
  bool use_pipedream = false;
  if (args.scene_mode == SceneMode::Pipedream) {
    std::string reason;
    const std::string resolved_dir = vkpt::scene::resolve_pipedream_assets_dir(args.assets_dir);
    if (resolved_dir.empty()) {
      reason = "pipedream asset directory not found";
    } else if (!pd_asset.load(resolved_dir, &reason)) {
      reason = "pd_asset load failed: " + reason;
    } else {
      use_pipedream = true;
    }
    if (!use_pipedream) {
      std::printf("[scene] fallback to builtin (%s)\n", reason.c_str());
    } else if (presets.current().hd_textures) {
      std::string hd_err;
      if (!pd_asset.load_hd_textures(&hd_err)) {
        std::fprintf(stderr, "[hd_textures] fallback to base textures (%s)\n", hd_err.c_str());
      }
    }
  }

  vkpt::scene::SceneData rt_scene;
  if (!use_pipedream) {
    if (!rt_scene.build()) {
      std::fprintf(stderr, "[main] rt_scene.build failed\n");
      swapchain.destroy();
      ctx.destroy();
      window.destroy();
      return 1;
    }
  }

  const auto init_extent = presets.current().internal_extent();
  vkpt::scene::Camera camera;
  camera.init();
  camera.set_render_extent(init_extent.width, init_extent.height);

  vkpt::scene::Timeline pd_timeline;
  vkpt::scene::CameraController pd_cam;
  vkpt::scene::QualitySwitch pd_qswitch(&presets);
  if (use_pipedream) {
    vkpt::scene::Vec3 room_lo{}, room_hi{};
    pd_asset.compute_room_bounds(room_lo, room_hi);
    pd_timeline.init(args.start_time_sec, args.loop_playback, pd_asset.duration_sec(),
                     pd_asset.fps(), pd_asset.frame_count());
    pd_cam.init(args.camera_mode, pd_asset.camera_track(), pd_timeline.frame_f(),
                init_extent.width, init_extent.height);
    pd_cam.set_room_bounds(room_lo, room_hi);
    std::printf(
        "[scene] pipedream Vulkan path loaded from %s: verts=%u tris=%u submeshes=%u "
        "textures=%zu time=%.3fs room=[%.2f..%.2f, %.2f..%.2f, %.2f..%.2f]\n",
        pd_asset.asset_dir().c_str(), pd_asset.vertex_count(), pd_asset.index_count() / 3u,
        pd_asset.submesh_count(), pd_asset.textures().size(), pd_timeline.time_sec(),
        room_lo.x, room_hi.x, room_lo.y, room_hi.y, room_lo.z, room_hi.z);
  }

  vkpt::Buffer frame_ubo{};
  if (ctx.is_valid()) {
    frame_ubo = vkpt::create_buffer(
        ctx, sizeof(vkpt::render::FrameUniforms), VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, true);
    if (!frame_ubo.valid() || !frame_ubo.mapped) {
      std::fprintf(stderr, "[main] frame_ubo allocation failed\n");
      swapchain.destroy();
      ctx.destroy();
      window.destroy();
      return 1;
    }
  }

  vkpt::render::AccelStruct accel;
  const bool accel_ok =
      use_pipedream
          ? accel.init_from_pd_asset(ctx, pd_asset, pd_timeline.frame_f(),
                                     pd_cam.to_shared_camera(), presets.current().mip_bias,
                                     presets.current().max_anisotropy,
                                     presets.current().hd_textures)
          : accel.init(ctx, rt_scene, presets.current().mip_bias,
                       presets.current().max_anisotropy);
  if (!accel_ok) {
    std::fprintf(stderr, "[main] AccelStruct::init failed\n");
    vkpt::destroy_buffer(ctx, frame_ubo);
    swapchain.destroy();
    ctx.destroy();
    window.destroy();
    return 1;
  }

  vkpt::render::PrimaryPass primary_pass;
  if (!primary_pass.init(ctx, init_extent.width, init_extent.height, accel, frame_ubo)) {
    std::fprintf(stderr, "[main] PrimaryPass::init failed\n");
    accel.destroy();
    vkpt::destroy_buffer(ctx, frame_ubo);
    swapchain.destroy();
    ctx.destroy();
    window.destroy();
    return 1;
  }

  vkpt::render::PtPass pt_pass;
  if (!pt_pass.init(ctx, init_extent.width, init_extent.height, accel, primary_pass, frame_ubo)) {
    std::fprintf(stderr, "[main] PtPass::init failed\n");
    primary_pass.destroy();
    accel.destroy();
    vkpt::destroy_buffer(ctx, frame_ubo);
    swapchain.destroy();
    ctx.destroy();
    window.destroy();
    return 1;
  }

  vkpt::shared::Look look;
  look.init_from(pd_asset.look());
  vkpt::render::TaaPass taa_pass;
  uint32_t taa_dst = 0;
  vkpt::render::PostPass post_pass;
  auto sync_post_pass_state = [&]() {
    if (!post_pass.ready()) return;
    const auto& cp = presets.current();
    const bool use_atrous =
        args.denoise_enabled && cp.atrous_iterations > 0u && taa_pass.atrous_ready();
    post_pass.set_denoise_enabled(args.denoise_enabled && cp.atrous_iterations > 0u && !use_atrous);
    post_pass.set_aa_enabled(args.denoise_enabled && cp.aa_enabled);
    post_pass.set_frame_gen(args.frame_gen_2x);
    post_pass.set_bloom_enabled(cp.bloom, cp.bloom_strength, cp.bloom_threshold);
    post_pass.set_ca_enabled(cp.chromatic_aberration, cp.ca_strength);
    const float fstop_eff = (cp.dof_fstop_override > 0.0f) ? cp.dof_fstop_override : 4.0f;
    const float focus_eff = (cp.dof_focus_override > 0.0f)
                                ? cp.dof_focus_override
                                : (use_pipedream ? pd_cam.focus_distance_m() : camera.focus_distance_m());
    post_pass.set_deferred_dof(cp.dof && cp.pipeline == vkpt::core::PipelineKind::Deferred,
                               fstop_eff, focus_eff);
    post_pass.set_upscaler(cp.upscaler, cp.sharpness);
    post_pass.set_hdr_config(swapchain.output_color_space(), swapchain.hdr_peak_nits(),
                             swapchain.hdr_paper_white_nits());
  };
  auto bind_taa_and_post = [&]() {
    if (!ctx.is_valid()) return;
    if (taa_pass.ready()) {
      const auto& pt = pt_pass.outputs();
      vkpt::render::TaaInputs tin{};
      tin.cur[0] = pt.demod_diffuse.view;
      tin.cur[1] = pt.specular.view;
      tin.cur[2] = pt.emissive.view;
      tin.cur[3] = pt.linear_depth.view;
      tin.cur[4] = pt.normal.view;
      tin.cur[5] = pt.motion_vector.view;
      tin.albedo = pt.albedo.view;
      taa_pass.update_descriptors(tin);
    }
    post_pass.bind_taa_sets(pt_pass.outputs(), taa_pass);
  };
  auto render_output_extent = [&]() -> VkExtent2D {
    const auto& cp = presets.current();
    return VkExtent2D{std::max(1u, cp.width), std::max(1u, cp.height)};
  };
  if (ctx.is_valid()) {
    taa_pass.init(ctx, primary_pass.width(), primary_pass.height());
    if (!post_pass.init(ctx, swapchain.format(), swapchain.output_color_space(),
                        render_output_extent(), pt_pass.outputs(), look, args.look_gain)) {
      std::fprintf(stderr, "[post] PostPass::init failed (continuing without composite)\n");
    } else {
      sync_post_pass_state();
      bind_taa_and_post();
      post_pass.set_display_extent(swapchain.extent());
    }
  }
  vkpt::audio::MusicPlayer music;
  const std::string resolved_music_path = [&]() -> std::string {
    std::error_code ec;
    if (!args.assets_dir.empty()) {
      const std::filesystem::path candidate = std::filesystem::path(args.assets_dir) / "music.wav";
      if (std::filesystem::exists(candidate, ec)) {
        return candidate.string();
      }
    }
    for (const char* def_wav : {"assets/chronos_original/music.wav", "assets/music.wav"}) {
      if (std::filesystem::exists(def_wav, ec)) {
        return std::string(def_wav);
      }
    }
    return "assets/chronos_original/music.wav";
  }();

  // ---- T9：HUD（Vulkan 绘制后端）。null-device 时 init() 返回 false，record() 不调用。
  vkpt::ui::HudPass hud_pass_ui;
  vkpt::ui::HudVk hud_vk;
  vkpt::ui::HudRuntime hud_rt{};
  if (ctx.is_valid()) {
    if (!hud_vk.init(ctx, swapchain.format(), swapchain.extent(), swapchain.output_color_space(),
                     swapchain.hdr_paper_white_nits())) {
      std::fprintf(stderr, "[hud] Vulkan HUD init failed (continuing without HUD)\n");
    }
  }
  auto reconfigure_output_passes = [&](VkFormat old_fmt, bool resize_render_post) {
    if (!ctx.is_valid()) return;
    if (swapchain.format() != old_fmt) {
      ctx.wait_idle();
      if (post_pass.init(ctx, swapchain.format(), swapchain.output_color_space(),
                         render_output_extent(), pt_pass.outputs(), look, args.look_gain)) {
        bind_taa_and_post();
        sync_post_pass_state();
        post_pass.set_display_extent(swapchain.extent());
      }
      hud_vk.init(ctx, swapchain.format(), swapchain.extent(), swapchain.output_color_space(),
                  swapchain.hdr_paper_white_nits());
    } else {
      if (resize_render_post) {
        post_pass.resize(pt_pass.outputs(), render_output_extent());
        sync_post_pass_state();
      }
      post_pass.set_display_extent(swapchain.extent());
      hud_vk.resize(swapchain.extent().width, swapchain.extent().height);
      hud_vk.set_hdr_config(swapchain.output_color_space(), swapchain.hdr_paper_white_nits());
    }
  };
  vkpt::ui::FrameStats stats;
  BenchStats bench{};
  bench.backend = "vulkan";
  bench.pipeline = vkpt::core::to_string(presets.current().pipeline);
  bench.preset = args.preset_is_ultra ? "ultra" : vkpt::core::to_string(presets.level());
  bench.bench_profile = args.bench_profile.empty() ? (args.preset_is_ultra ? "1440p_ultra" : "default")
                                                   : args.bench_profile;
  bench.device = ctx.caps().device_name;
  bench.rt = ctx.caps().has_hw_rt ? "HW-RayQuery" : "Compute-BVH-Fallback";
  bench.caps = ctx.caps();
  bench.spp = presets.current().spp;
  bench.bounces = presets.current().max_bounces;
  bench.nee_samples = presets.current().nee_samples;
  bench.vol_steps = presets.current().vol_steps;
  bench.taa_history = presets.current().taa_history_frames;
  bench.denoise = args.denoise_enabled;
  bench.frame_gen = args.frame_gen_2x ? "2x" : "off";
  bench.perf_opt = presets.current().perf_opt;
  bench.frustum_cull = presets.current().frustum_cull;
  bench.aa_enabled = presets.current().aa_enabled;
  bench.bloom = presets.current().bloom;
  bench.dof = presets.current().dof;
  bench.chromatic_aberration = presets.current().chromatic_aberration;
  bench.clearcoat = presets.current().clearcoat;
  bench.detail_bump = presets.current().detail_bump;
  bench.hd_textures = presets.current().hd_textures;
  bench.mip_bias = presets.current().mip_bias;
  bench.max_anisotropy = presets.current().max_anisotropy;
  bench.upscaler_requested = args.upscaler_requested;
  bench.upscaler_active = vkpt::core::to_string(presets.current().upscaler);
  bench.upscaler_quality = args.upscaler_quality_name;
  bench.sharpness = presets.current().sharpness;
  bench.color_mode_requested = vkpt::color_mode_name(args.color_mode);
  bench.color_mode_active = swapchain.is_hdr() ? "hdr" : "sdr";
  bench.swapchain_colorspace = vkpt::output_colorspace_name(swapchain.output_color_space());
  bench.hdr_peak_nits = swapchain.hdr_peak_nits();
  bench.hdr_paper_white_nits = swapchain.hdr_paper_white_nits();
  bench.output_w = presets.current().width;
  bench.output_h = presets.current().height;
  bench.window_w = swapchain.extent().width;
  bench.window_h = swapchain.extent().height;
  bench.internal_w = presets.current().internal_extent().width;
  bench.internal_h = presets.current().internal_extent().height;
  bench.render_scale = presets.current().render_scale;
  bench.scene_triangles = static_cast<double>(accel.triangle_count());
  std::array<double, static_cast<size_t>(vkpt::GpuStage::Count)> hud_stage{};
  bool hud_stage_valid = false;
  bool hud_visible = args.hud;

  // Parse --dump-times list ("5,22,46,...") -> 16-frame TAA warmup per target timestamp.
  std::vector<double> dump_targets;
  if (!args.dump_times.empty()) {
    std::stringstream ss(args.dump_times);
    std::string tok;
    while (std::getline(ss, tok, ',')) {
      if (!tok.empty()) dump_targets.push_back(std::strtod(tok.c_str(), nullptr));
    }
  }
  constexpr uint32_t kDumpWarmupFrames = 16u;
  size_t dump_idx = 0;
  uint32_t dump_step = 0;

  // Optional --cam-sweep-out: render 6 extreme User-orbit camera angles (checking bounds visually).
  struct CamSweepPose {
    const char* name;
    double yaw_deg;
    double pitch_deg;
    double scroll;
    double pan_x;
    double pan_y;
  };
  const std::array<CamSweepPose, 6> cam_sweep_poses{{
      {"front_level", 0.0, 0.0, 0.0, 0.0, 0.0},
      {"back_high", 180.0, 65.0, -4.0, 0.0, 0.0},
      {"left_low", -90.0, -55.0, -4.0, 0.0, 0.0},
      {"right_up", 90.0, 72.0, -4.0, 0.0, 0.0},
      {"corner_pan", 45.0, 35.0, -4.0, 500.0, 300.0},
      {"corner_pan_neg", -135.0, -35.0, -4.0, -500.0, -300.0},
  }};
  const bool do_cam_sweep = !args.cam_sweep_out.empty() && use_pipedream;
  size_t sweep_idx = 0;
  uint32_t sweep_step = 0;

  // Start audio strictly after HUD & pipeline init so first frame starts synchronized cleanly.
  if (!args.no_music) {
    if (music.init(resolved_music_path, args.start_time_sec)) {
      music.set_loop(args.loop_playback);
      std::fprintf(stderr, "[music] path=%s backend=%s start=%.2fs\n",
                   resolved_music_path.c_str(), music.backend(), args.start_time_sec);
    } else {
      std::fprintf(stderr, "[music] %s (%s)\n",
                   resolved_music_path.c_str(),
                   std::strcmp(music.backend(), "off") == 0
                       ? "unreadable (silent)"
                       : "no waveOut device (silent)");
    }
    std::fflush(stderr);
  }

  uint64_t rendered_frames = 0;
  uint64_t real_rendered_frames = 0;
  uint32_t last_slot = 0;
  bool last_frame_timings_collected = false;
  auto prev_wall = std::chrono::steady_clock::now();
  double last_wall_dt_sec = 1.0 / 60.0;
  float saved_upscale_scale =
      (presets.current().render_scale < 0.99f)
          ? presets.current().render_scale
          : ((presets.current().width >= 3840u) ? 0.50f : 0.67f);
  while (!window.should_close()) {
    if (!dump_targets.empty()) {
      if (dump_idx >= dump_targets.size()) break;
    } else if (do_cam_sweep) {
      if (sweep_idx >= cam_sweep_poses.size()) break;
    } else if (args.frames > 0 && rendered_frames >= args.frames) {
      break;
    }

    window.poll_events();
    if (window.should_close()) break;

    if (window.consume_resize()) {
      if (!window.is_headless() && (window.width() == 0 || window.height() == 0)) {
        std::this_thread::sleep_for(std::chrono::milliseconds(16));
        continue;
      }
      const VkFormat old_fmt = swapchain.format();
      swapchain.recreate(window.width(), window.height());
      reconfigure_output_passes(old_fmt, false);
      if (swapchain.format() != old_fmt) post_pass.reset_fg_history();
      std::printf("[window] resized -> %ux%u (render locked at %ux%u, GPU stretched)\n",
                  swapchain.extent().width, swapchain.extent().height,
                  presets.current().width, presets.current().height);
    }
    if (!window.is_headless() && (window.width() == 0 || window.height() == 0)) {
      std::this_thread::sleep_for(std::chrono::milliseconds(16));
      continue;
    }

    if (window.input().was_pressed(vkpt::Key::F2)) {
      static constexpr uint32_t kResSteps[4][2] = {
          {1280u, 720u}, {1920u, 1080u}, {2560u, 1440u}, {3840u, 2160u},
      };
      const auto cp = presets.current();
      const uint64_t cur_px = static_cast<uint64_t>(cp.width) * cp.height;
      uint32_t nw = kResSteps[0][0], nh = kResSteps[0][1];
      for (const auto& r : kResSteps) {
        if (static_cast<uint64_t>(r[0]) * r[1] > cur_px) {
          nw = r[0];
          nh = r[1];
          break;
        }
      }
      presets.set_output_extent(nw, nh);
      if (presets.current().upscaler != vkpt::core::UpscalerMode::Off) {
        saved_upscale_scale = (nw >= 3840u) ? 0.50f : 0.67f;
        auto cp_res = presets.current();
        cp_res.render_scale = saved_upscale_scale;
        presets.apply_custom_preset(cp_res);
      }
      const auto np = presets.current();
      const auto nie = np.internal_extent();
      std::printf("[res] switched live via [F2] -> %ux%u (internal=%ux%u, window=%ux%u)\n",
                  np.width, np.height, nie.width, nie.height,
                  swapchain.extent().width, swapchain.extent().height);
    }

    bool force_taa_reset = (real_rendered_frames == 0);
    if (use_pipedream) {
      const auto& win_in = window.input();
      if (win_in.was_pressed(vkpt::Key::Escape)) {
        window.request_close();
        break;
      }
      if (win_in.was_pressed(vkpt::Key::L)) {
        pd_timeline.toggle_loop();
        music.set_loop(pd_timeline.loop_enabled());
      }
      if (win_in.was_pressed(vkpt::Key::H)) {
        hud_visible = !hud_visible;
      }
      if (win_in.was_pressed(vkpt::Key::G)) {
        auto cp = presets.current();
        if (cp.upscaler == vkpt::core::UpscalerMode::Off) {
          cp.upscaler = vkpt::core::UpscalerMode::Fsr;
          cp.render_scale = saved_upscale_scale;
          if (cp.sharpness <= 1e-4f) cp.sharpness = 0.75f;
        } else if (cp.upscaler == vkpt::core::UpscalerMode::Fsr) {
          if (cp.render_scale < 0.99f) saved_upscale_scale = cp.render_scale;
          cp.upscaler = vkpt::core::UpscalerMode::Taau;
          cp.render_scale = saved_upscale_scale;
          cp.sharpness = 0.65f;
        } else {
          if (cp.render_scale < 0.99f) saved_upscale_scale = cp.render_scale;
          cp.upscaler = vkpt::core::UpscalerMode::Off;
          cp.render_scale = 1.0f;
          cp.sharpness = 0.0f;
        }
        presets.apply_custom_preset(cp);
        sync_post_pass_state();
        post_pass.reset_fg_history();
        const auto uie = presets.current().internal_extent();
        std::printf("[upscaler] switched live -> %s (scale=%.2f internal=%ux%u sharpness=%.2f)\n",
                    vkpt::core::to_string(cp.upscaler),
                    static_cast<double>(presets.current().render_scale), uie.width, uie.height,
                    static_cast<double>(cp.sharpness));
      }
      if (win_in.was_pressed(vkpt::Key::I)) {
        args.frame_gen_2x = !args.frame_gen_2x;
        post_pass.set_frame_gen(args.frame_gen_2x);
        std::printf("[frame-gen] switched live -> %s\n", args.frame_gen_2x ? "2x" : "off");
      }
      if (win_in.was_pressed(vkpt::Key::O)) {
        const VkFormat old_fmt = swapchain.format();
        const auto next_cm = (swapchain.color_mode() == vkpt::ColorMode::Hdr)
                                 ? vkpt::ColorMode::Sdr
                                 : vkpt::ColorMode::Hdr;
        swapchain.set_color_mode(next_cm, swapchain.hdr_peak_nits(),
                                 swapchain.hdr_paper_white_nits());
        reconfigure_output_passes(old_fmt, false);
        post_pass.reset_fg_history();
        std::printf("[color] switched live -> %s (%s)\n", vkpt::color_mode_name(next_cm),
                    vkpt::output_colorspace_name(swapchain.output_color_space()));
      }
      pd_qswitch.handle_input(win_in);
      const uint32_t qdirty = pd_qswitch.consume_dirty();
      if (vkpt::core::dirty_has(qdirty, vkpt::core::kDirtySampler)) {
        ctx.wait_idle();
        accel.update_sampler(presets.current().mip_bias, presets.current().max_anisotropy);
        primary_pass.update_descriptors(accel, frame_ubo);
        pt_pass.update_descriptors(accel, primary_pass, frame_ubo);
      }
      if (vkpt::core::dirty_has(qdirty, vkpt::core::kDirtyPostProcess) ||
          vkpt::core::dirty_has(qdirty, vkpt::core::kDirtyDenoise) ||
          vkpt::core::dirty_has(qdirty, vkpt::core::kDirtyUbo)) {
        sync_post_pass_state();
      }
    }

    const auto cur_preset = presets.current();
    const auto cur_ie = cur_preset.internal_extent();
    const bool internal_changed =
        (cur_ie.width != primary_pass.width() || cur_ie.height != primary_pass.height());
    const bool post_out_changed =
        post_pass.ready() &&
        (cur_preset.width != post_pass.output_width() ||
         cur_preset.height != post_pass.output_height());
    if (internal_changed || post_out_changed) {
      if (internal_changed) {
        camera.set_render_extent(cur_ie.width, cur_ie.height);
        pd_cam.set_render_extent(cur_ie.width, cur_ie.height);
        primary_pass.resize(cur_ie.width, cur_ie.height);
        pt_pass.resize(cur_ie.width, cur_ie.height, accel, primary_pass, frame_ubo);
        taa_pass.destroy();
        taa_pass.init(ctx, cur_ie.width, cur_ie.height);
      }
      post_pass.resize(pt_pass.outputs(), render_output_extent());
      post_pass.set_display_extent(swapchain.extent());
      sync_post_pass_state();
      bind_taa_and_post();
      taa_dst = 0;
      force_taa_reset = true;
      post_pass.reset_fg_history();
    }

    const bool fg_active = args.frame_gen_2x && post_pass.fg_ready() && dump_targets.empty() && !do_cam_sweep;
    const bool fg_present_pending_now = fg_active && post_pass.fg_has_pending_real();
    const bool dump_capture_now =
        (!dump_targets.empty() && dump_step + 1u == kDumpWarmupFrames) ||
        (do_cam_sweep && sweep_step + 1u == kDumpWarmupFrames);
    const bool out_dir_capture_now = (!args.out_dir.empty() && args.headless);
    const bool sync_wait = args.benchmark || dump_capture_now || out_dir_capture_now ||
                           (args.frames > 0 && args.frames <= 32);

    // Ensure previous GPU frame has completed before mutating shared frame_ubo / TLAS / G-Buffer,
    // and collect accurate wall-to-wall display FPS + GPU stage timings for HUD.
    {
      vkpt::FrameTimings prev_timings{};
      if (swapchain.wait_previous_frame(&prev_timings)) {
        const auto now_wall = std::chrono::steady_clock::now();
        const double wall_ms =
            std::chrono::duration<double, std::milli>(now_wall - prev_wall).count();
        prev_wall = now_wall;
        last_wall_dt_sec = std::clamp(wall_ms * 1e-3, 0.001, 0.1);
        if (!last_frame_timings_collected) {
          hud_stage = prev_timings.stage_ms;
          hud_stage_valid = prev_timings.gpu_timestamps_valid;
          stats.add(wall_ms);
          bench.stats.add(wall_ms);
          for (size_t st = 0; st < static_cast<size_t>(vkpt::GpuStage::Count); ++st) {
            bench.stage_sum_ms[st] += prev_timings.stage_ms[st];
          }
          bench.frames += 1;
          const bool should_log_frame = args.benchmark || args.headless || (args.frames > 0);
          if (should_log_frame && dump_targets.empty() && !do_cam_sweep) {
            const auto& cp_log = presets.current();
            std::printf(
                "[frame %llu] device=\"%s\" pipeline=%s wall=%.3f ms cpu=%.3f ms "
                "gpu_total=%.3f ms (valid=%s) [Primary=%.3f PathTrace=%.3f Denoise=%.3f "
                "Post=%.3f Hud=%.3f]\n",
                static_cast<unsigned long long>(prev_timings.frame_index),
                ctx.caps().device_name.c_str(),
                vkpt::core::to_string(cp_log.pipeline),
                wall_ms,
                prev_timings.cpu_frame_ms,
                prev_timings.gpu_total_ms,
                prev_timings.gpu_timestamps_valid ? "yes" : "no-fallback",
                prev_timings.stage_ms[static_cast<size_t>(vkpt::GpuStage::Primary)],
                prev_timings.stage_ms[static_cast<size_t>(vkpt::GpuStage::PathTrace)],
                prev_timings.stage_ms[static_cast<size_t>(vkpt::GpuStage::Denoise)],
                prev_timings.stage_ms[static_cast<size_t>(vkpt::GpuStage::Post)],
                prev_timings.stage_ms[static_cast<size_t>(vkpt::GpuStage::Hud)]);
          }
        }
      } else {
        prev_wall = std::chrono::steady_clock::now();
      }
    }

    const double dt = (!dump_targets.empty() || args.headless)
                          ? (1.0 / 30.0)
                          : ((real_rendered_frames == 0) ? 0.0 : last_wall_dt_sec);
    if (!fg_present_pending_now) {
      if (use_pipedream) {
        const auto& win_in = window.input();
        if (!dump_targets.empty()) {
          if (dump_step == 0u) {
            const double t_target = dump_targets[dump_idx];
            const double t_start =
                std::max(0.0, t_target - static_cast<double>(kDumpWarmupFrames - 1u) / 30.0);
            pd_timeline.set_time(t_start);
            pd_cam.snap_to_frame(pd_asset.camera_track(), pd_timeline.frame_f());
            force_taa_reset = true;
          } else {
            pd_timeline.advance(1.0 / 30.0);
            pd_cam.update(pd_asset.camera_track(), pd_timeline.frame_f(), 1.0f / 30.0f);
          }
        } else if (do_cam_sweep) {
          if (sweep_step == 0u) {
            const auto& sp = cam_sweep_poses[sweep_idx];
            pd_timeline.set_time(2.0);
            pd_cam.init(vkpt::scene::CameraController::Mode::User, pd_asset.camera_track(),
                        pd_timeline.frame_f(), presets.current().internal_extent().width,
                        presets.current().internal_extent().height);
            vkpt::scene::Vec3 rlo{}, rhi{};
            pd_asset.compute_room_bounds(rlo, rhi);
            pd_cam.set_room_bounds(rlo, rhi);
            pd_cam.on_mouse_drag(static_cast<float>(-sp.yaw_deg * (vkpt::scene::kPi / 180.0) / 0.0045),
                                 static_cast<float>(sp.pitch_deg * (vkpt::scene::kPi / 180.0) / 0.0045));
            if (std::abs(sp.scroll) > 0.0) pd_cam.on_scroll(static_cast<float>(sp.scroll));
            if (std::abs(sp.pan_x) > 0.0 || std::abs(sp.pan_y) > 0.0) {
              pd_cam.on_pan(static_cast<float>(sp.pan_x), static_cast<float>(sp.pan_y));
            }
            pd_cam.snap_to_frame(pd_asset.camera_track(), pd_timeline.frame_f());
            force_taa_reset = true;
          } else {
            pd_cam.update(pd_asset.camera_track(), pd_timeline.frame_f(), 0.05f);
          }
        } else {
          pd_cam.process_input(win_in);
          if (real_rendered_frames > 0) {
            const double prev_t = pd_timeline.time_sec();
            if (!args.no_music && music.ready()) {
              pd_timeline.set_time(static_cast<double>(music.position_sec()));
            } else {
              pd_timeline.advance(dt);
            }
            if (std::abs(pd_timeline.time_sec() - prev_t) > 0.35) {
              force_taa_reset = true;
            }
          }
          pd_cam.update(pd_asset.camera_track(), pd_timeline.frame_f(), static_cast<float>(dt));
        }
      } else {
        rt_scene.update(dt);
      }
    }

    vkpt::render::FrameUniforms ubo{};
    if (!fg_present_pending_now) {
    if (!fg_present_pending_now && use_pipedream) {
      if (dump_targets.empty() && !do_cam_sweep && !args.no_music) {
        music.set_sync_target(static_cast<float>(pd_timeline.time_sec()));
      }
      const auto view_m = pd_cam.view();
      const auto proj_m = pd_cam.proj();
      const auto vp_m = pd_cam.view_proj();
      const auto vp_inv_m = pd_cam.view_proj_inv();
      const auto prev_vp_m = pd_cam.prev_view_proj();
      std::memcpy(ubo.view, &view_m.m[0][0], 16 * sizeof(float));
      std::memcpy(ubo.proj, &proj_m.m[0][0], 16 * sizeof(float));
      std::memcpy(ubo.view_proj, &vp_m.m[0][0], 16 * sizeof(float));
      std::memcpy(ubo.view_proj_inv, &vp_inv_m.m[0][0], 16 * sizeof(float));
      std::memcpy(ubo.prev_view_proj, &prev_vp_m.m[0][0], 16 * sizeof(float));

      const auto cpos = pd_cam.position();
      const auto cfwd = pd_cam.forward();
      const auto cright = pd_cam.right();
      const auto cup = pd_cam.up();
      const float half_h = std::tan(0.5f * vkpt::scene::deg2rad(pd_cam.fov_y_deg()));
      const float aspect =
          static_cast<float>(cur_ie.width) / static_cast<float>(std::max(1u, cur_ie.height));
      const float half_w = half_h * aspect;

      ubo.camera_pos_near[0] = cpos.x;
      ubo.camera_pos_near[1] = cpos.y;
      ubo.camera_pos_near[2] = cpos.z;
      ubo.camera_pos_near[3] = pd_cam.near_plane();

      ubo.camera_fwd_far[0] = cfwd.x;
      ubo.camera_fwd_far[1] = cfwd.y;
      ubo.camera_fwd_far[2] = cfwd.z;
      ubo.camera_fwd_far[3] = pd_cam.far_plane();

      ubo.camera_right_tanx[0] = cright.x;
      ubo.camera_right_tanx[1] = cright.y;
      ubo.camera_right_tanx[2] = cright.z;
      ubo.camera_right_tanx[3] = half_w;

      ubo.camera_up_tany[0] = cup.x;
      ubo.camera_up_tany[1] = cup.y;
      ubo.camera_up_tany[2] = cup.z;
      ubo.camera_up_tany[3] = half_h;

      const auto jpx = vkpt::scene::halton_jitter(real_rendered_frames);
      const auto jndc = vkpt::scene::jitter_to_ndc(jpx, cur_ie.width, cur_ie.height);
      const float eff_focus = (cur_preset.dof_focus_override > 0.0f)
                                  ? cur_preset.dof_focus_override
                                  : pd_cam.focus_distance_m();
      const float eff_lens_r =
          (cur_preset.dof_fstop_override > 0.0f)
              ? (0.5f * (pd_cam.focal_length_mm() * 0.001f) / cur_preset.dof_fstop_override)
              : pd_cam.lens_radius_m();
      ubo.jitter_lens[0] = jpx.x;
      ubo.jitter_lens[1] = jpx.y;
      ubo.jitter_lens[2] = eff_lens_r;
      ubo.jitter_lens[3] = eff_focus;

      ubo.jitter_ndc_scale[0] = jndc.x;
      ubo.jitter_ndc_scale[1] = jndc.y;
      ubo.jitter_ndc_scale[2] = cur_preset.render_scale;
      ubo.jitter_ndc_scale[3] = cur_preset.mip_bias;
    } else {
      camera.update(nullptr, static_cast<float>(dt));

      const auto view_m = camera.view();
      const auto proj_m = camera.proj();
      const auto vp_m = camera.view_proj();
      const auto vp_inv_m = camera.view_proj_inv();
      const auto prev_vp_m = camera.prev_view_proj();
      std::memcpy(ubo.view, &view_m.m[0][0], 16 * sizeof(float));
      std::memcpy(ubo.proj, &proj_m.m[0][0], 16 * sizeof(float));
      std::memcpy(ubo.view_proj, &vp_m.m[0][0], 16 * sizeof(float));
      std::memcpy(ubo.view_proj_inv, &vp_inv_m.m[0][0], 16 * sizeof(float));
      std::memcpy(ubo.prev_view_proj, &prev_vp_m.m[0][0], 16 * sizeof(float));

      const auto cpos = camera.position();
      const auto cfwd = camera.forward();
      const auto cright = camera.right();
      const auto cup = camera.up();
      const float half_h = std::tan(0.5f * vkpt::scene::deg2rad(camera.fov_y_deg()));
      const float aspect =
          static_cast<float>(cur_ie.width) / static_cast<float>(std::max(1u, cur_ie.height));
      const float half_w = half_h * aspect;

      ubo.camera_pos_near[0] = cpos.x;
      ubo.camera_pos_near[1] = cpos.y;
      ubo.camera_pos_near[2] = cpos.z;
      ubo.camera_pos_near[3] = camera.config().near_plane;

      ubo.camera_fwd_far[0] = cfwd.x;
      ubo.camera_fwd_far[1] = cfwd.y;
      ubo.camera_fwd_far[2] = cfwd.z;
      ubo.camera_fwd_far[3] = camera.config().far_plane;

      ubo.camera_right_tanx[0] = cright.x;
      ubo.camera_right_tanx[1] = cright.y;
      ubo.camera_right_tanx[2] = cright.z;
      ubo.camera_right_tanx[3] = half_w;

      ubo.camera_up_tany[0] = cup.x;
      ubo.camera_up_tany[1] = cup.y;
      ubo.camera_up_tany[2] = cup.z;
      ubo.camera_up_tany[3] = half_h;

      const auto jpx = camera.jitter_px();
      const auto jndc = camera.jitter_ndc();
      ubo.jitter_lens[0] = jpx.x;
      ubo.jitter_lens[1] = jpx.y;
      ubo.jitter_lens[2] = camera.lens_radius_m();
      ubo.jitter_lens[3] = camera.focus_distance_m();

      ubo.jitter_ndc_scale[0] = jndc.x;
      ubo.jitter_ndc_scale[1] = jndc.y;
      ubo.jitter_ndc_scale[2] = cur_preset.render_scale;
      ubo.jitter_ndc_scale[3] = cur_preset.mip_bias;
    }

    const vkpt::shared::SkyParams sky{};
    ubo.sun_dir_cos[0] = sky.sun_dir.x;
    ubo.sun_dir_cos[1] = sky.sun_dir.y;
    ubo.sun_dir_cos[2] = sky.sun_dir.z;
    ubo.sun_dir_cos[3] = sky.sun_cos_angle;

    ubo.sun_rad_sky_int[0] = sky.sun_radiance.x;
    ubo.sun_rad_sky_int[1] = sky.sun_radiance.y;
    ubo.sun_rad_sky_int[2] = sky.sun_radiance.z;
    ubo.sun_rad_sky_int[3] = sky.sky_intensity;

    ubo.zenith_color_pow[0] = sky.zenith_color.x;
    ubo.zenith_color_pow[1] = sky.zenith_color.y;
    ubo.zenith_color_pow[2] = sky.zenith_color.z;
    ubo.zenith_color_pow[3] = accel.total_emissive_power();

    const bool use_preetham = !(use_pipedream && !pd_asset.world().use_preetham_sky);
    ubo.horizon_color_pad[0] = sky.horizon_color.x;
    ubo.horizon_color_pad[1] = sky.horizon_color.y;
    ubo.horizon_color_pad[2] = sky.horizon_color.z;
    ubo.horizon_color_pad[3] = use_pipedream ? args.probe_weight : 0.0f;

    if (use_preetham) {
      ubo.ground_color_pad[0] = sky.ground_color.x;
      ubo.ground_color_pad[1] = sky.ground_color.y;
      ubo.ground_color_pad[2] = sky.ground_color.z;
      ubo.ground_color_pad[3] = 0.0f;
      ubo.volume_color_aniso[0] = 0.72f;
      ubo.volume_color_aniso[1] = 0.82f;
      ubo.volume_color_aniso[2] = 1.0f;
      ubo.volume_color_aniso[3] = 0.2f;
    } else {
      const auto& w = pd_asset.world();
      ubo.ground_color_pad[0] = w.bg_color.x * w.bg_strength;
      ubo.ground_color_pad[1] = w.bg_color.y * w.bg_strength;
      ubo.ground_color_pad[2] = w.bg_color.z * w.bg_strength;
      ubo.ground_color_pad[3] = w.volume_density * args.vol_scale;
      ubo.volume_color_aniso[0] = w.volume_color.x;
      ubo.volume_color_aniso[1] = w.volume_color.y;
      ubo.volume_color_aniso[2] = w.volume_color.z;
      ubo.volume_color_aniso[3] = std::clamp(w.volume_anisotropy, -0.85f, 0.85f);
    }

    ubo.render_params[0] = cur_ie.width;
    ubo.render_params[1] = cur_ie.height;
    ubo.render_params[2] = static_cast<uint32_t>(real_rendered_frames);
    ubo.render_params[3] = cur_preset.spp;

    const bool use_forward_dof =
        cur_preset.dof && (cur_preset.pipeline == vkpt::core::PipelineKind::Forward);
    const uint32_t trace_flags =
        (use_forward_dof ? 1u : 0u) |
        ((cur_preset.taa_mode != vkpt::core::TaaMode::Off) ? 2u : 0u) |
        (use_preetham ? 4u : 0u);
    ubo.trace_params[0] = cur_preset.max_bounces;
    ubo.trace_params[1] =
        (cur_preset.pipeline == vkpt::core::PipelineKind::Deferred) ? 0u : 1u;
    ubo.trace_params[2] = trace_flags;
    ubo.trace_params[3] = accel.emissive_count();

    ubo.bvh_params[0] = accel.bvh_node_count();
    ubo.bvh_params[1] = accel.dynamic_first_tri();
    ubo.bvh_params[2] = accel.dynamic_tri_count();
    ubo.bvh_params[3] = accel.dynamic_instance_id();

    ubo.quality_params[0] = std::clamp(cur_preset.nee_samples, 1u, 8u);
    ubo.quality_params[1] = std::clamp(cur_preset.vol_steps, 1u, 8u);
    ubo.quality_params[2] =
        (cur_preset.clearcoat ? 1u : 0u) |
        (cur_preset.detail_bump ? 2u : 0u) |
        ((cur_preset.hd_textures && accel.has_hd_normals()) ? 4u : 0u) |
        (cur_preset.perf_opt ? 8u : 0u);
    ubo.quality_params[3] = 0u;
    ubo.effect_params[0] = cur_preset.dof_fstop_override;
    ubo.effect_params[1] = ubo.jitter_lens[3];
    ubo.effect_params[2] = cur_preset.detail_strength;
    ubo.effect_params[3] = cur_preset.clearcoat_scale;
    if (post_pass.ready() && cur_preset.dof &&
        cur_preset.pipeline == vkpt::core::PipelineKind::Deferred) {
      post_pass.set_deferred_dof(true,
                                 cur_preset.dof_fstop_override > 0.0f ? cur_preset.dof_fstop_override : 4.0f,
                                 ubo.jitter_lens[3]);
    }

    if (ctx.is_valid() && frame_ubo.mapped && !fg_present_pending_now) {
      std::memcpy(frame_ubo.mapped, &ubo, sizeof(ubo));
    }
    }  // end if (!fg_present_pending_now)

    vkpt::FrameContext frame{};
    bool need_resize = false;
    if (!swapchain.begin_frame(frame, &need_resize)) {
      if (need_resize) {
        if (!window.is_headless() && (window.width() == 0 || window.height() == 0)) {
          std::this_thread::sleep_for(std::chrono::milliseconds(16));
          continue;
        }
        const VkFormat old_fmt = swapchain.format();
        swapchain.recreate(window.width(), window.height());
        reconfigure_output_passes(old_fmt, false);
        if (swapchain.format() != old_fmt) post_pass.reset_fg_history();
        continue;
      }
      std::fprintf(stderr, "[main] begin_frame failed\n");
      break;
    }

    const bool taa_cut = use_pipedream && pd_cam.cut_occurred();
    const bool taa_reset_now = force_taa_reset || taa_cut;
    VkImageLayout final_layout =
        frame.is_fallback ? VK_IMAGE_LAYOUT_UNDEFINED
                          : (frame.is_headless ? VK_IMAGE_LAYOUT_GENERAL : VK_IMAGE_LAYOUT_PRESENT_SRC_KHR);

    if (fg_present_pending_now) {
      swapchain.begin_stage(frame, vkpt::GpuStage::Primary);
      swapchain.end_stage(frame, vkpt::GpuStage::Primary);
      swapchain.begin_stage(frame, vkpt::GpuStage::PathTrace);
      swapchain.end_stage(frame, vkpt::GpuStage::PathTrace);
      swapchain.begin_stage(frame, vkpt::GpuStage::Denoise);
      swapchain.end_stage(frame, vkpt::GpuStage::Denoise);

      swapchain.begin_stage(frame, vkpt::GpuStage::Post);
      if (!frame.is_fallback && frame.cmd != VK_NULL_HANDLE && frame.target_image != VK_NULL_HANDLE) {
        vkpt::cmd_transition_image(frame.cmd, frame.target_image, VK_IMAGE_ASPECT_COLOR_BIT,
                                   frame.target_layout, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, 0, 1);
        post_pass.record_fg_present_real(frame.cmd, frame.target_view, swapchain.extent(),
                                         pt_pass.outputs().linear_depth.handle);
        vkpt::cmd_transition_image(frame.cmd, frame.target_image, VK_IMAGE_ASPECT_COLOR_BIT,
                                   VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, final_layout, 0, 1);
      }
      swapchain.end_stage(frame, vkpt::GpuStage::Post);
      bench.real_frames += 1;
    } else {
      swapchain.begin_stage(frame, vkpt::GpuStage::Primary);
      if (use_pipedream) {
        accel.update_from_pd_asset(frame.cmd, pd_asset, pd_timeline.frame_f(),
                                   pd_cam.to_shared_camera());
      } else {
        accel.update_dynamic_instances(frame.cmd, rt_scene);
      }
      if (cur_preset.frustum_cull) {
        const float near_p = std::max(1e-3f, ubo.camera_pos_near[3]);
        const float far_p = std::max(near_p * 4.0f, ubo.camera_fwd_far[3]);
        const float test_d = std::clamp(1.0f, near_p * 2.0f, 0.5f * (near_p + far_p));
        const float cam_test_pt[3] = {
            ubo.camera_pos_near[0] + ubo.camera_fwd_far[0] * test_d,
            ubo.camera_pos_near[1] + ubo.camera_fwd_far[1] * test_d,
            ubo.camera_pos_near[2] + ubo.camera_fwd_far[2] * test_d,
        };
        primary_pass.record(frame.cmd, cur_preset.pipeline, accel, ubo.view_proj, cam_test_pt,
                            ubo.camera_pos_near, ubo.camera_up_tany[3]);
      } else {
        primary_pass.record(frame.cmd, cur_preset.pipeline, accel, nullptr, nullptr);
      }
      swapchain.end_stage(frame, vkpt::GpuStage::Primary);

      swapchain.begin_stage(frame, vkpt::GpuStage::PathTrace);
      pt_pass.record(frame.cmd, cur_ie.width, cur_ie.height);
      swapchain.end_stage(frame, vkpt::GpuStage::PathTrace);

      swapchain.begin_stage(frame, vkpt::GpuStage::Denoise);
      const bool taa_on = args.denoise_enabled &&
                          cur_preset.taa_mode != vkpt::core::TaaMode::Off &&
                          taa_pass.ready() && !frame.is_fallback && frame.cmd != VK_NULL_HANDLE;
      const uint32_t taa_written = taa_dst;
      uint32_t post_set = 2u;
      if (taa_on) {
        vkpt::cmd_memory_barrier(frame.cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                 VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT,
                                 VK_ACCESS_SHADER_READ_BIT);
        taa_pass.record(frame.cmd, 1u - taa_dst, taa_dst, cur_ie.width, cur_ie.height,
                        static_cast<float>(cur_preset.taa_history_frames), taa_reset_now);
        if (cur_preset.atrous_iterations > 0u && taa_pass.atrous_ready()) {
          taa_pass.record_atrous(frame.cmd, taa_dst, cur_ie.width, cur_ie.height,
                                 cur_preset.atrous_iterations);
          post_set = 3u + taa_written;
        } else {
          post_set = taa_written;
        }
        taa_dst ^= 1u;
      }
      swapchain.end_stage(frame, vkpt::GpuStage::Denoise);

      swapchain.begin_stage(frame, vkpt::GpuStage::Post);
      if (!frame.is_fallback && frame.cmd != VK_NULL_HANDLE && frame.target_image != VK_NULL_HANDLE) {
        vkpt::cmd_memory_barrier(
            frame.cmd,
            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
            VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
            VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,
            VK_ACCESS_SHADER_READ_BIT);
        vkpt::cmd_transition_image(frame.cmd, frame.target_image, VK_IMAGE_ASPECT_COLOR_BIT,
                                   frame.target_layout, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, 0, 1);
        if (fg_active) {
          const bool is_interp = post_pass.record_real_for_fg(
              frame.cmd, frame.target_view, swapchain.extent(), pt_pass.outputs().linear_depth.handle,
              post_set, ubo.jitter_lens[0], ubo.jitter_lens[1], taa_reset_now);
          if (is_interp) bench.interpolated_frames += 1;
          else bench.real_frames += 1;
        } else {
          post_pass.record(frame.cmd, frame.target_view, swapchain.extent(), post_set,
                           ubo.jitter_lens[0], ubo.jitter_lens[1], taa_reset_now, !taa_on);
          bench.real_frames += 1;
        }
        vkpt::cmd_transition_image(frame.cmd, frame.target_image, VK_IMAGE_ASPECT_COLOR_BIT,
                                   VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, final_layout, 0, 1);
      } else {
        bench.real_frames += 1;
      }
      swapchain.end_stage(frame, vkpt::GpuStage::Post);
      ++real_rendered_frames;
    }

    swapchain.begin_stage(frame, vkpt::GpuStage::Hud);
    if (hud_visible && hud_vk.ready() && !frame.is_fallback && frame.target_image != VK_NULL_HANDLE) {
      vkpt::ui::fill_hud_runtime(hud_rt, presets, ctx.caps().device_name, "vulkan",
                                 vkpt::core::to_string(cur_preset.pipeline), stats,
                                 args.denoise_enabled && cur_preset.atrous_iterations > 0u, true);
      hud_rt.is_cpu_backend = false;
      hud_rt.timeline_s = use_pipedream ? pd_timeline.time_sec() : 0.0;
      hud_rt.timeline_total_s = use_pipedream ? pd_asset.duration_sec() : 200.0;
      hud_rt.loop_playback = use_pipedream ? pd_timeline.loop_enabled() : args.loop_playback;
      hud_rt.camera_mode = use_pipedream ? (pd_cam.mode() == vkpt::scene::CameraController::Mode::User) : true;
      hud_rt.upscaler = vkpt::core::to_string(cur_preset.upscaler);
      hud_rt.present_mode = swapchain.present_mode_label();
      hud_rt.frame_gen_2x = fg_active;
      hud_rt.win_width = swapchain.extent().width;
      hud_rt.win_height = swapchain.extent().height;
      hud_rt.color_space = vkpt::output_colorspace_name(swapchain.output_color_space());
      hud_rt.hdr_peak_nits = swapchain.hdr_peak_nits();
      hud_rt.is_hdr = swapchain.is_hdr();
      hud_rt.history_ms = stats.window();
      hud_rt.p99_frame_ms = stats.percentile_ms(0.99);
      hud_rt.warn.clear();
      hud_rt.stage_primary_ms = hud_stage[static_cast<size_t>(vkpt::GpuStage::Primary)];
      hud_rt.stage_pathtrace_ms = hud_stage[static_cast<size_t>(vkpt::GpuStage::PathTrace)];
      hud_rt.stage_denoise_ms = hud_stage[static_cast<size_t>(vkpt::GpuStage::Denoise)];
      hud_rt.stage_post_ms = hud_stage[static_cast<size_t>(vkpt::GpuStage::Post)];
      hud_rt.stage_valid = hud_stage_valid;
      const uint32_t hud_scale = window.dpi() >= 144 ? 3u
          : (swapchain.extent().width >= 960 && swapchain.extent().height >= 540) ? 2u : 1u;
      hud_vk.set_scale(hud_scale);
      const auto hud_list = hud_pass_ui.build_vertices(
          hud_rt, swapchain.extent().width, swapchain.extent().height, hud_scale);
      if (hud_vk.upload(hud_list)) {
        vkpt::cmd_transition_image(frame.cmd, frame.target_image, VK_IMAGE_ASPECT_COLOR_BIT,
                                   final_layout, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, 0, 1);
        VkRenderingAttachmentInfo hud_att{};
        hud_att.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
        hud_att.imageView = frame.target_view;
        hud_att.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        hud_att.loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
        hud_att.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        VkRenderingInfo hud_ri{};
        hud_ri.sType = VK_STRUCTURE_TYPE_RENDERING_INFO;
        hud_ri.renderArea = {{0, 0}, swapchain.extent()};
        hud_ri.layerCount = 1;
        hud_ri.colorAttachmentCount = 1;
        hud_ri.pColorAttachments = &hud_att;
        vkCmdBeginRendering(frame.cmd, &hud_ri);
        hud_vk.record(frame.cmd, frame.frame_slot);
        vkCmdEndRendering(frame.cmd);
        vkpt::cmd_transition_image(frame.cmd, frame.target_image, VK_IMAGE_ASPECT_COLOR_BIT,
                                   VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, final_layout, 0, 1);
      }
    }
    swapchain.end_stage(frame, vkpt::GpuStage::Hud);

    if (!swapchain.end_and_submit_frame(frame, final_layout, sync_wait)) {
      std::fprintf(stderr, "[main] end_and_submit_frame failed\n");
      break;
    }

    last_frame_timings_collected = false;
    vkpt::FrameTimings timings{};
    if (sync_wait && swapchain.collect_frame_timings(frame.frame_slot, timings, true)) {
      last_frame_timings_collected = true;
      hud_stage = timings.stage_ms;
      hud_stage_valid = timings.gpu_timestamps_valid;
      stats.add(timings.cpu_frame_ms);
      bench.stats.add(timings.cpu_frame_ms);
      for (size_t st = 0; st < static_cast<size_t>(vkpt::GpuStage::Count); ++st) {
        bench.stage_sum_ms[st] += timings.stage_ms[st];
      }
      bench.frames += 1;
      if (dump_targets.empty() && !do_cam_sweep) {
        std::printf(
            "[frame %llu] device=\"%s\" pipeline=%s cpu=%.3f ms gpu_total=%.3f ms (valid=%s) "
            "[Primary=%.3f PathTrace=%.3f Denoise=%.3f Post=%.3f Hud=%.3f]\n",
            static_cast<unsigned long long>(timings.frame_index),
            ctx.caps().device_name.c_str(),
            vkpt::core::to_string(cur_preset.pipeline),
            timings.cpu_frame_ms,
            timings.gpu_total_ms,
            timings.gpu_timestamps_valid ? "yes" : "no-fallback",
            timings.stage_ms[static_cast<size_t>(vkpt::GpuStage::Primary)],
            timings.stage_ms[static_cast<size_t>(vkpt::GpuStage::PathTrace)],
            timings.stage_ms[static_cast<size_t>(vkpt::GpuStage::Denoise)],
            timings.stage_ms[static_cast<size_t>(vkpt::GpuStage::Post)],
            timings.stage_ms[static_cast<size_t>(vkpt::GpuStage::Hud)]);
      }
    }

    if (!dump_targets.empty()) {
      if (dump_step + 1u == kDumpWarmupFrames) {
        const double t_target = dump_targets[dump_idx];
        std::string p = args.dump_ppm;
        if (p.empty()) p = std::string("dump_t") + std::to_string(dump_idx) + ".ppm";
        else {
          const size_t dot = p.find_last_of('.');
          const size_t sl = p.find_last_of("/\\");
          const std::string suf = "_t" + std::to_string(dump_idx);
          if (dot != std::string::npos && (sl == std::string::npos || dot > sl)) p.insert(dot, suf);
          else p += suf;
        }
        std::error_code ec;
        const auto parent = std::filesystem::path(p).parent_path();
        if (!parent.empty()) std::filesystem::create_directories(parent, ec);
        if (swapchain.write_offscreen_ppm(frame.frame_slot, p)) {
          std::printf("[dump-times] idx=%zu t=%.3f actual=%.3f scene_frame=%u -> %s\n",
                      dump_idx, t_target, pd_timeline.time_sec(), pd_timeline.scene_frame(),
                      p.c_str());
        } else {
          std::fprintf(stderr, "[dump-times] failed idx=%zu t=%.3f -> %s\n",
                       dump_idx, t_target, p.c_str());
        }
        ++dump_idx;
        dump_step = 0;
      } else {
        ++dump_step;
      }
    } else if (do_cam_sweep) {
      if (sweep_step + 1u == kDumpWarmupFrames) {
        const auto& sp = cam_sweep_poses[sweep_idx];
        std::filesystem::create_directories(args.cam_sweep_out);
        const std::string out_p = (std::filesystem::path(args.cam_sweep_out) /
                                   (std::to_string(sweep_idx) + "_" + sp.name + ".ppm")).string();
        const vkpt::scene::Vec3 pos = pd_cam.cam_pos();
        const vkpt::scene::Vec3 ctr = pd_cam.orbit_center();
        if (swapchain.write_offscreen_ppm(frame.frame_slot, out_p)) {
          std::printf("[cam-sweep] %zu %s pos=(%.2f %.2f %.2f) ctr=(%.2f %.2f %.2f) -> %s\n",
                      sweep_idx, sp.name, pos.x, pos.y, pos.z, ctr.x, ctr.y, ctr.z, out_p.c_str());
        }
        ++sweep_idx;
        sweep_step = 0;
      } else {
        ++sweep_step;
      }
    } else if (out_dir_capture_now) {
      std::error_code ec;
      std::filesystem::create_directories(args.out_dir, ec);
      char fname[32];
      std::snprintf(fname, sizeof(fname), "frame_%04llu.ppm",
                    static_cast<unsigned long long>(rendered_frames));
      const std::string out_p = (std::filesystem::path(args.out_dir) / fname).string();
      if (!swapchain.write_offscreen_ppm(frame.frame_slot, out_p)) {
        std::fprintf(stderr, "[out-dir] failed to write %s\n", out_p.c_str());
      }
    }

    last_slot = frame.frame_slot;
    ++rendered_frames;
  }

  if (!args.dump_ppm.empty() && dump_targets.empty() && !do_cam_sweep && rendered_frames > 0) {
    if (swapchain.write_offscreen_ppm(last_slot, args.dump_ppm)) {
      std::printf("[output] wrote PPM frame to %s\n", args.dump_ppm.c_str());
    } else {
      std::fprintf(stderr, "[output] failed to write PPM frame to %s\n", args.dump_ppm.c_str());
    }
  }
  if (!args.dump_hdr.empty() && rendered_frames > 0) {
    if (swapchain.write_offscreen_hdr(last_slot, args.dump_hdr)) {
      std::printf("[output] wrote Radiance .hdr frame to %s\n", args.dump_hdr.c_str());
    } else {
      std::fprintf(stderr, "[output] failed to write .hdr frame to %s\n", args.dump_hdr.c_str());
    }
  }

  if (args.benchmark) {
    bench.frames = static_cast<uint32_t>(stats.frames());
    bench.gpu_timestamps = hud_stage_valid;
    bench.output_w = presets.current().width;
    bench.output_h = presets.current().height;
    bench.window_w = swapchain.extent().width;
    bench.window_h = swapchain.extent().height;
    bench.internal_w = presets.current().internal_extent().width;
    bench.internal_h = presets.current().internal_extent().height;
    bench.render_scale = presets.current().render_scale;
    vkpt::OffscreenStats off_stats{};
    if (swapchain.compute_offscreen_stats(last_slot, off_stats) && off_stats.valid) {
      bench.image_mean = off_stats.image_mean;
      bench.image_variance = off_stats.image_variance;
      bench.nan_pixels = off_stats.nan_pixels;
      bench.hdr_measured_peak_nits = off_stats.hdr_peak_nits;
      bench.hdr_measured_mean_nits = off_stats.hdr_mean_nits;
      bench.hdr_pct_above_sdr = off_stats.hdr_pct_above_sdr;
    }
    const std::string bj = bench_to_json(bench);
    std::printf("%s", bj.c_str());
    if (!args.json_out_path.empty()) {
      if (!write_text_file(args.json_out_path, bj)) {
        std::fprintf(stderr, "[output] failed to write benchmark JSON to %s\n",
                     args.json_out_path.c_str());
        return 1;
      }
      std::printf("[output] wrote benchmark JSON to %s\n", args.json_out_path.c_str());
    }
    std::fflush(stdout);
  }

  hud_vk.destroy();
  ctx.wait_idle();
  post_pass.destroy();
  taa_pass.destroy();
  music.shutdown();
  pt_pass.destroy();
  primary_pass.destroy();
  accel.destroy();
  vkpt::destroy_buffer(ctx, frame_ubo);
  swapchain.destroy();
  ctx.destroy();
  window.destroy();
  std::printf("[shutdown] rendered %llu frames cleanly, exit 0\n",
              static_cast<unsigned long long>(rendered_frames));
  return 0;
}
