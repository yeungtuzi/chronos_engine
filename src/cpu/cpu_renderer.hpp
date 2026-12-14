// cpu_renderer.hpp — Multi-threaded C++20 CPU software reference path tracer + SVGF-style denoiser.
#pragma once

#include "core/quality_preset.hpp"
#include "cpu/bvh.hpp"
#include "shared/look.hpp"
#include "shared/material.hpp"
#include "shared/math_types.hpp"
#include "scene/math.hpp"
#include "shared/sky.hpp"

#include <array>
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace vkpt::cpu {

struct CameraBasisCached {
  vkpt::shared::Vec3 origin{}, forward{}, right{}, up{};
  float half_h = 0.0f, half_w = 0.0f;
};

struct HudOverlayContext;

// T9：HUD 叠加钩子签名（CPU 后端在 compute_output_metrics 之前、写 PPM 之前调用，
// 统计量与截图都包含 HUD）。
using HudOverlayFn = std::function<void(uint8_t* rgb8, uint32_t w, uint32_t h, uint32_t stride_px,
                                        const HudOverlayContext& ctx)>;

struct CpuRenderOptions {
  bool denoise_enabled = true;
  uint32_t num_threads = 0;  // 0 = std::thread::hardware_concurrency()
  std::string out_dir;
  std::string dump_ppm;
  HudOverlayFn hud_overlay;  // 空 = 不叠 HUD
};

struct CpuFrameResult {
  uint64_t frame_index = 0;
  double total_ms = 0.0;
  double pathtrace_ms = 0.0;
  double denoise_ms = 0.0;
  double post_ms = 0.0;
  double io_ms = 0.0;
  double image_mean = 0.0;
  double image_variance = 0.0;
  double laplacian_variance = 0.0;
  uint64_t nan_pixels = 0;
  double hud_ms = 0.0;  // T9：HUD 叠加耗时（计入 total，单列出来便于分阶段统计）
  std::string ppm_path;
  // 显示变换中间量（--look-probe / 标定与回归脚本使用）：
  //   hdr_mean   = tone-mapped 之前的显示线性均值（每通道）
  //   agx_mean   = 曝光 + AgX Log（含 look）后的 LUT 输入均值（log2 归一化 [0,1]）
  double hdr_mean[3] = {0.0, 0.0, 0.0};
  double agx_mean[3] = {0.0, 0.0, 0.0};
  double srgb_tonemap_mean[3] = {0.0, 0.0, 0.0};  // 去掉 encode_gain 的 sRGB 均值
  double srgb_aces_mean[3] = {0.0, 0.0, 0.0};     // 同样输入的 ACES 结果（对照）
  double srgb_median[3] = {0.0, 0.0, 0.0};        // 去掉 encode_gain 的 sRGB 中位数
  double mean_luminance_linear = 0.0;             // display-linear 亮度均值
};

// T9：HUD 叠加钩子。CPU 后端在 compute_output_metrics 之前、写 PPM 之前调用，
// 使统计量与截图都包含 HUD（预留 T9 机械验收）。
struct HudOverlayContext {
  const CpuFrameResult* frame = nullptr;
};


struct CpuRunSummary {
  std::string preset = "medium";
  uint64_t frames = 0;
  double avg_fps = 0.0;
  double avg_frame_ms = 0.0;
  double avg_pathtrace_ms = 0.0;
  double avg_denoise_ms = 0.0;
  double avg_post_ms = 0.0;
  double avg_io_ms = 0.0;
  double bvh_build_ms = 0.0;
  uint32_t spp = 1;
  uint32_t bounces = 3;
  bool denoise = true;
  uint32_t atrous_iterations = 3;
  uint32_t samples_per_pixel = 1;
  uint32_t internal_width = 0;
  uint32_t internal_height = 0;
  uint32_t output_width = 0;
  uint32_t output_height = 0;
  float render_scale = 0.75f;
  uint32_t threads = 1;
  uint64_t scene_triangles = 0;
  uint64_t emissive_triangles = 0;
  double image_mean = 0.0;
  double image_variance = 0.0;
  double laplacian_variance = 0.0;
  uint64_t nan_pixels = 0;

  std::string to_json() const;
};

class CpuRenderer {
 public:
  void init(const shared::SceneData& scene, const core::QualityPreset& preset,
            core::QualityLevel level, const CpuRenderOptions& opts);
  void update_scene(const shared::SceneData& scene);
  void set_camera(const shared::CameraParams& cam);
  void reconfigure_quality(const core::QualityPreset& preset, core::QualityLevel level);
  void reset_history();
  // 离线观感（AgX + look + 曝光 + 编码增益）；未调用时保持旧行为（ACES）。
  void set_look(const shared::Look& look);
  // 标定接口：离线观感的曝光/增益扫描（不进 CLI，仅供开发期对拍）。
  shared::Look& mutable_look() { return look_; }
  // 显示变换的线性域标定系数（默认 1.0；离线 vs 实时的 0.36 EV 偏差由它吸收）。
  void set_look_gain(float g) { look_gain_ = (g > 0.0f) ? g : 1.0f; }
  float look_gain() const { return look_gain_; }
  int atrous_iterations() const { return static_cast<int>(preset_.atrous_iterations); }
  void set_atrous_iterations(int n) { preset_.atrous_iterations = static_cast<uint32_t>(std::max(0, n)); }
  const shared::Look& look() const { return look_; }

  CpuFrameResult render_frame(uint64_t frame_index);
  CpuRunSummary build_summary() const;
  bool write_ppm(const std::string& path) const;
  // 调试：把当前显示线性 HDR（tone-map 前）写成未编码 dump，标定脚本用它快速评估。
  void set_debug_hdr_dump(const std::string& path) { debug_hdr_dump_ = path; }
  // 写完一帧后显式落盘上一步 post 上采样后的显示线性 HDR（标定用）。
  void dump_debug_hdr(const std::string& path) const;

  uint32_t internal_width() const { return int_w_; }
  uint32_t internal_height() const { return int_h_; }
  uint32_t output_width() const { return out_w_; }
  uint32_t output_height() const { return out_h_; }
  uint32_t thread_count() const { return threads_; }
  double bvh_build_ms() const { return bvh_build_ms_; }

 private:
  void allocate_buffers();
  void rebuild_light_cdf();
  void run_pathtrace_stage(uint64_t frame_index, uint64_t& out_nan_pixels);
  void run_denoise_stage(uint64_t frame_index);
  void run_post_stage();
  void compute_output_metrics(double& out_mean, double& out_var, double& out_lap_var) const;

  const shared::SceneData* scene_ = nullptr;
  shared::CameraParams active_camera_{};
  bool has_camera_override_ = false;
  std::vector<uint32_t> active_light_indices_;
  std::vector<float> active_light_cdf_;
  std::vector<float> active_light_pdf_;
  bool history_dirty_ = false;
  core::QualityPreset preset_{};
  core::QualityLevel level_ = core::QualityLevel::Medium;
  CpuRenderOptions opts_{};
  shared::SkyParams sky_{};
  Bvh2 bvh_{};

  uint32_t int_w_ = 0;
  uint32_t int_h_ = 0;
  uint32_t out_w_ = 0;
  uint32_t out_h_ = 0;
  uint32_t threads_ = 1;
  double bvh_build_ms_ = 0.0;

  // Internal resolution G-buffer & demodulated radiance buffers
  std::vector<shared::Vec3> demod_diffuse_;
  std::vector<shared::Vec3> specular_;
  std::vector<shared::Vec3> emissive_;
  std::vector<shared::Vec3> albedo_;
  std::vector<shared::Vec3> normal_;
  std::vector<float> depth_;
  std::vector<float> roughness_;
  std::vector<uint8_t> hit_mask_;

  // Temporal accumulation across frames at internal resolution. alpha = 1/(n+1) with n capped by
  // preset_.taa_history_frames, so a short 8-frame window and a long (film-still) window are the
  // same code path. History is invalidated on camera cuts / big reprojection error / motion.
  std::vector<shared::Vec3> accum_diffuse_;   // demodulated diffuse radiance
  std::vector<shared::Vec3> accum_specular_;  // specular radiance
  std::vector<shared::Vec3> accum_albedo_;
  std::vector<shared::Vec3> accum_normal_;
  std::vector<float> accum_depth_;
  std::vector<uint8_t> accum_hit_;
  std::vector<float> accum_len_;   // accumulated sample count (<= taa_history_frames)
  std::vector<float> accum_var_;   // per-pixel luminance variance estimate (temporal)
  uint64_t accum_frames_ = 0;      // frames accumulated since last reset
  float accum_exposure_ = 0.0f;    // exposure scale used by the accumulated history
  scene::Mat4 view_proj_prev_{};   // camera used for the previous frame's accumulation
  CameraBasisCached cb_cache_{};
  float look_gain_ = 1.0f;
  std::string debug_hdr_dump_;  // 本帧主射线基（重投影用，见 run_denoise_stage）
  bool view_proj_prev_valid_ = false;

  // Temporal history & variance moments (legacy SVGF path, kept for bring-up comparison)

  std::vector<shared::Vec3> hist_diffuse_;
  std::vector<shared::Vec3> hist_specular_;
  std::vector<float> hist_m1_;
  std::vector<float> hist_m2_;
  std::vector<float> hist_len_;
  std::vector<shared::Vec3> prev_normal_;
  std::vector<float> prev_depth_;
  std::vector<uint8_t> prev_hit_mask_;

  // À-trous ping-pong & remodulated HDR buffers
  std::vector<shared::Vec3> ping_diff_;
  std::vector<shared::Vec3> pong_diff_;
  std::vector<shared::Vec3> ping_spec_;
  std::vector<shared::Vec3> pong_spec_;
  std::vector<float> variance_;
  std::vector<shared::Vec3> hdr_internal_;

  shared::Look look_{};  // 默认 ACES（旧行为）；init 后由 main 按 look.json 设置
  // 标定探针累加器（run_post_stage 每 4x4 抽一像素）：hdr / agx_log / sRGB(无增益) / ACES
  std::array<double, 12> probe_sum_{};
  uint64_t probe_count_ = 0;

  // Output resolution buffers
  std::vector<shared::Vec3> hdr_output_;
  std::vector<shared::Vec3> bloom_quarter_a_;
  std::vector<shared::Vec3> bloom_quarter_b_;
  std::vector<uint8_t> output_rgb8_;

  std::vector<CpuFrameResult> history_results_;
};

}  // namespace vkpt::cpu
