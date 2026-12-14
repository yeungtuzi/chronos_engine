// hud_pass.hpp — T9 零外部字体依赖的性能 HUD（设备/后端/FPS/帧时/分阶段耗时/档位/快捷键
// + 120 帧帧时柱状图）。两条后端共用：
//   * CPU 参考后端：HudPass::rasterize() 直接叠加到 RGB8 输出（写 PPM 前），机械验收走这条；
//   * Vulkan 后端：HudPass::prepare() 生成 HUD 顶点（背景面板 / 柱状图 / 基准线）与字体图集，
//     shaders/hud.{vert,frag} 在 Hud stage 内绘制。
// 字体来自 bitmap_font_8x12.hpp（tools/gen_bitmap_font.py 生成，不引 FreeType）。
#pragma once

#include "core/quality_preset.hpp"
#include "platform/window.hpp"

#include <array>
#include <cstdint>
#include <string>
#include <vector>

namespace vkpt::ui {

// 固定配色（sRGB 0..1；CPU 光栅化直接乘 255，Vulkan 版在提交前转线性）。
struct HudColor {
  float r, g, b, a;
};

constexpr uint32_t kHudHistogramFrames = 120;   // 120 帧滑动窗口
constexpr float kHudBudget60Ms = 16.667f;       // 16.67 ms 绿色基准线（60 fps）
constexpr float kHudBudget30Ms = 33.333f;       // 33.33 ms 黄色基准线（30 fps）

struct HudRuntime {
  std::string device_name = "CPU Reference (no Vulkan device)";
  std::string backend = "cpu-reference";
  std::string pipeline = "deferred";
  core::QualityLevel level = core::QualityLevel::Medium;
  core::QualityPreset preset{};
  bool denoise_on = true;
  bool hud_visible = true;
  bool loop_playback = true;       // L 键：循环 / 停在最后一帧
  double timeline_s = 0.0;         // 当前时间戳（T4c pd_asset 成片时间轴；未接入时 = 运行时长）
  double timeline_total_s = 204.0686;  // 成片总时长（Pipe Dream realtime 剪辑长度）
  bool camera_mode = false;        // false = cinematic 机位；true = 用户拖拽接管
  std::string upscaler = "off";    // off / fsr / taau
  std::string present_mode = "HEADLESS";
  bool frame_gen_2x = false;
  uint32_t win_width = 0;          // 实际窗口/交换链宽度（仅显示拉伸；0 表示与渲染相同）
  uint32_t win_height = 0;         // 实际窗口/交换链高度
  std::string color_space = "SDR-UNORM-sRGB";
  float hdr_peak_nits = 1000.0f;
  bool is_hdr = false;
  std::string warn;                // 非空时以黄色警示行显示（如设备回退）
  std::vector<double> history_ms;  // 最近 120 帧帧时（时间序）
  double fps = 0.0;
  double frame_ms = 0.0;
  double one_percent_low_fps = 0.0;
  double p99_frame_ms = 0.0;
  // GPU timestamp 分阶段（Vulkan）；CPU 后端填 0，额外用 cpu_* 字段。
  double stage_primary_ms = 0.0;
  double stage_pathtrace_ms = 0.0;
  double stage_denoise_ms = 0.0;
  double stage_post_ms = 0.0;
  double stage_io_ms = 0.0;        // CPU 后端专用（PPM 写盘）
  bool stage_valid = false;
  bool is_cpu_backend = true;
};

// 帧时间滑动统计：HUD 与 --benchmark 共用（EMA 平滑 FPS + 窗口内 1% low）。
class FrameStats {
 public:
  static constexpr size_t kWindow = 240;

  void reset();
  void add(double frame_ms);
  uint64_t frames() const { return frames_; }
  double smoothed_fps() const { return smoothed_fps_; }
  double smoothed_frame_ms() const { return smoothed_ms_; }
  double one_percent_low_fps() const;
  std::vector<double> window() const;  // 最近 kHudHistogramFrames 帧（时间序）
  double percentile_ms(double pct) const;  // 全量历史的 p99（pct=0.99）
  double mean_ms() const;              // 全历史帧时均值
  double min_ms() const;
  double max_ms() const;

 private:
  std::vector<double> ring_{};
  size_t head_ = 0;
  size_t count_ = 0;
  uint64_t frames_ = 0;
  double sum_ms_ = 0.0;  // 全历史累计（avg_frame_ms 用）
  double min_ms_ = 1e30;
  double max_ms_ = 0.0;
  double smoothed_ms_ = 0.0;
  double smoothed_fps_ = 0.0;
};

// 2D 顶点（Vulkan hud.vert 输入：位置为像素坐标，origin 左上）。
struct HudVertex {
  float x, y;
  float u, v;  // 字体图集 UV（纯色图元 = 0,0）
  float r, g, b, a;
};

struct HudVertexList {
  std::vector<HudVertex> vertices;  // 三角形列表
  uint32_t draw_width = 0;
  uint32_t draw_height = 0;
  uint32_t panel_w = 0;
  uint32_t panel_h = 0;
  uint32_t gpu_stage_ms = 0;  // 构建顶点耗时（微秒），=Hud stage 的一部分
};

bool hud_enabled_from_string(const std::string& s, bool* out);
void fill_hud_runtime(HudRuntime& rt, const core::QualityPresetManager& presets,
                      const std::string& device_name, const std::string& backend,
                      const std::string& pipeline, const FrameStats& stats, bool denoise_on,
                      bool hud_visible);

class HudPass {
 public:
  // 生成 HUD 顶点（像素坐标、8x12 字体按 scale 整数倍放大；2x 用于典型视口）。
  HudVertexList build_vertices(const HudRuntime& rt, uint32_t viewport_w, uint32_t viewport_h,
                               uint32_t scale = 2) const;

  // CPU 后端的机械验收路径：把 HUD 直接叠加进 RGB8 输出（左上 origin）。
  // 返回 false 表示 hud 关闭或参数非法。
  bool rasterize(uint8_t* rgb8, uint32_t w, uint32_t h, uint32_t stride_px,
                 const HudRuntime& rt, uint32_t scale = 2) const;

  // 绘制命令（按图元类型分段）。字体图集模式需要在绘制前把 atlas 采样器绑到 unit 0。
  enum class HudPrimMode : uint8_t { Solid = 0, Font = 1 };
  struct HudDrawCmd {
    uint32_t first_vertex = 0;
    uint32_t vertex_count = 0;
    HudPrimMode mode = HudPrimMode::Solid;
    float r, g, b, a;
  };
  // 把混合的三角形列表按 (mode,color) 切成连续段，段内顶点顺序保持三角形边界。
  // Vulkan 后端据此逐段 vkCmdDraw + push constant（避免逐顶点颜色走 vertex buffer 之外的依赖）。
  static std::vector<HudDrawCmd> build_draw_list(const HudVertexList& list);

  // 字体图集尺寸（Vulkan 版用于上传 R8 纹理）。
  static constexpr uint32_t atlas_width() { return 128; }
  static constexpr uint32_t atlas_height() { return 192; }
  static void build_font_atlas(uint8_t* out_r8);  // 16x16x8x12 点阵，R8 单通道

 private:
  void push_rect(HudVertexList& out, float x, float y, float w, float h, HudColor c) const;
};

}  // namespace vkpt::ui
