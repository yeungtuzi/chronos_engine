// quality_preset.hpp — 三档质量预设（Low / Medium / High）与 RTX 4070 Ti 帧预算参数表。
//
// 规格设计：三档预设预算（1080p@60fps = 16.67ms 帧预算；Medium 为核心锚点）。
// 设计约束：
//   * 内置静态默认表（kBuiltinPresets），单 exe 脱离 configs/presets.json 也能运行；
//   * 存在外部 JSON 时可按键覆盖内置表（field-key 覆盖，见 apply_json_overrides）；
//   * 档位切换只更新配置对象 + 置脏标记，GPU 侧重建由渲染器按 dirty flags 消费。
//
// 字段与单位：
//   render_scale      内部渲染分辨率倍率（相对输出分辨率），[0.25, 1.0]
//   spp               每像素采样数（primary hit）
//   max_bounces       最大弹射深度；不含 NEE 阴影射线（末级以 NEE 收尾）
//   mip_bias          采样器 mipLodBias（+1.0 = 降精度换带宽，-0.5 = 提精度）
//   max_anisotropy    采样器 maxAnisotropy（1 = 关闭）
//   atrous_iterations SVGF à-trous 降噪迭代次数（0 = 关闭降噪）
//   bloom / dof       后处理开关
//   chromatic_aberration  High 档微弱色散（可选）
//   taa_mode          TAA 模式（TAAU = 分辨率缩放 + 时域上采样）
//   tonemap           色调映射算子
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace vkpt::core {

struct RenderExtent {
  uint32_t width = 0;
  uint32_t height = 0;
};

enum class QualityLevel : uint8_t { Low = 0, Medium = 1, High = 2 };
inline constexpr size_t kQualityLevelCount = 3;

enum class PipelineKind : uint8_t { Deferred = 0, Forward = 1 };

enum class TaaMode : uint8_t {
  Off = 0,
  Taa,        // 时域抗锯齿（分辨率 1:1）
  Taau,       // 时域抗锯齿 + 上采样（render_scale < 1 时）
};

enum class TonemapOp : uint8_t {
  None = 0,
  Aces,  // ACES (Narkowicz / Hill 拟合，选择在 T8 固化)
};

enum class UpscalerMode : uint8_t {
  Off = 0,
  Fsr = 1,   // Cross-vendor Vulkan AMD FSR 1.0 (EASU + RCAS)
  Taau = 2,  // Cross-vendor Vulkan Output-Res Temporal Upscaling + RCAS
};

struct QualityPreset {
  // ---- 质量档参数（规格字段） ----
  float render_scale = 0.75f;
  uint32_t spp = 1;
  uint32_t max_bounces = 3;
  float mip_bias = 0.0f;
  float max_anisotropy = 8.0f;
  uint32_t atrous_iterations = 3;
  bool bloom = true;
  bool dof = false;
  bool chromatic_aberration = false;
  TaaMode taa_mode = TaaMode::Taau;
  TonemapOp tonemap = TonemapOp::Aces;

  // ---- 非质量档的会话参数（不参与锚值 dump JSON 契约） ----
  uint32_t width = 1920;                       // 输出分辨率（未给 --width 时取 1920）
  uint32_t height = 1080;                      // 输出分辨率（未给 --height 时取 1080）
  PipelineKind pipeline = PipelineKind::Deferred;
  uint32_t taa_history_frames = 16;            // 时域累积上限（2026-12-12：8->16 灭 speckle）

  // ---- Extended Benchmark / High-Fidelity Overrides ----
  uint32_t nee_samples = 2;
  uint32_t vol_steps = 1;
  bool clearcoat = false;
  float clearcoat_scale = 1.0f;
  bool detail_bump = false;
  float detail_strength = 1.0f;
  bool hd_textures = false;
  float bloom_strength = 0.65f;
  float bloom_threshold = 0.85f;
  float ca_strength = 0.0025f;
  float dof_fstop_override = 0.0f;  // 0 = use camera track
  float dof_focus_override = 0.0f;  // 0 = use camera track
  UpscalerMode upscaler = UpscalerMode::Off;
  float sharpness = 0.0f;
  bool perf_opt = true;
  bool frustum_cull = true;
  bool aa_enabled = true;

  // 内部渲染分辨率，按 render_scale 取整得到（支持 [0.25, 2.0] 超采样）；最小 1x1。
  RenderExtent internal_extent() const;
  // 该档在 4070 Ti 1080p 下的预算区间（毫秒），取自内置预算表。
  float budget_min_ms() const;
  float budget_max_ms() const;
};

// 预设键（配置文件与 --dump-presets 使用的稳定字符串）。
const char* to_string(QualityLevel level);        // "low" / "medium" / "high"
const char* to_string(TaaMode mode);              // "off" / "taa" / "taau"
const char* to_string(TonemapOp op);              // "none" / "aces"
const char* to_string(PipelineKind kind);         // "deferred" / "forward"
const char* to_string(UpscalerMode mode);         // "off" / "fsr" / "taau"

std::optional<QualityLevel> parse_quality_level(std::string_view s);
std::optional<PipelineKind> parse_pipeline_kind(std::string_view s);
std::optional<TaaMode> parse_taa_mode(std::string_view s);
std::optional<TonemapOp> parse_tonemap_op(std::string_view s);
std::optional<UpscalerMode> parse_upscaler_mode(std::string_view s);

// 内置默认静态表（与 configs/presets.json 的 values 段一致）。
struct PresetTable {
  std::array<QualityPreset, kQualityLevelCount> levels{};
  std::array<float, kQualityLevelCount> budget_min_ms{};
  std::array<float, kQualityLevelCount> budget_max_ms{};
};

const PresetTable& builtin_preset_table();

// ====================================================================== 脏标记
// 位值即契约：渲染器按位重建对应资源。新增位只能追加到尾部，不得改数值。
enum DirtyFlags : uint32_t {
  kDirtyNone = 0u,
  // --- 资源级（两帧之间可独立消费） ---
  kDirtyRenderScale = 1u << 0,  // render_scale 变：重建分辨率相关 RenderTarget / StorageImage / history
  kDirtySampler = 1u << 1,      // mip_bias / max_anisotropy 变：重建贴图 Sampler（或改 immutable sampler）
  kDirtyPushConstants = 1u << 2,  // spp / max_bounces 变：PushConstants 布局内数据刷新
  kDirtyUbo = 1u << 3,            // 降噪/后处理参数变：更新 UBO（frame uniform 块重写）
  kDirtyHistory = 1u << 4,        // 重置 TAA / SVGF 时域累积历史（history 计数清零、history 图像清空）
  kDirtyPostProcess = 1u << 5,    // bloom / dof / 色散 / tonemap 变：重建 Post 管线与中间纹理
  kDirtyDenoise = 1u << 6,        // atrous_iterations 变：重配 SVGF passes/descriptor 数量
  kDirtyTaa = 1u << 7,            // taa_mode 变：重建 TAA/TAAU 管线
  // --- 框架级（必须在帧边界、device idle 或带 fence 时消费） ---
  kDirtySwapchain = 1u << 16,     // 输出分辨率或 pipeline 变：重建 swapchain / 输出 RGBA8 目标
  kDirtyPipeline = 1u << 17,      // deferred <-> forward 切换：重建主渲染管线与 descriptor 布局
  kDirtyAll = 0xFFFFFFFFu,
};

constexpr bool dirty_has(uint32_t flags, DirtyFlags bit) {
  return (flags & static_cast<uint32_t>(bit)) != 0u;
}

struct DirtyReport {
  uint32_t flags = kDirtyNone;     // 需要重放的脏位 OR
  DirtyFlags since = kDirtyNone;   // 最近一次置位原因（调试用）
};

// 比较两份配置，返回需要重建的脏位（只有会改变 GPU 状态的差异才会置位）。
uint32_t diff_dirty_flags(const QualityPreset& from, const QualityPreset& to);
std::string dirty_flags_to_string(uint32_t flags);  // "render_scale|sampler|..." 或 "none"

// ====================================================================== 状态机
class QualityPresetManager {
 public:
  // 用内置表初始化；level 为启动档位（默认 Medium）。
  void init(QualityLevel level = QualityLevel::Medium);

  // 从文件加载覆盖；文件不存在视为未覆盖（返回 nullopt，err 为空）。
  std::optional<std::string> load_json_file(const std::string& path, std::string* err);
  // 直接在文本上应用（便于测试；源名仅用于报告）。
  std::optional<std::string> apply_json_text(std::string_view text, std::string_view source,
                                             std::string* err);

  // 档位切换：若与当前档位参数不同则生成脏位并登记；相同则 no-op（返回 kDirtyNone）。
  uint32_t set_level(QualityLevel level);
  // 原地改会话参数（分辨率 / pipeline / 扩展 benchmark 覆盖），同样按 diff 置位。
  uint32_t set_pipeline(PipelineKind kind);
  uint32_t set_output_extent(uint32_t width, uint32_t height);
  uint32_t apply_custom_preset(const QualityPreset& custom);
  // 帧边界调用：取出累积脏位并清零（渲染器在此重建资源）。
  uint32_t consume_dirty();

  QualityLevel level() const { return level_; }
  const QualityPreset& current() const { return current_; }
  const PresetTable& table() const { return table_; }
  uint32_t pending_dirty() const { return pending_dirty_; }

  // 结构化输出：presets.json 同构的文本（可用 --dump-presets 验收）。
  std::string to_json(bool pretty) const;
  // 人类可读表格（HUD/日志用）。
  std::string to_text_table() const;

 private:
  void reset_table();

  PresetTable table_{};
  QualityLevel level_ = QualityLevel::Medium;
  QualityPreset current_{};        // = table_.levels[level_] + 会话参数
  uint32_t pending_dirty_ = kDirtyNone;
  DirtyFlags last_dirty_reason_ = kDirtyNone;
};

// 快捷函数：内置表的某档（不经过外部 JSON），追加会话参数。
QualityPreset make_preset(QualityLevel level, uint32_t width, uint32_t height,
                          PipelineKind pipeline);

}  // namespace vkpt::core
