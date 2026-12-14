// quality_preset.cpp — 三档质量预设实现（内置表 + 键覆盖 JSON 解析 + 脏标记 diff）。
//
// JSON 解析：自写最小递归下降解析器（无第三方依赖），支持 object/array/string/number/
// true/false/null、// 与 /* */ 注释、尾逗号（配置手写友好）。只接受本模块 schema：
//   { "schema": 1,                                       // 可选，缺省视为 1
//     "presets": { "low": {...}, "medium": {...}, "high": {...}, "default": "medium" },
//     "overrides": [ { "preset": "low", "values": { "spp": 2 } }, ... ],
//     "runtime": { "width": 1920, "height": 1080, "pipeline": "deferred", ... } }
// 键名与字段一一对应（见 apply_object 中的映射），未知键报错（防拼写错误的静默失效）。
#include "core/quality_preset.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <variant>

namespace vkpt::core {
namespace {

// ------------------------------------------------------------------ 内置默认表
// 4070 Ti 1080p（16.67ms）预算下三档参数。Medium 为核心锚点。
PresetTable make_builtin_table() {
  PresetTable t{};

  QualityPreset low{};
  low.render_scale = 0.50f;
  low.spp = 1;
  low.max_bounces = 2;
  low.mip_bias = 1.0f;
  low.max_anisotropy = 2.0f;
  low.atrous_iterations = 2;
  low.bloom = false;
  low.dof = false;
  low.chromatic_aberration = false;
  low.taa_mode = TaaMode::Taau;
  low.tonemap = TonemapOp::Aces;
  low.pipeline = PipelineKind::Deferred;

  QualityPreset medium = low;
  medium.render_scale = 0.75f;
  medium.spp = 1;
  medium.max_bounces = 3;
  medium.mip_bias = 0.0f;
  medium.max_anisotropy = 8.0f;
  medium.atrous_iterations = 3;
  medium.bloom = true;
  medium.dof = false;
  medium.taa_mode = TaaMode::Taau;
  medium.tonemap = TonemapOp::Aces;

  QualityPreset high = low;
  high.render_scale = 1.00f;
  high.spp = 2;
  high.max_bounces = 5;
  high.mip_bias = -0.5f;
  high.max_anisotropy = 16.0f;
  high.atrous_iterations = 4;
  high.bloom = true;
  high.dof = true;
  high.chromatic_aberration = true;  // 规格：Chromatic Aberration(微弱可选)
  high.taa_mode = TaaMode::Taau;
  high.tonemap = TonemapOp::Aces;

  t.levels = {low, medium, high};
  // 预算（规格 §1）：Low <8.5ms；Medium 11.5~14.5ms；High 22~30ms。
  t.budget_min_ms = {0.0f, 11.5f, 22.0f};
  t.budget_max_ms = {8.5f, 14.5f, 30.0f};
  return t;
}

size_t level_index(QualityLevel level) { return static_cast<size_t>(level); }

}  // namespace

// ------------------------------------------------------------------ 名称映射
const char* to_string(QualityLevel level) {
  switch (level) {
    case QualityLevel::Low: return "low";
    case QualityLevel::Medium: return "medium";
    case QualityLevel::High: return "high";
  }
  return "unknown";
}

const char* to_string(TaaMode mode) {
  switch (mode) {
    case TaaMode::Off: return "off";
    case TaaMode::Taa: return "taa";
    case TaaMode::Taau: return "taau";
  }
  return "unknown";
}

const char* to_string(TonemapOp op) {
  switch (op) {
    case TonemapOp::None: return "none";
    case TonemapOp::Aces: return "aces";
  }
  return "unknown";
}

const char* to_string(PipelineKind kind) {
  switch (kind) {
    case PipelineKind::Deferred: return "deferred";
    case PipelineKind::Forward: return "forward";
  }
  return "unknown";
}

const char* to_string(UpscalerMode mode) {
  switch (mode) {
    case UpscalerMode::Off: return "off";
    case UpscalerMode::Fsr: return "fsr";
    case UpscalerMode::Taau: return "taau";
  }
  return "unknown";
}

std::optional<UpscalerMode> parse_upscaler_mode(std::string_view s) {
  if (s == "off" || s == "none" || s == "bilinear") return UpscalerMode::Off;
  if (s == "fsr" || s == "fsr1") return UpscalerMode::Fsr;
  if (s == "taau") return UpscalerMode::Taau;
  return std::nullopt;
}

std::optional<QualityLevel> parse_quality_level(std::string_view s) {
  if (s == "low") return QualityLevel::Low;
  if (s == "medium") return QualityLevel::Medium;
  if (s == "high") return QualityLevel::High;
  return std::nullopt;
}

std::optional<PipelineKind> parse_pipeline_kind(std::string_view s) {
  if (s == "deferred") return PipelineKind::Deferred;
  if (s == "forward") return PipelineKind::Forward;
  return std::nullopt;
}

std::optional<TaaMode> parse_taa_mode(std::string_view s) {
  if (s == "off") return TaaMode::Off;
  if (s == "taa") return TaaMode::Taa;
  if (s == "taau") return TaaMode::Taau;
  return std::nullopt;
}

std::optional<TonemapOp> parse_tonemap_op(std::string_view s) {
  if (s == "none") return TonemapOp::None;
  if (s == "aces") return TonemapOp::Aces;
  return std::nullopt;
}

const PresetTable& builtin_preset_table() {
  static const PresetTable table = make_builtin_table();
  return table;
}

// ------------------------------------------------------------------ QualityPreset
RenderExtent QualityPreset::internal_extent() const {
  const float s = std::clamp(render_scale, 0.25f, 2.0f);
  auto scale_dim = [s](uint32_t out) {
    // float -> double 会带尾差（2560*1.0f = 2559.9999...），取整前加 1e-3 抵消。
    const double v = std::floor(static_cast<double>(out) * static_cast<double>(s) + 1e-3);
    return static_cast<uint32_t>(std::max(1.0, v));
  };
  return RenderExtent{scale_dim(width), scale_dim(height)};
}

float QualityPreset::budget_min_ms() const {
  // budget 随档位取自内置表；current() 由 manager 同步 level_ 对应的预算。
  for (size_t i = 0; i < kQualityLevelCount; ++i) {
    const QualityPreset& p = builtin_preset_table().levels[i];
    if (p.spp == spp && p.max_bounces == max_bounces &&
        std::fabs(p.render_scale - render_scale) < 1e-6f) {
      return builtin_preset_table().budget_min_ms[i];
    }
  }
  return 0.0f;
}

float QualityPreset::budget_max_ms() const {
  for (size_t i = 0; i < kQualityLevelCount; ++i) {
    const QualityPreset& p = builtin_preset_table().levels[i];
    if (p.spp == spp && p.max_bounces == max_bounces &&
        std::fabs(p.render_scale - render_scale) < 1e-6f) {
      return builtin_preset_table().budget_max_ms[i];
    }
  }
  return 0.0f;
}

// ------------------------------------------------------------------ diff / 脏位
uint32_t diff_dirty_flags(const QualityPreset& a, const QualityPreset& b) {
  constexpr float kEps = 1e-6f;
  uint32_t d = kDirtyNone;
  const bool scale_changed = std::fabs(a.render_scale - b.render_scale) > kEps;
  const bool extent_changed = a.width != b.width || a.height != b.height;
  const bool pipeline_changed = a.pipeline != b.pipeline;

  if (scale_changed) {
    d |= kDirtyRenderScale;
    d |= kDirtyHistory;  // 分辨率变 ⇒ 时域历史失效
  }
  if (extent_changed) {
    d |= kDirtySwapchain;
    d |= kDirtyRenderScale;
    d |= kDirtyHistory;
  }
  if (pipeline_changed) {
    d |= kDirtyPipeline;
    d |= kDirtyHistory;  // 渲染管线变 ⇒ 历史张量语义不同
  }
  if (std::fabs(a.mip_bias - b.mip_bias) > kEps ||
      std::fabs(a.max_anisotropy - b.max_anisotropy) > kEps) {
    d |= kDirtySampler;
  }
  if (a.spp != b.spp || a.max_bounces != b.max_bounces) {
    d |= kDirtyPushConstants;
    d |= kDirtyHistory;  // 采样量变 ⇒ 历史权重重新收敛
  }
  if (a.atrous_iterations != b.atrous_iterations) {
    d |= kDirtyDenoise;
    d |= kDirtyUbo;
  }
  if (a.bloom != b.bloom || a.dof != b.dof || a.chromatic_aberration != b.chromatic_aberration ||
      a.tonemap != b.tonemap || a.upscaler != b.upscaler ||
      std::fabs(a.sharpness - b.sharpness) > kEps ||
      std::fabs(a.bloom_strength - b.bloom_strength) > kEps ||
      std::fabs(a.bloom_threshold - b.bloom_threshold) > kEps ||
      std::fabs(a.ca_strength - b.ca_strength) > kEps ||
      std::fabs(a.dof_fstop_override - b.dof_fstop_override) > kEps ||
      std::fabs(a.dof_focus_override - b.dof_focus_override) > kEps) {
    d |= kDirtyPostProcess;
    d |= kDirtyUbo;
  }
  if (a.taa_mode != b.taa_mode) {
    d |= kDirtyTaa;
    d |= kDirtyHistory;
  }
  if (a.taa_history_frames != b.taa_history_frames ||
      a.nee_samples != b.nee_samples || a.vol_steps != b.vol_steps ||
      a.clearcoat != b.clearcoat || std::fabs(a.clearcoat_scale - b.clearcoat_scale) > kEps ||
      a.detail_bump != b.detail_bump || std::fabs(a.detail_strength - b.detail_strength) > kEps ||
      a.perf_opt != b.perf_opt || a.frustum_cull != b.frustum_cull ||
      a.aa_enabled != b.aa_enabled) {
    d |= kDirtyUbo;
  }
  return d;
}

std::string dirty_flags_to_string(uint32_t flags) {
  if (flags == kDirtyNone) return "none";
  if (flags == kDirtyAll) return "all";
  static const std::pair<uint32_t, const char*> kNames[] = {
      {kDirtyRenderScale, "render_scale"}, {kDirtySampler, "sampler"},
      {kDirtyPushConstants, "push_constants"}, {kDirtyUbo, "ubo"},
      {kDirtyHistory, "history"}, {kDirtyPostProcess, "post_process"},
      {kDirtyDenoise, "denoise"}, {kDirtyTaa, "taa"},
      {kDirtySwapchain, "swapchain"}, {kDirtyPipeline, "pipeline"},
  };
  std::string out;
  for (const auto& [bit, name] : kNames) {
    if (!dirty_has(flags, static_cast<DirtyFlags>(bit))) continue;
    if (!out.empty()) out += '|';
    out += name;
  }
  return out;
}

// ================================================================== JSON 解析器
namespace {

struct JValue;
using JObject = std::vector<std::pair<std::string, JValue>>;
using JArray = std::vector<JValue>;

struct JValue {
  enum class Kind { Null, Bool, Number, String, Array, Object } kind = Kind::Null;
  bool b = false;
  double num = 0.0;
  std::string str;
  std::vector<JValue> arr;
  JObject obj;

  bool is_object() const { return kind == Kind::Object; }
  bool is_array() const { return kind == Kind::Array; }
  bool is_string() const { return kind == Kind::String; }
  bool is_number() const { return kind == Kind::Number; }
  bool is_bool() const { return kind == Kind::Bool; }
  const JValue* find(std::string_view key) const {
    for (const auto& kv : obj) {
      if (kv.first == key) return &kv.second;
    }
    return nullptr;
  }
};

class JsonParser {
 public:
  JsonParser(std::string_view text, std::string* err) : s_(text), err_(err) {}

  bool parse(JValue& out) {
    skip_ws();
    if (!parse_value(out, 0)) return false;
    skip_ws();
    if (pos_ != s_.size()) return fail("trailing characters after root value");
    return true;
  }

 private:
  bool fail(const std::string& msg) {
    if (err_) {
      char buf[64];
      std::snprintf(buf, sizeof(buf), " (at byte %zu)", pos_);
      *err_ = msg + buf;
    }
    return false;
  }

  void skip_ws() {
    for (;;) {
      while (pos_ < s_.size() &&
             (s_[pos_] == ' ' || s_[pos_] == '\t' || s_[pos_] == '\n' || s_[pos_] == '\r')) {
        ++pos_;
      }
      if (pos_ + 1 < s_.size() && s_[pos_] == '/' && s_[pos_ + 1] == '/') {
        while (pos_ < s_.size() && s_[pos_] != '\n') ++pos_;
        continue;
      }
      if (pos_ + 1 < s_.size() && s_[pos_] == '/' && s_[pos_ + 1] == '*') {
        pos_ += 2;
        while (pos_ + 1 < s_.size() && !(s_[pos_] == '*' && s_[pos_ + 1] == '/')) ++pos_;
        pos_ = std::min(pos_ + 2, s_.size());
        continue;
      }
      return;
    }
  }

  bool parse_value(JValue& out, int depth) {
    if (depth > 32) return fail("nesting too deep");
    skip_ws();
    if (pos_ >= s_.size()) return fail("unexpected end of input");
    const char c = s_[pos_];
    if (c == '{') return parse_object(out, depth);
    if (c == '[') return parse_array(out, depth);
    if (c == '"') {
      out.kind = JValue::Kind::String;
      return parse_string(out.str);
    }
    if (c == 't' || c == 'f') {
      const std::string_view word = c == 't' ? "true" : "false";
      if (s_.substr(pos_, word.size()) != word) return fail("invalid literal");
      out.kind = JValue::Kind::Bool;
      out.b = (c == 't');
      pos_ += word.size();
      return true;
    }
    if (s_.substr(pos_, 4) == "null") {
      out.kind = JValue::Kind::Null;
      pos_ += 4;
      return true;
    }
    if (c == '-' || (c >= '0' && c <= '9')) return parse_number(out);
    return fail(std::string("unexpected character '") + c + "'");
  }

  bool parse_object(JValue& out, int depth) {
    out.kind = JValue::Kind::Object;
    ++pos_;  // '{'
    skip_ws();
    if (pos_ < s_.size() && s_[pos_] == '}') {
      ++pos_;
      return true;
    }
    for (;;) {
      skip_ws();
      if (pos_ < s_.size() && s_[pos_] == '}') {  // 尾逗号容忍
        ++pos_;
        return true;
      }
      if (pos_ >= s_.size() || s_[pos_] != '"') return fail("expected object key string");
      std::string key;
      if (!parse_string(key)) return false;
      if (out.find(key)) return fail("duplicate key \"" + key + "\"");
      skip_ws();
      if (pos_ >= s_.size() || s_[pos_] != ':') return fail("expected ':' after key");
      ++pos_;
      JValue v;
      if (!parse_value(v, depth + 1)) return false;
      out.obj.emplace_back(std::move(key), std::move(v));
      skip_ws();
      if (pos_ >= s_.size()) return fail("unterminated object");
      if (s_[pos_] == ',') {
        ++pos_;
        continue;
      }
      if (s_[pos_] == '}') {
        ++pos_;
        return true;
      }
      return fail("expected ',' or '}' in object");
    }
  }

  bool parse_array(JValue& out, int depth) {
    out.kind = JValue::Kind::Array;
    ++pos_;  // '['
    skip_ws();
    if (pos_ < s_.size() && s_[pos_] == ']') {
      ++pos_;
      return true;
    }
    for (;;) {
      skip_ws();
      if (pos_ < s_.size() && s_[pos_] == ']') {
        ++pos_;
        return true;
      }
      JValue v;
      if (!parse_value(v, depth + 1)) return false;
      out.arr.push_back(std::move(v));
      skip_ws();
      if (pos_ >= s_.size()) return fail("unterminated array");
      if (s_[pos_] == ',') {
        ++pos_;
        continue;
      }
      if (s_[pos_] == ']') {
        ++pos_;
        return true;
      }
      return fail("expected ',' or ']' in array");
    }
  }

  bool parse_string(std::string& out) {
    ++pos_;  // '"'
    out.clear();
    while (pos_ < s_.size()) {
      const char c = s_[pos_++];
      if (c == '"') return true;
      if (static_cast<unsigned char>(c) < 0x20) return fail("control character in string");
      if (c != '\\') {
        out += c;
        continue;
      }
      if (pos_ >= s_.size()) return fail("unterminated escape");
      const char e = s_[pos_++];
      switch (e) {
        case '"': out += '"'; break;
        case '\\': out += '\\'; break;
        case '/': out += '/'; break;
        case 'b': out += '\b'; break;
        case 'f': out += '\f'; break;
        case 'n': out += '\n'; break;
        case 'r': out += '\r'; break;
        case 't': out += '\t'; break;
        case 'u': {
          if (pos_ + 4 > s_.size()) return fail("short \\u escape");
          unsigned cp = 0;
          for (int i = 0; i < 4; ++i) {
            const char h = s_[pos_ + static_cast<size_t>(i)];
            cp <<= 4;
            if (h >= '0' && h <= '9') cp |= static_cast<unsigned>(h - '0');
            else if (h >= 'a' && h <= 'f') cp |= static_cast<unsigned>(h - 'a' + 10);
            else if (h >= 'A' && h <= 'F') cp |= static_cast<unsigned>(h - 'A' + 10);
            else return fail("bad hex in \\u escape");
          }
          pos_ += 4;
          // 仅支持 BMP；代理对不处理（配置文件中不需要）。
          if (cp < 0x80) {
            out += static_cast<char>(cp);
          } else if (cp < 0x800) {
            out += static_cast<char>(0xC0 | (cp >> 6));
            out += static_cast<char>(0x80 | (cp & 0x3F));
          } else {
            out += static_cast<char>(0xE0 | (cp >> 12));
            out += static_cast<char>(0x80 | ((cp >> 6) & 0x3F));
            out += static_cast<char>(0x80 | (cp & 0x3F));
          }
          break;
        }
        default: return fail("invalid escape");
      }
    }
    return fail("unterminated string");
  }

  bool parse_number(JValue& out) {
    const size_t start = pos_;
    if (s_[pos_] == '-') ++pos_;
    while (pos_ < s_.size() && ((s_[pos_] >= '0' && s_[pos_] <= '9') || s_[pos_] == '.' ||
                                s_[pos_] == 'e' || s_[pos_] == 'E' || s_[pos_] == '+' ||
                                s_[pos_] == '-')) {
      ++pos_;
    }
    const std::string token(s_.substr(start, pos_ - start));
    char* end = nullptr;
    const double v = std::strtod(token.c_str(), &end);
    if (!end || *end != '\0') return fail("invalid number \"" + token + "\"");
    out.kind = JValue::Kind::Number;
    out.num = v;
    return true;
  }

  std::string_view s_;
  size_t pos_ = 0;
  std::string* err_;
};

// 数值/布尔键写入（带类型检查）。
bool read_number(const JValue& v, const std::string& ctx, double lo, double hi, double& out,
                 std::string* err) {
  if (!v.is_number()) {
    if (err) *err = ctx + ": expected number";
    return false;
  }
  if (v.num < lo || v.num > hi) {
    if (err) *err = ctx + ": value out of range [" + std::to_string(lo) + ", " +
                    std::to_string(hi) + "]";
    return false;
  }
  out = v.num;
  return true;
}

bool read_uint(const JValue& v, const std::string& ctx, uint32_t lo, uint32_t hi, uint32_t& out,
               std::string* err) {
  double d = 0.0;
  if (!read_number(v, ctx, static_cast<double>(lo), static_cast<double>(hi), d, err)) return false;
  out = static_cast<uint32_t>(std::llround(d));
  return true;
}

bool read_bool(const JValue& v, const std::string& ctx, bool& out, std::string* err) {
  if (!v.is_bool()) {
    if (err) *err = ctx + ": expected boolean";
    return false;
  }
  out = v.b;
  return true;
}

bool read_enum(const JValue& v, const std::string& ctx, std::string& out, std::string* err) {
  if (!v.is_string()) {
    if (err) *err = ctx + ": expected string";
    return false;
  }
  out = v.str;
  return true;
}

// 把 object 中的键覆盖进 preset；会话键（width/height/pipeline）写进 runtime 类字段。
// 返回值 flags 记录覆盖了哪些字段（用于“实际覆盖”报告）。
constexpr uint32_t kOvRender = 1u << 0, kOvSpp = 1u << 1, kOvBounces = 1u << 2,
                   kOvMip = 1u << 3, kOvAniso = 1u << 4, kOvAtrous = 1u << 5,
                   kOvBloom = 1u << 6, kOvDof = 1u << 7, kOvCa = 1u << 8, kOvTaa = 1u << 9,
                   kOvTonemap = 1u << 10, kOvWidth = 1u << 11, kOvHeight = 1u << 12,
                   kOvPipeline = 1u << 13, kOvHistory = 1u << 14;

bool apply_object(const JValue& obj, const std::string& ctx, QualityPreset& p, uint32_t& touched,
                  std::string* err) {
  if (!obj.is_object()) {
    if (err) *err = ctx + ": expected object";
    return false;
  }
  for (const auto& [key, val] : obj.obj) {
    const std::string kctx = ctx + "." + key;
    if (key == "render_scale") {
      double d = 0.0;
      if (!read_number(val, kctx, 0.25, 2.0, d, err)) return false;
      p.render_scale = static_cast<float>(d);
      touched |= kOvRender;
    } else if (key == "spp") {
      if (!read_uint(val, kctx, 1, 64, p.spp, err)) return false;
      touched |= kOvSpp;
    } else if (key == "max_bounces") {
      if (!read_uint(val, kctx, 0, 16, p.max_bounces, err)) return false;
      touched |= kOvBounces;
    } else if (key == "mip_bias") {
      double d = 0.0;
      if (!read_number(val, kctx, -8.0, 8.0, d, err)) return false;
      p.mip_bias = static_cast<float>(d);
      touched |= kOvMip;
    } else if (key == "max_anisotropy") {
      double d = 0.0;
      if (!read_number(val, kctx, 1.0, 16.0, d, err)) return false;
      p.max_anisotropy = static_cast<float>(d);
      touched |= kOvAniso;
    } else if (key == "atrous_iterations") {
      if (!read_uint(val, kctx, 0, 8, p.atrous_iterations, err)) return false;
      touched |= kOvAtrous;
    } else if (key == "bloom") {
      if (!read_bool(val, kctx, p.bloom, err)) return false;
      touched |= kOvBloom;
    } else if (key == "dof") {
      if (!read_bool(val, kctx, p.dof, err)) return false;
      touched |= kOvDof;
    } else if (key == "chromatic_aberration") {
      if (!read_bool(val, kctx, p.chromatic_aberration, err)) return false;
      touched |= kOvCa;
    } else if (key == "taa_mode") {
      std::string s;
      if (!read_enum(val, kctx, s, err)) return false;
      const auto mode = parse_taa_mode(s);
      if (!mode) {
        if (err) *err = kctx + ": unknown taa_mode \"" + s + "\"";
        return false;
      }
      p.taa_mode = *mode;
      touched |= kOvTaa;
    } else if (key == "tonemap") {
      std::string s;
      if (!read_enum(val, kctx, s, err)) return false;
      const auto op = parse_tonemap_op(s);
      if (!op) {
        if (err) *err = kctx + ": unknown tonemap \"" + s + "\"";
        return false;
      }
      p.tonemap = *op;
      touched |= kOvTonemap;
    } else if (key == "width") {
      if (!read_uint(val, kctx, 1, 16384, p.width, err)) return false;
      touched |= kOvWidth;
    } else if (key == "height") {
      if (!read_uint(val, kctx, 1, 16384, p.height, err)) return false;
      touched |= kOvHeight;
    } else if (key == "pipeline") {
      std::string s;
      if (!read_enum(val, kctx, s, err)) return false;
      const auto kind = parse_pipeline_kind(s);
      if (!kind) {
        if (err) *err = kctx + ": unknown pipeline \"" + s + "\"";
        return false;
      }
      p.pipeline = *kind;
      touched |= kOvPipeline;
    } else if (key == "taa_history_frames") {
      if (!read_uint(val, kctx, 0, 64, p.taa_history_frames, err)) return false;
      touched |= kOvHistory;
    } else if (key == "budget_min_ms" || key == "budget_max_ms" ||
               key == "description" || key == "note") {
      // 预算/说明字段：JSON 中保留做文档，运行时预算以表为准（未覆盖则忽略）。
    } else {
      if (err) *err = kctx + ": unknown key";
      return false;
    }
  }
  return true;
}

}  // namespace

// ================================================================== Manager
void QualityPresetManager::reset_table() { table_ = make_builtin_table(); }

void QualityPresetManager::init(QualityLevel level) {
  reset_table();
  level_ = level;
  current_ = table_.levels[level_index(level)];
  pending_dirty_ = kDirtyAll;  // 首帧：所有资源都还没建
  last_dirty_reason_ = kDirtyAll;
}

std::optional<std::string> QualityPresetManager::load_json_file(const std::string& path,
                                                                std::string* err) {
  std::error_code ec;
  if (!std::filesystem::exists(path, ec)) return std::nullopt;  // 文件不存在 = 未覆盖
  std::ifstream in(path, std::ios::binary);
  if (!in) {
    if (err) *err = "cannot open " + path;
    return std::nullopt;
  }
  std::ostringstream ss;
  ss << in.rdbuf();
  return apply_json_text(ss.str(), path, err);
}

std::optional<std::string> QualityPresetManager::apply_json_text(std::string_view text,
                                                                 std::string_view source,
                                                                 std::string* err) {
  if (err) err->clear();
  JValue root;
  std::string parse_err;
  JsonParser parser(text, &parse_err);
  if (!parser.parse(root)) {
    if (err) *err = std::string(source) + ": " + parse_err;
    return std::nullopt;
  }
  if (!root.is_object()) {
    if (err) *err = std::string(source) + ": root must be an object";
    return std::nullopt;
  }

  // 先在副本上应用，全部成功才提交（避免半覆盖）。
  PresetTable next = table_;
  std::vector<std::string> notes;
  std::string default_level;

  for (const auto& [key, val] : root.obj) {
    if (key == "schema") {
      if (!val.is_number() || val.num != 1.0) {
        if (err) *err = std::string(source) + ": unsupported schema (expected 1)";
        return std::nullopt;
      }
    } else if (key == "description" || key == "note" || key == "budget_anchor") {
      continue;
    } else if (key == "runtime_default" || key == "runtime") {
      // 会话参数应用到全部三档（档位自身的 width/height/pipeline 在运行时被 CLI 覆盖）。
      uint32_t touched = 0;
      for (size_t i = 0; i < kQualityLevelCount; ++i) {
        QualityPreset tmp = next.levels[i];
        if (!apply_object(val, std::string(source) + "." + std::string(key), tmp, touched,
                          err)) {
          return std::nullopt;
        }
        next.levels[i] = tmp;
      }
      notes.push_back(std::string(key) + " applied");
    } else if (key == "presets") {
      if (!val.is_object()) {
        if (err) *err = std::string(source) + ".presets: expected object";
        return std::nullopt;
      }
      for (const auto& [name, pval] : val.obj) {
        if (name == "default") {
          if (!read_enum(pval, std::string(source) + ".presets.default", default_level, err)) {
            return std::nullopt;
          }
          continue;
        }
        const auto level = parse_quality_level(name);
        if (!level) {
          if (err) *err = std::string(source) + ".presets: unknown level \"" + name + "\"";
          return std::nullopt;
        }
        QualityPreset tmp = next.levels[level_index(*level)];
        uint32_t touched = 0;
        if (!apply_object(pval, std::string(source) + ".presets." + name, tmp, touched, err)) {
          return std::nullopt;
        }
        next.levels[level_index(*level)] = tmp;
        notes.push_back("presets." + name);
      }
    } else if (key == "overrides") {
      if (!val.is_array()) {
        if (err) *err = std::string(source) + ".overrides: expected array";
        return std::nullopt;
      }
      for (size_t i = 0; i < val.arr.size(); ++i) {
        const JValue& item = val.arr[i];
        const std::string ictx = std::string(source) + ".overrides[" + std::to_string(i) + "]";
        if (!item.is_object()) {
          if (err) *err = ictx + ": expected object";
          return std::nullopt;
        }
        const JValue* pname = item.find("preset");
        const JValue* values = item.find("values");
        std::string name;
        if (!pname || !read_enum(*pname, ictx + ".preset", name, err)) {
          if (err && err->empty()) *err = ictx + ".preset: missing";
          return std::nullopt;
        }
        const auto level = parse_quality_level(name);
        if (!level) {
          if (err) *err = ictx + ".preset: unknown level \"" + name + "\"";
          return std::nullopt;
        }
        if (!values) {
          if (err) *err = ictx + ".values: missing";
          return std::nullopt;
        }
        QualityPreset tmp = next.levels[level_index(*level)];
        uint32_t touched = 0;
        if (!apply_object(*values, ictx + ".values", tmp, touched, err)) return std::nullopt;
        next.levels[level_index(*level)] = tmp;
        notes.push_back("overrides[" + std::to_string(i) + "]→" + name);
      }
    } else if (const auto level = parse_quality_level(key)) {
      // 简写：顶层直接写 "low": {...}
      QualityPreset tmp = next.levels[level_index(*level)];
      uint32_t touched = 0;
      if (!apply_object(val, std::string(source) + "." + key, tmp, touched, err)) {
        return std::nullopt;
      }
      next.levels[level_index(*level)] = tmp;
      notes.push_back("top-level " + std::string(key));
    } else {
      if (err) *err = std::string(source) + ": unknown top-level key \"" + key + "\"";
      return std::nullopt;
    }
  }

  // 提交：保留当前会话参数（width/height/pipeline），只替换档位数值表。
  const QualityPreset session = current_;
  table_ = next;
  current_ = table_.levels[level_index(level_)];
  current_.width = session.width;
  current_.height = session.height;
  current_.pipeline = session.pipeline;
  current_.taa_history_frames = session.taa_history_frames;

  std::string report = std::string(source) + ": OK";
  for (const auto& n : notes) report += " | " + n;
  if (!default_level.empty()) {
    const auto lvl = parse_quality_level(default_level);
    if (lvl && *lvl != level_) {
      set_level(*lvl);
      report += std::string(" | default→") + to_string(*lvl);
    }
  }
  return report;
}

uint32_t QualityPresetManager::set_level(QualityLevel level) {
  QualityPreset next = table_.levels[level_index(level)];
  next.width = current_.width;
  next.height = current_.height;
  next.pipeline = current_.pipeline;
  next.taa_history_frames = current_.taa_history_frames;
  next.nee_samples = current_.nee_samples;
  next.vol_steps = current_.vol_steps;
  next.clearcoat = current_.clearcoat;
  next.clearcoat_scale = current_.clearcoat_scale;
  next.detail_bump = current_.detail_bump;
  next.detail_strength = current_.detail_strength;
  next.hd_textures = current_.hd_textures;
  next.bloom_strength = current_.bloom_strength;
  next.bloom_threshold = current_.bloom_threshold;
  next.ca_strength = current_.ca_strength;
  next.dof_fstop_override = current_.dof_fstop_override;
  next.dof_focus_override = current_.dof_focus_override;
  next.upscaler = current_.upscaler;
  next.sharpness = current_.sharpness;
  if (current_.upscaler != UpscalerMode::Off && current_.render_scale < 0.99f) {
    next.render_scale = std::min(next.render_scale, current_.render_scale);
  }
  const uint32_t flags = diff_dirty_flags(current_, next);
  level_ = level;
  current_ = next;
  if (flags != kDirtyNone) {
    pending_dirty_ |= flags;
    last_dirty_reason_ = static_cast<DirtyFlags>(flags);
  }
  return flags;
}

uint32_t QualityPresetManager::apply_custom_preset(const QualityPreset& custom) {
  const uint32_t flags = diff_dirty_flags(current_, custom);
  current_ = custom;
  pending_dirty_ |= flags;
  if (flags) last_dirty_reason_ = static_cast<DirtyFlags>(flags);
  return flags;
}

uint32_t QualityPresetManager::set_pipeline(PipelineKind kind) {
  QualityPreset next = current_;
  next.pipeline = kind;
  const uint32_t flags = diff_dirty_flags(current_, next);
  current_ = next;
  pending_dirty_ |= flags;
  if (flags) last_dirty_reason_ = static_cast<DirtyFlags>(flags);
  return flags;
}

uint32_t QualityPresetManager::set_output_extent(uint32_t width, uint32_t height) {
  QualityPreset next = current_;
  next.width = width ? width : current_.width;
  next.height = height ? height : current_.height;
  const uint32_t flags = diff_dirty_flags(current_, next);
  current_ = next;
  pending_dirty_ |= flags;
  if (flags) last_dirty_reason_ = static_cast<DirtyFlags>(flags);
  return flags;
}

uint32_t QualityPresetManager::consume_dirty() {
  const uint32_t flags = pending_dirty_;
  pending_dirty_ = kDirtyNone;
  return flags;
}

// ================================================================== 输出
namespace {

std::string fmt_float(float v) {
  char buf[32];
  std::snprintf(buf, sizeof(buf), "%.2f", static_cast<double>(v));
  return buf;
}

std::string fmt_mb(float v) {
  char buf[32];
  std::snprintf(buf, sizeof(buf), "%+.2f", static_cast<double>(v));
  return buf;
}

// JSON 合法数字：不带 '+' 号（"+1.00" 不是合法 JSON）。
std::string jfloat(float v) {
  char buf[32];
  std::snprintf(buf, sizeof(buf), "%.2f", static_cast<double>(v));
  return buf;
}

const char* jbool(bool b) { return b ? "true" : "false"; }

}  // namespace

std::string QualityPresetManager::to_json(bool pretty) const {
  std::ostringstream o;
  const std::string nl = pretty ? "\n" : "";
  const std::string in1 = pretty ? "  " : "";
  const std::string in2 = pretty ? "    " : "";
  const std::string in3 = pretty ? "      " : "";
  const std::string sp = pretty ? " " : "";

  o << "{" << nl;
  o << in1 << "\"schema\":" << sp << 1 << "," << nl;
  o << in1 << "\"budget_anchor\":" << sp
    << "\"RTX 4070 Ti, 1920x1080, 60fps (16.67 ms frame budget)\"," << nl;
  o << in1 << "\"default\":" << sp << "\"" << to_string(level_) << "\"," << nl;
  o << in1 << "\"runtime\":" << sp << "{" << nl;
  const RenderExtent ie = current_.internal_extent();
  o << in2 << "\"width\":" << sp << current_.width << "," << nl;
  o << in2 << "\"height\":" << sp << current_.height << "," << nl;
  o << in2 << "\"internal_width\":" << sp << ie.width << "," << nl;
  o << in2 << "\"internal_height\":" << sp << ie.height << "," << nl;
  o << in2 << "\"pipeline\":" << sp << "\"" << to_string(current_.pipeline) << "\"," << nl;
  o << in2 << "\"taa_history_frames\":" << sp << current_.taa_history_frames << "," << nl;
  o << in2 << "\"pending_dirty\":" << sp << "\"" << dirty_flags_to_string(pending_dirty_) << "\""
    << nl;
  o << in1 << "}," << nl;
  o << in1 << "\"presets\":" << sp << "{" << nl;

  for (size_t i = 0; i < kQualityLevelCount; ++i) {
    const QualityPreset& p = table_.levels[i];
    const RenderExtent e = p.internal_extent();
    o << in2 << "\"" << to_string(static_cast<QualityLevel>(i)) << "\":" << sp << "{" << nl;
    o << in3 << "\"render_scale\":" << sp << jfloat(p.render_scale) << "," << nl;
    o << in3 << "\"internal_resolution\":" << sp << "\"" << e.width << "x" << e.height << "\","
      << nl;
    o << in3 << "\"spp\":" << sp << p.spp << "," << nl;
    o << in3 << "\"max_bounces\":" << sp << p.max_bounces << "," << nl;
    o << in3 << "\"mip_bias\":" << sp << jfloat(p.mip_bias) << "," << nl;
    o << in3 << "\"max_anisotropy\":" << sp << jfloat(p.max_anisotropy) << "," << nl;
    o << in3 << "\"atrous_iterations\":" << sp << p.atrous_iterations << "," << nl;
    o << in3 << "\"bloom\":" << sp << jbool(p.bloom) << "," << nl;
    o << in3 << "\"dof\":" << sp << jbool(p.dof) << "," << nl;
    o << in3 << "\"chromatic_aberration\":" << sp << jbool(p.chromatic_aberration) << "," << nl;
    o << in3 << "\"taa_mode\":" << sp << "\"" << to_string(p.taa_mode) << "\"," << nl;
    o << in3 << "\"tonemap\":" << sp << "\"" << to_string(p.tonemap) << "\"," << nl;
    o << in3 << "\"budget_ms\":" << sp << "[" << jfloat(table_.budget_min_ms[i]) << ", "
      << jfloat(table_.budget_max_ms[i]) << "]" << nl;
    o << in2 << "}" << (i + 1 < kQualityLevelCount ? "," : "") << nl;
  }
  o << in1 << "}" << nl;
  o << "}";
  return o.str();
}

std::string QualityPresetManager::to_text_table() const {
  std::ostringstream o;
  o << "preset      scale  internal   spp  bounces  mip_bias  aniso  atrous  "
       "bloom  dof   ca    taa   tonemap  budget_ms\n";
  for (size_t i = 0; i < kQualityLevelCount; ++i) {
    const QualityPreset& p = table_.levels[i];
    const RenderExtent e = p.internal_extent();
    char line[256];
    const std::string internal = std::to_string(e.width) + "x" + std::to_string(e.height);
    std::snprintf(line, sizeof(line),
                  "%-8s%8s  %-9s %4u %8u %9s %6s %7u %6s %5s %5s %5s %8s  [%.1f, %.1f]\n",
                  to_string(static_cast<QualityLevel>(i)), fmt_float(p.render_scale).c_str(),
                  internal.c_str(), p.spp, p.max_bounces, fmt_mb(p.mip_bias).c_str(),
                  fmt_float(p.max_anisotropy).c_str(), p.atrous_iterations, jbool(p.bloom),
                  jbool(p.dof), jbool(p.chromatic_aberration), to_string(p.taa_mode),
                  to_string(p.tonemap), static_cast<double>(table_.budget_min_ms[i]),
                  static_cast<double>(table_.budget_max_ms[i]));
    o << line;
  }
  return o.str();
}

QualityPreset make_preset(QualityLevel level, uint32_t width, uint32_t height,
                          PipelineKind pipeline) {
  QualityPreset p = builtin_preset_table().levels[level_index(level)];
  if (width) p.width = width;
  if (height) p.height = height;
  p.pipeline = pipeline;
  return p;
}

}  // namespace vkpt::core
