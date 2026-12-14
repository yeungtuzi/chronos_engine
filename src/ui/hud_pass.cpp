#include "ui/hud_pass.hpp"

#include "ui/bitmap_font_8x12.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdarg>
#include <cstring>
#include <string>

namespace vkpt::ui {
namespace {

constexpr float kRowH = static_cast<float>(kFontLineHeight);  // 14 px（scale=1）
constexpr uint32_t kPad = 8;
constexpr uint32_t kBarChartH = 64;      // 柱状图区高度（scale=1）
constexpr float kChartMaxMs = 40.0f;     // 柱高上限（>33.33 基准线）

constexpr HudColor kPanel{0.06f, 0.07f, 0.09f, 0.72f};      // 半透明深色面板
constexpr HudColor kPanelEdge{0.55f, 0.75f, 1.0f, 0.35f};
constexpr HudColor kText{0.92f, 0.95f, 1.0f, 1.0f};
constexpr HudColor kTextDim{0.65f, 0.72f, 0.82f, 1.0f};
constexpr HudColor kAccent{0.45f, 0.95f, 1.0f, 1.0f};
constexpr HudColor kGreen{0.30f, 0.95f, 0.42f, 0.95f};
constexpr HudColor kYellow{0.98f, 0.84f, 0.25f, 0.95f};
constexpr HudColor kBarOk{0.35f, 0.80f, 1.0f, 0.95f};
constexpr HudColor kBarWarn{0.98f, 0.70f, 0.25f, 0.95f};
constexpr HudColor kBarBad{0.95f, 0.35f, 0.35f, 0.95f};

}  // namespace

// ------------------------------------------------------------------ FrameStats
void FrameStats::reset() {
  ring_.clear();
  head_ = 0;
  count_ = 0;
  frames_ = 0;
  sum_ms_ = 0.0;
  min_ms_ = 1e30;
  max_ms_ = 0.0;
  smoothed_ms_ = 0.0;
  smoothed_fps_ = 0.0;
}

void FrameStats::add(double frame_ms) {
  if (!(frame_ms > 0.0) || !std::isfinite(frame_ms)) frame_ms = 1e-3;
  if (count_ < kWindow) {
    ring_.push_back(frame_ms);
    ++count_;
  } else {
    ring_[head_] = frame_ms;
    head_ = (head_ + 1) % kWindow;
  }
  ++frames_;
  sum_ms_ += frame_ms;
  min_ms_ = std::min(min_ms_, frame_ms);
  max_ms_ = std::max(max_ms_, frame_ms);
  // EMA α≈0.1：≈10 帧时间常数，读数不跳但能跟住档位切换。
  if (frames_ == 1) {
    smoothed_ms_ = frame_ms;
  } else {
    smoothed_ms_ = smoothed_ms_ * 0.9 + frame_ms * 0.1;
  }
  smoothed_fps_ = (smoothed_ms_ > 1e-6) ? 1000.0 / smoothed_ms_ : 0.0;
}

double FrameStats::one_percent_low_fps() const {
  if (count_ == 0) return 0.0;
  std::vector<double> sorted(ring_.begin(), ring_.end());
  std::sort(sorted.begin(), sorted.end());  // 升序：最快在前、最慢在末尾
  const size_t n = sorted.size();
  const size_t k = std::max<size_t>(1, n / 100);
  // 1% low = 最慢 1% 帧（升序末尾 k 个）平均帧时的倒数。
  double sum = 0.0;
  for (size_t i = n - k; i < n; ++i) sum += sorted[i];
  const double ms = sum / static_cast<double>(k);
  return ms > 1e-6 ? 1000.0 / ms : 0.0;
}

std::vector<double> FrameStats::window() const {
  std::vector<double> out;
  const size_t take = std::min<size_t>(count_, kHudHistogramFrames);
  out.reserve(take);
  if (count_ >= kWindow) {
    const size_t start = (head_ + kWindow - take) % kWindow;
    for (size_t i = 0; i < take; ++i) out.push_back(ring_[(start + i) % kWindow]);
  } else {
    const size_t start = ring_.size() - take;
    for (size_t i = 0; i < take; ++i) out.push_back(ring_[start + i]);
  }
  return out;
}

double FrameStats::mean_ms() const {
  return frames_ ? sum_ms_ / static_cast<double>(frames_) : 0.0;
}

double FrameStats::min_ms() const { return frames_ ? min_ms_ : 0.0; }

double FrameStats::max_ms() const { return frames_ ? max_ms_ : 0.0; }

double FrameStats::percentile_ms(double pct) const {
  if (count_ == 0) return 0.0;
  std::vector<double> sorted(ring_.begin(), ring_.end());
  std::sort(sorted.begin(), sorted.end());
  double p = pct;
  if (p > 1.0) p /= 100.0;
  p = std::clamp(p, 0.0, 1.0);
  size_t idx = static_cast<size_t>(std::ceil(p * static_cast<double>(sorted.size()))) ;
  idx = idx == 0 ? 0 : idx - 1;
  return sorted[std::min(idx, sorted.size() - 1)];
}

// ------------------------------------------------------------------ helpers
bool hud_enabled_from_string(const std::string& s, bool* out) {
  if (!out) return false;
  if (s == "on" || s == "1" || s == "true") {
    *out = true;
    return true;
  }
  if (s == "off" || s == "0" || s == "false") {
    *out = false;
    return true;
  }
  return false;
}

void fill_hud_runtime(HudRuntime& rt, const core::QualityPresetManager& presets,
                      const std::string& device_name, const std::string& backend,
                      const std::string& pipeline, const FrameStats& stats, bool denoise_on,
                      bool hud_visible) {
  rt.device_name = device_name;
  rt.backend = backend;
  rt.pipeline = pipeline;
  rt.level = presets.level();
  rt.preset = presets.current();
  rt.denoise_on = denoise_on;
  rt.hud_visible = hud_visible;
  rt.fps = stats.smoothed_fps();
  rt.frame_ms = stats.smoothed_frame_ms();
  rt.one_percent_low_fps = stats.one_percent_low_fps();
}

// ------------------------------------------------------------------ HudPass
void HudPass::push_rect(HudVertexList& out, float x, float y, float w, float h, HudColor c) const {
  if (w <= 0.0f || h <= 0.0f) return;
  const float x1 = x + w;
  const float y1 = y + h;
  // uv (-1,-1) = 纯色哨兵（hud.frag:18 以 v_uv.x >= 0 区分字体/纯色图元）。
  auto v = [&](float px, float py) { return HudVertex{px, py, -1.0f, -1.0f, c.r, c.g, c.b, c.a}; };
  const HudVertex a = v(x, y), b = v(x1, y), cc = v(x1, y1);
  const HudVertex d = v(x, y), e = v(x1, y1), f = v(x, y1);
  out.vertices.insert(out.vertices.end(), {a, b, cc, d, e, f});
}

void HudPass::build_font_atlas(uint8_t* out_r8) {
  const uint32_t cw = kFontGlyphW;
  const uint32_t ch = kFontGlyphH;
  std::memset(out_r8, 0, static_cast<size_t>(atlas_width()) * atlas_height());
  for (uint32_t g = 0; g < kFontCharCount; ++g) {
    const uint32_t gx = (g % 16u) * cw;
    const uint32_t gy = (g / 16u) * ch;
    for (uint32_t y = 0; y < ch; ++y) {
      const uint8_t bits = kBitmapFont8x12[g][y];
      for (uint32_t x = 0; x < cw; ++x) {
        if (bits & (0x80u >> x)) {
          out_r8[static_cast<size_t>(gy + y) * atlas_width() + gx + x] = 255;
        }
      }
    }
  }
}

std::vector<HudPass::HudDrawCmd> HudPass::build_draw_list(const HudVertexList& list) {
  std::vector<HudDrawCmd> cmds;
  if (list.vertices.empty()) return cmds;
  size_t i = 0;
  while (i < list.vertices.size()) {
    const HudVertex& v0 = list.vertices[i];
    const HudPrimMode mode = (v0.u < 0.0f) ? HudPrimMode::Solid : HudPrimMode::Font;
    HudDrawCmd cmd{};
    cmd.first_vertex = static_cast<uint32_t>(i);
    cmd.mode = mode;
    cmd.r = v0.r;
    cmd.g = v0.g;
    cmd.b = v0.b;
    cmd.a = v0.a;
    constexpr float kEps = 1e-4f;
    while (i + 2 < list.vertices.size()) {
      const HudVertex& a = list.vertices[i];
      const HudVertex& b = list.vertices[i + 1];
      const HudVertex& c = list.vertices[i + 2];
      const HudPrimMode m = (a.u < 0.0f) ? HudPrimMode::Solid : HudPrimMode::Font;
      const bool same = m == mode && std::fabs(a.r - cmd.r) < kEps && std::fabs(a.g - cmd.g) < kEps &&
                        std::fabs(a.b - cmd.b) < kEps && std::fabs(a.a - cmd.a) < kEps;
      if (!same) break;
      // 字体三角形带真实 UV（保留 a/b/c 各自的采样坐标）
      (void)b;
      (void)c;
      i += 3;
      cmd.vertex_count += 3;
    }
    if (cmd.vertex_count == 0) ++i;
    cmds.push_back(cmd);
  }
  return cmds;
}

namespace {

// 一行文字：字形按 scale 整数倍放大（点阵字放大保持硬边，截图可读）。
void push_text(HudVertexList& out, float x, float y, const std::string& text, float scale,
               HudColor c) {
  const float gx = static_cast<float>(kFontGlyphW) * scale;
  float cx = x;
  for (char chr : text) {
    const uint8_t* rows = glyph_rows(chr);
    if (rows) {
      for (uint32_t r = 0; r < kFontGlyphH; ++r) {
        const uint8_t bits = rows[r];
        if (!bits) continue;
        // 连续像素合并成一个矩形，减少顶点数。
        uint32_t x0 = 0;
        while (x0 < kFontGlyphW) {
          if (bits & (0x80u >> x0)) {
            uint32_t x1 = x0;
            while (x1 < kFontGlyphW && (bits & (0x80u >> x1))) ++x1;
            // 连续像素段 → 一个矩形（与 push_rect 等价，但免去一次函数调用）。
            const float rx = cx + static_cast<float>(x0) * scale;
            const float ry = y + static_cast<float>(r) * scale;
            const float rw = static_cast<float>(x1 - x0) * scale;
            // 图集 UV：cell = (g%16, g/16)，段 [x0,x1)×行 r 子矩形；g 映射与
            // build_font_atlas（:160-168）及 glyph_rows（bitmap_font_8x12.hpp:114-118）一致。
            const uint32_t g = static_cast<uint32_t>(chr) - kFontFirstChar;
            const float au0 = static_cast<float>((g % 16u) * kFontGlyphW + x0) /
                              static_cast<float>(HudPass::atlas_width());
            const float au1 = static_cast<float>((g % 16u) * kFontGlyphW + x1) /
                              static_cast<float>(HudPass::atlas_width());
            const float av0 = static_cast<float>((g / 16u) * kFontGlyphH + r) /
                              static_cast<float>(HudPass::atlas_height());
            const float av1 = av0 + 1.0f / static_cast<float>(HudPass::atlas_height());
            const HudVertex a{rx, ry, au0, av0, c.r, c.g, c.b, c.a};
            const HudVertex b{rx + rw, ry, au1, av0, c.r, c.g, c.b, c.a};
            const HudVertex cc{rx + rw, ry + scale, au1, av1, c.r, c.g, c.b, c.a};
            const HudVertex d{rx, ry, au0, av0, c.r, c.g, c.b, c.a};
            const HudVertex e{rx + rw, ry + scale, au1, av1, c.r, c.g, c.b, c.a};
            const HudVertex f{rx, ry + scale, au0, av1, c.r, c.g, c.b, c.a};
            out.vertices.insert(out.vertices.end(), {a, b, cc, d, e, f});
            x0 = x1;
          } else {
            ++x0;
          }
        }
      }
    }
    cx += gx;
  }
}

std::string fmt(const char* f, ...) {
  char buf[512];
  va_list ap;
  va_start(ap, f);
  std::vsnprintf(buf, sizeof(buf), f, ap);
  va_end(ap);
  return std::string(buf);
}

void rasterize_list(const HudVertexList& list, uint8_t* rgb8, uint32_t w, uint32_t h,
                    uint32_t stride_px) {
  for (size_t i = 0; i + 2 < list.vertices.size(); i += 3) {
    const HudVertex& a = list.vertices[i];
    const HudVertex& b = list.vertices[i + 1];
    const HudVertex& c = list.vertices[i + 2];
    const float minx = std::min({a.x, b.x, c.x});
    const float maxx = std::max({a.x, b.x, c.x});
    const float miny = std::min({a.y, b.y, c.y});
    const float maxy = std::max({a.y, b.y, c.y});
    const int x0 = std::max(0, static_cast<int>(std::floor(minx)));
    const int x1 = std::min(static_cast<int>(w) - 1, static_cast<int>(std::ceil(maxx)) - 1);
    const int y0 = std::max(0, static_cast<int>(std::floor(miny)));
    const int y1 = std::min(static_cast<int>(h) - 1, static_cast<int>(std::ceil(maxy)) - 1);
    if (x0 > x1 || y0 > y1) continue;
    const float area = (b.x - a.x) * (c.y - a.y) - (c.x - a.x) * (b.y - a.y);
    if (std::fabs(area) < 1e-6f) continue;
    const float inv = 1.0f / area;
    for (int y = y0; y <= y1; ++y) {
      for (int x = x0; x <= x1; ++x) {
        const float px = static_cast<float>(x) + 0.5f;
        const float py = static_cast<float>(y) + 0.5f;
        const float w0 = ((b.x - px) * (c.y - py) - (c.x - px) * (b.y - py)) * inv;
        const float w1 = ((c.x - px) * (a.y - py) - (a.x - px) * (c.y - py)) * inv;
        const float w2 = 1.0f - w0 - w1;
        if (w0 < -1e-4f || w1 < -1e-4f || w2 < -1e-4f) continue;
        const float alpha = std::clamp(a.a, 0.0f, 1.0f);
        const float cr = std::clamp(a.r * 255.0f, 0.0f, 255.0f);
        const float cg = std::clamp(a.g * 255.0f, 0.0f, 255.0f);
        const float cb = std::clamp(a.b * 255.0f, 0.0f, 255.0f);
        uint8_t* px_out = rgb8 + (static_cast<size_t>(y) * stride_px + static_cast<size_t>(x)) * 3u;
        px_out[0] = static_cast<uint8_t>(std::lround(px_out[0] * (1.0f - alpha) + cr * alpha));
        px_out[1] = static_cast<uint8_t>(std::lround(px_out[1] * (1.0f - alpha) + cg * alpha));
        px_out[2] = static_cast<uint8_t>(std::lround(px_out[2] * (1.0f - alpha) + cb * alpha));
      }
    }
  }
}

}  // namespace

HudVertexList HudPass::build_vertices(const HudRuntime& rt, uint32_t viewport_w,
                                      uint32_t viewport_h, uint32_t scale) const {
  HudVertexList out{};
  out.draw_width = viewport_w;
  out.draw_height = viewport_h;
  if (scale == 0) scale = 1;

  const float s = static_cast<float>(scale);
  const float row = kRowH * s;
  const float pad = static_cast<float>(kPad) * s;

  // ---- 行内容（精简版：设备/后端、管线、档位+参数、FPS/p99、分阶段、时间轴+循环、操作提示）
  std::string lines[24];
  HudColor line_colors[24];
  uint32_t n = 0;
  auto add = [&](const std::string& t, HudColor c) {
    if (n < 24) {
      lines[n] = t;
      line_colors[n] = c;
      ++n;
    }
  };

  add(fmt("\"%s\"", rt.device_name.c_str()), kText);
  add(fmt("%s | %s | %s | %s | %s%s", rt.backend.c_str(), rt.pipeline.c_str(),
          rt.present_mode.c_str(), rt.color_space.c_str(),
          rt.is_hdr ? fmt(" %.0fnits | ", static_cast<double>(rt.hdr_peak_nits)).c_str() : "",
          rt.stage_valid ? "HW Timestamp" : "CPU Timing"),
      rt.is_hdr ? kAccent : kTextDim);
  const char* lvl = core::to_string(rt.level);
  const auto ie = rt.preset.internal_extent();
  // 档位行：当前档高亮（accent），另两档暗色。
  {
    std::string row_txt;
    row_txt = "[";
    row_txt += (rt.level == core::QualityLevel::Low) ? "1 LOW*" : "1 LOW ";
    row_txt += "][";
    row_txt += (rt.level == core::QualityLevel::Medium) ? "2 MED*" : "2 MED ";
    row_txt += "][";
    row_txt += (rt.level == core::QualityLevel::High) ? "3 HIGH*" : "3 HIGH ";
    row_txt += "]";
    row_txt += fmt("  upscaler=%s(sharp=%.2f) hd_tex=%s%s", rt.upscaler.c_str(),
                   static_cast<double>(rt.preset.sharpness),
                   rt.preset.hd_textures ? "on" : "off",
                   rt.frame_gen_2x ? "  FG:2x" : "");
    add(row_txt, kAccent);
  }
  if (rt.win_width > 0u && rt.win_height > 0u &&
      (rt.win_width != rt.preset.width || rt.win_height != rt.preset.height)) {
    add(fmt("    preset=%s res=%ux%u->win=%ux%u(GPU) in=%ux%u(x%.2f) spp=%u b=%u nee=%u vol=%u",
            lvl, rt.preset.width, rt.preset.height, rt.win_width, rt.win_height, ie.width,
            ie.height, static_cast<double>(rt.preset.render_scale), rt.preset.spp,
            rt.preset.max_bounces, rt.preset.nee_samples, rt.preset.vol_steps),
        kText);
  } else {
    add(fmt("    preset=%s out=%ux%u in=%ux%u(x%.2f) spp=%u b=%u nee=%u vol=%u",
            lvl, rt.preset.width, rt.preset.height, ie.width, ie.height,
            static_cast<double>(rt.preset.render_scale), rt.preset.spp, rt.preset.max_bounces,
            rt.preset.nee_samples, rt.preset.vol_steps),
        kText);
  }
  add(fmt("    dn=%s(%u) aniso=%.0f mip=%+.1f bloom=%s cc=%s bump=%s dof=%s ca=%s",
          rt.denoise_on ? "on" : "off", rt.denoise_on ? rt.preset.atrous_iterations : 0u,
          static_cast<double>(rt.preset.max_anisotropy),
          static_cast<double>(rt.preset.mip_bias), rt.preset.bloom ? "on" : "off",
          rt.preset.clearcoat ? "on" : "off", rt.preset.detail_bump ? "on" : "off",
          rt.preset.dof ? "on" : "off", rt.preset.chromatic_aberration ? "on" : "off"),
      kText);
  if (rt.frame_gen_2x) {
    add(fmt("FPS %6.1f (real %5.1f)  frame %5.2f ms  1%%low %5.1f  p99 %5.2f ms",
            rt.fps, rt.fps * 0.5, rt.frame_ms, rt.one_percent_low_fps, rt.p99_frame_ms),
        kText);
  } else {
    add(fmt("FPS %6.1f  frame %6.2f ms  1%%low %6.1f  p99 %6.2f ms", rt.fps, rt.frame_ms,
            rt.one_percent_low_fps, rt.p99_frame_ms),
        kText);
  }
  if (rt.stage_valid) {
    add(fmt("GPU  Primary %.2f | PT %.2f | DN %.2f | Post %.2f ms", rt.stage_primary_ms,
            rt.stage_pathtrace_ms, rt.stage_denoise_ms, rt.stage_post_ms),
        kTextDim);
  } else {
    add(fmt("CPU  PT %.2f | DN %.2f | Post %.2f | IO %.2f ms", rt.stage_pathtrace_ms,
            rt.stage_denoise_ms, rt.stage_post_ms, rt.stage_io_ms),
        kTextDim);
  }
  add(fmt("t %7.2f / %7.2f s  loop=%s", rt.timeline_s, rt.timeline_total_s,
          rt.loop_playback ? "ON" : "OFF"),
      kText);

  // 用户可操作面：质量 / 分辨率 / 相机 / 超分 / HDR / 循环 / HUD / 退出
  std::string hint = "[1/2/3] Preset [F2] Res ";
  if (rt.camera_mode) {
    hint += "[Drag] Orbit [Wheel] Zoom [R] Cam ";
  } else {
    hint += "[Cam: Cine] ";
  }
  hint += "[G] Upscaler [I] FG [O] HDR/SDR [L] Loop ";
  hint += rt.hud_visible ? "[H] HUD " : "";
  hint += "[ESC] Quit";
  add(hint, kTextDim);

  std::string warn;
  if (!rt.warn.empty()) add("! " + rt.warn, kYellow);

  // ---- 面板尺寸
  uint32_t max_chars = 0;
  for (uint32_t i = 0; i < n; ++i) max_chars = std::max<uint32_t>(max_chars, lines[i].size());
  // kFontAdvance 以 1x 点阵像素计，故按 max_chars * kFontAdvance * scale 取宽。
  const float margin = pad * 0.5f * s;  // 面板距视口左上
  const float text_w = static_cast<float>(max_chars) * static_cast<float>(kFontAdvance) * s;
  const float panel_w =
      std::min(text_w + 2.0f * pad, static_cast<float>(viewport_w) - 2.0f * margin);
  const float chart_h = static_cast<float>(kBarChartH) * s;
  const float panel_h = pad + row * static_cast<float>(n) + chart_h + pad;
  out.panel_w = static_cast<uint32_t>(std::ceil(panel_w));
  out.panel_h = static_cast<uint32_t>(std::ceil(panel_h));

  const float x0 = margin;
  const float y0 = margin;
  auto rnd = [](float v) { return std::floor(v + 0.5f); };
  push_rect(out, rnd(x0), rnd(y0), rnd(panel_w), rnd(panel_h), kPanel);
  push_rect(out, rnd(x0), rnd(y0), rnd(panel_w), std::max(1.0f, s), kPanelEdge);

  float ty = y0 + pad;
  for (uint32_t i = 0; i < n; ++i) {
    push_text(out, x0 + pad, ty, lines[i], s, line_colors[i]);
    ty += row;
  }

  // ---- 120 帧帧时柱状图 + 16.67 / 33.33 基准线
  const float cx = x0 + pad;
  const float cy = ty;
  const float cw = panel_w - 2.0f * pad;
  push_rect(out, cx, cy, cw, chart_h, HudColor{0.02f, 0.03f, 0.05f, 0.55f});
  const float scale_y = chart_h / kChartMaxMs;
  const float y16 = std::floor(cy + chart_h - kHudBudget60Ms * scale_y + 0.5f);
  const float y33 = std::floor(cy + chart_h - kHudBudget30Ms * scale_y + 0.5f);
  push_rect(out, rnd(cx), y16, rnd(cw), std::max(1.0f, s), kGreen);
  push_rect(out, rnd(cx), y33, rnd(cw), std::max(1.0f, s), kYellow);
  // 基准线标签：右侧留出 5 字宽，压在各自线上方 1px（不压柱）。
  const float label_x = cx + cw - 5.0f * kFontAdvance * s;
  push_text(out, label_x, y16 - static_cast<float>(kFontGlyphH) * s - 1.0f * s, "16.67", s, kGreen);
  push_text(out, label_x, y33 - static_cast<float>(kFontGlyphH) * s - 1.0f * s, "33.33", s, kYellow);

  const auto hist = rt.history_ms;
  const uint32_t bars = static_cast<uint32_t>(
      std::min<size_t>(kHudHistogramFrames, hist.empty() ? 0u : hist.size()));
  if (bars > 0) {
    // 柱只占图表左侧，右侧给基准线标签留位。
    const float bars_w = cw - 5.5f * kFontAdvance * s;
    // 120 个槽位占 bars_w；已有样本贴右（最新帧在最右）。
    const float slot_w = bars_w / static_cast<float>(kHudHistogramFrames);
    for (uint32_t i = 0; i < bars; ++i) {
      const double ms = hist[hist.size() - bars + i];
      const float hgt = static_cast<float>(
          std::clamp(ms / kChartMaxMs, 0.0, 1.0) * static_cast<double>(chart_h));
      const HudColor c = (ms <= static_cast<double>(kHudBudget60Ms))
                             ? kBarOk
                             : ((ms <= static_cast<double>(kHudBudget30Ms)) ? kBarWarn : kBarBad);
      const float bx = cx + static_cast<float>(kHudHistogramFrames - bars + i) * slot_w;
      // 槽内收 1px 缝，保证柱与柱之间可区分。
      push_rect(out, bx, cy + chart_h - hgt, std::max(1.0f, slot_w - 1.0f * s), hgt, c);
    }
  }
  return out;
}

bool HudPass::rasterize(uint8_t* rgb8, uint32_t w, uint32_t h, uint32_t stride_px,
                        const HudRuntime& rt, uint32_t scale) const {
  if (!rgb8 || w == 0 || h == 0) return false;
  const HudVertexList list = build_vertices(rt, w, h, scale);
  if (list.vertices.empty()) return false;
  rasterize_list(list, rgb8, w, h, stride_px == 0 ? w : stride_px);
  return true;
}

}  // namespace vkpt::ui
