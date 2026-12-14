// look.hpp — 离线成片显示变换（AgX + AgX - Medium High Contrast + 曝光 + 编码增益）的 CPU 实现。
//
// 契约来源：assets/pipedream/look.json（tools/gen_look_luts.py 用 Blender 自带 OCIO config 烘焙）。
// Vulkan post shader 用同一个 LookGpuParams + AgX 3D LUT + 1D 曲线表实现，见
// shaders/include/look.glsl 的对应函数。
//
// 链（与 OCIO config.ocio：display "sRGB" + view "AgX" 的 AgX Base sRGB 一致）：
//   1. 曝光          c *= exposure_scale（= 2^exposure_ev，离线烘进 blend 的 -2 EV）
//   2. Rec.709 -> Linear FilmLight E-Gamut（AgX 的 chroma inset 在 LUT 内）
//   3. 每通道 lg2 归一：tg = (log2(c) - shaper.min) / (shaper.max - shaper.min)
//        （OCIO AllocationTransform lg2, vars [-12.47393, 12.5260688117]）
//   4. AgX formation 3D LUT（AgX_Base_sRGB.cube，57^3，三线性/四面体插值）
//      -> pow 2.4，得到显示线性 Rec.709
//      精度：对 0.001..10 的灰度，与 Blender/OCIO（--factory-startup + AgX，look=None）逐点
//      一致到 0.002（8-bit 量化误差以内）。
//   5. look "AgX - Medium High Contrast"：离线数据给出的模型（display-referred，逐通道）：
//        y = 0.2 * lu(e(y0)) + 0.8 * y0            （e = filmic_to_0-85，lu = filmic_to_0-70）
//      其中 y0 是上一步的显示线性值。两条曲线（spi1d）使用 OCIO 语义（幂 2.2 编码空间内的标量
//      曲线）；混合系数 0.2/0.8 由离线帧（120p 样片 t=8.5 s 与 t=45.3 s）与实时 HDR 逐对拟合得出，
//      见 tools/check_look.py。用 Blender/OCIO 直接探针时该 look 在 1D 灰度上不是良定义的
//      （16-bit 半浮点像素在低亮度处被钳到 0），因此不能作为 look 的标定源。
//   6. sRGB（OCIO 复合函数）-> 显示参考值；再乘 encode_gain（成片编码端 1:0.91:1）。
#pragma once

#include "scene/pd_asset.hpp"
#include "shared/math_types.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <cstdint>
#include <vector>

namespace vkpt::shared {

// GPU 友好的标量常数（post shader 用同一组值）。
struct LookGpuParams {
  float exposure_scale = 1.0f;    // 2^exposure_ev
  float shaper_min = -12.47393f;
  float shaper_max = 12.5260688117f;
  float shaper_scale = 0.004f;    // 1 / (shaper_max - shaper_min)
  float look_mix = 0.2f;          // "对比度分量"混合系数（0 = 关闭 look）
  int32_t baked_grid = 0;         // 烘焙 AgX LUT 格点（0 = 未加载，退回参数化链）
  float baked_vmax = 4.0f;        // 域上界：u = sqrt(x / vmax) * (grid-1)
  float encode_gain[3] = {1.0f, 1.0f, 1.0f};
  int32_t lut_size = 0;
  int32_t use_look = 0;
};

// 标量曲线：按 OCIO spi1d 语义使用（屏幕参考值，幂 2.2 编码空间）。GPU 侧传 256 点表 + 域。
struct LookCurve {
  float from = 0.0f;
  float to = 1.0f;
  std::vector<float> v;

  float at(float x) const {
    if (v.size() < 2u || to <= from) return x;
    const float t = clampf((x - from) / (to - from), 0.0f, 1.0f);
    const float idx = t * static_cast<float>(v.size() - 1u);
    const uint32_t i0 = static_cast<uint32_t>(idx);
    const uint32_t i1 = std::min(i0 + 1u, static_cast<uint32_t>(v.size() - 1u));
    const float f = idx - static_cast<float>(i0);
    return v[i0] + (v[i1] - v[i0]) * f;
  }
};

struct LookMatrix {
  float m[3][3] = {{1, 0, 0}, {0, 1, 0}, {0, 0, 1}};  // 行主序
  Vec3 operator*(const Vec3& v) const {
    return {m[0][0] * v.x + m[0][1] * v.y + m[0][2] * v.z,
            m[1][0] * v.x + m[1][1] * v.y + m[1][2] * v.z,
            m[2][0] * v.x + m[2][1] * v.y + m[2][2] * v.z};
  }
};

// IEEE 754 binary16 -> float（baked AgX LUT 用 float16 存盘）。
inline float half_to_float(uint16_t h) {
  const uint32_t s = static_cast<uint32_t>(h & 0x8000u) << 16;
  const uint32_t e = (h >> 10) & 0x1Fu;
  const uint32_t m = h & 0x3FFu;
  uint32_t bits = 0;
  if (e == 0u) {
    if (m == 0u) {
      bits = s;
    } else {
      // subnormal
      float v = static_cast<float>(m) * 5.960464477539063e-8f;
      v = std::ldexp(v, -14);
      return (s ? -v : v);
    }
  } else if (e == 31u) {
    bits = s | 0x7F800000u | (m << 13);
  } else {
    bits = s | ((e + 112u) << 23) | (m << 13);
  }
  float out = 0.0f;
  std::memcpy(&out, &bits, sizeof(out));
  return out;
}

inline float look_srgb_encode(float c) {
  c = clampf(c, 0.0f, 1.0f);
  return c <= 0.0031308f ? c * 12.92f : 1.055f * std::pow(c, 1.0f / 2.4f) - 0.055f;
}
// OCIO 的 spi1d 使用 "幂 2.2 编码空间"：x^2.2 <-> x^(1/2.2)。
inline float look_pow22(float c) { return c <= 0.0f ? 0.0f : std::pow(c, 2.2f); }
inline float look_pow_inv22(float c) { return c <= 0.0f ? 0.0f : std::pow(c, 1.0f / 2.2f); }

class Look {
 public:
  void init_from(const scene::PdLookDesc& desc);
  void init_defaults();  // 旧行为：ACES

  bool ready() const { return ready_; }
  bool is_agx() const { return mode_ == Mode::Agx; }
  const LookGpuParams& gpu() const { return gpu_; }
  const std::vector<float>& agx_lut() const { return lut_; }
  const LookCurve& contrast_curve() const { return e_; }   // filmic_to_0-85
  const LookCurve& contrast_base() const { return lu_; }   // filmic_to_0-70

  // 场景线性 HDR -> 编码后的显示参考值 [0,1]。
  // linear_gain：标定系数，乘在**线性域、进 LUT 之前**（AgX 是压缩曲线，乘在 LUT 之后会改变
  // 曲线形状，所以只能在 LUT 之前）。由渲染器持有的标定参数传入，Look 自己不存曝光。
  Vec3 apply(const Vec3& hdr, float linear_gain = 1.0f) const;
  // 曝光 + AgX Log（LUT 输入），诊断用。
  Vec3 to_agx_log(const Vec3& hdr) const;
  // 旧行为（ACES，Narkowicz 2015）+ sRGB。
  static Vec3 aces(const Vec3& hdr);
  // 本文件链但去掉 encode_gain（标定探针用）。
  Vec3 tonemap_only(const Vec3& hdr) const;

  // 标定接口（开发期曝光扫描；非 CLI）。
  // 旧接口保留给非烘焙（参数化 OCIO）路径；烘焙路径下曝光/标定完全由调用方以 linear_gain 传入。
  void set_calibration(float exposure_ev, float scene_scale) {
    exposure_scale_ = std::exp2(exposure_ev);
    gpu_.exposure_scale = exposure_scale_;
    scene_scale_[0] = scene_scale_[1] = scene_scale_[2] = scene_scale;
  }
  float exposure_ev() const { return std::log2(std::max(exposure_scale_, 1e-9f)); }

 private:
  enum class Mode { Aces, Agx };
  Mode mode_ = Mode::Aces;
  bool ready_ = false;
  LookGpuParams gpu_{};
  LookMatrix rec709_to_egamut_;
  std::vector<float> lut_;  // size^3 * 3
  uint32_t lut_size_ = 0;
  LookCurve e_, lu_;
  float look_mix_ = 0.2f;
  float exposure_scale_ = 1.0f;
  float scene_scale_[3] = {1.0f, 1.0f, 1.0f};
  float encode_gain_[3] = {1.0f, 1.0f, 1.0f};

  // 烘焙 AgX LUT（assets/look/agx_baked_lut.bin）：唯一的 AgX 权威实现。
  // 域 u = sqrt(max(x,0)/vmax)*(N-1)，三线性插值，C 序 [b][g][r][channel]，值已编码为显示 sRGB。
  std::vector<float> baked_;
  uint32_t baked_grid_ = 0;
  float baked_vmax_ = 4.0f;

  float shaper_encode(float c) const {
    if (c <= 1e-30f) return 0.0f;
    return clampf((std::log2(c) - gpu_.shaper_min) * gpu_.shaper_scale, 0.0f, 1.0f);
  }
  Vec3 lookup3d(const Vec3& t) const;
 public:
  bool has_baked() const { return baked_grid_ >= 2u; }
  Vec3 sample_baked(const Vec3& linear) const;
  // 烘焙 AgX LUT 原始数据（grid^3*3 float，C 序 [b][g][r][channel]），供 GPU SSBO 上传。
  const std::vector<float>& baked_data() const { return baked_; }
 private:
  Vec3 formation(const Vec3& t_in) const;  // step 4（LUT + kw2 + pow 2.4），输出显示线性 Rec.709
};

inline void Look::init_defaults() {
  mode_ = Mode::Aces;
  ready_ = true;
  gpu_ = LookGpuParams{};
  encode_gain_[0] = encode_gain_[1] = encode_gain_[2] = 1.0f;
}

inline Vec3 Look::aces(const Vec3& hdr) {
  const Vec3 t = aces_tonemap(Vec3{std::max(0.0f, hdr.x), std::max(0.0f, hdr.y),
                                   std::max(0.0f, hdr.z)});
  return {look_srgb_encode(t.x), look_srgb_encode(t.y), look_srgb_encode(t.z)};
}

inline Vec3 Look::sample_baked(const Vec3& lin) const {
  const uint32_t n = baked_grid_;
  const float k = static_cast<float>(n - 1u) / std::sqrt(baked_vmax_);
  auto warp = [&](float v) { return std::sqrt(std::max(v, 0.0f)) * k; };
  const float fx = warp(lin.x), fy = warp(lin.y), fz = warp(lin.z);
  const uint32_t x0 = std::min(static_cast<uint32_t>(std::min(fx, static_cast<float>(n - 1u))), n - 2u);
  const uint32_t y0 = std::min(static_cast<uint32_t>(std::min(fy, static_cast<float>(n - 1u))), n - 2u);
  const uint32_t z0 = std::min(static_cast<uint32_t>(std::min(fz, static_cast<float>(n - 1u))), n - 2u);
  const float ax = clampf(fx - static_cast<float>(x0), 0.0f, 1.0f);
  const float ay = clampf(fy - static_cast<float>(y0), 0.0f, 1.0f);
  const float az = clampf(fz - static_cast<float>(z0), 0.0f, 1.0f);
  auto at = [&](uint32_t x, uint32_t y, uint32_t z) -> const float* {
    return &baked_[(((static_cast<size_t>(z) * n) + y) * n + x) * 3u];
  };
  Vec3 out{};
  for (int c = 0; c < 3; ++c) {
    const float c000 = at(x0, y0, z0)[c], c100 = at(x0 + 1, y0, z0)[c];
    const float c010 = at(x0, y0 + 1, z0)[c], c110 = at(x0 + 1, y0 + 1, z0)[c];
    const float c001 = at(x0, y0, z0 + 1)[c], c101 = at(x0 + 1, y0, z0 + 1)[c];
    const float c011 = at(x0, y0 + 1, z0 + 1)[c], c111 = at(x0 + 1, y0 + 1, z0 + 1)[c];
    const float c00 = c000 + (c100 - c000) * ax, c10 = c010 + (c110 - c010) * ax;
    const float c01 = c001 + (c101 - c001) * ax, c11 = c011 + (c111 - c011) * ax;
    const float c0 = c00 + (c10 - c00) * ay, c1 = c01 + (c11 - c01) * ay;
    (&out.x)[c] = c0 + (c1 - c0) * az;
  }
  return out;
}

inline void Look::init_from(const scene::PdLookDesc& d) {
  if (!d.loaded || !d.agx_cube.valid()) {
    init_defaults();
    return;
  }
  mode_ = Mode::Agx;
  ready_ = true;
  if (d.baked_lut.valid()) {
    baked_ = d.baked_lut.rgb;
    baked_grid_ = d.baked_lut.grid;
    baked_vmax_ = d.baked_lut.vmax;
    gpu_.baked_grid = static_cast<int32_t>(baked_grid_);
    gpu_.baked_vmax = baked_vmax_;
  }
  lut_ = d.agx_cube.rgb;
  lut_size_ = d.agx_cube.size;
  for (int r = 0; r < 3; ++r) {
    for (int c = 0; c < 3; ++c) rec709_to_egamut_.m[r][c] = d.matrix_rec709_to_egamut[r][c];
  }
  e_.from = d.contrast_curve.from[0];
  e_.to = d.contrast_curve.to[0];
  e_.v = d.contrast_curve.v;
  lu_.from = d.contrast_base.from[0];
  lu_.to = d.contrast_base.to[0];
  lu_.v = d.contrast_base.v;
  look_mix_ = d.look_mix;
  exposure_scale_ = std::exp2(d.exposure_ev);
  encode_gain_[0] = d.encode_gain.x;
  encode_gain_[1] = d.encode_gain.y;
  encode_gain_[2] = d.encode_gain.z;

  gpu_ = LookGpuParams{};
  // 上面的整体重置抹掉了 baked_grid/baked_vmax（:227-228 在重置之前执行），必须回填；
  // 否则 PostPass::init 见 grid=0 ⇒ LUT 缓冲仅 4B ⇒ 合成读全零（黑图根因）。
  if (d.baked_lut.valid()) {
    gpu_.baked_grid = static_cast<int32_t>(baked_grid_);
    gpu_.baked_vmax = baked_vmax_;
  }
  gpu_.exposure_scale = exposure_scale_;
  gpu_.shaper_min = d.shaper_min;
  gpu_.shaper_max = d.shaper_max;
  gpu_.shaper_scale = 1.0f / (d.shaper_max - d.shaper_min);
  gpu_.look_mix = look_mix_;
  gpu_.encode_gain[0] = encode_gain_[0];
  gpu_.encode_gain[1] = encode_gain_[1];
  gpu_.encode_gain[2] = encode_gain_[2];
  gpu_.lut_size = static_cast<int32_t>(lut_size_);
  gpu_.use_look = (e_.v.size() >= 2u && lu_.v.size() >= 2u && look_mix_ > 0.0f) ? 1 : 0;
}

inline Vec3 Look::lookup3d(const Vec3& t) const {
  const uint32_t n = lut_size_;
  if (n < 2u) return t;
  const float fx = clampf(t.x, 0.0f, 1.0f) * static_cast<float>(n - 1u);
  const float fy = clampf(t.y, 0.0f, 1.0f) * static_cast<float>(n - 1u);
  const float fz = clampf(t.z, 0.0f, 1.0f) * static_cast<float>(n - 1u);
  const uint32_t x0 = std::min(static_cast<uint32_t>(fx), n - 2u);
  const uint32_t y0 = std::min(static_cast<uint32_t>(fy), n - 2u);
  const uint32_t z0 = std::min(static_cast<uint32_t>(fz), n - 2u);
  const float ax = fx - static_cast<float>(x0), ay = fy - static_cast<float>(y0),
              az = fz - static_cast<float>(z0);
  auto at = [&](uint32_t x, uint32_t y, uint32_t z) -> const float* {
    const size_t i = ((static_cast<size_t>(z) * n + y) * n + x) * 3u;
    return &lut_[i];
  };
  Vec3 r{};
  for (int c = 0; c < 3; ++c) {
    const float c000 = at(x0, y0, z0)[c], c100 = at(x0 + 1, y0, z0)[c];
    const float c010 = at(x0, y0 + 1, z0)[c], c110 = at(x0 + 1, y0 + 1, z0)[c];
    const float c001 = at(x0, y0, z0 + 1)[c], c101 = at(x0 + 1, y0, z0 + 1)[c];
    const float c011 = at(x0, y0 + 1, z0 + 1)[c], c111 = at(x0 + 1, y0 + 1, z0 + 1)[c];
    const float c00 = c000 + (c100 - c000) * ax, c10 = c010 + (c110 - c010) * ax;
    const float c01 = c001 + (c101 - c001) * ax, c11 = c011 + (c111 - c011) * ax;
    const float c0 = c00 + (c10 - c00) * ay, c1 = c01 + (c11 - c01) * ay;
    (&r.x)[c] = c0 + (c1 - c0) * az;
  }
  return r;
}

inline Vec3 Look::formation(const Vec3& t_in) const {
  // 与 Blender/OCIO（--factory-startup，look=None）逐点一致到 ≤0.002 的版本：
  // 直接对 57^3 formation LUT 做三线性插值，再取 1/2.4（LUT 输出为幂 2.4 编码的显示线性）。
  const Vec3 k = lookup3d(t_in);
  return {std::pow(clampf(k.x, 0.0f, 1.0f), 2.4f), std::pow(clampf(k.y, 0.0f, 1.0f), 2.4f),
          std::pow(clampf(k.z, 0.0f, 1.0f), 2.4f)};
}

inline Vec3 Look::to_agx_log(const Vec3& hdr) const {
  const Vec3 e{hdr.x * exposure_scale_ * scene_scale_[0], hdr.y * exposure_scale_ * scene_scale_[1],
               hdr.z * exposure_scale_ * scene_scale_[2]};
  const Vec3 g = rec709_to_egamut_ * e;
  return {shaper_encode(g.x), shaper_encode(g.y), shaper_encode(g.z)};
}

inline Vec3 Look::tonemap_only(const Vec3& hdr) const {
  if (mode_ != Mode::Agx) return aces(hdr);
  const float g0 = encode_gain_[0], g1 = encode_gain_[1], g2 = encode_gain_[2];
  return apply({hdr.x / g0, hdr.y / g1, hdr.z / g2});
}

inline Vec3 Look::apply(const Vec3& hdr, float linear_gain) const {
  if (mode_ != Mode::Agx) return aces(hdr);
  if (baked_grid_ >= 2u) {
    // 烘焙 AgX（含 look 与 -2EV）：LUT 输入就是场景线性辐射，runtime_exposure = 1.0，
    // 只有标定增益乘在线性域。LUT 输出已是编码后的显示 sRGB。
    const Vec3 s = sample_baked(hdr * linear_gain);
    return {clampf(s.x * encode_gain_[0], 0.0f, 1.0f), clampf(s.y * encode_gain_[1], 0.0f, 1.0f),
            clampf(s.z * encode_gain_[2], 0.0f, 1.0f)};
  }
  const Vec3 t = to_agx_log(hdr);
  Vec3 lin = formation(t);  // 显示线性 Rec.709（AgX 输出）
  float ch[3] = {lin.x, lin.y, lin.z};
  if (gpu_.use_look) {
    // look：y = m * lu(e(y)) + (1-m) * y（e/lu 在幂 2.2 编码空间内）
    for (int c = 0; c < 3; ++c) {
      const float y = look_pow22(clampf(ch[c], 0.0f, 1.0f));
      const float contrast = look_pow_inv22(lu_.at(e_.at(y)));
      ch[c] = look_mix_ * clampf(contrast, 0.0f, 1.0f) + (1.0f - look_mix_) * clampf(y, 0.0f, 1.0f);
    }
  }
  return {clampf(look_srgb_encode(ch[0]) * encode_gain_[0], 0.0f, 1.0f),
          clampf(look_srgb_encode(ch[1]) * encode_gain_[1], 0.0f, 1.0f),
          clampf(look_srgb_encode(ch[2]) * encode_gain_[2], 0.0f, 1.0f)};
}

}  // namespace vkpt::shared
