// procedural_textures.cpp — 纹理生成实现。全部确定性（整数哈希噪声，无 <random> 平台差异）。
#include "scene/procedural_textures.hpp"

#include <cmath>
#include <cstring>
#include <string>
#include <type_traits>
#include <utility>

namespace vkpt::scene {
namespace {

inline uint32_t hash_u32(uint32_t x) {
  x ^= x >> 16;
  x *= 0x7feb352du;
  x ^= x >> 15;
  x *= 0x846ca68bu;
  x ^= x >> 16;
  return x;
}

// 二维晶格哈希 → [0,1)
inline float lattice_hash(int ix, int iy, uint32_t seed) {
  const uint32_t h = hash_u32(static_cast<uint32_t>(ix) * 0x9E3779B1u ^
                              hash_u32(static_cast<uint32_t>(iy) * 0x85EBCA77u ^ seed));
  return static_cast<float>(h & 0xFFFFFFu) / static_cast<float>(0x1000000u);
}

inline int wrap_mod(int v, int m) {
  const int r = v % m;
  return r < 0 ? r + m : r;
}

// 五次多项式插值（C2 连续，比三次更少条纹）。
inline float quintic(float t) { return t * t * t * (t * (t * 6.0f - 15.0f) + 10.0f); }

inline float mixf(float a, float b, float t) { return a + (b - a) * t; }

inline float smoothstepf(float e0, float e1, float x) {
  const float t = clampf((x - e0) / (e1 - e0), 0.0f, 1.0f);
  return t * t * (3.0f - 2.0f * t);
}

// 抗锯齿条纹：f 为相位（周期 1，允许负值），w 为像素在 f 中的步长。
// duty 为条纹占宽比例；返回像素窗口 [-w/2, +w/2] 内的占空比（w→0 退化为硬阈值，
// w≥1 退化为均值 duty），远景斜视角因此不会出现摩尔纹/闪烁。
float aa_stripe(float f, float duty, float w) {
  f = f - std::floor(f);
  const float s = 0.5f * duty;
  const float lo = 0.5f - s;
  const float hi = 0.5f + s;
  if (w <= 1e-5f) return (f >= lo && f < hi) ? 1.0f : 0.0f;
  float total = 0.0f;
  for (int k = -1; k <= 1; ++k) {
    // 第 k 个周期内的条纹区间与像素窗口求交。
    const float bl = f + static_cast<float>(k) + lo;
    const float bh = f + static_cast<float>(k) + hi;
    const float o_lo = fmaxf(bl, f - 0.5f * w);
    const float o_hi = fminf(bh, f + 0.5f * w);
    if (o_hi > o_lo) total += o_hi - o_lo;
  }
  return clampf(total / w, 0.0f, 1.0f);
}

}  // namespace

float value_noise(float x, float y, int period_x, int period_y, uint32_t seed) {
  const float fx = std::floor(x);
  const float fy = std::floor(y);
  const int ix = static_cast<int>(fx);
  const int iy = static_cast<int>(fy);
  const float tx = quintic(x - fx);
  const float ty = quintic(y - fy);
  const float v00 = lattice_hash(wrap_mod(ix, period_x), wrap_mod(iy, period_y), seed);
  const float v10 = lattice_hash(wrap_mod(ix + 1, period_x), wrap_mod(iy, period_y), seed);
  const float v01 = lattice_hash(wrap_mod(ix, period_x), wrap_mod(iy + 1, period_y), seed);
  const float v11 = lattice_hash(wrap_mod(ix + 1, period_x), wrap_mod(iy + 1, period_y), seed);
  return mixf(mixf(v00, v10, tx), mixf(v01, v11, tx), ty);
}

float fbm(float x, float y, int period, int octaves, uint32_t seed) {
  float sum = 0.0f;
  float amp = 0.5f;
  float norm = 0.0f;
  int p = period;
  float fx = x;
  float fy = y;
  for (int o = 0; o < octaves; ++o) {
    sum += amp * value_noise(fx, fy, p, p, seed + static_cast<uint32_t>(o) * 7919u);
    norm += amp;
    amp *= 0.5f;
    p *= 2;
    fx *= 2.0f;
    fy *= 2.0f;
  }
  return norm > 0.0f ? sum / norm : 0.0f;
}

// ---------------------------------------------------------------- 大理石（棋盘）
void generate_marble(uint32_t size, uint32_t seed, std::vector<float>* height,
                     std::vector<Vec3>* albedo, std::vector<float>* roughness) {
  const float S = static_cast<float>(size);
  height->assign(static_cast<size_t>(size) * size, 0.0f);
  albedo->assign(static_cast<size_t>(size) * size, Vec3{});
  roughness->assign(static_cast<size_t>(size) * size, 0.0f);

  const float tile = S * 0.5f;  // 2x2 棋盘块，每块 512
  const Vec3 light_base{0.82f, 0.80f, 0.76f};
  const Vec3 dark_base{0.045f, 0.048f, 0.055f};

  for (uint32_t y = 0; y < size; ++y) {
    for (uint32_t x = 0; x < size; ++x) {
      const float fx = static_cast<float>(x) + 0.5f;
      const float fy = static_cast<float>(y) + 0.5f;
      const int tx = static_cast<int>(std::floor(static_cast<float>(x) / tile));
      const int ty = static_cast<int>(std::floor(static_cast<float>(y) / tile));
      const bool even = ((tx + ty) & 1) == 0;

      // 每块独立噪声种子（平铺上无重复感）。
      const uint32_t cell_seed = seed ^ (static_cast<uint32_t>(tx) * 0x9E3779B1u) ^
                                 (static_cast<uint32_t>(ty) * 0x85EBCA77u);
      // 扭曲域的大理石纹：低频 fBm 驱动，周期取块宽，块内连续。
      const float warp = fbm(fx / tile * 4.0f, fy / tile * 4.0f, 4, 4, cell_seed);
      const float vein_phase = fx / S * 22.0f + fy / S * 7.0f + warp * 6.0f;
      const float vein = std::pow(1.0f - std::fabs(std::sin(vein_phase * kPi)), 12.0f);
      const float grain = fbm(fx / tile * 48.0f, fy / tile * 48.0f, 48, 3, cell_seed + 17u);

      // 板缝：块边 1.5px 暗线（无几何，靠贴图读出来）。
      const float dx = std::fmin(fx - static_cast<float>(tx) * tile, (static_cast<float>(tx) + 1.0f) * tile - fx);
      const float dy = std::fmin(fy - static_cast<float>(ty) * tile, (static_cast<float>(ty) + 1.0f) * tile - fy);
      const float seam = smoothstepf(0.5f, 2.0f, std::fmin(dx, dy));

      Vec3 col;
      float rough;
      if (even) {
        col = light_base * (0.92f + 0.16f * grain);
        col = lerp(col, Vec3{0.55f, 0.52f, 0.48f}, vein * 0.35f);
        rough = 0.10f + 0.06f * (1.0f - grain);
      } else {
        col = dark_base * (0.8f + 0.5f * grain);
        col = lerp(col, Vec3{0.38f, 0.34f, 0.30f}, vein * 0.75f);  // 金纹
        col = lerp(col, Vec3{0.30f, 0.31f, 0.34f}, vein * vein * 0.3f);
        rough = 0.11f + 0.08f * vein;
      }
      col = lerp(Vec3{0.02f, 0.02f, 0.02f}, col, seam);
      rough = mixf(0.55f, rough, seam);

      const float h = 0.5f + 0.35f * grain - 0.15f * vein;
      const size_t i = static_cast<size_t>(y) * size + x;
      (*height)[i] = h * (0.55f + 0.45f * seam) + seam * 0.1f;
      (*albedo)[i] = col;
      (*roughness)[i] = clampf(rough, 0.03f, 1.0f);
    }
  }
}

// ---------------------------------------------------------------- 砖石
void generate_brick(uint32_t size, uint32_t seed, std::vector<float>* height,
                    std::vector<Vec3>* albedo) {
  const float S = static_cast<float>(size);
  height->assign(static_cast<size_t>(size) * size, 0.0f);
  albedo->assign(static_cast<size_t>(size) * size, Vec3{});

  const int rows = 16;                       // 皮数：每皮 64px
  const int bricks_per_row = 8;              // 每皮 8 块：每块 128px
  const float row_h = S / static_cast<float>(rows);
  const float brick_w = S / static_cast<float>(bricks_per_row);
  const float mortar = 3.0f;                 // 灰缝宽（px）
  const float px = 1.0f / S;

  for (uint32_t y = 0; y < size; ++y) {
    const float fy = static_cast<float>(y) + 0.5f;
    const int ry = static_cast<int>(fy / row_h);
    const float offset = ((ry & 1) != 0) ? 0.5f * brick_w : 0.0f;  // 错缝
    for (uint32_t x = 0; x < size; ++x) {
      const float fx = static_cast<float>(x) + 0.5f;
      const float sx = fx + offset;
      const int bx = static_cast<int>(std::floor(sx / brick_w));
      const uint32_t cell_seed = seed ^ (static_cast<uint32_t>(ry) * 0x9E3779B1u) ^
                                 (static_cast<uint32_t>(bx % bricks_per_row) * 0x85EBCA77u);

      // 抗锯齿灰缝覆盖：砖色覆盖度 = (U 向砖宽覆盖) × (V 向皮高覆盖)；
      // px 为 1 像素在归一化坐标（以 tile 宽为 1）中的步长。
      const float cover_u = aa_stripe(sx / brick_w, 1.0f - mortar / brick_w, px);
      const float cover_v = aa_stripe(fy / row_h, 1.0f - mortar / row_h, px);
      const float brick_cov = cover_u * cover_v;

      const float n1 = value_noise(fx / S * 64.0f, fy / S * 64.0f, 64, 64, cell_seed);
      const float n2 = fbm(fx / S * 16.0f, fy / S * 16.0f, 16, 3, cell_seed + 3u);
      const Vec3 brick_col = Vec3{0.42f, 0.15f, 0.09f} * (0.75f + 0.5f * n2) +
                             Vec3{0.05f, 0.04f, 0.03f} * n1;
      const Vec3 mortar_col = Vec3{0.62f, 0.60f, 0.55f} * (0.85f + 0.2f * n1);
      const Vec3 col = lerp(mortar_col, brick_col, brick_cov);

      const float h = mixf(0.25f, 0.75f, brick_cov) + 0.2f * (brick_cov * (n1 - 0.5f));
      const size_t i = static_cast<size_t>(y) * size + x;
      (*height)[i] = h;
      (*albedo)[i] = col;
    }
  }
}

// ---------------------------------------------------------------- 拉丝金属
void generate_brushed_metal(uint32_t size, uint32_t seed, std::vector<float>* height,
                            std::vector<float>* roughness) {
  const float S = static_cast<float>(size);
  height->assign(static_cast<size_t>(size) * size, 0.0f);
  roughness->assign(static_cast<size_t>(size) * size, 0.0f);

  for (uint32_t y = 0; y < size; ++y) {
    const float fy = static_cast<float>(y) + 0.5f;
    for (uint32_t x = 0; x < size; ++x) {
      const float fx = static_cast<float>(x) + 0.5f;
      // 拉丝沿 U 方向：V 高频（每像素），U 低频（长丝）。
      const float thread = value_noise(fx / S * 6.0f, fy, 6, static_cast<int>(size), seed);
      const float streak = value_noise(fx / S * 2.0f, fy / S * 8.0f, 2, 8, seed + 5u);
      // 稀疏深划痕：1D 哈希阈值，落在少数几行。
      const int row = static_cast<int>(fy);
      const float scratch = lattice_hash(row, 0, seed + 91u);
      const bool has_scratch = scratch > 0.972f;
      const float scratch_depth = has_scratch ? 0.6f * (lattice_hash(row, 1, seed + 91u)) : 0.0f;
      // 抗锯齿：划痕是 1 像素宽的线，像素中心命中才计入（像素即像素，不额外模糊）。
      const float h = 0.5f + 0.35f * (thread - 0.5f) + 0.15f * (streak - 0.5f) - scratch_depth;
      float r = 0.10f + 0.16f * thread + 0.08f * streak + scratch_depth * 0.25f;
      r = clampf(r, 0.05f, 0.36f);
      const size_t i = static_cast<size_t>(y) * size + x;
      (*height)[i] = h;
      (*roughness)[i] = r;
    }
  }
}

// ---------------------------------------------------------------- 灰泥
void generate_plaster(uint32_t size, uint32_t seed, std::vector<float>* height,
                      std::vector<Vec3>* albedo) {
  const float S = static_cast<float>(size);
  height->assign(static_cast<size_t>(size) * size, 0.0f);
  albedo->assign(static_cast<size_t>(size) * size, Vec3{});
  for (uint32_t y = 0; y < size; ++y) {
    for (uint32_t x = 0; x < size; ++x) {
      const float fx = static_cast<float>(x) + 0.5f;
      const float fy = static_cast<float>(y) + 0.5f;
      const float fine = value_noise(fx / S * 128.0f, fy / S * 128.0f, 128, 128, seed);
      const float mid = fbm(fx / S * 16.0f, fy / S * 16.0f, 16, 4, seed + 1u);
      const float h = 0.5f + 0.25f * (fine - 0.5f) + 0.35f * (mid - 0.5f);
      const Vec3 base{0.66f, 0.63f, 0.58f};
      const float tint = 0.88f + 0.24f * mid;
      const size_t i = static_cast<size_t>(y) * size + x;
      (*height)[i] = h;
      (*albedo)[i] = base * tint;
    }
  }
}

// ---------------------------------------------------------------- 降采样 / 编码
void downsample_height(const std::vector<float>& src, uint32_t src_size, std::vector<float>* dst) {
  const uint32_t n = src_size / 2;
  dst->assign(static_cast<size_t>(n) * n, 0.0f);
  for (uint32_t y = 0; y < n; ++y) {
    for (uint32_t x = 0; x < n; ++x) {
      const uint32_t x0 = x * 2, y0 = y * 2;
      const uint32_t x1 = (x0 + 1) % src_size, y1 = (y0 + 1) % src_size;
      const float a = src[static_cast<size_t>(y0) * src_size + x0];
      const float b = src[static_cast<size_t>(y0) * src_size + x1];
      const float c = src[static_cast<size_t>(y1) * src_size + x0];
      const float d = src[static_cast<size_t>(y1) * src_size + x1];
      (*dst)[static_cast<size_t>(y) * n + x] = 0.25f * (a + b + c + d);
    }
  }
}

void downsample_scalar(const std::vector<float>& src, uint32_t src_size, std::vector<float>* dst) {
  downsample_height(src, src_size, dst);  // 与高度相同的盒式平均
}

void downsample_color(const std::vector<Vec3>& src, uint32_t src_size, std::vector<Vec3>* dst) {
  const uint32_t n = src_size / 2;
  dst->assign(static_cast<size_t>(n) * n, Vec3{});
  for (uint32_t y = 0; y < n; ++y) {
    for (uint32_t x = 0; x < n; ++x) {
      const uint32_t x0 = x * 2, y0 = y * 2;
      const uint32_t x1 = (x0 + 1) % src_size, y1 = (y0 + 1) % src_size;
      const Vec3 a = src[static_cast<size_t>(y0) * src_size + x0];
      const Vec3 b = src[static_cast<size_t>(y0) * src_size + x1];
      const Vec3 c = src[static_cast<size_t>(y1) * src_size + x0];
      const Vec3 d = src[static_cast<size_t>(y1) * src_size + x1];
      (*dst)[static_cast<size_t>(y) * n + x] = (a + b + c + d) * 0.25f;
    }
  }
}

void height_to_normal_rgba8(const std::vector<float>& height, uint32_t size, float strength,
                            std::vector<uint8_t>* out) {
  out->assign(static_cast<size_t>(size) * size * 4u, 255u);
  const int n = static_cast<int>(size);
  const float s = strength;
  for (uint32_t y = 0; y < size; ++y) {
    for (uint32_t x = 0; x < size; ++x) {
      const int xi = static_cast<int>(x), yi = static_cast<int>(y);
      const float hl = height[static_cast<size_t>(yi) * size + wrap_mod(xi - 1, n)];
      const float hr = height[static_cast<size_t>(yi) * size + wrap_mod(xi + 1, n)];
      const float hd = height[static_cast<size_t>(wrap_mod(yi - 1, n)) * size + x];
      const float hu = height[static_cast<size_t>(wrap_mod(yi + 1, n)) * size + x];
      // 切空间法线 n = normalize(-dh/du, -dh/dv, 1)，du = dv = 2/n（相邻像素中心 2px）；
      // s 为高度→斜率增益（不同纹理的凹凸尺度不同）。
      Vec3 nrm = normalize(Vec3{-(hr - hl) * s, -(hu - hd) * s, 2.0f / static_cast<float>(n)});
      const size_t o = (static_cast<size_t>(yi) * size + xi) * 4u;
      (*out)[o + 0] = static_cast<uint8_t>(clampf(nrm.x * 0.5f + 0.5f, 0.0f, 1.0f) * 255.0f + 0.5f);
      (*out)[o + 1] = static_cast<uint8_t>(clampf(nrm.y * 0.5f + 0.5f, 0.0f, 1.0f) * 255.0f + 0.5f);
      (*out)[o + 2] = 0;  // z = 0：由 (x,y) 重建
      (*out)[o + 3] = 255;
    }
  }
}

void scalar_to_rgba8(const std::vector<float>& values, std::vector<uint8_t>* out) {
  out->resize(values.size() * 4u);
  for (size_t i = 0; i < values.size(); ++i) {
    const uint8_t v = static_cast<uint8_t>(clampf(values[i], 0.0f, 1.0f) * 255.0f + 0.5f);
    (*out)[i * 4 + 0] = v;
    (*out)[i * 4 + 1] = v;
    (*out)[i * 4 + 2] = v;
    (*out)[i * 4 + 3] = 255;
  }
}

void color_to_rgba8(const std::vector<Vec3>& colors, std::vector<uint8_t>* out) {
  out->resize(colors.size() * 4u);
  for (size_t i = 0; i < colors.size(); ++i) {
    const Vec3 c = clamp01(colors[i]);
    (*out)[i * 4 + 0] = static_cast<uint8_t>(c.x * 255.0f + 0.5f);
    (*out)[i * 4 + 1] = static_cast<uint8_t>(c.y * 255.0f + 0.5f);
    (*out)[i * 4 + 2] = static_cast<uint8_t>(c.z * 255.0f + 0.5f);
    (*out)[i * 4 + 3] = 255;
  }
}

// ---------------------------------------------------------------- TextureLibrary
namespace {

// 把一整套 mip 级（每级一份 RGBA8）追加进 Texture2D。
void append_mips(Texture2D* tex, const std::vector<std::vector<uint8_t>>& levels, uint32_t size) {
  tex->base_width = size;
  tex->base_height = size;
  tex->mip_count = static_cast<uint32_t>(levels.size());
  tex->mips.clear();
  tex->data.clear();
  size_t offset = 0;
  uint32_t w = size;
  for (uint32_t l = 0; l < levels.size(); ++l) {
    TextureMip m{};
    m.width = w;
    m.height = w;
    m.row_bytes = w * 4u;
    m.offset = offset;
    offset += static_cast<size_t>(m.row_bytes) * m.height;
    tex->mips.push_back(m);
    w = (w > 1u) ? w / 2u : 1u;
  }
  tex->data.resize(offset);
  for (uint32_t l = 0; l < levels.size(); ++l) {
    const auto& src = levels[l];
    if (src.size() == tex->mips[l].row_bytes * tex->mips[l].height) {
      std::memcpy(tex->data.data() + tex->mips[l].offset, src.data(), src.size());
    }
  }
}

// 从 float 场按每级重建法线（高度 → 盒式降采样 → 求导），保证 mip 链上都有大尺度凹凸。
void build_normal_mip_chain(std::vector<float> height, uint32_t size, float strength,
                            std::vector<std::vector<uint8_t>>* levels) {
  levels->clear();
  uint32_t w = size;
  while (true) {
    std::vector<uint8_t> px;
    height_to_normal_rgba8(height, w, strength, &px);
    levels->push_back(std::move(px));
    if (w == 1u) break;
    std::vector<float> next;
    downsample_height(height, w, &next);
    height = std::move(next);
    w /= 2u;
  }
}

template <typename T>
std::vector<T> downsample_box(const std::vector<T>& src, uint32_t src_size) {
  if constexpr (std::is_same_v<T, Vec3>) {
    std::vector<Vec3> d;
    downsample_color(src, src_size, &d);
    return d;
  } else {
    std::vector<float> d;
    downsample_scalar(src, src_size, &d);
    return d;
  }
}

void encode_rgba8(const std::vector<Vec3>& f, std::vector<uint8_t>* px) { color_to_rgba8(f, px); }
void encode_rgba8(const std::vector<float>& f, std::vector<uint8_t>* px) { scalar_to_rgba8(f, px); }

// 标量/颜色场：每级先编码，下一级由本级 2x2 盒式平均得到。
template <typename T>
void build_simple_mip_chain(const std::vector<T>& field, uint32_t size,
                            std::vector<std::vector<uint8_t>>* levels) {
  levels->clear();
  uint32_t w = size;
  std::vector<T> cur = field;
  while (true) {
    std::vector<uint8_t> px;
    encode_rgba8(cur, &px);
    if (px.size() != static_cast<size_t>(w) * w * 4u) {
      levels->clear();
      return;  // 输入尺寸不符：由调用方的 valid() 检查兜底
    }
    levels->push_back(std::move(px));
    if (w == 1u) break;
    cur = downsample_box(cur, w);
    w /= 2u;
  }
}

uint32_t log2_floor(uint32_t v) {
  uint32_t r = 0;
  while (v > 1u) {
    v >>= 1;
    ++r;
  }
  return r;
}

}  // namespace

bool TextureLibrary::build(const TextureLibraryOptions& opts, std::string* err) {
  clear();
  if (opts.size < 4) {
    if (err) *err = "texture size must be >= 4";
    return false;
  }
  uint32_t s = opts.size;
  if (s & (s - 1u)) {
    if (err) *err = "texture size must be a power of two (got " + std::to_string(opts.size) + ")";
    return false;
  }
  size_ = s;
  mips_ = log2_floor(s) + 1u;  // 1024 -> 11
  const uint32_t seed = opts.seed;

  for (size_t i = 0; i < sets_.size(); ++i) {
    TextureSet& set = sets_[i];
    set.albedo = Texture2D{};
    set.roughness = Texture2D{};
    set.normal = Texture2D{};
    set.ao = Texture2D{};
  }
  sets_[0].name = "marble";
  sets_[1].name = "brick";
  sets_[2].name = "brushed_metal";
  sets_[3].name = "plaster";

  std::vector<float> height;
  std::vector<Vec3> albedo;
  std::vector<float> rough;
  std::vector<std::vector<uint8_t>> chain;

  // ---- marble：albedo + roughness + normal
  {
    generate_marble(s, seed + 1000u, &height, &albedo, &rough);
    TextureSet& set = sets_[0];
    set.albedo.name = "marble_albedo";
    set.roughness.name = "marble_roughness";
    set.normal.name = "marble_normal";
    build_simple_mip_chain(albedo, s, &chain);
    append_mips(&set.albedo, chain, s);
    build_simple_mip_chain(rough, s, &chain);
    append_mips(&set.roughness, chain, s);
    build_normal_mip_chain(height, s, 3.0f, &chain);
    append_mips(&set.normal, chain, s);
  }

  // ---- brick：albedo + normal
  {
    generate_brick(s, seed + 2000u, &height, &albedo);
    TextureSet& set = sets_[1];
    set.albedo.name = "brick_albedo";
    set.normal.name = "brick_normal";
    build_simple_mip_chain(albedo, s, &chain);
    append_mips(&set.albedo, chain, s);
    build_normal_mip_chain(height, s, 5.0f, &chain);
    append_mips(&set.normal, chain, s);
  }

  // ---- brushed metal：roughness + normal
  {
    generate_brushed_metal(s, seed + 3000u, &height, &rough);
    TextureSet& set = sets_[2];
    set.roughness.name = "brushed_metal_roughness";
    set.normal.name = "brushed_metal_normal";
    build_simple_mip_chain(rough, s, &chain);
    append_mips(&set.roughness, chain, s);
    build_normal_mip_chain(height, s, 0.6f, &chain);
    append_mips(&set.normal, chain, s);
  }

  // ---- plaster：albedo + normal（拱腹/顶棚的细分凹凸）
  {
    generate_plaster(s, seed + 4000u, &height, &albedo);
    TextureSet& set = sets_[3];
    set.albedo.name = "plaster_albedo";
    set.normal.name = "plaster_normal";
    build_simple_mip_chain(albedo, s, &chain);
    append_mips(&set.albedo, chain, s);
    build_normal_mip_chain(height, s, 1.0f, &chain);
    append_mips(&set.normal, chain, s);
  }

  total_bytes_ = 0;
  for (const auto& set : sets_) {
    for (const Texture2D* t : {&set.albedo, &set.roughness, &set.normal, &set.ao}) {
      if (t->mip_count > 0) {
        if (!t->valid()) {
          if (err) *err = "internal: mip chain size mismatch for " + std::string(t->name);
          clear();
          return false;
        }
        total_bytes_ += t->bytes();
      }
    }
  }
  built_ = true;
  return true;
}

void TextureLibrary::clear() {
  for (auto& set : sets_) {
    set = TextureSet{};
  }
  owned_placeholders_.clear();
  mips_ = 0;
  size_ = 0;
  total_bytes_ = 0;
  built_ = false;
}

const TextureSet& TextureLibrary::set(TextureMaterialId id) const {
  const size_t idx = static_cast<size_t>(id);
  return idx < sets_.size() ? sets_[idx] : sets_[static_cast<size_t>(TextureMaterialId::kPlaster)];
}

}  // namespace vkpt::scene
