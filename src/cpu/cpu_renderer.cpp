#include "cpu/cpu_renderer.hpp"

#include "shared/brdf.hpp"
#include "shared/sampling.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstring>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <thread>

namespace vkpt::cpu {
namespace {

using namespace vkpt::shared;
using vkpt::scene::Mat4;

template <typename Fn>
void parallel_for_range(uint32_t total_items, uint32_t num_threads, uint32_t chunk, Fn&& fn) {
  if (total_items == 0) return;
  if (num_threads <= 1 || total_items <= chunk) {
    fn(0u, total_items);
    return;
  }
  std::atomic<uint32_t> next{0};
  const uint32_t workers = std::min(num_threads, (total_items + chunk - 1u) / chunk);
  std::vector<std::thread> pool;
  pool.reserve(workers);
  for (uint32_t t = 0; t < workers; ++t) {
    pool.emplace_back([&]() {
      for (;;) {
        const uint32_t start = next.fetch_add(chunk, std::memory_order_relaxed);
        if (start >= total_items) break;
        const uint32_t end = std::min(start + chunk, total_items);
        fn(start, end);
      }
    });
  }
  for (auto& th : pool) th.join();
}

inline Vec3 load_vec3(const float* p) { return {p[0], p[1], p[2]}; }

struct CameraBasis {
  Vec3 origin;
  Vec3 forward;
  Vec3 right;
  Vec3 up;
  float half_h;
  float half_w;
};

CameraBasis make_camera_basis(const CameraParams& cam, uint32_t w, uint32_t h) {
  CameraBasis cb{};
  cb.origin = cam.position;
  cb.forward = normalize(cam.look_at - cam.position);
  // CameraParams.world_up 是相机自身的 +Y（pd_asset 由 cf.quat 的 +Y 给出，与 forward 正交）。
  // Blender 的相机 +X = forward x up（右手系：X x Y = Z = -forward），所以
  // right = normalize(cross(forward, up))，up' = cross(right, forward)。
  // 2026-12-12：曾误改成 cross(up, forward)（= -X），整帧左右镜像；镜像后与 ref4k 的
  // 64x36 luma 相关从 0.52 掉到 0.15，方向就是这里。
  cb.right = normalize(cross(cb.forward, cam.world_up));
  cb.up = normalize(cross(cb.right, cb.forward));
  const float aspect = static_cast<float>(w) / static_cast<float>(std::max(1u, h));
  const float fov_rad = cam.fov_y_deg * (kPi / 180.0f);
  cb.half_h = std::tan(0.5f * fov_rad);
  cb.half_w = cb.half_h * aspect;
  return cb;
}

inline Ray generate_camera_ray(const CameraBasis& cb, const CameraParams& cam, uint32_t px,
                               uint32_t py, uint32_t w, uint32_t h, const Vec2& jitter,
                               bool use_dof, const Vec2& lens_u) {
  const float ndc_x = ((static_cast<float>(px) + 0.5f + jitter.x) / static_cast<float>(w)) * 2.0f - 1.0f;
  const float ndc_y = 1.0f - ((static_cast<float>(py) + 0.5f + jitter.y) / static_cast<float>(h)) * 2.0f;

  Vec3 dir = normalize(cb.forward + cb.right * (ndc_x * cb.half_w) + cb.up * (ndc_y * cb.half_h));
  Vec3 origin = cb.origin;

  if (use_dof && cam.aperture > 1e-5f && cam.focus_dist > 0.1f) {
    const float ft = cam.focus_dist / std::max(dot(dir, cb.forward), 0.1f);
    const Vec3 focus_pt = origin + dir * ft;
    const Vec2 disk = sample_concentric_disk(lens_u.x, lens_u.y) * cam.aperture;
    origin = origin + cb.right * disk.x + cb.up * disk.y;
    dir = normalize(focus_pt - origin);
  }

  Ray r{};
  r.origin = origin;
  r.dir = dir;
  r.tmin = 1e-4f;
  r.tmax = 1e30f;
  return r;
}

inline float smoothstep_f(float edge0, float edge1, float x) {
  if (edge1 <= edge0) return x >= edge1 ? 1.0f : 0.0f;
  const float t = clampf((x - edge0) / (edge1 - edge0), 0.0f, 1.0f);
  return t * t * (3.0f - 2.0f * t);
}

struct AnalyticLightSample {
  Vec3 wi{};
  Vec3 radiance_over_pdf{};
  float pdf_solid_angle = 0.0f;
  float dist = 1e20f;
  bool valid = false;
};

inline AnalyticLightSample sample_analytic_light_entry(const AnalyticLight& l, float light_prob,
                                                       const Vec3& ref_pos, float u1, float u2) {
  AnalyticLightSample out{};
  if (l.energy <= 1e-5f || light_prob <= 1e-8f) return out;
  const Vec3 lcol{l.color[0], l.color[1], l.color[2]};
  const auto ltype = static_cast<AnalyticLightType>(l.type);

  if (ltype == AnalyticLightType::Sun) {
    const Vec3 ldir = normalize(Vec3{l.dir[0], l.dir[1], l.dir[2]});
    out.wi = -ldir;
    out.dist = 1e20f;
    out.pdf_solid_angle = light_prob;
    out.radiance_over_pdf = lcol * (l.energy / light_prob);
    out.valid = true;
    return out;
  }

  const Vec3 lpos{l.pos[0], l.pos[1], l.pos[2]};
  const Vec3 ldir = normalize(Vec3{l.dir[0], l.dir[1], l.dir[2]});

  if (ltype == AnalyticLightType::AreaDisk) {
    // AREA 灯的盘半径来自 Blender 的 `size`（DISK 直径），由 pd_asset 写进 radius/area。旧代码用
    // max(radius, 0.02) => 所有面光退化成 r=0.02 m 小盘，按 energy/(pi*area) 换算后辐射度被放大
    // 7.8e3~1.1e5 倍（Ambient 2.5 m / Fill 3.0 m），这是实时画面"过曝成白"的主因。
    const float r_disk = std::max(l.radius, 0.02f);
    const Vec2 disk = sample_concentric_disk(u1, u2) * r_disk;
    Vec3 t, b;
    make_orthonormal_basis(ldir, t, b);
    const Vec3 sample_pos = lpos + t * disk.x + b * disk.y;
    const Vec3 to_l = sample_pos - ref_pos;
    const float dist2 = length_sq(to_l);
    if (dist2 <= 1e-6f) return out;
    const float dist = std::sqrt(dist2);
    const Vec3 wi = to_l * (1.0f / dist);
    const float cos_l = dot(ldir, -wi);
    if (cos_l <= 1e-4f) return out;
    const float area = std::max(l.area, kPi * r_disk * r_disk);
    // Blender area light radiant exitance = energy / (pi * area)
    const Vec3 L = lcol * (l.energy / (kPi * area));
    const float pdf_sa = light_prob * dist2 / (area * cos_l);
    if (pdf_sa <= 1e-10f) return out;
    out.wi = wi;
    out.dist = dist;
    out.pdf_solid_angle = pdf_sa;
    out.radiance_over_pdf = L * (1.0f / pdf_sa);
    out.valid = true;
    return out;
  }

  // POINT or SPOT: sample small jittered offset on light sphere for soft shadows
  Vec3 sample_pos = lpos;
  if (l.radius > 1e-4f) {
    const float z = 1.0f - 2.0f * u1;
    const float rr = std::sqrt(std::max(0.0f, 1.0f - z * z));
    const float phi = kTwoPi * u2;
    sample_pos = lpos + Vec3{rr * std::cos(phi), rr * std::sin(phi), z} * (l.radius * 0.5f);
  }
  const Vec3 to_l = sample_pos - ref_pos;
  const float dist2 = length_sq(to_l);
  if (dist2 <= 1e-6f) return out;
  const float dist = std::sqrt(dist2);
  const Vec3 wi = to_l * (1.0f / dist);

  float atten = 1.0f;
  if (ltype == AnalyticLightType::Spot) {
    const float cos_theta = dot(ldir, -wi);
    if (cos_theta <= l.spot_cos_outer) return out;
    atten = smoothstep_f(l.spot_cos_outer, l.spot_cos_inner, cos_theta);
    if (atten <= 1e-5f) return out;
  }

  // Blender point/spot radiant intensity = energy / (4 * pi) W/sr -> irradiance = I / dist^2
  const Vec3 contrib = lcol * (l.energy * atten / (4.0f * kPi * dist2 * light_prob));
  out.wi = wi;
  out.dist = dist;
  out.pdf_solid_angle = light_prob;
  out.radiance_over_pdf = contrib;
  out.valid = true;
  return out;
}

// Henyey-Greenstein 相位函数方向采样（与 hg_phase 配对，二者归一化一致）。
inline Vec3 sample_hg_phase(float g, const Vec3& wi_in, float u1, float u2) {
  const float cos_theta = (u1 < 0.5f)
                              ? (1.0f + g * g -
                                 std::pow((1.0f - g * g) / (1.0f + g - 2.0f * g * u1), 2.0f)) /
                                    (2.0f * std::max(g, 1e-4f))
                              : (1.0f + g * g -
                                 std::pow((1.0f - g * g) / (1.0f - g + 2.0f * g * (u1 - 1.0f)), 2.0f)) /
                                    (2.0f * std::max(g, 1e-4f));
  const float sin_theta = std::sqrt(std::max(0.0f, 1.0f - cos_theta * cos_theta));
  const float phi = kTwoPi * u2;
  Vec3 t, b;
  make_orthonormal_basis(wi_in, t, b);
  return normalize(t * (sin_theta * std::cos(phi)) + b * (sin_theta * std::sin(phi)) +
                   wi_in * cos_theta);
}

inline float hg_phase(float cos_theta, float g) {
  const float g2 = g * g;
  const float denom = std::max(0.05f, 1.0f + g2 - 2.0f * g * cos_theta);
  return (1.0f - g2) / (4.0f * kPi * denom * std::sqrt(denom));
}

// 预烘间接辐照探针：按世界位置三线性插值。值 = Cycles DIFFUSE bake 的 6 面均值，量纲相当于
// 入射辐照度/π，所以漫反射间接项直接 L_ind = albedo * probe（不要再除 π）。
inline Vec3 sample_irradiance_probe(const shared::SceneData::IrradianceProbe& p, const Vec3& x) {
  if (!p.valid()) return Vec3{0.0f};
  auto axis = [](float v, float lo, float hi, uint32_t n, uint32_t* i0, float* f) {
    const float t = (hi > lo) ? (v - lo) / (hi - lo) : 0.0f;
    const float c = clampf(t, 0.0f, 1.0f) * static_cast<float>(n - 1u);
    *i0 = std::min(static_cast<uint32_t>(c), n - 2u);
    *f = clampf(c - static_cast<float>(*i0), 0.0f, 1.0f);
  };
  uint32_t x0, y0, z0;
  float fx, fy, fz;
  axis(x.x, p.bbox_min[0], p.bbox_max[0], p.grid[0], &x0, &fx);
  axis(x.y, p.bbox_min[1], p.bbox_max[1], p.grid[1], &y0, &fy);
  axis(x.z, p.bbox_min[2], p.bbox_max[2], p.grid[2], &z0, &fz);
  auto at = [&](uint32_t ix, uint32_t iy, uint32_t iz) -> const float* {
    const size_t idx = ((static_cast<size_t>(iz) * p.grid[1] + iy) * p.grid[0] + ix) * 3u;
    return &p.rgb[idx];
  };
  Vec3 out{};
  for (int c = 0; c < 3; ++c) {
    const float c000 = at(x0, y0, z0)[c], c100 = at(x0 + 1, y0, z0)[c];
    const float c010 = at(x0, y0 + 1, z0)[c], c110 = at(x0 + 1, y0 + 1, z0)[c];
    const float c001 = at(x0, y0, z0 + 1)[c], c101 = at(x0 + 1, y0, z0 + 1)[c];
    const float c011 = at(x0, y0 + 1, z0 + 1)[c], c111 = at(x0 + 1, y0 + 1, z0 + 1)[c];
    const float c00 = c000 + (c100 - c000) * fx, c10 = c010 + (c110 - c010) * fx;
    const float c01 = c001 + (c101 - c001) * fx, c11 = c011 + (c111 - c011) * fx;
    const float c0 = c00 + (c10 - c00) * fy, c1 = c01 + (c11 - c01) * fy;
    (&out.x)[c] = c0 + (c1 - c0) * fz;
  }
  return out;
}

}  // namespace

void CpuRenderer::allocate_buffers() {
  const auto ie = preset_.internal_extent();
  int_w_ = std::max(1u, ie.width);
  int_h_ = std::max(1u, ie.height);
  out_w_ = std::max(1u, preset_.width);
  out_h_ = std::max(1u, preset_.height);

  const size_t n_int = static_cast<size_t>(int_w_) * int_h_;
  accum_diffuse_.assign(n_int, Vec3{});
  accum_specular_.assign(n_int, Vec3{});
  accum_albedo_.assign(n_int, Vec3{});
  accum_normal_.assign(n_int, Vec3{});
  accum_depth_.assign(n_int, 0.0f);
  accum_hit_.assign(n_int, 0u);
  accum_len_.assign(n_int, 0.0f);
  accum_var_.assign(n_int, 0.0f);
  accum_frames_ = 0;
  view_proj_prev_valid_ = false;
  demod_diffuse_.assign(n_int, Vec3{});
  specular_.assign(n_int, Vec3{});
  emissive_.assign(n_int, Vec3{});
  albedo_.assign(n_int, Vec3{});
  normal_.assign(n_int, Vec3{});
  depth_.assign(n_int, 0.0f);
  roughness_.assign(n_int, 0.5f);
  hit_mask_.assign(n_int, 0u);

  hist_diffuse_.assign(n_int, Vec3{});
  hist_specular_.assign(n_int, Vec3{});
  hist_m1_.assign(n_int, 0.0f);
  hist_m2_.assign(n_int, 0.0f);
  hist_len_.assign(n_int, 0.0f);
  prev_normal_.assign(n_int, Vec3{});
  prev_depth_.assign(n_int, 0.0f);
  prev_hit_mask_.assign(n_int, 0u);

  ping_diff_.assign(n_int, Vec3{});
  pong_diff_.assign(n_int, Vec3{});
  ping_spec_.assign(n_int, Vec3{});
  pong_spec_.assign(n_int, Vec3{});
  variance_.assign(n_int, 0.0f);
  hdr_internal_.assign(n_int, Vec3{});

  const size_t n_out = static_cast<size_t>(out_w_) * out_h_;
  hdr_output_.assign(n_out, Vec3{});
  const uint32_t qw = std::max(1u, out_w_ / 4u);
  const uint32_t qh = std::max(1u, out_h_ / 4u);
  bloom_quarter_a_.assign(static_cast<size_t>(qw) * qh, Vec3{});
  bloom_quarter_b_.assign(static_cast<size_t>(qw) * qh, Vec3{});
  output_rgb8_.assign(n_out * 3u, 0u);
  history_dirty_ = true;
}

void CpuRenderer::rebuild_light_cdf() {
  active_light_indices_.clear();
  active_light_cdf_.clear();
  active_light_pdf_.clear();
  if (!scene_ || scene_->lights.empty()) return;

  std::vector<float> weights;
  double total_w = 0.0;
  for (uint32_t i = 0; i < static_cast<uint32_t>(scene_->lights.size()); ++i) {
    const auto& l = scene_->lights[i];
    const Vec3 c{l.color[0], l.color[1], l.color[2]};
    const float w = l.energy * std::max(0.05f, luminance(c));
    if (w <= 1e-5f) continue;
    active_light_indices_.push_back(i);
    weights.push_back(w);
    total_w += static_cast<double>(w);
  }
  if (total_w <= 1e-8 || active_light_indices_.empty()) {
    active_light_indices_.clear();
    return;
  }
  const float inv = static_cast<float>(1.0 / total_w);
  float acc = 0.0f;
  active_light_cdf_.resize(weights.size());
  active_light_pdf_.resize(weights.size());
  for (size_t i = 0; i < weights.size(); ++i) {
    const float p = weights[i] * inv;
    active_light_pdf_[i] = p;
    acc += p;
    active_light_cdf_[i] = acc;
  }
  active_light_cdf_.back() = 1.0f;
}

void CpuRenderer::set_look(const shared::Look& look) { look_ = look; }

void CpuRenderer::init(const shared::SceneData& scene, const core::QualityPreset& preset,
                       core::QualityLevel level, const CpuRenderOptions& opts) {
  scene_ = &scene;
  preset_ = preset;
  level_ = level;
  opts_ = opts;
  if (!look_.ready()) look_.init_defaults();
  has_camera_override_ = false;
  history_results_.clear();

  if (opts_.num_threads > 0) {
    threads_ = opts_.num_threads;
  } else {
    const uint32_t hw = std::thread::hardware_concurrency();
    threads_ = hw > 0 ? hw : 4u;
  }

  const auto t0 = std::chrono::steady_clock::now();
  bvh_.build(*scene_);
  const auto t1 = std::chrono::steady_clock::now();
  bvh_build_ms_ = std::chrono::duration<double, std::milli>(t1 - t0).count();

  rebuild_light_cdf();
  allocate_buffers();
}

void CpuRenderer::update_scene(const shared::SceneData& scene) {
  scene_ = &scene;
  const auto t0 = std::chrono::steady_clock::now();
  bvh_.build(*scene_);
  const auto t1 = std::chrono::steady_clock::now();
  bvh_build_ms_ = std::chrono::duration<double, std::milli>(t1 - t0).count();
  rebuild_light_cdf();
}

void CpuRenderer::set_camera(const shared::CameraParams& cam) {
  active_camera_ = cam;
  has_camera_override_ = true;
}

void CpuRenderer::reconfigure_quality(const core::QualityPreset& preset, core::QualityLevel level) {
  preset_ = preset;
  level_ = level;
  allocate_buffers();
}

void CpuRenderer::reset_history() {
  std::fill(hist_len_.begin(), hist_len_.end(), 0.0f);
  std::fill(accum_len_.begin(), accum_len_.end(), 0.0f);
  std::fill(accum_var_.begin(), accum_var_.end(), 0.0f);
  std::fill(accum_hit_.begin(), accum_hit_.end(), 0u);
  accum_frames_ = 0u;
  view_proj_prev_valid_ = false;
  history_dirty_ = true;
}

namespace {
// 与 CameraController::recompute_matrices 相同的视角/投影约定：view = 以 forward 为 -Z 的右手系，
// 深度 [0,1]（Vulkan 风格），用于时间重投影（屏幕空间位移）。
scene::Mat4 look_at_view(const Vec3& eye, const Vec3& fwd_in, const Vec3& up_in) {
  const Vec3 f = normalize(fwd_in);
  const Vec3 r = normalize(cross(f, up_in));   // Blender 相机 +X
  const Vec3 u = cross(r, f);                  // 相机 +Y
  scene::Mat4 m{};
  m.m[0][0] = r.x; m.m[1][0] = r.y; m.m[2][0] = r.z; m.m[3][0] = -dot(r, eye);
  m.m[0][1] = u.x; m.m[1][1] = u.y; m.m[2][1] = u.z; m.m[3][1] = -dot(u, eye);
  m.m[0][2] = -f.x; m.m[1][2] = -f.y; m.m[2][2] = -f.z; m.m[3][2] = dot(f, eye);
  m.m[0][3] = 0.0f; m.m[1][3] = 0.0f; m.m[2][3] = 0.0f; m.m[3][3] = 1.0f;
  return m;
}

scene::Mat4 perspective_depth01(float fov_y_deg, float aspect, float zn, float zf) {
  const float f = 1.0f / std::tan(0.5f * fov_y_deg * (kPi / 180.0f));
  scene::Mat4 m{};
  m.m[0][0] = f / std::max(aspect, 1e-4f);
  m.m[1][1] = f;
  m.m[2][2] = zf / (zn - zf);
  m.m[2][3] = -1.0f;
  m.m[3][2] = (zn * zf) / (zn - zf);
  return m;
}

scene::Mat4 camera_view_proj(const CameraParams& cam, uint32_t w, uint32_t h) {
  const Vec3 fwd = normalize(cam.look_at - cam.position);
  const scene::Mat4 view = look_at_view(cam.position, fwd, cam.world_up);
  const float aspect = static_cast<float>(w) / static_cast<float>(std::max(1u, h));
  return scene::mul(perspective_depth01(cam.fov_y_deg, aspect, 0.01f, 200.0f), view);
}
}  // namespace

void CpuRenderer::run_pathtrace_stage(uint64_t frame_index, uint64_t& out_nan_pixels) {
  const CameraParams& cam = has_camera_override_ ? active_camera_ : scene_->default_camera;
  const vkpt::cpu::CameraBasis cb = make_camera_basis(cam, int_w_, int_h_);
  cb_cache_ = CameraBasisCached{cb.origin, cb.forward, cb.right, cb.up, cb.half_h, cb.half_w};
  const uint32_t spp = std::max(1u, preset_.spp);
  const uint32_t max_bounces = preset_.max_bounces;
  const bool use_jitter = (preset_.taa_mode != core::TaaMode::Off);
  const Vec2 frame_jitter = use_jitter ? halton_23_jitter(static_cast<uint32_t>(frame_index))
                                       : Vec2{0.0f, 0.0f};

  constexpr uint32_t kTile = 16u;
  const uint32_t tiles_x = (int_w_ + kTile - 1u) / kTile;
  const uint32_t tiles_y = (int_h_ + kTile - 1u) / kTile;
  const uint32_t total_tiles = tiles_x * tiles_y;

  std::atomic<uint64_t> nan_count{0};

  parallel_for_range(total_tiles, threads_, 1u, [&](uint32_t t_begin, uint32_t t_end) {
    uint64_t local_nan = 0;
    for (uint32_t tile_idx = t_begin; tile_idx < t_end; ++tile_idx) {
      const uint32_t tx = tile_idx % tiles_x;
      const uint32_t ty = tile_idx / tiles_x;
      const uint32_t x0 = tx * kTile;
      const uint32_t y0 = ty * kTile;
      const uint32_t x1 = std::min(x0 + kTile, int_w_);
      const uint32_t y1 = std::min(y0 + kTile, int_h_);

      for (uint32_t py = y0; py < y1; ++py) {
        for (uint32_t px = x0; px < x1; ++px) {
          const size_t pidx = static_cast<size_t>(py) * int_w_ + px;

          Vec3 sum_diff{};
          Vec3 sum_spec{};
          Vec3 sum_emissive{};
          Vec3 primary_albedo{1.0f};
          Vec3 primary_normal{0.0f, 1.0f, 0.0f};
          float primary_depth = 1e4f;
          float primary_rough = 0.5f;
          uint8_t primary_hit = 0u;

          for (uint32_t s = 0; s < spp; ++s) {
            SamplerState rng(px, py, static_cast<uint32_t>(frame_index), s, spp);
            const Vec2 sub = use_jitter ? frame_jitter : (rng.next_2d() - Vec2{0.5f, 0.5f});
            const Vec2 lens_u = preset_.dof ? rng.next_2d() : Vec2{0.5f, 0.5f};

            Ray ray = generate_camera_ray(cb, cam, px, py, int_w_, int_h_, sub, preset_.dof,
                                          lens_u);
            if (std::getenv("PD_DEBUG_RAY") && px == int_w_ / 2u && py == int_h_ / 2u && s == 0u) {
              std::fprintf(
                  stderr,
                  "[dbg-ray] frame=%llu origin=(%.3f %.3f %.3f) dir=(%.4f %.4f %.4f) "
                  "fwd=(%.4f %.4f %.4f) up=(%.4f %.4f %.4f) right=(%.4f %.4f %.4f) fovy=%.3f\n",
                  static_cast<unsigned long long>(frame_index), ray.origin.x, ray.origin.y,
                  ray.origin.z, ray.dir.x, ray.dir.y, ray.dir.z, cb.forward.x, cb.forward.y,
                  cb.forward.z, cb.up.x, cb.up.y, cb.up.z, cb.right.x, cb.right.y, cb.right.z,
                  cam.fov_y_deg);
            }

            Vec3 throughput{1.0f};
            Vec3 sample_diff{};
            Vec3 sample_spec{};
            Vec3 sample_emissive{};
            float prev_brdf_pdf = 1.0f;
            float path_roughness = 0.0f;
            bool first_is_specular = false;

            for (uint32_t bounce = 0; bounce <= max_bounces; ++bounce) {
              HitRecord hit{};
              if (!bvh_.intersect(ray, *scene_, hit)) {
                Vec3 sky_rad{};
                float mis_w = 1.0f;
                if (scene_->world.use_preetham_sky) {
                  sky_rad = eval_sky(ray.dir, sky_, true);
                  if (bounce > 0u) {
                    const float spdf = sky_light_pdf(ray.dir, sky_);
                    if (spdf > 0.0f) mis_w = power_heuristic(prev_brdf_pdf, spdf);
                  }
                } else {
                  sky_rad = scene_->world.bg_color * scene_->world.bg_strength;
                }
                const Vec3 contrib =
                    firefly_clamp(throughput * sky_rad * mis_w, bounce, path_roughness);
                if (bounce == 0u) {
                  sample_emissive += contrib;
                } else if (first_is_specular) {
                  sample_spec += contrib;
                } else {
                  sample_diff += contrib;
                }
                break;
              }

              const Triangle& tri = scene_->triangles[hit.tri_index];
              const Vertex& v0 = scene_->vertices[tri.i0];
              const Vertex& v1 = scene_->vertices[tri.i1];
              const Vertex& v2 = scene_->vertices[tri.i2];

              const float w0 = 1.0f - hit.u - hit.v;
              const Vec3 p0 = load_vec3(v0.pos);
              const Vec3 p1 = load_vec3(v1.pos);
              const Vec3 p2 = load_vec3(v2.pos);
              const Vec3 hit_pos = p0 * w0 + p1 * hit.u + p2 * hit.v;

              Vec3 geom_n = normalize(cross(p1 - p0, p2 - p0));
              Vec3 n = normalize(load_vec3(v0.normal) * w0 + load_vec3(v1.normal) * hit.u +
                                 load_vec3(v2.normal) * hit.v);
              if (dot(geom_n, n) < 0.0f) geom_n = -geom_n;
              const Vec3 emitter_n = geom_n;

              if (dot(n, -ray.dir) < 0.0f) n = -n;
              if (dot(geom_n, n) < 0.0f) geom_n = -geom_n;

              const float tex_u = v0.u * w0 + v1.u * hit.u + v2.u * hit.v;
              const float tex_v = v0.v * w0 + v1.v * hit.u + v2.v * hit.v;
              const float lod = std::max(
                  0.0f, std::log2(std::max(hit.t, 0.25f) * 2.0f / static_cast<float>(int_h_)) +
                            preset_.mip_bias + (bounce > 0u ? 1.5f : 0.0f));

              const Material& raw_mat = scene_->materials[tri.mat_id];
              const EvaluatedMaterial mat =
                  evaluate_material(raw_mat, scene_->textures, tex_u, tex_v, lod);

              // 预烘辐照探针：补齐 NEE 覆盖不到的间接光（离线的世界体积散射把灯光散射到墙面，
              // 这部分实时侧无法用解析光表示）。只加在漫反射叶瓣上，不加到镜面。
              if (bounce == 0u && scene_->probes.valid()) {
                const Vec3 e_ind = sample_irradiance_probe(scene_->probes, hit_pos);
                sample_diff += e_ind * mat.base_color;
              }

              if (bounce == 0u && s == 0u) {
                primary_albedo = mat.base_color;
                primary_normal = n;
                primary_depth = hit.t;
                primary_rough = mat.roughness;
                primary_hit = 1u;
              }

              // Direct emission on hit
              if (luminance(mat.emissive) > 1e-6f &&
                  (bounce == 0u || dot(emitter_n, -ray.dir) > 1e-5f)) {
                float mis_w = 1.0f;
                if (bounce > 0u) {
                  const float light_pdf = emissive_light_pdf_solid_angle(
                      *scene_, hit.tri_index, ray.origin, hit_pos, emitter_n);
                  mis_w = power_heuristic(prev_brdf_pdf, light_pdf);
                }
                const Vec3 contrib =
                    firefly_clamp(throughput * mat.emissive * mis_w, bounce, path_roughness);
                if (bounce == 0u) {
                  sample_emissive += contrib;
                } else if (first_is_specular) {
                  sample_spec += contrib;
                } else {
                  sample_diff += contrib;
                }
              }

              const Vec3 view_dir = -ray.dir;
              const Vec3 ray_bias = hit_pos + geom_n * 1e-3f;

              // ---- NEE 1: Emissive Area Lights ----
              const bool emissive_enabled = [&] {
                if (const char* mask = std::getenv("PD_LIGHT_MASK")) return std::strstr(mask, "emis") != nullptr;
                return true;
              }();
              if (emissive_enabled && !scene_->emissive_triangles.empty()) {
                const float u_sel = rng.next_1d();
                const Vec2 u_pt = rng.next_2d();
                const AreaLightSample ls =
                    sample_emissive_light(*scene_, ray_bias, u_sel, u_pt.x, u_pt.y);
                if (ls.valid) {
                  const Vec3 to_l = ls.position - ray_bias;
                  const float dist = length(to_l);
                  if (dist > 2e-3f) {
                    const Vec3 wi = to_l * (1.0f / dist);
                    const float ndotl = dot(n, wi);
                    if (ndotl > 1e-4f) {
                      Ray shadow_ray{};
                      shadow_ray.origin = ray_bias;
                      shadow_ray.dir = wi;
                      shadow_ray.tmin = 1e-3f;
                      shadow_ray.tmax = dist - 2e-3f;
                      if (!bvh_.intersect_any(shadow_ray, *scene_)) {
                        const BrdfEval brdf = eval_brdf(mat, n, view_dir, wi);
                        if (brdf.pdf > 1e-8f) {
                          const float w_mis = power_heuristic(ls.pdf_solid_angle, brdf.pdf);
                          const float scale = (ndotl * w_mis) / ls.pdf_solid_angle;
                          const Vec3 d_term = firefly_clamp(
                              throughput * brdf.diffuse * ls.radiance * scale,
                              bounce, path_roughness);
                          const Vec3 s_term = firefly_clamp(
                              throughput * brdf.specular * ls.radiance * scale,
                              bounce, path_roughness);
                          if (bounce == 0u) {
                            sample_diff += d_term;
                            sample_spec += s_term;
                          } else if (first_is_specular) {
                            sample_spec += d_term + s_term;
                          } else {
                            sample_diff += d_term + s_term;
                          }
                        }
                      }
                    }
                  }
                }
              }

              // ---- NEE 2: Preetham Sky + Sun Disk Mixture ----
              if (scene_->world.use_preetham_sky) {
                const float u_sky_sel = rng.next_1d();
                const Vec2 u_sky = rng.next_2d();
                Vec3 sky_wi{};
                Vec3 sky_rad{};
                float sky_pdf = 0.0f;
                if (sample_sky_light(sky_, u_sky_sel, u_sky.x, u_sky.y, sky_wi, sky_rad,
                                     sky_pdf)) {
                  const float ndotl = dot(n, sky_wi);
                  if (ndotl > 1e-4f) {
                    Ray shadow_ray{};
                    shadow_ray.origin = ray_bias;
                    shadow_ray.dir = sky_wi;
                    shadow_ray.tmin = 1e-3f;
                    shadow_ray.tmax = 1e20f;
                    if (!bvh_.intersect_any(shadow_ray, *scene_)) {
                      const BrdfEval brdf = eval_brdf(mat, n, view_dir, sky_wi);
                      if (brdf.pdf > 1e-8f) {
                        const float w_mis = power_heuristic(sky_pdf, brdf.pdf);
                        const float scale = (ndotl * w_mis) / sky_pdf;
                        const Vec3 d_term = firefly_clamp(
                            throughput * brdf.diffuse * sky_rad * scale,
                            bounce, path_roughness);
                        const Vec3 s_term = firefly_clamp(
                            throughput * brdf.specular * sky_rad * scale,
                            bounce, path_roughness);
                        if (bounce == 0u) {
                          sample_diff += d_term;
                          sample_spec += s_term;
                        } else if (first_is_specular) {
                          sample_spec += d_term + s_term;
                        } else {
                          sample_diff += d_term + s_term;
                        }
                      }
                    }
                  }
                }
              }

              // ---- NEE 3: Analytic Lights (POINT / SPOT / AREA_DISK / SUN) ----
              if (!active_light_indices_.empty()) {
                const uint32_t n_light_samples = (bounce == 0u) ? 2u : 1u;
                const float inv_ls = 1.0f / static_cast<float>(n_light_samples);
                for (uint32_t li = 0; li < n_light_samples; ++li) {
                  const float u_lsel = rng.next_1d();
                  const Vec2 u_lpt = rng.next_2d();
                  auto it = std::lower_bound(active_light_cdf_.begin(), active_light_cdf_.end(), u_lsel);
                  size_t cdf_idx = static_cast<size_t>(
                      std::min<ptrdiff_t>(std::distance(active_light_cdf_.begin(), it),
                                          static_cast<ptrdiff_t>(active_light_cdf_.size()) - 1));
                  const AnalyticLight& al = scene_->lights[active_light_indices_[cdf_idx]];
                  // 诊断：PD_LIGHT_MASK=amb,spot,point,area —— 只保留指定类别的解析光（照明隔离实验）。
                  if (const char* mask = std::getenv("PD_LIGHT_MASK")) {
                    const auto at = static_cast<AnalyticLightType>(al.type);
                    const char* nm = (at == AnalyticLightType::Spot) ? "spot"
                                     : (at == AnalyticLightType::Point) ? "point"
                                     : (at == AnalyticLightType::AreaDisk) ? "area" : "sun";
                    if (!std::strstr(mask, nm)) continue;
                  }
                  const AnalyticLightSample als = sample_analytic_light_entry(
                      al, active_light_pdf_[cdf_idx], ray_bias, u_lpt.x, u_lpt.y);
                  if (als.valid && als.dist > 2e-3f) {
                    const float ndotl = dot(n, als.wi);
                    if (ndotl > 1e-4f) {
                      Ray shadow_ray{};
                      shadow_ray.origin = ray_bias;
                      shadow_ray.dir = als.wi;
                      shadow_ray.tmin = 1e-3f;
                      shadow_ray.tmax = (als.dist < 1e19f) ? (als.dist - 2e-3f) : 1e20f;
                      if (!bvh_.intersect_any(shadow_ray, *scene_)) {
                        const BrdfEval brdf = eval_brdf(mat, n, view_dir, als.wi);
                        if (brdf.pdf > 1e-8f) {
                          const float scale = ndotl * inv_ls;
                          const Vec3 d_term = firefly_clamp(
                              throughput * brdf.diffuse * als.radiance_over_pdf * scale,
                              bounce, path_roughness);
                          const Vec3 s_term = firefly_clamp(
                              throughput * brdf.specular * als.radiance_over_pdf * scale,
                              bounce, path_roughness);
                          if (bounce == 0u) {
                            sample_diff += d_term;
                            sample_spec += s_term;
                          } else if (first_is_specular) {
                            sample_spec += d_term + s_term;
                          } else {
                            sample_diff += d_term + s_term;
                          }
                        }
                      }
                    }
                  }
                }
              }

              // ---- Volumetric scattering (world volume scatter node of final_4k.blend) ----
              // 离线 world 里有一个 Volume Scatter（density 0.010 m^-1，anisotropy 0.2），路径追踪必须
              // 对介质做真实散射采样（每段随机吸收/散射事件）。旧实现只做了"单点单灯"的假散射：
              // 用 key_l.energy 当辐照、把结果按 bounce0 直接加进 emissive 项（= 不乘 albedo，
              // 漂在空中），且因为 analytic 光只有 ~1e-3 W，实际上等于没有体积光。
              if (bounce == 0u && scene_->world.volume_density > 1e-5f) {
                const float sigma_s = scene_->world.volume_density;
                const float t_vol = std::min(hit.t, 20.0f);
                const float u_t = rng.next_1d();
                const float t_hit = -std::log(std::max(1.0f - u_t, 1e-6f)) / sigma_s;
                if (t_hit < t_vol) {
                  // 介质内散射事件：相位函数采样新方向，透射率按 1 化（等概率选择分通道消光）。
                  const Vec2 u_ph = rng.next_2d();
                  const Vec3 wi = sample_hg_phase(scene_->world.volume_anisotropy, ray.dir, u_ph.x, u_ph.y);
                  Ray nr{};
                  nr.origin = ray.origin + ray.dir * t_hit;
                  nr.dir = wi;
                  // 单次散射估计：对解析光做 NEE（MIS 简化为 BSDF=相位函数）。
                  Vec3 scat{};
                  if (!active_light_indices_.empty()) {
                    const float u_sel = rng.next_1d();
                    auto it = std::lower_bound(active_light_cdf_.begin(), active_light_cdf_.end(), u_sel);
                    size_t ci = static_cast<size_t>(std::min<ptrdiff_t>(
                        std::distance(active_light_cdf_.begin(), it),
                        static_cast<ptrdiff_t>(active_light_cdf_.size()) - 1));
                    const AnalyticLight& al = scene_->lights[active_light_indices_[ci]];
                    const Vec3 lp{al.pos[0], al.pos[1], al.pos[2]};
                    const Vec3 to_l = lp - nr.origin;
                    const float ld = length(to_l);
                    const float cosl = dot(wi, to_l * (1.0f / std::max(ld, 1e-4f)));
                    const float ph = hg_phase(cosl, scene_->world.volume_anisotropy);
                    const Vec3 lc{al.color[0], al.color[1], al.color[2]};
                    // 点/聚光 irradiance = I/d^2（I = energy/(4pi)），面光用面积近似忽略。
                    if (static_cast<AnalyticLightType>(al.type) != AnalyticLightType::AreaDisk) {
                      const Vec3 E = lc * (al.energy / (4.0f * kPi * std::max(ld * ld, 1e-4f)));
                      Ray sr{};
                      sr.origin = nr.origin;
                      sr.dir = to_l * (1.0f / std::max(ld, 1e-4f));
                      sr.tmin = 1e-3f;
                      sr.tmax = ld - 1e-3f;
                      if (!bvh_.intersect_any(sr, *scene_)) {
                        scat += E * scene_->world.volume_color * (ph * sigma_s);
                      }
                    }
                  }
                  sample_diff += scat * throughput;
                  throughput = Vec3{0.0f};  // 单次散射近似：不再追踪反射后的路径
                  break;
                } else {
                  throughput = throughput * std::exp(-sigma_s * hit.t);
                }
              }

              if (bounce >= max_bounces) break;

              if (apply_russian_roulette(bounce, throughput, rng.next_1d())) break;

              const float u_lobe = rng.next_1d();
              const Vec2 u_dir = rng.next_2d();
              const BrdfSample bs = sample_brdf(mat, n, view_dir, u_lobe, u_dir.x, u_dir.y);
              if (!bs.valid) break;

              if (bounce == 0u) {
                first_is_specular = bs.is_specular;
              }
              path_roughness = std::max(path_roughness, bs.is_specular ? mat.roughness : 1.0f);
              const float ndotl = std::max(dot(n, bs.wi), 0.0f);
              const Vec3 f_total = bs.diffuse + bs.specular;
              throughput = throughput * f_total * (ndotl / bs.pdf);
              if (!is_finite_vec3(throughput) || max_comp(throughput) <= 1e-6f) break;

              prev_brdf_pdf = bs.pdf;
              ray.origin = ray_bias;
              ray.dir = bs.wi;
              ray.tmin = 1e-3f;
              ray.tmax = 1e30f;
            }

            if (!is_finite_vec3(sample_diff) || !is_finite_vec3(sample_spec) ||
                !is_finite_vec3(sample_emissive)) {
              ++local_nan;
            } else {
              sum_diff += sample_diff;
              sum_spec += sample_spec;
              sum_emissive += sample_emissive;
            }
          }

          const float inv_spp = 1.0f / static_cast<float>(spp);
          const Vec3 avg_diff = sum_diff * inv_spp;
          const Vec3 avg_spec = sum_spec * inv_spp;
          const Vec3 avg_emissive = sum_emissive * inv_spp;

          const Vec3 safe_albedo{
              std::max(primary_albedo.x, 0.04f),
              std::max(primary_albedo.y, 0.04f),
              std::max(primary_albedo.z, 0.04f),
          };

          if (primary_hit) {
            demod_diffuse_[pidx] = {avg_diff.x / safe_albedo.x, avg_diff.y / safe_albedo.y,
                                    avg_diff.z / safe_albedo.z};
            albedo_[pidx] = safe_albedo;
          } else {
            demod_diffuse_[pidx] = Vec3{0.0f};
            albedo_[pidx] = Vec3{1.0f};
          }
          specular_[pidx] = avg_spec;
          emissive_[pidx] = avg_emissive;
          normal_[pidx] = primary_normal;
          depth_[pidx] = primary_depth;
          roughness_[pidx] = primary_rough;
          hit_mask_[pidx] = primary_hit;
        }
      }
    }
    nan_count.fetch_add(local_nan, std::memory_order_relaxed);
  });

  out_nan_pixels = nan_count.load(std::memory_order_relaxed);
}

void CpuRenderer::dump_debug_hdr(const std::string& path) const {
  std::ofstream dh(path, std::ios::binary);
  const uint32_t wh[2] = {out_w_, out_h_};
  dh.write(reinterpret_cast<const char*>(wh), sizeof(wh));
  dh.write(reinterpret_cast<const char*>(hdr_output_.data()),
           static_cast<std::streamsize>(hdr_output_.size() * sizeof(Vec3)));
}

void CpuRenderer::run_denoise_stage(uint64_t frame_index) {
  const uint32_t w = int_w_;
  const uint32_t h = int_h_;
  const uint32_t iters = preset_.atrous_iterations;
  const bool denoise = opts_.denoise_enabled && iters > 0u;
  const CameraParams& cam = has_camera_override_ ? active_camera_ : scene_->default_camera;
  if (const char* nee = std::getenv("PD_DEBUG_NEE")) {
    // NEE 光源表：必须覆盖全部解析光，不做视锥/屏幕剔除（画面外与相机背后的灯同样照亮场景）。
    std::fprintf(stderr, "[dbg-nee] active_light_entries=%zu scene_lights=%zu cdf=%zu\n",
                 active_light_indices_.size(), scene_->lights.size(), active_light_cdf_.size());
    std::fprintf(stderr, "[dbg-nee] world bg=(%.4f %.4f %.4f) strength=%.3f preetham=%d density=%.3f\n",
                 scene_->world.bg_color.x, scene_->world.bg_color.y, scene_->world.bg_color.z,
                 scene_->world.bg_strength, scene_->world.use_preetham_sky ? 1 : 0,
                 scene_->world.volume_density);
    (void)nee;
  }
  if (std::getenv("PD_DEBUG_LIGHT") && frame_index == 0u) {
    std::fprintf(stderr, "[dbg-light] lights=%zu emissive_tris=%zu world_density=%.4f\n",
                 scene_->lights.size(), scene_->emissive_triangles.size(),
                 scene_->world.volume_density);
    for (size_t i = 0; i < scene_->lights.size() && i < 20u; ++i) {
      const auto& l = scene_->lights[i];
      std::fprintf(stderr,
                   "  [%2zu] type=%u pos=(%.3f %.3f %.3f) energy=%.4f color=(%.2f %.2f %.2f) "
                   "radius=%.3f area=%.4f\n",
                   i, l.type, l.pos[0], l.pos[1], l.pos[2], l.energy, l.color[0], l.color[1],
                   l.color[2], l.radius, l.area);
    }
  }
  if (std::getenv("PD_DEBUG_RAYCAST") && frame_index == 0u) {
    // 与 blender -b 的 sc.ray_cast 对拍：给定像素 -> 引擎坐标方向/命中点/距离。
    struct Px { uint32_t x, y; };
    const Px px_list[] = {{100, 40}, {240, 135}, {400, 240}, {60, 200}, {430, 60}};
    const CameraBasis pcb = make_camera_basis(cam, int_w_, int_h_);
    for (const Px& p : px_list) {
      if (p.x >= int_w_ || p.y >= int_h_) continue;
      const float ndx = ((static_cast<float>(p.x) + 0.5f) / static_cast<float>(int_w_)) * 2.0f - 1.0f;
      const float ndy = 1.0f - ((static_cast<float>(p.y) + 0.5f) / static_cast<float>(int_h_)) * 2.0f;
      const Vec3 d = normalize(pcb.forward + pcb.right * (ndx * pcb.half_w) +
                               pcb.up * (ndy * pcb.half_h));
      Ray r{};
      r.origin = pcb.origin;
      r.dir = d;
      r.tmin = 1e-4f;
      r.tmax = 1e30f;
      HitRecord hr{};
      const bool hit = bvh_.intersect(r, *scene_, hr);
      std::fprintf(stderr,
                   "[dbg-px] %u %u ndx=%.3f ndy=%.3f dir_eng=(%.4f %.4f %.4f) hit=%d t=%.3f\n", p.x,
                   p.y, ndx, ndy, d.x, d.y, d.z, hit ? 1 : 0, hit ? hr.t : -1.0f);
    }
  }
  if (std::getenv("PD_DEBUG_RAYCAST") && frame_index == 0u) {
    // 屏幕中心 + 下半屏几个采样点的最近命中（引擎坐标），用于和 blend 里同朝向的相机射线对拍。
    const CameraBasis dcb = make_camera_basis(cam, int_w_, int_h_);
    for (float py : {-0.5f, 0.0f, 0.5f}) {
      for (float px : {-0.9f, 0.0f, 0.9f}) {
        const Vec3 dir = normalize(dcb.forward + dcb.right * (px * dcb.half_w) +
                                   dcb.up * (py * dcb.half_h));
        Ray r{};
        r.origin = dcb.origin;
        r.dir = dir;
        r.tmin = 1e-4f;
        r.tmax = 1e30f;
        HitRecord h{};
        const bool hit = bvh_.intersect(r, *scene_, h);
        std::fprintf(stderr, "[dbg-rc] ndc=(%.1f %.1f) dir=(%.3f %.3f %.3f) hit=%d t=%.3f p=(%.3f %.3f %.3f)\n",
                     px, py, dir.x, dir.y, dir.z, hit ? 1 : 0, hit ? h.t : -1.0f,
                     hit ? (r.origin.x + dir.x * h.t) : 0.0f,
                     hit ? (r.origin.y + dir.y * h.t) : 0.0f,
                     hit ? (r.origin.z + dir.z * h.t) : 0.0f);
      }
    }
  }
  if (std::getenv("PD_DEBUG_CAM")) {
    const CameraBasis dbg = make_camera_basis(cam, int_w_, int_h_);
    std::fprintf(stderr,
                 "[dbg-cam] override=%d pos=(%.3f %.3f %.3f) look_at=(%.3f %.3f %.3f) fwd=(%.4f %.4f %.4f) "
                 "up=(%.4f %.4f %.4f) right=(%.4f %.4f %.4f) fovy=%.3f\n",
                 has_camera_override_ ? 1 : 0, cam.position.x, cam.position.y, cam.position.z,
                 cam.look_at.x, cam.look_at.y, cam.look_at.z, dbg.forward.x, dbg.forward.y,
                 dbg.forward.z, dbg.up.x, dbg.up.y, dbg.up.z, dbg.right.x, dbg.right.y,
                 dbg.right.z, cam.fov_y_deg);
  }
  const scene::Mat4 view_proj = camera_view_proj(cam, w, h);
  // 曝光/增益翻转（只发生在标定扫描里）同样要重置历史；detail/look 阶跃一般不应重置。
  if (accum_frames_ > 0u &&
      std::abs(std::log2(std::max(look_gain_, 1e-9f)) - std::log2(std::max(accum_exposure_, 1e-9f))) >
          1e-3f) {
    std::fill(accum_len_.begin(), accum_len_.end(), 0.0f);
    accum_frames_ = 0u;
  }
  accum_exposure_ = look_gain_;
  const float max_len = denoise ? static_cast<float>(std::max(1u, preset_.taa_history_frames)) : 1.0f;
  const bool have_prev = view_proj_prev_valid_ && accum_frames_ > 0u;

  // 1. Temporal accumulation with per-pixel reprojection (world position from depth).
  //
  // 离线离线式的做法：每帧 1 spp，按 1/(n+1) 做指数滑动平均，n 上限 = taa_history_frames（8）。
  // 重投影：用上一帧 view_proj 把当前像素的世界坐标投到上一帧屏幕，双线性取历史；接受条件
  // （法线夹角 < 25°、深度相对差 < 5%、命中一致性）任一不满足就丢弃历史（切镜头/拖相机/物体遮挡变化）。
  parallel_for_range(h, threads_, 16u, [&](uint32_t y0, uint32_t y1) {
    for (uint32_t y = y0; y < y1; ++y) {
      for (uint32_t x = 0; x < w; ++x) {
        const size_t i = static_cast<size_t>(y) * w + x;
        const Vec3 cur_d = demod_diffuse_[i];
        const Vec3 cur_s = specular_[i] + emissive_[i];
        const float lum = luminance(cur_d + cur_s);

        bool accepted = false;
        Vec3 old_d{}, old_s{};
        float old_n = 0.0f, old_var = 0.0f;
        if (have_prev && hit_mask_[i]) {
          const float nx = ((static_cast<float>(x) + 0.5f) / static_cast<float>(w)) * 2.0f - 1.0f;
          const float ny = ((static_cast<float>(y) + 0.5f) / static_cast<float>(h)) * 2.0f - 1.0f;
          const Vec3 dir = normalize(cb_cache_.forward + cb_cache_.right * (nx * cb_cache_.half_w) +
                                     cb_cache_.up * (ny * cb_cache_.half_h));
          const Vec3 world = cam.position + dir * depth_[i];
          const auto pc = scene::mul(view_proj_prev_, scene::Vec4{world.x, world.y, world.z, 1.0f});
          if (pc.w > 1e-4f) {
            const float px = (pc.x / pc.w) * 0.5f + 0.5f;
            const float py = -(pc.y / pc.w) * 0.5f + 0.5f;
            const float sx = px * static_cast<float>(w) - 0.5f;
            const float sy = py * static_cast<float>(h) - 0.5f;
            if (sx >= 0.0f && sy >= 0.0f && sx < static_cast<float>(w - 1u) &&
                sy < static_cast<float>(h - 1u)) {
              const uint32_t x0 = static_cast<uint32_t>(sx);
              const uint32_t y0 = static_cast<uint32_t>(sy);
              const float tx = sx - static_cast<float>(x0);
              const float ty = sy - static_cast<float>(y0);
              // 4-tap bilinear history with per-tap validity (all four must be hits)
              const size_t idx00 = static_cast<size_t>(y0) * w + x0;
              const size_t idx10 = idx00 + 1u;
              const size_t idx01 = idx00 + w;
              const size_t idx11 = idx01 + 1u;
              if (accum_hit_[idx00] && accum_hit_[idx10] && accum_hit_[idx01] && accum_hit_[idx11]) {
                const Vec3 cn = normal_[i];
                const float cd = depth_[i];
                const Vec3 n_mid = normalize(accum_normal_[idx00] * ((1 - tx) * (1 - ty)) +
                                             accum_normal_[idx10] * (tx * (1 - ty)) +
                                             accum_normal_[idx01] * ((1 - tx) * ty) +
                                             accum_normal_[idx11] * (tx * ty));
                const float d_mid = accum_depth_[idx00] * ((1 - tx) * (1 - ty)) +
                                    accum_depth_[idx10] * (tx * (1 - ty)) +
                                    accum_depth_[idx01] * ((1 - tx) * ty) +
                                    accum_depth_[idx11] * (tx * ty);
                const float n_len = accum_len_[idx00] * ((1 - tx) * (1 - ty)) +
                                    accum_len_[idx10] * (tx * (1 - ty)) +
                                    accum_len_[idx01] * ((1 - tx) * ty) +
                                    accum_len_[idx11] * (tx * ty);
                const float v_mid = accum_var_[idx00] * ((1 - tx) * (1 - ty)) +
                                    accum_var_[idx10] * (tx * (1 - ty)) +
                                    accum_var_[idx01] * ((1 - tx) * ty) +
                                    accum_var_[idx11] * (tx * ty);
                if (dot(cn, n_mid) > 0.90f &&
                    std::abs(cd - d_mid) <= 0.05f * std::max(cd, 0.1f) && n_len > 0.5f) {
                  old_d = accum_diffuse_[idx00] * ((1 - tx) * (1 - ty)) +
                          accum_diffuse_[idx10] * (tx * (1 - ty)) +
                          accum_diffuse_[idx01] * ((1 - tx) * ty) +
                          accum_diffuse_[idx11] * (tx * ty);
                  old_s = accum_specular_[idx00] * ((1 - tx) * (1 - ty)) +
                          accum_specular_[idx10] * (tx * (1 - ty)) +
                          accum_specular_[idx01] * ((1 - tx) * ty) +
                          accum_specular_[idx11] * (tx * ty);
                  old_n = n_len;
                  old_var = v_mid;
                  accepted = true;
                }
              }
            }
          }
        }

        const float n_new = accepted ? std::min(old_n + 1.0f, max_len) : 1.0f;
        const float alpha = 1.0f / n_new;
        const Vec3 acc_d = accepted ? mix(old_d, cur_d, alpha) : cur_d;
        const Vec3 acc_s = accepted ? mix(old_s, cur_s, alpha) : cur_s;
        const float new_lum = luminance(acc_d + acc_s);
        const float var = accepted ? mixf(old_var, (new_lum - lum) * (new_lum - lum), alpha)
                                   : 1e-4f;

        accum_diffuse_[i] = acc_d;
        accum_specular_[i] = acc_s;
        accum_albedo_[i] = albedo_[i];
        accum_normal_[i] = normal_[i];
        accum_depth_[i] = depth_[i];
        accum_hit_[i] = hit_mask_[i];
        accum_len_[i] = n_new;
        accum_var_[i] = var;

        ping_diff_[i] = acc_d;
        ping_spec_[i] = acc_s;
        variance_[i] = std::max(var, 1e-4f);
      }
    }
  });
  history_dirty_ = false;  // 本帧已重建历史（reset_history 已在开头使 have_prev=false）
  view_proj_prev_ = view_proj;
  view_proj_prev_valid_ = true;
  ++accum_frames_;

  if (!denoise) {
    // 仅累积（不做空域滤波）：--denoise off 时保留单帧行为（历史长度上限 1，见 max_len）。
    parallel_for_range(h, threads_, 16u, [&](uint32_t y0, uint32_t y1) {
      for (uint32_t y = y0; y < y1; ++y) {
        for (uint32_t x = 0; x < w; ++x) {
          const size_t i = static_cast<size_t>(y) * w + x;
          hdr_internal_[i] = ping_diff_[i] * albedo_[i] + ping_spec_[i];
        }
      }
    });
    return;
  }

  // 2. À-trous edge-stopping spatial passes on the accumulated signal.
  constexpr float kKernel3[3] = {0.25f, 0.50f, 0.25f};
  for (uint32_t pass = 0; pass < iters; ++pass) {
    const int step = 1 << static_cast<int>(pass);
    const float sigma_l = 1.6f;

    parallel_for_range(h, threads_, 16u, [&](uint32_t y0, uint32_t y1) {
      for (uint32_t y = y0; y < y1; ++y) {
        for (uint32_t x = 0; x < w; ++x) {
          const size_t idx = static_cast<size_t>(y) * w + x;
          if (!hit_mask_[idx]) {
            pong_diff_[idx] = ping_diff_[idx];
            pong_spec_[idx] = ping_spec_[idx];
            continue;
          }

          const Vec3 c_diff = ping_diff_[idx];
          const Vec3 c_spec = ping_spec_[idx];
          const Vec3 c_norm = normal_[idx];
          const float c_depth = depth_[idx];
          const float c_rough = roughness_[idx];
          const float c_lum_d = luminance(c_diff);
          const float c_lum_s = luminance(c_spec);
          const float var_sqrt = std::sqrt(std::max(variance_[idx], 1e-4f));
          const float depth_scale = std::max(c_depth * 0.04f, 0.02f);
          const float spec_sigma_l = sigma_l * (0.25f + 0.75f * c_rough);

          Vec3 sum_d = c_diff * (kKernel3[1] * kKernel3[1]);
          Vec3 sum_s = c_spec * (kKernel3[1] * kKernel3[1]);
          float w_sum_d = kKernel3[1] * kKernel3[1];
          float w_sum_s = kKernel3[1] * kKernel3[1];

          for (int ky = -1; ky <= 1; ++ky) {
            const int ny = static_cast<int>(y) + ky * step;
            if (ny < 0 || ny >= static_cast<int>(h)) continue;
            for (int kx = -1; kx <= 1; ++kx) {
              if (kx == 0 && ky == 0) continue;
              const int nx = static_cast<int>(x) + kx * step;
              if (nx < 0 || nx >= static_cast<int>(w)) continue;

              const size_t nidx = static_cast<size_t>(ny) * w + static_cast<size_t>(nx);
              if (!hit_mask_[nidx]) continue;

              const float kw = kKernel3[ky + 1] * kKernel3[kx + 1];
              const float ndot = std::max(0.0f, dot(c_norm, normal_[nidx]));
              const float w_n = std::pow(ndot, 64.0f);
              const float dz = std::abs(c_depth - depth_[nidx]) / depth_scale;
              const float w_z = std::exp(-dz);

              const float dl_d = std::abs(c_lum_d - luminance(ping_diff_[nidx])) /
                                 (sigma_l * var_sqrt + 0.08f);
              const float w_d = kw * w_n * w_z * std::exp(-dl_d);

              const float dl_s = std::abs(c_lum_s - luminance(ping_spec_[nidx])) /
                                 (spec_sigma_l * var_sqrt + 0.05f);
              const float w_s = kw * w_n * w_z * std::exp(-dl_s);

              sum_d += ping_diff_[nidx] * w_d;
              sum_s += ping_spec_[nidx] * w_s;
              w_sum_d += w_d;
              w_sum_s += w_s;
            }
          }

          pong_diff_[idx] = sum_d * (1.0f / std::max(w_sum_d, 1e-6f));
          pong_spec_[idx] = sum_s * (1.0f / std::max(w_sum_s, 1e-6f));
        }
      }
    });

    std::swap(ping_diff_, pong_diff_);
    std::swap(ping_spec_, pong_spec_);
  }

  // 3. Remodulate diffuse albedo + specular + emission.
  parallel_for_range(h, threads_, 16u, [&](uint32_t y0, uint32_t y1) {
    for (uint32_t y = y0; y < y1; ++y) {
      for (uint32_t x = 0; x < w; ++x) {
        const size_t i = static_cast<size_t>(y) * w + x;
        hdr_internal_[i] = ping_diff_[i] * albedo_[i] + ping_spec_[i];
      }
    }
  });
}

void CpuRenderer::run_post_stage() {
  probe_sum_.fill(0.0);
  probe_count_ = 0;
  // 1. Upsample internal HDR buffer -> output HDR buffer
  if (int_w_ == out_w_ && int_h_ == out_h_) {
    std::copy(hdr_internal_.begin(), hdr_internal_.end(), hdr_output_.begin());
  } else {
    parallel_for_range(out_h_, threads_, 16u, [&](uint32_t y0, uint32_t y1) {
      const float sx = static_cast<float>(int_w_) / static_cast<float>(out_w_);
      const float sy = static_cast<float>(int_h_) / static_cast<float>(out_h_);
      for (uint32_t y = y0; y < y1; ++y) {
        const float fy = (static_cast<float>(y) + 0.5f) * sy - 0.5f;
        const int iy0 = std::clamp(static_cast<int>(std::floor(fy)), 0, static_cast<int>(int_h_) - 1);
        const int iy1 = std::clamp(iy0 + 1, 0, static_cast<int>(int_h_) - 1);
        const float ty = clampf(fy - static_cast<float>(iy0), 0.0f, 1.0f);

        for (uint32_t x = 0; x < out_w_; ++x) {
          const float fx = (static_cast<float>(x) + 0.5f) * sx - 0.5f;
          const int ix0 =
              std::clamp(static_cast<int>(std::floor(fx)), 0, static_cast<int>(int_w_) - 1);
          const int ix1 = std::clamp(ix0 + 1, 0, static_cast<int>(int_w_) - 1);
          const float tx = clampf(fx - static_cast<float>(ix0), 0.0f, 1.0f);

          const Vec3& c00 = hdr_internal_[static_cast<size_t>(iy0) * int_w_ + static_cast<size_t>(ix0)];
          const Vec3& c10 = hdr_internal_[static_cast<size_t>(iy0) * int_w_ + static_cast<size_t>(ix1)];
          const Vec3& c01 = hdr_internal_[static_cast<size_t>(iy1) * int_w_ + static_cast<size_t>(ix0)];
          const Vec3& c11 = hdr_internal_[static_cast<size_t>(iy1) * int_w_ + static_cast<size_t>(ix1)];

          const Vec3 top = mix(c00, c10, tx);
          const Vec3 bot = mix(c01, c11, tx);
          hdr_output_[static_cast<size_t>(y) * out_w_ + x] = mix(top, bot, ty);
        }
      }
    });
  }

  // 2. Optional quarter-res bloom
  const uint32_t qw = std::max(1u, out_w_ / 4u);
  const uint32_t qh = std::max(1u, out_h_ / 4u);
  if (preset_.bloom && qw >= 4u && qh >= 4u) {
    parallel_for_range(qh, threads_, 16u, [&](uint32_t y0, uint32_t y1) {
      for (uint32_t y = y0; y < y1; ++y) {
        const uint32_t sy = std::min(y * 4u + 2u, out_h_ - 1u);
        for (uint32_t x = 0; x < qw; ++x) {
          const uint32_t sx = std::min(x * 4u + 2u, out_w_ - 1u);
          const Vec3 c = hdr_output_[static_cast<size_t>(sy) * out_w_ + sx];
          const float lum = luminance(c);
          const float w_b = std::max(0.0f, lum - 1.15f) / std::max(lum, 1e-4f);
          bloom_quarter_a_[static_cast<size_t>(y) * qw + x] = c * w_b;
        }
      }
    });

    // Horizontal + vertical 5-tap blur
    parallel_for_range(qh, threads_, 16u, [&](uint32_t y0, uint32_t y1) {
      for (uint32_t y = y0; y < y1; ++y) {
        for (uint32_t x = 0; x < qw; ++x) {
          Vec3 acc{};
          for (int dx = -2; dx <= 2; ++dx) {
            const uint32_t nx = static_cast<uint32_t>(
                std::clamp(static_cast<int>(x) + dx, 0, static_cast<int>(qw) - 1));
            acc += bloom_quarter_a_[static_cast<size_t>(y) * qw + nx];
          }
          bloom_quarter_b_[static_cast<size_t>(y) * qw + x] = acc * 0.2f;
        }
      }
    });

    parallel_for_range(qh, threads_, 16u, [&](uint32_t y0, uint32_t y1) {
      for (uint32_t y = y0; y < y1; ++y) {
        for (uint32_t x = 0; x < qw; ++x) {
          Vec3 acc{};
          for (int dy = -2; dy <= 2; ++dy) {
            const uint32_t ny = static_cast<uint32_t>(
                std::clamp(static_cast<int>(y) + dy, 0, static_cast<int>(qh) - 1));
            acc += bloom_quarter_b_[static_cast<size_t>(ny) * qw + x];
          }
          bloom_quarter_a_[static_cast<size_t>(y) * qw + x] = acc * 0.2f;
        }
      }
    });
  }

  // 3. Optional subtle chromatic aberration + 显示变换 + sRGB 编码 -> RGB8
  //
  // 离线成片的观感在 look_ 里复刻（AgX view + "AgX - Medium High Contrast" look + 曝光 -2 EV +
  // 编码端 G 增益 0.91；参数与 LUT 来自 assets/pipedream/look.json，见 shared/look.hpp）。
  // look_ 未初始化时走旧行为（ACES，Narkowicz 2015）。
  parallel_for_range(out_h_, threads_, 16u, [&](uint32_t y0, uint32_t y1) {
    const float inv_w = 1.0f / static_cast<float>(out_w_);
    const float inv_h = 1.0f / static_cast<float>(out_h_);
    for (uint32_t y = y0; y < y1; ++y) {
      for (uint32_t x = 0; x < out_w_; ++x) {
        const size_t idx = static_cast<size_t>(y) * out_w_ + x;
        Vec3 col = hdr_output_[idx];

        if (preset_.chromatic_aberration) {
          const float u = (static_cast<float>(x) + 0.5f) * inv_w - 0.5f;
          const float v = (static_cast<float>(y) + 0.5f) * inv_h - 0.5f;
          const int ox = static_cast<int>(std::round(u * 2.0f));
          const int oy = static_cast<int>(std::round(v * 2.0f));
          const uint32_t rx = static_cast<uint32_t>(
              std::clamp(static_cast<int>(x) + ox, 0, static_cast<int>(out_w_) - 1));
          const uint32_t ry = static_cast<uint32_t>(
              std::clamp(static_cast<int>(y) + oy, 0, static_cast<int>(out_h_) - 1));
          const uint32_t bx = static_cast<uint32_t>(
              std::clamp(static_cast<int>(x) - ox, 0, static_cast<int>(out_w_) - 1));
          const uint32_t by = static_cast<uint32_t>(
              std::clamp(static_cast<int>(y) - oy, 0, static_cast<int>(out_h_) - 1));
          col.x = hdr_output_[static_cast<size_t>(ry) * out_w_ + rx].x;
          col.z = hdr_output_[static_cast<size_t>(by) * out_w_ + bx].z;
        }

        if (preset_.bloom && qw >= 4u && qh >= 4u) {
          const uint32_t bx = std::min(x / 4u, qw - 1u);
          const uint32_t by = std::min(y / 4u, qh - 1u);
          col += bloom_quarter_a_[static_cast<size_t>(by) * qw + bx] * 0.06f;
        }

        Vec3 out_display{};
        if (std::getenv("PD_HDR_NOLOOK")) {
          out_display = {clampf(col.x, 0.0f, 1.0f), clampf(col.y, 0.0f, 1.0f), clampf(col.z, 0.0f, 1.0f)};
        } else if (!look_.ready()) {
          // look 未加载（无 look.json / baked LUT）时退回 ACES。
          out_display = Look::aces(col);
        } else {
          out_display = look_.apply(col, look_gain_);
        }

        // 标定探针累加（每 4x4 抽一个像素，开销可忽略）
        if ((x & 3u) == 0u && (y & 3u) == 0u) {
          double* acc = probe_sum_.data();
          acc[0] += col.x; acc[1] += col.y; acc[2] += col.z;
          const Vec3 agx = look_.to_agx_log(col);
          acc[3] += agx.x; acc[4] += agx.y; acc[5] += agx.z;
          const Vec3 no_gain_disp = look_.tonemap_only(col);
          acc[6] += no_gain_disp.x; acc[7] += no_gain_disp.y; acc[8] += no_gain_disp.z;
          const Vec3 aces = Look::aces(col);
          acc[9] += aces.x; acc[10] += aces.y; acc[11] += aces.z;
          ++probe_count_;
        }

        const size_t off = idx * 3u;
        output_rgb8_[off + 0] = static_cast<uint8_t>(std::lround(clampf(out_display.x, 0.0f, 1.0f) * 255.0f));
        output_rgb8_[off + 1] = static_cast<uint8_t>(std::lround(clampf(out_display.y, 0.0f, 1.0f) * 255.0f));
        output_rgb8_[off + 2] = static_cast<uint8_t>(std::lround(clampf(out_display.z, 0.0f, 1.0f) * 255.0f));
      }
    }
  });
}

void CpuRenderer::compute_output_metrics(double& out_mean, double& out_var,
                                         double& out_lap_var) const {
  const size_t total_bytes = output_rgb8_.size();
  if (total_bytes == 0) {
    out_mean = 0.0;
    out_var = 0.0;
    out_lap_var = 0.0;
    return;
  }

  double sum = 0.0;
  double sum_sq = 0.0;
  for (uint8_t b : output_rgb8_) {
    const double v = static_cast<double>(b);
    sum += v;
    sum_sq += v * v;
  }
  const double n = static_cast<double>(total_bytes);
  out_mean = sum / n;
  out_var = std::max(0.0, (sum_sq / n) - out_mean * out_mean);

  // 3x3 discrete Laplacian variance on Rec.709 luma (0..255 scale)
  if (out_w_ < 3u || out_h_ < 3u) {
    out_lap_var = 0.0;
    return;
  }

  auto luma_at = [&](uint32_t x, uint32_t y) -> double {
    const size_t off = (static_cast<size_t>(y) * out_w_ + x) * 3u;
    return 0.2126 * static_cast<double>(output_rgb8_[off + 0]) +
           0.7152 * static_cast<double>(output_rgb8_[off + 1]) +
           0.0722 * static_cast<double>(output_rgb8_[off + 2]);
  };

  double lap_sum = 0.0;
  double lap_sum_sq = 0.0;
  uint64_t lap_count = 0;
  for (uint32_t y = 1; y + 1 < out_h_; ++y) {
    for (uint32_t x = 1; x + 1 < out_w_; ++x) {
      const double lap = 4.0 * luma_at(x, y) - luma_at(x - 1, y) - luma_at(x + 1, y) -
                         luma_at(x, y - 1) - luma_at(x, y + 1);
      lap_sum += lap;
      lap_sum_sq += lap * lap;
      ++lap_count;
    }
  }
  const double ln = static_cast<double>(lap_count);
  const double lap_mean = lap_sum / ln;
  out_lap_var = std::max(0.0, (lap_sum_sq / ln) - lap_mean * lap_mean);
}

bool CpuRenderer::write_ppm(const std::string& path) const {
  if (path.empty() || output_rgb8_.empty()) return false;
  std::error_code ec;
  const auto parent = std::filesystem::path(path).parent_path();
  if (!parent.empty()) {
    std::filesystem::create_directories(parent, ec);
  }
  std::ofstream out(path, std::ios::binary);
  if (!out) return false;
  char header[64];
  const int hlen = std::snprintf(header, sizeof(header), "P6\n%u %u\n255\n", out_w_, out_h_);
  if (hlen <= 0) return false;
  out.write(header, hlen);
  out.write(reinterpret_cast<const char*>(output_rgb8_.data()),
            static_cast<std::streamsize>(output_rgb8_.size()));
  return static_cast<bool>(out);
}

CpuFrameResult CpuRenderer::render_frame(uint64_t frame_index) {
  using Clock = std::chrono::steady_clock;
  const auto t_start = Clock::now();

  CpuFrameResult res{};
  res.frame_index = frame_index;

  const auto t_pt0 = Clock::now();
  run_pathtrace_stage(frame_index, res.nan_pixels);
  const auto t_pt1 = Clock::now();
  res.pathtrace_ms = std::chrono::duration<double, std::milli>(t_pt1 - t_pt0).count();

  const auto t_dn0 = Clock::now();
  run_denoise_stage(frame_index);
  const auto t_dn1 = Clock::now();
  res.denoise_ms = std::chrono::duration<double, std::milli>(t_dn1 - t_dn0).count();

  const auto t_post0 = Clock::now();
  run_post_stage();
  const auto t_post1 = Clock::now();
  res.post_ms = std::chrono::duration<double, std::milli>(t_post1 - t_post0).count();

  if (opts_.hud_overlay) {
    const auto t_hud0 = Clock::now();
    HudOverlayContext hctx{};
    hctx.frame = &res;
    opts_.hud_overlay(output_rgb8_.data(), out_w_, out_h_, out_w_, hctx);
    const auto t_hud1 = Clock::now();
    res.hud_ms = std::chrono::duration<double, std::milli>(t_hud1 - t_hud0).count();
  }

  compute_output_metrics(res.image_mean, res.image_variance, res.laplacian_variance);
  if (probe_count_ > 0u) {
    const double inv = 1.0 / static_cast<double>(probe_count_);
    for (int c = 0; c < 3; ++c) {
      res.hdr_mean[c] = probe_sum_[static_cast<size_t>(c)] * inv;
      res.agx_mean[c] = probe_sum_[static_cast<size_t>(3 + c)] * inv;
      res.srgb_tonemap_mean[c] = probe_sum_[static_cast<size_t>(6 + c)] * inv;
      res.srgb_aces_mean[c] = probe_sum_[static_cast<size_t>(9 + c)] * inv;
    }
    res.mean_luminance_linear =
        0.2126 * res.hdr_mean[0] + 0.7152 * res.hdr_mean[1] + 0.0722 * res.hdr_mean[2];
  }

  const auto t_io0 = Clock::now();
  if (!opts_.out_dir.empty()) {
    char fname[64];
    std::snprintf(fname, sizeof(fname), "frame_%04llu.ppm",
                  static_cast<unsigned long long>(frame_index));
    const std::filesystem::path p = std::filesystem::path(opts_.out_dir) / fname;
    if (write_ppm(p.string())) {
      res.ppm_path = p.string();
    }
  }
  const auto t_io1 = Clock::now();
  res.io_ms = std::chrono::duration<double, std::milli>(t_io1 - t_io0).count();

  const auto t_end = Clock::now();
  res.total_ms = std::chrono::duration<double, std::milli>(t_end - t_start).count();
  history_results_.push_back(res);
  return res;
}

CpuRunSummary CpuRenderer::build_summary() const {
  CpuRunSummary s{};
  s.preset = core::to_string(level_);
  s.frames = static_cast<uint64_t>(history_results_.size());
  s.spp = preset_.spp;
  s.bounces = preset_.max_bounces;
  s.denoise = opts_.denoise_enabled && (preset_.atrous_iterations > 0u);
  s.atrous_iterations = opts_.denoise_enabled ? preset_.atrous_iterations : 0u;
  s.samples_per_pixel = preset_.spp;
  s.internal_width = int_w_;
  s.internal_height = int_h_;
  s.output_width = out_w_;
  s.output_height = out_h_;
  s.render_scale = preset_.render_scale;
  s.threads = threads_;
  s.bvh_build_ms = bvh_build_ms_;
  s.scene_triangles = scene_ ? static_cast<uint64_t>(scene_->triangles.size()) : 0u;
  s.emissive_triangles = scene_ ? static_cast<uint64_t>(scene_->emissive_triangles.size()) : 0u;

  if (!history_results_.empty()) {
    double sum_ms = 0.0, sum_pt = 0.0, sum_dn = 0.0, sum_post = 0.0, sum_io = 0.0;
    for (const auto& r : history_results_) {
      sum_ms += r.total_ms;
      sum_pt += r.pathtrace_ms;
      sum_dn += r.denoise_ms;
      sum_post += r.post_ms;
      sum_io += r.io_ms;
      s.nan_pixels += r.nan_pixels;
    }
    const double n = static_cast<double>(history_results_.size());
    s.avg_frame_ms = sum_ms / n;
    s.avg_fps = (s.avg_frame_ms > 1e-6) ? (1000.0 / s.avg_frame_ms) : 0.0;
    s.avg_pathtrace_ms = sum_pt / n;
    s.avg_denoise_ms = sum_dn / n;
    s.avg_post_ms = sum_post / n;
    s.avg_io_ms = sum_io / n;

    // Report final frame pixel health metrics
    const auto& last = history_results_.back();
    s.image_mean = last.image_mean;
    s.image_variance = last.image_variance;
    s.laplacian_variance = last.laplacian_variance;
  }
  return s;
}

std::string CpuRunSummary::to_json() const {
  std::ostringstream oss;
  oss.setf(std::ios::fixed);
  oss.precision(4);
  oss << "{\n"
      << "  \"backend\": \"cpu\",\n"
      << "  \"preset\": \"" << preset << "\",\n"
      << "  \"frames\": " << frames << ",\n"
      << "  \"avg_fps\": " << avg_fps << ",\n"
      << "  \"avg_frame_ms\": " << avg_frame_ms << ",\n"
      << "  \"spp\": " << spp << ",\n"
      << "  \"bounces\": " << bounces << ",\n"
      << "  \"denoise\": " << (denoise ? "true" : "false") << ",\n"
      << "  \"atrous_iterations\": " << atrous_iterations << ",\n"
      << "  \"samples_per_pixel\": " << samples_per_pixel << ",\n"
      << "  \"image_mean\": " << image_mean << ",\n"
      << "  \"image_variance\": " << image_variance << ",\n"
      << "  \"laplacian_variance\": " << laplacian_variance << ",\n"
      << "  \"nan_pixels\": " << nan_pixels << ",\n"
      << "  \"internal_width\": " << internal_width << ",\n"
      << "  \"internal_height\": " << internal_height << ",\n"
      << "  \"output_width\": " << output_width << ",\n"
      << "  \"output_height\": " << output_height << ",\n"
      << "  \"render_scale\": " << render_scale << ",\n"
      << "  \"threads\": " << threads << ",\n"
      << "  \"scene_triangles\": " << scene_triangles << ",\n"
      << "  \"emissive_triangles\": " << emissive_triangles << ",\n"
      << "  \"bvh_build_ms\": " << bvh_build_ms << ",\n"
      << "  \"stage_ms\": {\n"
      << "    \"pathtrace\": " << avg_pathtrace_ms << ",\n"
      << "    \"denoise\": " << avg_denoise_ms << ",\n"
      << "    \"post\": " << avg_post_ms << ",\n"
      << "    \"io\": " << avg_io_ms << "\n"
      << "  }\n"
      << "}";
  return oss.str();
}

}  // namespace vkpt::cpu
