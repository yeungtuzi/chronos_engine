// material.hpp — Shared PBR material, neutral scene data, and texture mip sampling.
//
// GLSL 对应文件与函数名（供 T5/T6/T7 GPU 实现对齐）：
//   * shaders/include/material.glsl :
//       - struct Material (std430, 64 bytes)
//       - struct Vertex   (std430, 48 bytes)
//       - struct Triangle (std430, 16 bytes)
//       - struct EmissiveTriangle (std430, 32 bytes)
//       - evalMaterial(Material mat, float u, float v, float lod) <-> evaluate_material
//   * GLSL built-in sampler2D :
//       - textureLod(tex, vec2(u, v), lod)                        <-> sample_texture_mip
#pragma once

#include "shared/math_types.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

namespace vkpt::shared {

inline constexpr uint32_t kSharedMatFlagEmissive = 1u << 0;
inline constexpr uint32_t kSharedMatFlagMetal = 1u << 1;
inline constexpr uint32_t kSharedMatFlagThinGlass = 1u << 2;
inline constexpr uint32_t kSharedMatFlagBackfaceCull = 1u << 5;
inline constexpr uint32_t kSharedMatFlagNoShadow = 1u << 6;
inline constexpr uint32_t kSharedMatFlagEnvReflect = 1u << 7;

// GLSL: shaders/include/material.glsl :: struct Vertex (48 bytes, std430)
//   vec4 pos_u;     // xyz = position, w = u
//   vec4 norm_v;    // xyz = normal,   w = v
//   vec4 tangent;   // xyz = tangent,  w = bitangent sign
struct alignas(16) Vertex {
  float pos[3]{};
  float u = 0.0f;
  float normal[3]{};
  float v = 0.0f;
  float tangent[4]{1.0f, 0.0f, 0.0f, 1.0f};
};
static_assert(sizeof(Vertex) == 48, "Vertex must be 48 bytes for GPU std430");

// GLSL: shaders/include/material.glsl :: struct Triangle (16 bytes, std430)
//   uvec4 data; // x=i0, y=i1, z=i2, w=mat_id
struct alignas(16) Triangle {
  uint32_t i0 = 0;
  uint32_t i1 = 0;
  uint32_t i2 = 0;
  uint32_t mat_id = 0;
};
static_assert(sizeof(Triangle) == 16, "Triangle must be 16 bytes for GPU std430");

// GLSL: shaders/include/material.glsl :: struct Material (64 bytes, std430)
//   vec4 base_color_metallic;    // xyz = base_color, w = metallic
//   vec4 emissive_roughness;     // xyz = emissive,   w = roughness
//   vec4 ior_coat_flags;         // x = ior, y = clearcoat, z = clearcoat_roughness, floatBitsToUint(w) = flags
//   ivec4 tex_indices;           // x = albedo_tex, y = normal_tex, z = roughness_tex, w = emissive_tex
struct alignas(16) Material {
  float base_color[3]{0.8f, 0.8f, 0.8f};
  float metallic = 0.0f;
  float emissive[3]{0.0f, 0.0f, 0.0f};
  float roughness = 0.5f;
  float ior = 1.5f;
  float clearcoat = 0.0f;
  float clearcoat_roughness = 0.1f;
  uint32_t flags = 0u;
  int32_t albedo_tex = -1;
  int32_t normal_tex = -1;
  int32_t roughness_tex = -1;
  int32_t emissive_tex = -1;
};
static_assert(sizeof(Material) == 64, "Material must be 64 bytes for GPU std430");

// GLSL: shaders/include/material.glsl :: struct EmissiveTriangle (32 bytes, std430)
//   uvec4 tri_and_area; // x = tri_index, float area, float cdf, float pdf
//   vec4  emission_pow; // xyz = emission, w = power
struct alignas(16) EmissiveTriangle {
  uint32_t tri_index = 0;
  float area = 0.0f;
  float cdf = 0.0f;
  float pdf = 0.0f;
  float emission[3]{0.0f, 0.0f, 0.0f};
  float power = 0.0f;
};
static_assert(sizeof(EmissiveTriangle) == 32, "EmissiveTriangle must be 32 bytes for GPU std430");

struct TextureMipLevel {
  uint32_t width = 0;
  uint32_t height = 0;
  std::vector<uint8_t> rgba8;  // row-major RGBA8
};

struct TextureMipChain {
  std::vector<TextureMipLevel> mips;
  bool is_srgb = true;
};

struct EvaluatedMaterial {
  Vec3 base_color{0.8f, 0.8f, 0.8f};
  Vec3 emissive{0.0f, 0.0f, 0.0f};
  float metallic = 0.0f;
  float roughness = 0.5f;
  float ior = 1.5f;
};

struct CameraParams {
  Vec3 position{0.0f, 1.95f, 4.4f};
  Vec3 look_at{0.0f, 1.25f, -2.0f};
  Vec3 world_up{0.0f, 1.0f, 0.0f};
  float fov_y_deg = 52.0f;
  float aperture = 0.03f;
  float focus_dist = 6.0f;
};

// Analytic light (POINT / SPOT / SUN / AREA_DISK), 64 bytes std430-aligned.
enum class AnalyticLightType : uint32_t {
  Point = 0u,
  Spot = 1u,
  Sun = 2u,
  AreaDisk = 3u,
};

struct alignas(16) AnalyticLight {
  float pos[3]{0.0f, 0.0f, 0.0f};
  uint32_t type = 0u;  // AnalyticLightType
  float dir[3]{0.0f, -1.0f, 0.0f};
  float spot_cos_outer = -1.0f;
  float color[3]{1.0f, 1.0f, 1.0f};
  float energy = 0.0f;
  float radius = 0.1f;
  float spot_cos_inner = 1.0f;
  float area = 0.0314159f;
  uint32_t flags = 0u;
};
static_assert(sizeof(AnalyticLight) == 64, "AnalyticLight must be 64 bytes for GPU std430");

struct WorldParams {
  Vec3 bg_color{0.01f, 0.013f, 0.022f};
  float bg_strength = 0.5f;
  Vec3 volume_color{0.72f, 0.82f, 1.0f};
  float volume_density = 0.0f;
  float volume_anisotropy = 0.2f;
  bool use_preetham_sky = true;
};

// Neutral scene input consumed by both CPU backend and GPU uploaders (T4 compatible).
struct SceneData {
  std::vector<Vertex> vertices;
  std::vector<Triangle> triangles;
  std::vector<Material> materials;
  std::vector<EmissiveTriangle> emissive_triangles;
  std::vector<TextureMipChain> textures;
  std::vector<AnalyticLight> lights;
  WorldParams world{};
  float total_emissive_power = 0.0f;
  CameraParams default_camera{};
  // 上一帧相机（时间重投影 / motion vectors）。position 与 look_at 相等表示无历史。
  CameraParams prev_camera{};
  // 预烘间接辐照探针体（assets/pipedream/probes.bin）。值 = Cycles DIFFUSE bake 的
  // 6 面均值，单位相当于入射辐照度/π；漫反射间接项直接用 albedo * probe（不再除 π）。
  struct IrradianceProbe {
    uint32_t grid[3]{0, 0, 0};
    float bbox_min[3]{0, 0, 0};
    float bbox_max[3]{0, 0, 0};
    std::vector<float> rgb;  // grid[2] x grid[1] x grid[0] x 3（z 最慢，x 最快）
    bool valid() const {
      return grid[0] >= 2u && grid[1] >= 2u && grid[2] >= 2u &&
             rgb.size() == size_t(grid[0]) * grid[1] * grid[2] * 3u;
    }
  };
  IrradianceProbe probes{};
};

inline Vec4 sample_mip_bilinear(const TextureMipLevel& mip, float u, float v, bool is_srgb) {
  if (mip.width == 0 || mip.height == 0 || mip.rgba8.size() < size_t(mip.width) * mip.height * 4u) {
    return {1.0f, 1.0f, 1.0f, 1.0f};
  }
  const float fu = u - std::floor(u);
  const float fv = v - std::floor(v);
  const float fx = fu * static_cast<float>(mip.width) - 0.5f;
  const float fy = fv * static_cast<float>(mip.height) - 0.5f;
  const int x0 = static_cast<int>(std::floor(fx));
  const int y0 = static_cast<int>(std::floor(fy));
  const float tx = fx - static_cast<float>(x0);
  const float ty = fy - static_cast<float>(y0);

  auto wrap = [](int idx, uint32_t dim) -> uint32_t {
    const int m = static_cast<int>(dim);
    int r = idx % m;
    if (r < 0) r += m;
    return static_cast<uint32_t>(r);
  };

  auto fetch = [&](uint32_t x, uint32_t y) -> Vec4 {
    const size_t off = (static_cast<size_t>(y) * mip.width + x) * 4u;
    const float r = static_cast<float>(mip.rgba8[off + 0]) * (1.0f / 255.0f);
    const float g = static_cast<float>(mip.rgba8[off + 1]) * (1.0f / 255.0f);
    const float b = static_cast<float>(mip.rgba8[off + 2]) * (1.0f / 255.0f);
    const float a = static_cast<float>(mip.rgba8[off + 3]) * (1.0f / 255.0f);
    if (is_srgb) {
      return {srgb_to_linear(r), srgb_to_linear(g), srgb_to_linear(b), a};
    }
    return {r, g, b, a};
  };

  const uint32_t ix0 = wrap(x0, mip.width);
  const uint32_t ix1 = wrap(x0 + 1, mip.width);
  const uint32_t iy0 = wrap(y0, mip.height);
  const uint32_t iy1 = wrap(y0 + 1, mip.height);

  const Vec4 c00 = fetch(ix0, iy0);
  const Vec4 c10 = fetch(ix1, iy0);
  const Vec4 c01 = fetch(ix0, iy1);
  const Vec4 c11 = fetch(ix1, iy1);

  const float w00 = (1.0f - tx) * (1.0f - ty);
  const float w10 = tx * (1.0f - ty);
  const float w01 = (1.0f - tx) * ty;
  const float w11 = tx * ty;

  return {
      c00.x * w00 + c10.x * w10 + c01.x * w01 + c11.x * w11,
      c00.y * w00 + c10.y * w10 + c01.y * w01 + c11.y * w11,
      c00.z * w00 + c10.z * w10 + c01.z * w01 + c11.z * w11,
      c00.w * w00 + c10.w * w10 + c01.w * w01 + c11.w * w11,
  };
}

// GLSL: textureLod(sampler2D tex, vec2(u, v), lod)
inline Vec4 sample_texture_mip(const TextureMipChain& tex, float u, float v, float lod) {
  if (tex.mips.empty()) return {1.0f, 1.0f, 1.0f, 1.0f};
  const float max_lod = static_cast<float>(tex.mips.size() - 1);
  const float clod = clampf(lod, 0.0f, max_lod);
  const size_t l0 = static_cast<size_t>(std::floor(clod));
  const size_t l1 = std::min(l0 + 1, tex.mips.size() - 1);
  const float frac = clod - static_cast<float>(l0);
  const Vec4 a = sample_mip_bilinear(tex.mips[l0], u, v, tex.is_srgb);
  if (l0 == l1 || frac <= 1e-4f) return a;
  const Vec4 b = sample_mip_bilinear(tex.mips[l1], u, v, tex.is_srgb);
  return {
      mixf(a.x, b.x, frac),
      mixf(a.y, b.y, frac),
      mixf(a.z, b.z, frac),
      mixf(a.w, b.w, frac),
  };
}

// GLSL: shaders/include/material.glsl :: evalMaterial(mat, u, v, lod)
inline EvaluatedMaterial evaluate_material(const Material& mat,
                                           const std::vector<TextureMipChain>& textures,
                                           float u, float v, float lod) {
  EvaluatedMaterial out{};
  out.base_color = {mat.base_color[0], mat.base_color[1], mat.base_color[2]};
  out.emissive = {mat.emissive[0], mat.emissive[1], mat.emissive[2]};
  out.metallic = saturate(mat.metallic);
  out.roughness = clampf(mat.roughness, 0.02f, 1.0f);
  out.ior = mat.ior;

  if (mat.albedo_tex >= 0 && static_cast<size_t>(mat.albedo_tex) < textures.size()) {
    const Vec4 texel = sample_texture_mip(textures[static_cast<size_t>(mat.albedo_tex)], u, v, lod);
    out.base_color = out.base_color * texel.xyz();
  }
  if (mat.roughness_tex >= 0 && static_cast<size_t>(mat.roughness_tex) < textures.size()) {
    const Vec4 texel =
        sample_texture_mip(textures[static_cast<size_t>(mat.roughness_tex)], u, v, lod);
    out.roughness = clampf(out.roughness * texel.y, 0.02f, 1.0f);
  }
  if (mat.emissive_tex >= 0 && static_cast<size_t>(mat.emissive_tex) < textures.size()) {
    const Vec4 texel =
        sample_texture_mip(textures[static_cast<size_t>(mat.emissive_tex)], u, v, lod);
    out.emissive = out.emissive * texel.xyz();
  }
  return out;
}

// Builds area*luminance-weighted PDF/CDF over all emissive triangles for NEE.
inline void rebuild_emissive_table(SceneData& scene) {
  scene.emissive_triangles.clear();
  scene.total_emissive_power = 0.0f;

  for (uint32_t ti = 0; ti < static_cast<uint32_t>(scene.triangles.size()); ++ti) {
    const Triangle& tri = scene.triangles[ti];
    if (tri.mat_id >= scene.materials.size()) continue;
    const Material& mat = scene.materials[tri.mat_id];
    const Vec3 em{mat.emissive[0], mat.emissive[1], mat.emissive[2]};
    const float lum = luminance(em);
    if (lum <= 1e-6f) continue;

    const Vec3 p0{scene.vertices[tri.i0].pos[0], scene.vertices[tri.i0].pos[1],
                  scene.vertices[tri.i0].pos[2]};
    const Vec3 p1{scene.vertices[tri.i1].pos[0], scene.vertices[tri.i1].pos[1],
                  scene.vertices[tri.i1].pos[2]};
    const Vec3 p2{scene.vertices[tri.i2].pos[0], scene.vertices[tri.i2].pos[1],
                  scene.vertices[tri.i2].pos[2]};
    const float area = 0.5f * length(cross(p1 - p0, p2 - p0));
    if (area <= 1e-10f) continue;

    EmissiveTriangle et{};
    et.tri_index = ti;
    et.area = area;
    et.emission[0] = em.x;
    et.emission[1] = em.y;
    et.emission[2] = em.z;
    et.power = area * lum;
    scene.total_emissive_power += et.power;
    scene.emissive_triangles.push_back(et);
  }

  if (scene.total_emissive_power <= 0.0f) return;

  float running = 0.0f;
  const float inv_total = 1.0f / scene.total_emissive_power;
  for (size_t i = 0; i < scene.emissive_triangles.size(); ++i) {
    auto& et = scene.emissive_triangles[i];
    et.pdf = et.power * inv_total;
    running += et.pdf;
    et.cdf = running;
  }
  if (!scene.emissive_triangles.empty()) {
    scene.emissive_triangles.back().cdf = 1.0f;
  }
}

}  // namespace vkpt::shared
