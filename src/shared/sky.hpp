// sky.hpp — Procedural Preetham-style sky/sun and emissive area-light NEE + PDFs.
//
// GLSL 对应文件与函数名（供 T6 GPU 实现对齐）：
//   * shaders/include/sky_nee.glsl :
//       - struct SkyParams
//       - preethamPerezFactor(float cosTheta, float cosGamma)     <-> preetham_perez_factor
//       - evalSky(vec3 dir, SkyParams sky, bool includeSunDisk)   <-> eval_sky
//       - sampleSun(SkyParams sky, float u1, float u2, ...)       <-> sample_sun_light
//       - sunPdf(vec3 dir, SkyParams sky)                         <-> sun_light_pdf
//       - skyLightPdf(vec3 dir, SkyParams sky)                    <-> sky_light_pdf
//       - sampleSkyLight(SkyParams sky, float uSel, float u1, float u2, ...) <-> sample_sky_light
//       - sampleEmissiveLight(vec3 refPos, float u0, float u1, float u2) <-> sample_emissive_light
//       - emissiveLightPdfSolidAngle(uint triIdx, vec3 refPos, vec3 hitPos, vec3 lightN) <-> emissive_light_pdf_solid_angle
//       - computeFireflyLimit / fireflyClamp / applyRussianRoulette <-> compute_firefly_limit / firefly_clamp / apply_russian_roulette
#pragma once

#include "shared/material.hpp"
#include "shared/math_types.hpp"
#include "shared/sampling.hpp"

#include <algorithm>
#include <cmath>

namespace vkpt::shared {

inline constexpr float kSkySunSampleProb = 0.65f;

struct SkyParams {
  Vec3 sun_dir = normalize(Vec3{-0.35f, 0.78f, 0.52f});
  Vec3 sun_radiance{14.0f, 12.5f, 10.0f};
  float sun_cos_angle = 0.9965f;  // ~4.79 deg half-angle for soft sunlight shadows
  Vec3 zenith_color{0.18f, 0.36f, 0.72f};
  Vec3 horizon_color{0.68f, 0.78f, 0.90f};
  Vec3 ground_color{0.08f, 0.08f, 0.09f};
  float sky_intensity = 1.65f;
};

// GLSL: sky_nee.glsl :: preethamPerezFactor(float cosTheta, float cosGamma)
inline float preetham_perez_factor(float cos_theta, float cos_gamma) {
  const float ct = std::max(cos_theta, 0.02f);
  const float gamma = std::acos(clampf(cos_gamma, -1.0f, 1.0f));
  const float f_horizon = 1.0f - 0.85f * std::exp(-0.32f / ct);
  const float f_sun = 1.0f + 1.8f * std::exp(-3.0f * gamma) + 0.35f * cos_gamma * cos_gamma;
  const float norm = (1.0f - 0.85f * std::exp(-0.32f)) *
                     (1.0f + 1.8f * std::exp(-3.0f * 0.68f) + 0.35f * 0.60f);
  return clampf((f_horizon * f_sun) / std::max(norm, 0.1f), 0.35f, 3.2f);
}

// GLSL: sky_nee.glsl :: evalSky(vec3 dir, SkyParams sky, bool includeSunDisk)
inline Vec3 eval_sky(const Vec3& dir, const SkyParams& sky, bool include_sun_disk = true) {
  const Vec3 d = normalize(dir);
  Vec3 col{};
  if (d.y >= 0.0f) {
    const float t = std::pow(1.0f - saturate(d.y), 2.5f);
    const float sun_cos = std::max(0.0f, dot(d, sky.sun_dir));
    const float perez = mixf(1.0f, preetham_perez_factor(d.y, dot(d, sky.sun_dir)), 0.55f);
    col = mix(sky.zenith_color, sky.horizon_color, t) * (sky.sky_intensity * perez);
    // Subtle circumsolar scattering glow
    col += Vec3{0.35f, 0.28f, 0.18f} * std::pow(sun_cos, 12.0f) * sky.sky_intensity;
  } else {
    const float t = saturate(-d.y * 3.0f);
    col = mix(sky.horizon_color * 0.45f, sky.ground_color, t);
  }
  if (include_sun_disk && dot(d, sky.sun_dir) >= sky.sun_cos_angle) {
    col += sky.sun_radiance;
  }
  return col;
}

// GLSL: sky_nee.glsl :: sunPdf(vec3 dir, SkyParams sky)
inline float sun_light_pdf(const Vec3& dir, const SkyParams& sky) {
  if (dot(dir, sky.sun_dir) < sky.sun_cos_angle) return 0.0f;
  const float solid_angle = kTwoPi * (1.0f - sky.sun_cos_angle);
  return 1.0f / std::max(solid_angle, 1e-8f);
}

// GLSL: sky_nee.glsl :: sampleSun(SkyParams sky, float u1, float u2, out vec3 dir, out vec3 rad, out float pdf)
inline bool sample_sun_light(const SkyParams& sky, float u1, float u2, Vec3& out_dir,
                             Vec3& out_radiance, float& out_pdf) {
  const float cos_theta = mixf(sky.sun_cos_angle, 1.0f, saturate(u1));
  const float sin_theta = std::sqrt(std::max(0.0f, 1.0f - cos_theta * cos_theta));
  const float phi = kTwoPi * u2;

  Vec3 t, b;
  make_orthonormal_basis(sky.sun_dir, t, b);
  out_dir = normalize(t * (sin_theta * std::cos(phi)) +
                      b * (sin_theta * std::sin(phi)) +
                      sky.sun_dir * cos_theta);

  const float solid_angle = kTwoPi * (1.0f - sky.sun_cos_angle);
  out_pdf = 1.0f / std::max(solid_angle, 1e-8f);
  out_radiance = sky.sun_radiance;
  return true;
}

// GLSL: sky_nee.glsl :: skyLightPdf(vec3 dir, SkyParams sky)
inline float sky_light_pdf(const Vec3& dir, const SkyParams& sky) {
  const float p_sun = (sky.sun_dir.y > -0.05f) ? kSkySunSampleProb : 0.0f;
  const float pdf_sun = sun_light_pdf(dir, sky);
  const float pdf_dome = (dir.y >= 0.0f) ? (1.0f / kTwoPi) : 0.0f;
  return p_sun * pdf_sun + (1.0f - p_sun) * pdf_dome;
}

// GLSL: sky_nee.glsl :: sampleSkyLight(SkyParams sky, float uSelect, float u1, float u2, out vec3 outDir, out vec3 outRad, out float outPdf)
inline bool sample_sky_light(const SkyParams& sky, float u_select, float u1, float u2,
                             Vec3& out_dir, Vec3& out_radiance, float& out_pdf) {
  const float p_sun = (sky.sun_dir.y > -0.05f) ? kSkySunSampleProb : 0.0f;
  if (u_select < p_sun) {
    Vec3 dummy_rad{};
    float dummy_pdf = 0.0f;
    sample_sun_light(sky, u1, u2, out_dir, dummy_rad, dummy_pdf);
  } else {
    const float cos_theta = saturate(u1);
    const float sin_theta = std::sqrt(std::max(0.0f, 1.0f - cos_theta * cos_theta));
    const float phi = kTwoPi * u2;
    out_dir = {sin_theta * std::cos(phi), cos_theta, sin_theta * std::sin(phi)};
  }
  out_radiance = eval_sky(out_dir, sky, true);
  out_pdf = sky_light_pdf(out_dir, sky);
  return out_pdf > 1e-8f;
}

struct AreaLightSample {
  Vec3 position{};
  Vec3 normal{};
  Vec3 radiance{};
  float pdf_solid_angle = 0.0f;
  float distance = 0.0f;
  uint32_t tri_index = 0;
  bool valid = false;
};

// GLSL: sky_nee.glsl :: sampleEmissiveLight(...)
inline AreaLightSample sample_emissive_light(const SceneData& scene, const Vec3& ref_pos,
                                             float u_select, float u1, float u2) {
  AreaLightSample out{};
  const size_t n = scene.emissive_triangles.size();
  if (n == 0) return out;

  // Binary search over CDF
  size_t lo = 0;
  size_t hi = n - 1;
  while (lo < hi) {
    const size_t mid = (lo + hi) >> 1;
    if (scene.emissive_triangles[mid].cdf < u_select) {
      lo = mid + 1;
    } else {
      hi = mid;
    }
  }

  const EmissiveTriangle& et = scene.emissive_triangles[lo];
  const Triangle& tri = scene.triangles[et.tri_index];
  const Vertex& v0 = scene.vertices[tri.i0];
  const Vertex& v1 = scene.vertices[tri.i1];
  const Vertex& v2 = scene.vertices[tri.i2];
  const Vec3 p0{v0.pos[0], v0.pos[1], v0.pos[2]};
  const Vec3 p1{v1.pos[0], v1.pos[1], v1.pos[2]};
  const Vec3 p2{v2.pos[0], v2.pos[1], v2.pos[2]};

  const Vec2 bary = sample_triangle_barycentric(u1, u2);
  const float b1 = bary.x;
  const float b2 = bary.y;
  const float b0 = 1.0f - b1 - b2;

  const Vec3 light_pos = b0 * p0 + b1 * p1 + b2 * p2;
  Vec3 light_n = cross(p1 - p0, p2 - p0);
  const float nlen = length(light_n);
  if (nlen <= 1e-10f) return out;
  light_n = light_n * (1.0f / nlen);

  // Align geometric normal with vertex normal (supports both CW and CCW emitter meshes).
  const Vec3 vn{
      v0.normal[0] + v1.normal[0] + v2.normal[0],
      v0.normal[1] + v1.normal[1] + v2.normal[1],
      v0.normal[2] + v1.normal[2] + v2.normal[2],
  };
  if (length_sq(vn) > 1e-10f && dot(light_n, vn) < 0.0f) {
    light_n = -light_n;
  }

  const Vec3 to_light = light_pos - ref_pos;
  const float dist2 = length_sq(to_light);
  if (dist2 <= 1e-8f) return out;
  const float dist = std::sqrt(dist2);
  const Vec3 wi = to_light * (1.0f / dist);

  const float cos_light = dot(light_n, -wi);
  if (cos_light <= 1e-5f) return out;

  const float area_pdf = et.pdf / std::max(et.area, 1e-10f);
  const float solid_angle_pdf = area_pdf * dist2 / cos_light;
  if (solid_angle_pdf <= 1e-10f) return out;

  out.position = light_pos;
  out.normal = light_n;
  out.radiance = {et.emission[0], et.emission[1], et.emission[2]};
  out.pdf_solid_angle = solid_angle_pdf;
  out.distance = dist;
  out.tri_index = et.tri_index;
  out.valid = true;
  return out;
}

// GLSL: sky_nee.glsl :: emissiveLightPdfSolidAngle(...)
inline float emissive_light_pdf_solid_angle(const SceneData& scene, uint32_t tri_index,
                                            const Vec3& ref_pos, const Vec3& hit_pos,
                                            const Vec3& light_normal) {
  if (scene.emissive_triangles.empty() || scene.total_emissive_power <= 0.0f) return 0.0f;
  const Vec3 to_light = hit_pos - ref_pos;
  const float dist2 = length_sq(to_light);
  if (dist2 <= 1e-8f) return 0.0f;
  const float dist = std::sqrt(dist2);
  const Vec3 wi = to_light * (1.0f / dist);
  const float cos_light = dot(light_normal, -wi);
  if (cos_light <= 1e-5f) return 0.0f;

  // Compute triangle power directly (O(1)) without linear scan.
  const Triangle& tri = scene.triangles[tri_index];
  const Material& mat = scene.materials[tri.mat_id];
  const Vec3 em{mat.emissive[0], mat.emissive[1], mat.emissive[2]};
  const float lum = luminance(em);
  if (lum <= 1e-6f) return 0.0f;

  const float pdf_area = lum / scene.total_emissive_power;  // (area * lum / total) / area
  return pdf_area * dist2 / cos_light;
}

// GLSL: sky_nee.glsl :: computeFireflyLimit(uint bounce, float pathRoughness)
inline float compute_firefly_limit(uint32_t bounce, float path_roughness) {
  if (bounce == 0u) return 40.0f;
  const float base_limit = (bounce == 1u) ? 18.0f : 10.0f;
  const float rough_factor = mixf(1.0f, 0.35f, saturate(path_roughness));
  return std::max(base_limit * rough_factor, 4.0f);
}

// GLSL: sky_nee.glsl :: fireflyClamp(vec3 radiance, uint bounce, float pathRoughness)
inline Vec3 firefly_clamp(const Vec3& radiance, uint32_t bounce, float path_roughness) {
  if (!is_finite_vec3(radiance)) return Vec3{0.0f};
  const Vec3 pos{
      std::max(0.0f, radiance.x),
      std::max(0.0f, radiance.y),
      std::max(0.0f, radiance.z),
  };
  const float limit = compute_firefly_limit(bounce, path_roughness);
  const float m = max_comp(pos);
  if (m > limit && m > 1e-6f) {
    return pos * (limit / m);
  }
  return pos;
}

// GLSL: sky_nee.glsl :: applyRussianRoulette(uint bounce, inout vec3 throughput, float uRand)
// Returns true if the path should terminate.
inline bool apply_russian_roulette(uint32_t bounce, Vec3& throughput, float u_rand) {
  if (bounce < 2u) return false;
  const float p_survive = clampf(max_comp(throughput), 0.05f, 0.95f);
  if (u_rand > p_survive) return true;
  throughput = throughput * (1.0f / p_survive);
  return false;
}

}  // namespace vkpt::shared
