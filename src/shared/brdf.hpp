// brdf.hpp — Smith Height-Correlated GGX (VNDF) + Lambertian Diffuse BRDF.
//
// GLSL 对应文件与函数名（供 T6 GPU 实现对齐）：
//   * shaders/include/brdf.glsl :
//       - fresnelSchlick(float cosTheta, vec3 F0)                  <-> fresnel_schlick
//       - D_GGX(float NdotH, float alpha)                          <-> d_ggx
//       - G1_SmithGGX(float NdotV, float alpha)                    <-> g1_smith_ggx
//       - G2_SmithGGX(float NdotV, float NdotL, float alpha)       <-> g2_smith_ggx_correlated
//       - ggxDirectionalAlbedo(float NdotV, float roughness)       <-> ggx_directional_albedo
//       - ggxEnergyCompensation(vec3 F0, float NdotV, float r)     <-> ggx_energy_compensation
//       - sampleGGXVNDF(vec3 Ve, float alpha, float u1, float u2)  <-> sample_ggx_vndf
//       - evalBRDF(Material mat, vec3 N, vec3 V, vec3 L)           <-> eval_brdf
//       - sampleBRDF(Material mat, vec3 N, vec3 V, float u0, float u1, float u2) <-> sample_brdf
#pragma once

#include "shared/material.hpp"
#include "shared/math_types.hpp"
#include "shared/sampling.hpp"

#include <algorithm>
#include <cmath>

namespace vkpt::shared {

// GLSL: brdf.glsl :: fresnelSchlick(float cosTheta, vec3 F0)
inline Vec3 fresnel_schlick(float cos_theta, const Vec3& f0) {
  const float m = saturate(1.0f - cos_theta);
  const float m2 = m * m;
  const float m5 = m2 * m2 * m;
  return f0 + (Vec3(1.0f) - f0) * m5;
}

// GLSL: brdf.glsl :: D_GGX(float NdotH, float alpha)
inline float d_ggx(float ndoth, float alpha) {
  const float a2 = alpha * alpha;
  const float d = (ndoth * ndoth) * (a2 - 1.0f) + 1.0f;
  return a2 / std::max(kPi * d * d, 1e-12f);
}

// GLSL: brdf.glsl :: G1_SmithGGX(float NdotV, float alpha)
inline float g1_smith_ggx(float ndotv, float alpha) {
  const float a2 = alpha * alpha;
  const float denom = ndotv + std::sqrt(a2 + (1.0f - a2) * ndotv * ndotv);
  return (2.0f * ndotv) / std::max(denom, 1e-12f);
}

// GLSL: brdf.glsl :: G2_SmithGGX(float NdotV, float NdotL, float alpha)
// Height-correlated Smith G2 for isotropic GGX.
inline float g2_smith_ggx_correlated(float ndotv, float ndotl, float alpha) {
  const float a2 = alpha * alpha;
  const float ggxv = ndotl * std::sqrt(a2 + (1.0f - a2) * ndotv * ndotv);
  const float ggxl = ndotv * std::sqrt(a2 + (1.0f - a2) * ndotl * ndotl);
  return (2.0f * ndotv * ndotl) / std::max(ggxv + ggxl, 1e-12f);
}

// GLSL: brdf.glsl :: sampleGGXVNDF(vec3 Ve, float alpha, float u1, float u2)
// Heitz (2018) "Sampling the GGX Distribution of Visible Normals" (local space, Z = normal).
inline Vec3 sample_ggx_vndf(const Vec3& ve, float alpha, float u1, float u2) {
  const Vec3 vh = normalize(Vec3{alpha * ve.x, alpha * ve.y, std::max(ve.z, 1e-5f)});
  const float lensq = vh.x * vh.x + vh.y * vh.y;
  const Vec3 t1 = lensq > 1e-8f
                      ? Vec3{-vh.y, vh.x, 0.0f} * (1.0f / std::sqrt(lensq))
                      : Vec3{1.0f, 0.0f, 0.0f};
  const Vec3 t2 = cross(vh, t1);

  const float r = std::sqrt(saturate(u1));
  const float phi = kTwoPi * u2;
  const float t_1 = r * std::cos(phi);
  float t_2 = r * std::sin(phi);
  const float s = 0.5f * (1.0f + vh.z);
  t_2 = (1.0f - s) * std::sqrt(std::max(0.0f, 1.0f - t_1 * t_1)) + s * t_2;

  const Vec3 nh = t_1 * t1 + t_2 * t2 +
                  std::sqrt(std::max(0.0f, 1.0f - t_1 * t_1 - t_2 * t_2)) * vh;
  return normalize(Vec3{alpha * nh.x, alpha * nh.y, std::max(0.0f, nh.z)});
}

// GLSL: brdf.glsl :: ggxDirectionalAlbedo(float NdotV, float roughness)
// Analytical fit of directional albedo E(NdotV, roughness) for Height-Correlated Smith GGX.
inline float ggx_directional_albedo(float ndotv, float roughness) {
  const float r = saturate(roughness);
  const float r2 = r * r;
  const float r3 = r2 * r;
  const float nv = saturate(ndotv);
  const float snv = std::sqrt(nv);
  const float e = 1.0f
                  + (-1.2047f * r + 3.4738f * r2 - 2.1978f * r3)
                  + (3.0141f * r - 11.4043f * r2 + 7.3130f * r3) * snv
                  + (-1.4696f * r + 6.7583f * r2 - 5.0020f * r3) * nv;
  return clampf(e, 0.25f, 1.0f);
}

// GLSL: brdf.glsl :: ggxEnergyCompensation(vec3 F0, float NdotV, float roughness)
// Turquin (2019) multiple-scattering energy compensation factor.
inline Vec3 ggx_energy_compensation(const Vec3& f0, float ndotv, float roughness) {
  const float e = ggx_directional_albedo(ndotv, roughness);
  return Vec3(1.0f) + f0 * (1.0f / e - 1.0f);
}

inline float specular_lobe_probability(const EvaluatedMaterial& mat, const Vec3& f0, float ndotv) {
  if (mat.metallic >= 0.999f) return 1.0f;
  const Vec3 fv = fresnel_schlick(ndotv, f0);
  const float spec_w = luminance(fv);
  const float diff_w = luminance((Vec3(1.0f) - fv) * mat.base_color) * (1.0f - mat.metallic);
  const float total = spec_w + diff_w;
  if (total <= 1e-6f) return clampf(mixf(luminance(f0), 1.0f, mat.metallic), 0.10f, 0.95f);
  return clampf(spec_w / total, 0.10f, 0.95f);
}

struct BrdfEval {
  Vec3 diffuse{};
  Vec3 specular{};
  float pdf = 0.0f;
};

// GLSL: brdf.glsl :: evalBRDF(Material mat, vec3 N, vec3 V, vec3 L)
// Evaluates f(V, L) separated into diffuse and specular lobes (without cosine NdotL), plus PDF.
inline BrdfEval eval_brdf(const EvaluatedMaterial& mat, const Vec3& n, const Vec3& v,
                          const Vec3& l) {
  BrdfEval res{};
  const float ndotv = dot(n, v);
  const float ndotl = dot(n, l);
  if (ndotv <= 1e-5f || ndotl <= 1e-5f) return res;

  const Vec3 h_raw = v + l;
  if (length_sq(h_raw) <= 1e-12f) return res;
  const Vec3 h = normalize(h_raw);
  const float ndoth = std::max(dot(n, h), 0.0f);
  const float vdoth = std::max(dot(v, h), 0.0f);

  const float alpha = std::max(mat.roughness * mat.roughness, 0.0025f);
  const Vec3 f0 = mix(Vec3(0.04f), mat.base_color, mat.metallic);
  const Vec3 fresnel = fresnel_schlick(vdoth, f0);

  const float d = d_ggx(ndoth, alpha);
  const float g2 = g2_smith_ggx_correlated(ndotv, ndotl, alpha);
  const float g1v = g1_smith_ggx(ndotv, alpha);

  // Specular microfacet BRDF with Turquin multiple-scattering energy compensation
  const Vec3 energy_comp = ggx_energy_compensation(f0, ndotv, mat.roughness);
  res.specular = fresnel * (d * g2 / std::max(4.0f * ndotv * ndotl, 1e-8f)) * energy_comp;

  // Diffuse Lambertian lobe weighted by (1 - F) * (1 - metallic)
  const Vec3 kd = (Vec3(1.0f) - fresnel) * (1.0f - mat.metallic);
  res.diffuse = kd * mat.base_color * kInvPi;

  const float p_spec = specular_lobe_probability(mat, f0, ndotv);
  const float pdf_spec = (g1v * d) / std::max(4.0f * ndotv, 1e-8f);
  const float pdf_diff = ndotl * kInvPi;
  res.pdf = p_spec * pdf_spec + (1.0f - p_spec) * pdf_diff;
  return res;
}

struct BrdfSample {
  Vec3 wi{};
  Vec3 diffuse{};
  Vec3 specular{};
  float pdf = 0.0f;
  bool is_specular = false;
  bool valid = false;
};

// GLSL: brdf.glsl :: sampleBRDF(Material mat, vec3 N, vec3 V, float uLobe, float u1, float u2)
inline BrdfSample sample_brdf(const EvaluatedMaterial& mat, const Vec3& n, const Vec3& v,
                              float u_lobe, float u1, float u2) {
  BrdfSample out{};
  const float ndotv = dot(n, v);
  if (ndotv <= 1e-5f) return out;

  Vec3 t, b;
  make_orthonormal_basis(n, t, b);

  const float alpha = std::max(mat.roughness * mat.roughness, 0.0025f);
  const Vec3 f0 = mix(Vec3(0.04f), mat.base_color, mat.metallic);
  const float p_spec = specular_lobe_probability(mat, f0, ndotv);

  Vec3 wi{};
  if (u_lobe < p_spec) {
    out.is_specular = true;
    const Vec3 ve_local{dot(v, t), dot(v, b), ndotv};
    const Vec3 h_local = sample_ggx_vndf(ve_local, alpha, u1, u2);
    const Vec3 h = normalize(h_local.x * t + h_local.y * b + h_local.z * n);
    wi = reflect(-v, h);
  } else {
    out.is_specular = false;
    float dummy_pdf = 0.0f;
    const Vec3 l_local = sample_cosine_hemisphere(u1, u2, dummy_pdf);
    wi = normalize(l_local.x * t + l_local.y * b + l_local.z * n);
  }

  const float ndotl = dot(n, wi);
  if (ndotl <= 1e-5f) return out;

  const BrdfEval ev = eval_brdf(mat, n, v, wi);
  if (ev.pdf <= 1e-10f) return out;

  out.wi = wi;
  out.diffuse = ev.diffuse;
  out.specular = ev.specular;
  out.pdf = ev.pdf;
  out.valid = true;
  return out;
}

}  // namespace vkpt::shared
