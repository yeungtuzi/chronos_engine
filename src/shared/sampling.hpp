// sampling.hpp — Spatiotemporal blue-noise hash, Sobol-Owen QMC, Halton(2,3) jitter, and MIS.
//
// GLSL 对应文件与函数名（供 T6 GPU 实现对齐）：
//   * shaders/include/sampling.glsl :
//       - pcgHash(uint v)                                       <-> pcg_hash
//       - uintToUnorm(uint u)                                   <-> uint_to_unorm
//       - reverseBits(uint x)                                   <-> reverse_bits32
//       - laineKarrasPermutation(uint x, uint seed)             <-> laine_karras_permutation
//       - owenScramble(uint x, uint seed)                       <-> owen_scramble
//       - sobolOwen2D(uint sampleIdx, uint sx, uint sy)         <-> sobol_owen_2d
//       - interleavedGradientNoise(uint px, uint py, uint frame)<-> interleaved_gradient_noise
//       - spatiotemporalBlueNoise2D(uint px, uint py, uint f, uint d) <-> spatiotemporal_blue_noise_2d
//       - halton(uint index, uint base)                         <-> halton
//       - halton23Jitter(uint frameIndex)                       <-> halton_23_jitter
//       - spatiotemporalHash(uint px, uint py, uint frame, uint dim) <-> spatiotemporal_blue_hash
//       - struct SamplerState / next1D / next2D                 <-> SamplerState::next_1d / next_2d
//       - sampleCosineHemisphere(float u1, float u2, out float pdf) <-> sample_cosine_hemisphere
//       - sampleTriangleBarycentric(float u1, float u2)         <-> sample_triangle_barycentric
//       - sampleConcentricDisk(float u1, float u2)              <-> sample_concentric_disk
//       - powerHeuristic(float pdfA, float pdfB)                <-> power_heuristic
#pragma once

#include "shared/math_types.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>

namespace vkpt::shared {

// GLSL: sampling.glsl :: pcgHash(uint v)
inline uint32_t pcg_hash(uint32_t v) {
  uint32_t state = v * 747796405u + 2891336453u;
  uint32_t word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
  return (word >> 22u) ^ word;
}

// GLSL: sampling.glsl :: uintToUnorm(uint u)
// Converts 32-bit uint to float in [0, 1).
inline float uint_to_unorm(uint32_t u) {
  return static_cast<float>(u >> 8u) * (1.0f / 16777216.0f);
}

// GLSL: sampling.glsl :: reverseBits(uint x)  (maps to GLSL bitfieldReverse)
inline uint32_t reverse_bits32(uint32_t x) {
  x = ((x & 0x55555555u) << 1u) | ((x >> 1u) & 0x55555555u);
  x = ((x & 0x33333333u) << 2u) | ((x >> 2u) & 0x33333333u);
  x = ((x & 0x0F0F0F0Fu) << 4u) | ((x >> 4u) & 0x0F0F0F0Fu);
  x = ((x & 0x00FF00FFu) << 8u) | ((x >> 8u) & 0x00FF00FFu);
  return (x << 16u) | (x >> 16u);
}

// GLSL: sampling.glsl :: laineKarrasPermutation(uint x, uint seed)
// Burley (2020) / Laine-Karras (2011) Owen-style nested hash scrambling.
inline uint32_t laine_karras_permutation(uint32_t x, uint32_t seed) {
  x += seed;
  x ^= x * 0x6c50b47cu;
  x ^= x * 0xb82f1e52u;
  x ^= x * 0xc7afe638u;
  x ^= x * 0x8d22f6e6u;
  return x;
}

// GLSL: sampling.glsl :: owenScramble(uint x, uint seed)
// Preserves base-2 dyadic stratification by applying Laine-Karras in bit-reversed order.
inline uint32_t owen_scramble(uint32_t x, uint32_t seed) {
  return reverse_bits32(laine_karras_permutation(reverse_bits32(x), seed));
}

// GLSL: sampling.glsl :: sobolOwen2D(uint sampleIdx, uint seedX, uint seedY)
// 2D Sobol sequence (dim 0 = Van der Corput, dim 1 = Sobol matrix) with Owen scrambling.
inline Vec2 sobol_owen_2d(uint32_t sample_idx, uint32_t seed_x, uint32_t seed_y) {
  const uint32_t idx = owen_scramble(sample_idx, seed_x ^ seed_y);
  const uint32_t x_bits = reverse_bits32(idx);

  // Sobol dimension 1 direction numbers (polynomial x + 1 -> Pascal triangle mod 2).
  uint32_t y_bits = 0u;
  uint32_t v = 0x80000000u;
  uint32_t s = idx;
  while (s != 0u) {
    if ((s & 1u) != 0u) y_bits ^= v;
    s >>= 1u;
    v ^= (v >> 1u);
  }

  const uint32_t ox = owen_scramble(x_bits, seed_x);
  const uint32_t oy = owen_scramble(y_bits, seed_y);
  return {uint_to_unorm(ox), uint_to_unorm(oy)};
}

// GLSL: sampling.glsl :: halton(uint index, uint base)
inline float halton(uint32_t index, uint32_t base) {
  float f = 1.0f;
  float r = 0.0f;
  uint32_t i = index;
  while (i > 0u) {
    f /= static_cast<float>(base);
    r += f * static_cast<float>(i % base);
    i /= base;
  }
  return r;
}

// GLSL: sampling.glsl :: halton23Jitter(uint frameIndex)
// Centered sub-pixel jitter in [-0.5, 0.5).
inline Vec2 halton_23_jitter(uint32_t frame_index) {
  const uint32_t idx = (frame_index % 16u) + 1u;
  return {halton(idx, 2u) - 0.5f, halton(idx, 3u) - 0.5f};
}

// GLSL: sampling.glsl :: spatiotemporalHash(uint px, uint py, uint frame, uint dim)
// Spatiotemporal blue-noise-like decorrelated hash using R2 golden-ratio offset + PCG.
inline uint32_t spatiotemporal_blue_hash(uint32_t px, uint32_t py, uint32_t frame, uint32_t dim) {
  // Golden-ratio R2 constants scaled to 32-bit integers for temporal rotation.
  constexpr uint32_t kR2X = 3242174889u;  // ~ 2^32 * 0.7548776662
  constexpr uint32_t kR2Y = 2447445414u;  // ~ 2^32 * 0.5698402909
  const uint32_t spatial = (px * 1973u) ^ (py * 9277u) ^ (dim * 26699u);
  const uint32_t temporal = (frame * kR2X) ^ ((frame >> 1u) * kR2Y);
  return pcg_hash(spatial ^ temporal ^ 0x9e3779b9u);
}

// GLSL: sampling.glsl :: interleavedGradientNoise(uint px, uint py, uint frame)
// Jiménez (2014) spatiotemporal Interleaved Gradient Noise with R2 temporal shift.
inline float interleaved_gradient_noise(uint32_t px, uint32_t py, uint32_t frame) {
  const float fx = static_cast<float>(px) + 5.588238f * static_cast<float>(frame & 63u);
  const float fy = static_cast<float>(py) + 5.588238f * static_cast<float>((frame * 3u) & 63u);
  const float inner = 0.06711056f * fx + 0.00583715f * fy;
  const float f1 = inner - std::floor(inner);
  const float v = 52.9829189f * f1;
  return v - std::floor(v);
}

// GLSL: sampling.glsl :: spatiotemporalBlueNoise2D(uint px, uint py, uint frame, uint dim)
// Cranley-Patterson R2 golden-ratio rotation of IGN offset combined with Owen-scrambled Sobol.
inline Vec2 spatiotemporal_blue_noise_2d(uint32_t px, uint32_t py, uint32_t frame, uint32_t dim) {
  const uint32_t seed_x = spatiotemporal_blue_hash(px, py, 0u, dim * 2u);
  const uint32_t seed_y = spatiotemporal_blue_hash(px, py, 0u, dim * 2u + 1u);
  const Vec2 qmc = sobol_owen_2d(frame, seed_x, seed_y);
  const float ign0 = interleaved_gradient_noise(px, py, frame + dim * 7u);
  const float ign1 = interleaved_gradient_noise(px + 13u, py + 29u, frame + dim * 11u);
  constexpr float kAlpha1 = 0.7548776662f;
  constexpr float kAlpha2 = 0.5698402909f;
  const float u = qmc.x + ign0 * 0.25f + static_cast<float>(dim) * kAlpha1;
  const float v = qmc.y + ign1 * 0.25f + static_cast<float>(dim) * kAlpha2;
  return {u - std::floor(u), v - std::floor(v)};
}

// GLSL: sampling.glsl :: struct SamplerState
struct SamplerState {
  uint32_t px = 0;
  uint32_t py = 0;
  uint32_t frame = 0;
  uint32_t sample_idx = 0;
  uint32_t spp = 1u;
  uint32_t dim = 0;
  uint32_t rng_state = 0;

  SamplerState() = default;
  SamplerState(uint32_t px_, uint32_t py_, uint32_t frame_, uint32_t sample_idx_,
               uint32_t spp_ = 1u)
      : px(px_),
        py(py_),
        frame(frame_),
        sample_idx(sample_idx_),
        spp(std::max(1u, spp_)),
        dim(0),
        rng_state(spatiotemporal_blue_hash(px_, py_, frame_, sample_idx_ + 17u)) {}

  // GLSL: sampling.glsl :: next1D(inout SamplerState s)
  float next_1d() {
    if (dim < 16u) {
      const uint32_t seed_x = spatiotemporal_blue_hash(px, py, 0u, dim * 2u);
      const uint32_t seed_y = spatiotemporal_blue_hash(px, py, 0u, dim * 2u + 1u);
      const Vec2 v = sobol_owen_2d(frame * spp + sample_idx, seed_x, seed_y);
      ++dim;
      return v.x;
    }
    rng_state = pcg_hash(rng_state + dim++);
    return uint_to_unorm(rng_state);
  }

  // GLSL: sampling.glsl :: next2D(inout SamplerState s)
  Vec2 next_2d() {
    if (dim < 16u) {
      const uint32_t seed_x = spatiotemporal_blue_hash(px, py, 0u, dim * 2u);
      const uint32_t seed_y = spatiotemporal_blue_hash(px, py, 0u, dim * 2u + 1u);
      const Vec2 v = sobol_owen_2d(frame * spp + sample_idx, seed_x, seed_y);
      dim += 2u;
      return v;
    }
    const uint32_t a = pcg_hash(rng_state + dim++);
    const uint32_t b = pcg_hash(a + dim++);
    rng_state = b;
    return {uint_to_unorm(a), uint_to_unorm(b)};
  }
};

// GLSL: sampling.glsl :: sampleCosineHemisphere(float u1, float u2, out float pdf)
// Returns direction in tangent space (Z = normal).
inline Vec3 sample_cosine_hemisphere(float u1, float u2, float& pdf) {
  const float r = std::sqrt(saturate(u1));
  const float phi = kTwoPi * u2;
  const float x = r * std::cos(phi);
  const float y = r * std::sin(phi);
  const float z = std::sqrt(std::max(0.0f, 1.0f - u1));
  pdf = z * kInvPi;
  return {x, y, z};
}

// GLSL: sampling.glsl :: sampleTriangleBarycentric(float u1, float u2)
// Returns (b1, b2) so point = (1 - b1 - b2)*p0 + b1*p1 + b2*p2.
inline Vec2 sample_triangle_barycentric(float u1, float u2) {
  const float su = std::sqrt(saturate(u1));
  return {1.0f - su, u2 * su};
}

// GLSL: sampling.glsl :: sampleConcentricDisk(float u1, float u2)
inline Vec2 sample_concentric_disk(float u1, float u2) {
  const float a = 2.0f * u1 - 1.0f;
  const float b = 2.0f * u2 - 1.0f;
  if (a == 0.0f && b == 0.0f) return {0.0f, 0.0f};
  float r = 0.0f;
  float phi = 0.0f;
  if (std::abs(a) > std::abs(b)) {
    r = a;
    phi = (kPi * 0.25f) * (b / a);
  } else {
    r = b;
    phi = (kPi * 0.5f) - (kPi * 0.25f) * (a / b);
  }
  return {r * std::cos(phi), r * std::sin(phi)};
}

// GLSL: sampling.glsl :: powerHeuristic(float pdfA, float pdfB) (beta = 2)
inline float power_heuristic(float pdf_a, float pdf_b) {
  const float a2 = pdf_a * pdf_a;
  const float b2 = pdf_b * pdf_b;
  const float denom = a2 + b2;
  return (denom > 1e-20f) ? (a2 / denom) : 0.0f;
}

}  // namespace vkpt::shared
