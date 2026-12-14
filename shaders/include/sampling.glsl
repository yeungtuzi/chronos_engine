#ifndef VKPT_SAMPLING_GLSL
#define VKPT_SAMPLING_GLSL

#include "include/common.glsl"

uint pcgHash(uint v) {
  uint state = v * 747796405u + 2891336453u;
  uint word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
  return (word >> 22u) ^ word;
}

float uintToUnorm(uint u) {
  return float(u >> 8u) * (1.0 / 16777216.0);
}

uint reverseBits(uint x) {
  return bitfieldReverse(x);
}

uint laineKarrasPermutation(uint x, uint seed) {
  x += seed;
  x ^= x * 0x6c50b47cu;
  x ^= x * 0xb82f1e52u;
  x ^= x * 0xc7afe638u;
  x ^= x * 0x8d22f6e6u;
  return x;
}

uint owenScramble(uint x, uint seed) {
  return reverseBits(laineKarrasPermutation(reverseBits(x), seed));
}

vec2 sobolOwen2D(uint sampleIdx, uint seedX, uint seedY) {
  uint idx = owenScramble(sampleIdx, seedX ^ seedY);
  uint xBits = reverseBits(idx);

  uint yBits = 0u;
  uint v = 0x80000000u;
  uint s = idx;
  while (s != 0u) {
    if ((s & 1u) != 0u) yBits ^= v;
    s >>= 1u;
    v ^= (v >> 1u);
  }

  uint ox = owenScramble(xBits, seedX);
  uint oy = owenScramble(yBits, seedY);
  return vec2(uintToUnorm(ox), uintToUnorm(oy));
}

float halton(uint index, uint base) {
  float f = 1.0;
  float r = 0.0;
  uint i = index;
  while (i > 0u) {
    f /= float(base);
    r += f * float(i % base);
    i /= base;
  }
  return r;
}

vec2 halton23Jitter(uint frameIndex) {
  uint idx = (frameIndex % 16u) + 1u;
  return vec2(halton(idx, 2u) - 0.5, halton(idx, 3u) - 0.5);
}

uint spatiotemporalHash(uint px, uint py, uint frame, uint dim) {
  const uint kR2X = 3242174889u;
  const uint kR2Y = 2447445414u;
  uint spatial = (px * 1973u) ^ (py * 9277u) ^ (dim * 26699u);
  uint temporal = (frame * kR2X) ^ ((frame >> 1u) * kR2Y);
  return pcgHash(spatial ^ temporal ^ 0x9e3779b9u);
}

float interleavedGradientNoise(uint px, uint py, uint frame) {
  float fx = float(px) + 5.588238 * float(frame & 63u);
  float fy = float(py) + 5.588238 * float((frame * 3u) & 63u);
  return fract(52.9829189 * fract(0.06711056 * fx + 0.00583715 * fy));
}

vec2 spatiotemporalBlueNoise2D(uint px, uint py, uint frame, uint dim) {
  uint seedX = spatiotemporalHash(px, py, 0u, dim * 2u);
  uint seedY = spatiotemporalHash(px, py, 0u, dim * 2u + 1u);
  vec2 qmc = sobolOwen2D(frame, seedX, seedY);
  float ign0 = interleavedGradientNoise(px, py, frame + dim * 7u);
  float ign1 = interleavedGradientNoise(px + 13u, py + 29u, frame + dim * 11u);
  const float kAlpha1 = 0.7548776662;
  const float kAlpha2 = 0.5698402909;
  return fract(qmc + vec2(ign0, ign1) * 0.25 + float(dim) * vec2(kAlpha1, kAlpha2));
}

struct SamplerState {
  uint px;
  uint py;
  uint frame;
  uint sampleIdx;
  uint spp;
  uint dim;
  uint rngState;
};

SamplerState initSampler(uint px, uint py, uint frame, uint sampleIdx, uint spp) {
  SamplerState s;
  s.px = px;
  s.py = py;
  s.frame = frame;
  s.sampleIdx = sampleIdx;
  s.spp = max(1u, spp);
  s.dim = 0u;
  s.rngState = spatiotemporalHash(px, py, frame, sampleIdx + 17u);
  return s;
}

SamplerState initSampler(uint px, uint py, uint frame, uint sampleIdx) {
  return initSampler(px, py, frame, sampleIdx, 1u);
}

float next1D(inout SamplerState s) {
  if (s.dim < 16u) {
    uint seedX = spatiotemporalHash(s.px, s.py, 0u, s.dim * 2u);
    uint seedY = spatiotemporalHash(s.px, s.py, 0u, s.dim * 2u + 1u);
    vec2 v = sobolOwen2D(s.frame * s.spp + s.sampleIdx, seedX, seedY);
    s.dim += 1u;
    return v.x;
  }
  s.rngState = pcgHash(s.rngState + s.dim);
  s.dim += 1u;
  return uintToUnorm(s.rngState);
}

vec2 next2D(inout SamplerState s) {
  if (s.dim < 16u) {
    uint seedX = spatiotemporalHash(s.px, s.py, 0u, s.dim * 2u);
    uint seedY = spatiotemporalHash(s.px, s.py, 0u, s.dim * 2u + 1u);
    vec2 v = sobolOwen2D(s.frame * s.spp + s.sampleIdx, seedX, seedY);
    s.dim += 2u;
    return v;
  }
  uint a = pcgHash(s.rngState + s.dim);
  s.dim += 1u;
  uint b = pcgHash(a + s.dim);
  s.dim += 1u;
  s.rngState = b;
  return vec2(uintToUnorm(a), uintToUnorm(b));
}

vec3 sampleCosineHemisphere(float u1, float u2, out float pdf) {
  float r = sqrt(saturate(u1));
  float phi = TWO_PI * u2;
  float x = r * cos(phi);
  float y = r * sin(phi);
  float z = sqrt(max(0.0, 1.0 - u1));
  pdf = z * INV_PI;
  return vec3(x, y, z);
}

vec2 sampleTriangleBarycentric(float u1, float u2) {
  float su = sqrt(saturate(u1));
  return vec2(1.0 - su, u2 * su);
}

vec2 sampleConcentricDisk(float u1, float u2) {
  float a = 2.0 * u1 - 1.0;
  float b = 2.0 * u2 - 1.0;
  if (a == 0.0 && b == 0.0) return vec2(0.0);
  float r;
  float phi;
  if (abs(a) > abs(b)) {
    r = a;
    phi = (PI * 0.25) * (b / a);
  } else {
    r = b;
    phi = (PI * 0.5) - (PI * 0.25) * (a / b);
  }
  return vec2(r * cos(phi), r * sin(phi));
}

float powerHeuristic(float pdfA, float pdfB) {
  float a2 = pdfA * pdfA;
  float b2 = pdfB * pdfB;
  float denom = a2 + b2;
  return (denom > 1e-20) ? (a2 / denom) : 0.0;
}

#endif  // VKPT_SAMPLING_GLSL
