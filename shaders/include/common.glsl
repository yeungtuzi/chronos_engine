#ifndef VKPT_COMMON_GLSL
#define VKPT_COMMON_GLSL

const float PI = 3.14159265358979323846;
const float INV_PI = 0.31830988618379067154;
const float TWO_PI = 6.28318530717958647692;
const float EPS = 1e-6;

float saturate(float x) {
  return clamp(x, 0.0, 1.0);
}

vec3 saturate(vec3 v) {
  return clamp(v, vec3(0.0), vec3(1.0));
}

float luminance(vec3 c) {
  return dot(c, vec3(0.2126, 0.7152, 0.0722));
}

// Duff et al. (2017) branchless orthonormal basis matching math_types.hpp::make_orthonormal_basis
void makeONB(vec3 n, out vec3 t, out vec3 b) {
  float s = (n.z >= 0.0) ? 1.0 : -1.0;
  float a = -1.0 / (s + n.z);
  float bVal = n.x * n.y * a;
  t = vec3(1.0 + s * n.x * n.x * a, s * bVal, -s * n.x);
  b = vec3(bVal, s + n.y * n.y * a, -n.y);
}

// Right-handed tangent frame matching scene.hpp
void tangentBasis(vec3 n, out vec3 t, out vec3 b) {
  vec3 up = length(cross(n, vec3(0.0, 1.0, 0.0))) < 1e-3
                ? vec3(0.0, 0.0, 1.0)
                : vec3(0.0, 1.0, 0.0);
  t = normalize(cross(up, n));
  b = cross(n, t);
}

vec2 octEncode(vec3 n) {
  float l1 = abs(n.x) + abs(n.y) + abs(n.z);
  vec2 p = (l1 > 1e-12) ? (n.xy / l1) : vec2(0.0);
  if (n.z < 0.0) {
    vec2 signNotZero = vec2(p.x >= 0.0 ? 1.0 : -1.0, p.y >= 0.0 ? 1.0 : -1.0);
    p = (1.0 - abs(p.yx)) * signNotZero;
  }
  return p;
}

vec3 octDecode(vec2 f) {
  vec3 n = vec3(f.x, f.y, 1.0 - abs(f.x) - abs(f.y));
  if (n.z < 0.0) {
    vec2 signNotZero = vec2(n.x >= 0.0 ? 1.0 : -1.0, n.y >= 0.0 ? 1.0 : -1.0);
    n.xy = (1.0 - abs(n.yx)) * signNotZero;
  }
  return normalize(n);
}

vec3 safeClampRadiance(vec3 v, float maxVal) {
  if (any(isnan(v)) || any(isinf(v))) return vec3(0.0);
  vec3 pos = max(v, vec3(0.0));
  float m = max(pos.x, max(pos.y, pos.z));
  if (m > maxVal && m > 1e-6) {
    return pos * (maxVal / m);
  }
  return pos;
}

#endif  // VKPT_COMMON_GLSL
