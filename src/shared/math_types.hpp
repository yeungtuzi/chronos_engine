// math_types.hpp — Shared vector/AABB/ray math and color transforms.
//
// GLSL 对应文件与函数名（供 T5/T6/T7 GPU 实现对齐）：
//   * shaders/include/common.glsl :
//       - PI / INV_PI / TWO_PI / EPS
//       - makeONB(vec3 n, out vec3 t, out vec3 b)        <-> make_orthonormal_basis
//       - luminance(vec3 c)                              <-> luminance
//   * shaders/post.comp / shaders/remodulate.comp :
//       - acesTonemap(vec3 x)                            <-> aces_tonemap
//       - linearToSRGB(float c)                          <-> linear_to_srgb
//       - srgbToLinear(float c)                          <-> srgb_to_linear
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>

namespace vkpt::shared {

inline constexpr float kPi = 3.14159265358979323846f;
inline constexpr float kInvPi = 1.0f / kPi;
inline constexpr float kTwoPi = 2.0f * kPi;
inline constexpr float kEps = 1e-6f;

struct Vec2 {
  float x = 0.0f;
  float y = 0.0f;

  constexpr Vec2() = default;
  constexpr explicit Vec2(float v) : x(v), y(v) {}
  constexpr Vec2(float x_, float y_) : x(x_), y(y_) {}

  constexpr Vec2 operator+(const Vec2& o) const { return {x + o.x, y + o.y}; }
  constexpr Vec2 operator-(const Vec2& o) const { return {x - o.x, y - o.y}; }
  constexpr Vec2 operator*(float s) const { return {x * s, y * s}; }
  constexpr Vec2 operator*(const Vec2& o) const { return {x * o.x, y * o.y}; }
  constexpr Vec2 operator/(float s) const { return {x / s, y / s}; }
};

struct Vec3 {
  float x = 0.0f;
  float y = 0.0f;
  float z = 0.0f;

  constexpr Vec3() = default;
  constexpr explicit Vec3(float v) : x(v), y(v), z(v) {}
  constexpr Vec3(float x_, float y_, float z_) : x(x_), y(y_), z(z_) {}

  constexpr float operator[](size_t i) const {
    return i == 0 ? x : (i == 1 ? y : z);
  }
  constexpr float& operator[](size_t i) {
    return i == 0 ? x : (i == 1 ? y : z);
  }

  constexpr Vec3 operator-() const { return {-x, -y, -z}; }
  constexpr Vec3 operator+(const Vec3& o) const { return {x + o.x, y + o.y, z + o.z}; }
  constexpr Vec3 operator-(const Vec3& o) const { return {x - o.x, y - o.y, z - o.z}; }
  constexpr Vec3 operator*(const Vec3& o) const { return {x * o.x, y * o.y, z * o.z}; }
  constexpr Vec3 operator/(const Vec3& o) const { return {x / o.x, y / o.y, z / o.z}; }
  constexpr Vec3 operator*(float s) const { return {x * s, y * s, z * s}; }
  constexpr Vec3 operator/(float s) const {
    const float inv = 1.0f / s;
    return {x * inv, y * inv, z * inv};
  }

  constexpr Vec3& operator+=(const Vec3& o) {
    x += o.x;
    y += o.y;
    z += o.z;
    return *this;
  }
  constexpr Vec3& operator-=(const Vec3& o) {
    x -= o.x;
    y -= o.y;
    z -= o.z;
    return *this;
  }
  constexpr Vec3& operator*=(const Vec3& o) {
    x *= o.x;
    y *= o.y;
    z *= o.z;
    return *this;
  }
  constexpr Vec3& operator*=(float s) {
    x *= s;
    y *= s;
    z *= s;
    return *this;
  }
};

constexpr Vec3 operator*(float s, const Vec3& v) { return {s * v.x, s * v.y, s * v.z}; }

struct Vec4 {
  float x = 0.0f;
  float y = 0.0f;
  float z = 0.0f;
  float w = 0.0f;

  constexpr Vec4() = default;
  constexpr Vec4(float x_, float y_, float z_, float w_) : x(x_), y(y_), z(z_), w(w_) {}
  constexpr Vec4(const Vec3& v, float w_) : x(v.x), y(v.y), z(v.z), w(w_) {}

  constexpr Vec3 xyz() const { return {x, y, z}; }
};

constexpr float clampf(float x, float lo, float hi) {
  return x < lo ? lo : (x > hi ? hi : x);
}

constexpr float saturate(float x) { return clampf(x, 0.0f, 1.0f); }

constexpr float mixf(float a, float b, float t) { return a + (b - a) * t; }

constexpr Vec3 mix(const Vec3& a, const Vec3& b, float t) {
  return {mixf(a.x, b.x, t), mixf(a.y, b.y, t), mixf(a.z, b.z, t)};
}

constexpr Vec3 vmin(const Vec3& a, const Vec3& b) {
  return {a.x < b.x ? a.x : b.x, a.y < b.y ? a.y : b.y, a.z < b.z ? a.z : b.z};
}

constexpr Vec3 vmax(const Vec3& a, const Vec3& b) {
  return {a.x > b.x ? a.x : b.x, a.y > b.y ? a.y : b.y, a.z > b.z ? a.z : b.z};
}

constexpr float dot(const Vec3& a, const Vec3& b) {
  return a.x * b.x + a.y * b.y + a.z * b.z;
}

constexpr Vec3 cross(const Vec3& a, const Vec3& b) {
  return {
      a.y * b.z - a.z * b.y,
      a.z * b.x - a.x * b.z,
      a.x * b.y - a.y * b.x,
  };
}

constexpr float length_sq(const Vec3& v) { return dot(v, v); }

inline float length(const Vec3& v) { return std::sqrt(length_sq(v)); }

inline Vec3 normalize(const Vec3& v) {
  const float len2 = length_sq(v);
  if (len2 <= 1e-24f) return {0.0f, 1.0f, 0.0f};
  return v * (1.0f / std::sqrt(len2));
}

constexpr Vec3 reflect(const Vec3& i, const Vec3& n) {
  return i - 2.0f * dot(i, n) * n;
}

constexpr float max_comp(const Vec3& v) {
  return std::max(v.x, std::max(v.y, v.z));
}

// GLSL: common.glsl :: luminance(vec3 c)
constexpr float luminance(const Vec3& c) {
  return 0.2126f * c.x + 0.7152f * c.y + 0.0722f * c.z;
}

inline bool is_finite_vec3(const Vec3& v) {
  return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z);
}

// GLSL: common.glsl :: makeONB(vec3 n, out vec3 t, out vec3 b)
// Duff et al. (2017) branchless orthonormal basis.
inline void make_orthonormal_basis(const Vec3& n, Vec3& t, Vec3& b) {
  const float sign = (n.z >= 0.0f) ? 1.0f : -1.0f;
  const float a = -1.0f / (sign + n.z);
  const float b_val = n.x * n.y * a;
  t = Vec3{1.0f + sign * n.x * n.x * a, sign * b_val, -sign * n.x};
  b = Vec3{b_val, sign + n.y * n.y * a, -n.y};
}

struct Aabb {
  Vec3 bmin{std::numeric_limits<float>::infinity(),
            std::numeric_limits<float>::infinity(),
            std::numeric_limits<float>::infinity()};
  Vec3 bmax{-std::numeric_limits<float>::infinity(),
            -std::numeric_limits<float>::infinity(),
            -std::numeric_limits<float>::infinity()};

  static Aabb empty() { return Aabb{}; }

  void expand(const Vec3& p) {
    bmin = vmin(bmin, p);
    bmax = vmax(bmax, p);
  }

  void expand(const Aabb& o) {
    bmin = vmin(bmin, o.bmin);
    bmax = vmax(bmax, o.bmax);
  }

  Vec3 centroid() const { return (bmin + bmax) * 0.5f; }
  Vec3 extent() const { return bmax - bmin; }

  int longest_axis() const {
    const Vec3 e = extent();
    if (e.x >= e.y && e.x >= e.z) return 0;
    if (e.y >= e.z) return 1;
    return 2;
  }
};

struct Ray {
  Vec3 origin{};
  float tmin = 1e-4f;
  Vec3 dir{0.0f, 0.0f, -1.0f};
  float tmax = 1e30f;
};

// GLSL: post.comp :: srgbToLinear(float c)
inline float srgb_to_linear(float c) {
  c = saturate(c);
  if (c <= 0.04045f) return c / 12.92f;
  return std::pow((c + 0.055f) / 1.055f, 2.4f);
}

// GLSL: post.comp :: linearToSRGB(float c)
inline float linear_to_srgb(float c) {
  c = saturate(c);
  if (c <= 0.0031308f) return c * 12.92f;
  return 1.055f * std::pow(c, 1.0f / 2.4f) - 0.055f;
}

// GLSL: post.comp :: acesTonemap(vec3 x)
// Narkowicz (2015) ACES filmic approximation.
inline Vec3 aces_tonemap(const Vec3& x) {
  constexpr float a = 2.51f;
  constexpr float b = 0.03f;
  constexpr float c = 2.43f;
  constexpr float d = 0.59f;
  constexpr float e = 0.14f;
  auto map_ch = [](float v) {
    v = std::max(v, 0.0f);
    return saturate((v * (a * v + b)) / (v * (c * v + d) + e));
  };
  return {map_ch(x.x), map_ch(x.y), map_ch(x.z)};
}

}  // namespace vkpt::shared
