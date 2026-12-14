// math.hpp — scene / camera / CPU 后端（T4b）共用的最小线性代数。
//
// 约定（全局统一，GPU shader 侧必须一致）：
//   * 右手坐标系，右手矩阵乘法：v' = M * v；矩阵按列主序（column-major）存储。
//   * 相机基：forward 指向视线方向（-Z_view），right = +X_view，up = +Y_view。
//   * 深度范围 [0,1]，NDC z ∈ [0,1]（Vulkan 约定，见 Camera::projection 的 depth_zero_to_one）；
//     离屏 CPU 后端若沿用 [-1,1] 习惯，可用 z_01 字段在着色阶段自行重映射。
//   * 三角形绕序：从几何外侧观察为**顺时针（CW）**，对应 Vulkan frontFace = VK_FRONT_FACE_CLOCKWISE；
//     几何法线始终由「外表面朝向」计算（不依赖绕序），因此两侧符号一致。
#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>

namespace vkpt::scene {

struct Vec2 {
  float x = 0.0f;
  float y = 0.0f;
};

struct Vec3 {
  float x = 0.0f, y = 0.0f, z = 0.0f;
};

struct Vec4 {
  float x = 0.0f, y = 0.0f, z = 0.0f, w = 0.0f;
};

// 列主序 3x3：m[c] 为第 c 列。
struct Mat3 {
  float m[3][3] = {{1, 0, 0}, {0, 1, 0}, {0, 0, 1}};
};

// 列主序 4x4：m[c] 为第 c 列（与 GLSL mat4 内存布局一致）。
struct Mat4 {
  float m[4][4] = {{1, 0, 0, 0}, {0, 1, 0, 0}, {0, 0, 1, 0}, {0, 0, 0, 1}};
};

inline constexpr float kPi = 3.14159265358979323846f;
inline constexpr float kInvPi = 0.31830988618379067154f;
inline constexpr float kInf = 1e30f;  // 有限大数：替换 INFINITY 以免 CPU/GPU 端 NaN 扩散

inline Vec2 operator+(Vec2 a, Vec2 b) { return {a.x + b.x, a.y + b.y}; }
inline Vec2 operator*(Vec2 a, float s) { return {a.x * s, a.y * s}; }

inline Vec3 operator+(Vec3 a, Vec3 b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
inline Vec3 operator-(Vec3 a, Vec3 b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
inline Vec3 operator-(Vec3 a) { return {-a.x, -a.y, -a.z}; }
inline Vec3 operator*(Vec3 a, float s) { return {a.x * s, a.y * s, a.z * s}; }
inline Vec3 operator*(float s, Vec3 a) { return a * s; }
inline Vec3 operator*(Vec3 a, Vec3 b) { return {a.x * b.x, a.y * b.y, a.z * b.z}; }  // 逐分量
inline Vec3 operator/(Vec3 a, float s) { return a * (1.0f / s); }
inline Vec3& operator+=(Vec3& a, Vec3 b) {
  a = a + b;
  return a;
}

inline float dot(Vec3 a, Vec3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
inline Vec3 cross(Vec3 a, Vec3 b) {
  return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
inline float length(Vec3 a) { return std::sqrt(dot(a, a)); }
inline Vec3 normalize(Vec3 a) {
  const float l = length(a);
  return l > 1e-20f ? a / l : Vec3{0.0f, 0.0f, 1.0f};
}
inline Vec3 vmin(Vec3 a, Vec3 b) {
  return {a.x < b.x ? a.x : b.x, a.y < b.y ? a.y : b.y, a.z < b.z ? a.z : b.z};
}
inline Vec3 vmax(Vec3 a, Vec3 b) {
  return {a.x > b.x ? a.x : b.x, a.y > b.y ? a.y : b.y, a.z > b.z ? a.z : b.z};
}
inline float clampf(float v, float lo, float hi) { return v < lo ? lo : (v > hi ? hi : v); }
inline Vec3 clamp01(Vec3 v) {
  return {clampf(v.x, 0.0f, 1.0f), clampf(v.y, 0.0f, 1.0f), clampf(v.z, 0.0f, 1.0f)};
}
inline Vec3 lerp(Vec3 a, Vec3 b, float t) { return a + (b - a) * t; }
inline Vec3 reflect(Vec3 d, Vec3 n) { return d - n * (2.0f * dot(d, n)); }
inline Vec3 mul(Mat3 a, Vec3 v) {
  return {a.m[0][0] * v.x + a.m[1][0] * v.y + a.m[2][0] * v.z,
          a.m[0][1] * v.x + a.m[1][1] * v.y + a.m[2][1] * v.z,
          a.m[0][2] * v.x + a.m[1][2] * v.y + a.m[2][2] * v.z};
}

inline float deg2rad(float d) { return d * (kPi / 180.0f); }

// ---------------------------------------------------------------- 矩阵运算
inline Mat4 identity4() { return Mat4{}; }

inline Mat4 mul(Mat4 a, Mat4 b) {
  Mat4 r{};
  for (int c = 0; c < 4; ++c) {
    for (int i = 0; i < 4; ++i) {
      float s = 0.0f;
      for (int k = 0; k < 4; ++k) s += a.m[k][i] * b.m[c][k];
      r.m[c][i] = s;
    }
  }
  return r;
}

inline Vec4 mul(Mat4 a, Vec4 v) {
  Vec4 r{};
  r.x = a.m[0][0] * v.x + a.m[1][0] * v.y + a.m[2][0] * v.z + a.m[3][0] * v.w;
  r.y = a.m[0][1] * v.x + a.m[1][1] * v.y + a.m[2][1] * v.z + a.m[3][1] * v.w;
  r.z = a.m[0][2] * v.x + a.m[1][2] * v.y + a.m[2][2] * v.z + a.m[3][2] * v.w;
  r.w = a.m[0][3] * v.x + a.m[1][3] * v.y + a.m[2][3] * v.z + a.m[3][3] * v.w;
  return r;
}

inline Mat4 translation(Vec3 t) {
  Mat4 r{};
  r.m[3][0] = t.x;
  r.m[3][1] = t.y;
  r.m[3][2] = t.z;
  return r;
}

inline Mat4 scaling(Vec3 s) {
  Mat4 r{};
  r.m[0][0] = s.x;
  r.m[1][1] = s.y;
  r.m[2][2] = s.z;
  return r;
}

inline Mat4 rotation_x(float rad) {
  Mat4 r{};
  const float c = std::cos(rad), s = std::sin(rad);
  r.m[1][1] = c;
  r.m[1][2] = s;
  r.m[2][1] = -s;
  r.m[2][2] = c;
  return r;
}

inline Mat4 rotation_y(float rad) {
  Mat4 r{};
  const float c = std::cos(rad), s = std::sin(rad);
  r.m[0][0] = c;
  r.m[0][2] = -s;
  r.m[2][0] = s;
  r.m[2][2] = c;
  return r;
}

inline Mat4 rotation_z(float rad) {
  Mat4 r{};
  const float c = std::cos(rad), s = std::sin(rad);
  r.m[0][0] = c;
  r.m[0][1] = s;
  r.m[1][0] = -s;
  r.m[1][1] = c;
  return r;
}

// 编译期可用的矩阵倍率：只做平移/旋转/非均匀缩放，避免引入 LU 分解依赖。
inline Vec3 transform_point(Mat4 m, Vec3 p) {
  const Vec4 r = mul(m, Vec4{p.x, p.y, p.z, 1.0f});
  const float w = (r.w != 0.0f) ? r.w : 1.0f;
  return {r.x / w, r.y / w, r.z / w};
}

inline Vec3 transform_direction(Mat4 m, Vec3 d) {
  const Vec4 r = mul(m, Vec4{d.x, d.y, d.z, 0.0f});
  return {r.x, r.y, r.z};
}

// 法线变换：左上 3x3 的逆转置（非均匀缩放 / 动态雕塑压缩时需要）。
inline Mat3 normal_matrix(Mat4 m) {
  const float a00 = m.m[0][0], a01 = m.m[0][1], a02 = m.m[0][2];
  const float a10 = m.m[1][0], a11 = m.m[1][1], a12 = m.m[1][2];
  const float a20 = m.m[2][0], a21 = m.m[2][1], a22 = m.m[2][2];
  const float c00 = a11 * a22 - a12 * a21;
  const float c01 = a12 * a20 - a10 * a22;
  const float c02 = a10 * a21 - a11 * a20;
  const float det = a00 * c00 + a01 * c01 + a02 * c02;
  const float inv_det = (std::fabs(det) > 1e-20f) ? 1.0f / det : 0.0f;
  // inverse(A) 的列；逆转置 = inverse(A)^T ⇒ r[c][i] = inverse(A)[i][c]
  Mat3 inv{};
  inv.m[0][0] = c00 * inv_det;
  inv.m[0][1] = (a02 * a21 - a01 * a22) * inv_det;
  inv.m[0][2] = (a01 * a12 - a02 * a11) * inv_det;
  inv.m[1][0] = c01 * inv_det;
  inv.m[1][1] = (a00 * a22 - a02 * a20) * inv_det;
  inv.m[1][2] = (a02 * a10 - a00 * a12) * inv_det;
  inv.m[2][0] = c02 * inv_det;
  inv.m[2][1] = (a01 * a20 - a00 * a21) * inv_det;
  inv.m[2][2] = (a00 * a11 - a01 * a10) * inv_det;
  Mat3 nt{};
  for (int c = 0; c < 3; ++c)
    for (int i = 0; i < 3; ++i) nt.m[c][i] = inv.m[i][c];
  return nt;
}

// 4x4 全逆（ViewProj 逆矩阵用：一般矩阵，不能假定正交）。
inline Mat4 inverse(Mat4 a) {
  const float* m = &a.m[0][0];  // 列主序摊平：m[c*4+i]
  const float* mt = &a.m[0][0];
  float inv[16];
  const float a00 = mt[0], a01 = mt[1], a02 = mt[2], a03 = mt[3];
  const float a10 = mt[4], a11 = mt[5], a12 = mt[6], a13 = mt[7];
  const float a20 = mt[8], a21 = mt[9], a22 = mt[10], a23 = mt[11];
  const float a30 = mt[12], a31 = mt[13], a32 = mt[14], a33 = mt[15];
  (void)m;
  inv[0] = a11 * a22 * a33 - a11 * a23 * a32 - a21 * a12 * a33 + a21 * a13 * a32 + a31 * a12 * a23 -
           a31 * a13 * a22;
  inv[4] = -a10 * a22 * a33 + a10 * a23 * a32 + a20 * a12 * a33 - a20 * a13 * a32 - a30 * a12 * a23 +
           a30 * a13 * a22;
  inv[8] = a10 * a21 * a33 - a10 * a23 * a31 - a20 * a11 * a33 + a20 * a13 * a31 + a30 * a11 * a23 -
           a30 * a13 * a21;
  inv[12] = -a10 * a21 * a32 + a10 * a22 * a31 + a20 * a11 * a32 - a20 * a12 * a31 - a30 * a11 * a22 +
            a30 * a12 * a21;
  inv[1] = -a01 * a22 * a33 + a01 * a23 * a32 + a21 * a02 * a33 - a21 * a03 * a32 - a31 * a02 * a23 +
           a31 * a03 * a22;
  inv[5] = a00 * a22 * a33 - a00 * a23 * a32 - a20 * a02 * a33 + a20 * a03 * a32 + a30 * a02 * a23 -
           a30 * a03 * a22;
  inv[9] = -a00 * a21 * a33 + a00 * a23 * a31 + a20 * a01 * a33 - a20 * a03 * a31 - a30 * a01 * a23 +
           a30 * a03 * a21;
  inv[13] = a00 * a21 * a32 - a00 * a22 * a31 - a20 * a01 * a32 + a20 * a02 * a31 + a30 * a01 * a22 -
            a30 * a02 * a21;
  inv[2] = a01 * a12 * a33 - a01 * a13 * a32 - a11 * a02 * a33 + a11 * a03 * a32 + a31 * a02 * a13 -
           a31 * a03 * a12;
  inv[6] = -a00 * a12 * a33 + a00 * a13 * a32 + a10 * a02 * a33 - a10 * a03 * a32 - a30 * a02 * a13 +
           a30 * a03 * a12;
  inv[10] = a00 * a11 * a33 - a00 * a13 * a31 - a10 * a01 * a33 + a10 * a03 * a31 + a30 * a01 * a13 -
            a30 * a03 * a11;
  inv[14] = -a00 * a11 * a32 + a00 * a12 * a31 + a10 * a01 * a32 - a10 * a02 * a31 - a30 * a01 * a12 +
            a30 * a02 * a11;
  inv[3] = -a01 * a12 * a23 + a01 * a13 * a22 + a11 * a02 * a23 - a11 * a03 * a22 - a21 * a02 * a13 +
           a21 * a03 * a12;
  inv[7] = a00 * a12 * a23 - a00 * a13 * a22 - a10 * a02 * a23 + a10 * a03 * a22 + a20 * a02 * a13 -
           a20 * a03 * a12;
  inv[11] = -a00 * a11 * a23 + a00 * a13 * a21 + a10 * a01 * a23 - a10 * a03 * a21 - a20 * a01 * a13 +
            a20 * a03 * a11;
  inv[15] = a00 * a11 * a22 - a00 * a12 * a21 - a10 * a01 * a22 + a10 * a02 * a21 + a20 * a01 * a12 -
            a20 * a02 * a11;

  float det = a.m[0][0] * inv[0] + a.m[1][0] * inv[1] + a.m[2][0] * inv[2] + a.m[3][0] * inv[3];
  Mat4 r{};
  if (std::fabs(det) < 1e-30f) return r;
  det = 1.0f / det;
  float* o = &r.m[0][0];
  for (int i = 0; i < 16; ++i) o[i] = inv[i] * det;
  return r;
}

// 3x3 逆（切线空间 → 世界用）。
inline Mat3 inverse(Mat3 a) {
  const float a00 = a.m[0][0], a01 = a.m[0][1], a02 = a.m[0][2];
  const float a10 = a.m[1][0], a11 = a.m[1][1], a12 = a.m[1][2];
  const float a20 = a.m[2][0], a21 = a.m[2][1], a22 = a.m[2][2];
  const float c00 = a11 * a22 - a12 * a21;
  const float c01 = a12 * a20 - a10 * a22;
  const float c02 = a10 * a21 - a11 * a20;
  const float det = a00 * c00 + a01 * c01 + a02 * c02;
  Mat3 r{};
  if (std::fabs(det) < 1e-30f) return r;
  const float inv_det = 1.0f / det;
  r.m[0][0] = c00 * inv_det;
  r.m[1][0] = (a02 * a21 - a01 * a22) * inv_det;
  r.m[2][0] = (a01 * a12 - a02 * a11) * inv_det;
  r.m[0][1] = c01 * inv_det;
  r.m[1][1] = (a00 * a22 - a02 * a20) * inv_det;
  r.m[2][1] = (a02 * a10 - a00 * a12) * inv_det;
  r.m[0][2] = c02 * inv_det;
  r.m[1][2] = (a01 * a20 - a00 * a21) * inv_det;
  r.m[2][2] = (a00 * a11 - a01 * a10) * inv_det;
  return r;
}

}  // namespace vkpt::scene
