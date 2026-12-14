// scene.cpp — 康奈尔回廊几何生成（确定性，无随机源）。布局契约见 scene.hpp 顶部注释。
//
// 建筑参数（单位：米，坐标轴 Y 向上，中庭长轴沿 Z）：
//   中庭：X ∈ [-8, 8]，Z ∈ [-14, 14]，天窗 Y = 12
//   回廊：侧廊 X ∈ ±[6, 9]、端廊 Z ∈ ±[10, 14]，回廊楼板 Y = 5.5（厚 0.4），顶棚 Y = 10
//   侧墙：X = ±9 的整面墙，红（-X）/ 绿（+X），法线朝内 ⇒ 柱间可见 ⇒ Color Bleeding 源
//   柱列：X = ±6，Z ∈ {-8, -4, 0, 4, 8}，半径 0.45；底层 Y 0–5.0，二层 Y 5.5–10.0
//   拱：每层每侧 4 跨，净跨 4.0（柱心距），矢高 2.1（劣弧，拱脚切线竖直）；楔石 14 块/跨
//   东端入口拱门：跨度 X ∈ [-8, 8]，劣弧矢高 7（拱顶 Y = 12），深 0.6，位于 Z = 14
//
// 三角面预算（确定性；实测值由 --dump-scene 打印，scripts/check_scene_dump.py 断言 10k–40k）：
//   地面 2 / 侧墙与踢脚 8 / 回廊楼板 24 / 顶棚 18 / 阶梯 160 / 封闭墙与线脚 约 300
//   柱列 960（底层+二层各 10 根，柱础/柱身/柱头） / 拱券+拱肩+楔石+拱腹 1792 / 入口拱 66
//   天窗与窗格 100 / 灯板 224（4 块 + 灯框 + 吊杆） / 球阵 10152（9 球 ×24×24 + 底座）
//   旋转雕塑 约 1000（扭扭头 28 环 + 轴杆 + 基座）
// 合计 14,654 三角形（落在 15k–40k 设计区间的下沿；任务书校验下限 10k）。
#include "scene/scene.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace vkpt::scene {
namespace {

// ------------------------------------------------------------------ 常量
constexpr float kAtriumHalfX = 8.0f;
constexpr float kAtriumHalfZ = 14.0f;
constexpr float kGalleryInnerX = 6.0f;
constexpr float kGalleryOuterX = 9.0f;
constexpr float kGalleryInnerZ = 10.0f;
constexpr float kSkylightY = 12.0f;
constexpr float kCeilingY = 10.0f;
constexpr float kGalleryFloorY = 5.5f;
constexpr float kLampY = 9.0f;
constexpr Vec3 kSunIrradiance = {1.00f, 0.93f, 0.83f};  // 正午偏暖的太阳颜色 × 20
constexpr float kSunStrength = 20.0f;

struct P2 {
  float u, v;
};

// 主方向排序（X/Y/Z 轴排序，ISO 方向固定），返回落在 ±u、±v 上的两个轴。
void axis_basis(int axis, int& u_axis, int& v_axis) {
  u_axis = (axis + 1) % 3;
  v_axis = (axis + 2) % 3;
}

void set3(float* dst, Vec3 v) {
  dst[0] = v.x;
  dst[1] = v.y;
  dst[2] = v.z;
}

// 拱弧段比率（高宽比 h/span）→ 圆心是否在拱脚之上。
//   ratio 0.50 → 半圆（圆心在拱脚）；ratio < 0.50 → 劣弧（圆心在拱脚之上 c>0），
//   此时拱脚处切线竖直，拱与柱头是 C1 连续的。
//   半径 R、圆心高 c、半张角 φ 的闭式解：x = span/2 = R sinφ、h = R(1-cosφ)；
//   令 t = span/(2h)，q = t - 1 则 cosφ = -q + sqrt(q²+1)（1-cosφ=sin²φ/(1+cosφ) 推得）。
struct Arc {
  float r;      // 半径
  float c;      // 圆心相对拱脚的高度（正 = 拱脚以上）
  float phi;    // 半张角
  bool valid;   // false：比率 ≥ 0.5，调用者应改用半圆参数化
};

Arc solve_arc(float span, float rise) {
  Arc a{};
  const float half = 0.5f * span;
  const float ratio = rise / span;
  if (!(ratio < 0.5f) || rise <= 0.0f) {
    a.r = half;
    a.c = 0.0f;
    a.phi = 0.5f * kPi;
    a.valid = false;
    return a;
  }
  const float q = half / rise - 1.0f;
  const float cos_phi = std::sqrt(q * q + 1.0f) - q;
  const float phi = std::acos(clampf(cos_phi, -1.0f, 1.0f));
  const float sin_phi = std::sin(phi);
  a.r = half / sin_phi;
  a.c = a.r * (1.0f - cos_phi);
  a.phi = phi;
  a.valid = true;
  return a;
}

// +Z 朝向的拱弧：中心 (cx, cy, cz)，半跨 half、矢高 rise。返回该段的中心角（从拱脚起算）。
struct ArchPoint {
  Vec3 inner;    // 内弧点
  Vec3 outer;    // 外弧点（半径 + thickness）
  Vec3 in_nrm;   // 内弧朝下/朝内法线
  Vec3 out_nrm;  // 外弧朝上/朝外法线
};
ArchPoint arch_point(const Arc& arc, float half, float rise, float cx, float cy, float cz,
                     float thickness, float t) {
  // 参数 t ∈ [0,1]：0 = 左拱脚（-X 侧），1 = 右拱脚；使用 θ ∈ [π-φ, φ]，即
  // 点 = 圆心 + R(sin α, cos α)，α 从 φ（右拱脚）到 -φ？（右侧 α = φ：x=R sinφ = half）。
  // 统一：u = (1-2t)·φ（t=0 → u=+φ 在左？），这里取 u ∈ [-φ, +φ]，x = R sin u，y = c + R cos u。
  const float u = (2.0f * t - 1.0f) * arc.phi;
  const float su = std::sin(u), cu = std::cos(u);
  const Vec3 c{cx, cy, cz};
  ArchPoint p{};
  p.inner = c + Vec3{arc.r * su, arc.c + arc.r * cu, 0.0f};
  // 内弧法线 = 指向圆心（朝下/朝内）
  p.in_nrm = normalize(Vec3{-su, -cu, 0.0f});
  p.outer = c + Vec3{(arc.r + thickness) * su, arc.c + (arc.r + thickness) * cu, 0.0f};
  p.out_nrm = normalize(Vec3{su, cu, 0.0f});
  (void)half;
  (void)rise;
  return p;
}

// 轴对齐平面的 UV 投影轴（UV 平面即该面的切平面）。
void plane_uv_axes(Vec3 outward, Vec3& uv_u, Vec3& uv_v) {
  const float ax = std::fabs(outward.x), ay = std::fabs(outward.y), az = std::fabs(outward.z);
  if (ay >= ax && ay >= az) {
    uv_u = {1.0f, 0.0f, 0.0f};
    uv_v = {0.0f, 0.0f, 1.0f};
  } else if (ax >= az) {
    uv_u = {0.0f, 0.0f, 1.0f};
    uv_v = {0.0f, 1.0f, 0.0f};
  } else {
    uv_u = {0.0f, 1.0f, 0.0f};
    uv_v = {1.0f, 0.0f, 0.0f};
  }
}

}  // namespace

// ====================================================================== 几何写入
void SceneData::begin_mesh() {
  mesh_first_vertex_ = static_cast<uint32_t>(vertices.size());
  pending_indices_.clear();
}

uint32_t SceneData::emit_vertex(Vec3 pos, Vec3 nrm, Vec2 uv, uint32_t material,
                                uint32_t instance_id) {
  Vertex v{};
  v.px = pos.x;
  v.py = pos.y;
  v.pz = pos.z;
  v.nx = nrm.x;
  v.ny = nrm.y;
  v.nz = nrm.z;
  v.u = uv.x;
  v.v = uv.y;
  v.material = material;
  v.prev_row = instance_id;
  vertices.push_back(v);
  return static_cast<uint32_t>(vertices.size() - 1) - mesh_first_vertex_;
}

void SceneData::add_triangle(Vec3 a, Vec3 b, Vec3 c, Vec3 outward, Vec3 /*uv_a*/, Vec3 uv_uvu,
                             Vec3 uv_uvv, float uv_off, uint32_t material, uint32_t instance_id) {
  // 为统一绕序（CW，从外侧看）：若三点的几何法线与 outward 同向则交换 b/c。
  const Vec3 geo = cross(b - a, c - a);
  const bool same = dot(geo, outward) > 0.0f;
  const Vec3 bb = same ? c : b;
  const Vec3 cc = same ? b : c;
  // 顶点法线 = 三角形几何法线（平直着色）。建筑场景的平面/拱券/球阵都是「小面 + 平滑法线」
  // 只会让硬边变软、拱与拱肩交界处出现错误光照；平直法线对 TLAS/BVH 与 CPU 后端最稳，
  // 且绕序可机械验证：三角面几何法线 == 顶点法线（--dump-scene 的 winding_agreement）。
  const Vec3 n = normalize(same ? geo : -geo);
  // 顶点法线 = 外表面朝向（outward）。绕序统一为 CW（从外侧看），CW 的几何法线 = -(B−A)×(C−A)，
  // 与 outward 同向；三角形由 (a,b,c) 变为 (a,c,b) 时几何法线也翻转 ⇒ 统一取 G 的符号。
  (void)outward;
  const Vec2 uv_b{dot(bb, uv_uvu) + uv_off, dot(bb, uv_uvv) + uv_off};
  const Vec2 uv_c{dot(cc, uv_uvu) + uv_off, dot(cc, uv_uvv) + uv_off};
  const uint32_t i0 = emit_vertex(a, n, {dot(a, uv_uvu) + uv_off, dot(a, uv_uvv) + uv_off}, material,
                                  instance_id);
  const uint32_t i1 = emit_vertex(bb, n, uv_b, material, instance_id);
  const uint32_t i2 = emit_vertex(cc, n, uv_c, material, instance_id);
  pending_indices_.push_back(i0);
  pending_indices_.push_back(i1);
  pending_indices_.push_back(i2);
}

void SceneData::emit_winding_cw(uint32_t i0, uint32_t i1, uint32_t i2, uint32_t i3, Vec3 outward) {
  const auto P = [&](uint32_t i) {
    const Vertex& v = vertices[i];
    return Vec3{v.px, v.py, v.pz};
  };
  const bool same = dot(cross(P(i1) - P(i0), P(i2) - P(i0)), outward) > 0.0f;
  pending_indices_.push_back(i0);
  pending_indices_.push_back(same ? i2 : i1);
  pending_indices_.push_back(same ? i1 : i2);
  pending_indices_.push_back(i0);
  pending_indices_.push_back(same ? i3 : i2);
  pending_indices_.push_back(same ? i2 : i3);
}

void SceneData::add_quad_uv(const float uv_u[4][2], const Vec3 p[4], Vec3 outward,
                            uint32_t material, uint32_t instance_id) {
  const Vec3 n = normalize(outward);
  const Vec3 geo = cross(p[1] - p[0], p[2] - p[0]);
  const bool ccw = dot(geo, n) > 0.0f;
  uint32_t v[4];
  for (int k = 0; k < 4; ++k) {
    v[k] = emit_vertex(p[k], n, {uv_u[k][0], uv_u[k][1]}, material, instance_id);
  }
  const uint32_t o[4] = {v[0], ccw ? v[1] : v[3], v[2], ccw ? v[3] : v[1]};
  pending_indices_.push_back(o[0]);
  pending_indices_.push_back(o[1]);
  pending_indices_.push_back(o[2]);
  pending_indices_.push_back(o[0]);
  pending_indices_.push_back(o[2]);
  pending_indices_.push_back(o[3]);
}

void SceneData::add_quad(const Vec3 p[4], Vec3 outward, uint32_t material, uint32_t instance_id,
                         float uv_scale, float uv_off) {
  Vec3 uv_u, uv_v;
  plane_uv_axes(outward, uv_u, uv_v);
  const Vec3 uvs = uv_u * uv_scale;
  const Vec3 uvt = uv_v * uv_scale;
  add_triangle(p[0], p[1], p[2], outward, p[0], uvs, uvt, uv_off, material, instance_id);
  add_triangle(p[0], p[2], p[3], outward, p[0], uvs, uvt, uv_off, material, instance_id);
}

uint32_t SceneData::commit_mesh(Mat4 bounds_space) {
  MeshRef m{};
  m.first_vertex = mesh_first_vertex_;
  m.vertex_count = static_cast<uint32_t>(vertices.size()) - mesh_first_vertex_;
  m.first_index = static_cast<uint32_t>(indices.size());
  m.index_count = static_cast<uint32_t>(pending_indices_.size());
  m.material = 0xFFFFFFFFu;
  m.flags = 0;
  // 包围盒：按网格顶点（世界空间）计算；动态雕塑走专用路径（局部空间模板）。
  Vec3 lo{kInf, kInf, kInf}, hi{-kInf, -kInf, -kInf};
  for (uint32_t i = mesh_first_vertex_; i < vertices.size(); ++i) {
    const Vec3 p{vertices[i].px, vertices[i].py, vertices[i].pz};
    const Vec3 q = transform_point(bounds_space, p);
    lo = vmin(lo, q);
    hi = vmax(hi, q);
  }
  set3(m.bounds_min, lo);
  set3(m.bounds_max, hi);
  for (uint32_t idx : pending_indices_) indices.push_back(mesh_first_vertex_ + idx);
  pending_indices_.clear();
  mesh_first_vertex_ = static_cast<uint32_t>(vertices.size());
  meshes.push_back(m);
  return static_cast<uint32_t>(meshes.size() - 1);
}

void SceneData::add_box(Vec3 center, Vec3 half, uint32_t material, uint32_t instance_id,
                        float uv_scale, float uv_off) {
  const float s = uv_scale;
  for (int axis = 0; axis < 3; ++axis) {
    for (int sign = -1; sign <= 1; sign += 2) {
      Vec3 outward{0, 0, 0};
      if (axis == 0) outward.x = static_cast<float>(sign);
      if (axis == 1) outward.y = static_cast<float>(sign);
      if (axis == 2) outward.z = static_cast<float>(sign);
      const float* hc = &half.x;
      // 面中心 + 两个切向半轴。
      Vec3 fc = center;
      (&fc.x)[axis] += static_cast<float>(sign) * hc[axis];
      int ua, va;
      axis_basis(axis, ua, va);
      Vec3 hu{0, 0, 0}, hv{0, 0, 0};
      (&hu.x)[ua] = hc[ua];
      (&hv.x)[va] = hc[va];
      Vec3 p[4];
      p[0] = fc - hu - hv;
      p[1] = fc + hu - hv;
      p[2] = fc + hu + hv;
      p[3] = fc - hu + hv;
      add_quad(p, outward, material, instance_id, s, uv_off);
    }
  }
}

void SceneData::add_cylinder(Vec3 base, float radius, float height, uint32_t segments,
                             uint32_t material, uint32_t instance_id, bool cap_top,
                             bool cap_bottom) {
  const Vec3 top = base + Vec3{0.0f, height, 0.0f};
  const float du = 2.0f * kPi * radius / static_cast<float>(segments);  // 弧长步长（米）
  for (uint32_t i = 0; i < segments; ++i) {
    const float a0 = 2.0f * kPi * static_cast<float>(i) / static_cast<float>(segments);
    const float a1 = 2.0f * kPi * static_cast<float>(i + 1) / static_cast<float>(segments);
    // 环向参数化 P(θ) = (cos θ, 0, +sin θ)：θ 增大 = 从 +Y 俯视逆时针（右手系）；
    // 全场景环向几何（圆柱 / 球经度 / 雕塑）统一用这一方向。
    const Vec3 d0{std::cos(a0), 0.0f, std::sin(a0)};
    const Vec3 d1{std::cos(a1), 0.0f, std::sin(a1)};
    const Vec3 b0 = base + d0 * radius;
    const Vec3 b1 = base + d1 * radius;
    const Vec3 t0 = top + d0 * radius;
    const Vec3 t1 = top + d1 * radius;
    const Vec3 n0 = normalize(d0), n1 = normalize(d1);
    const uint32_t u0 = static_cast<uint32_t>(std::floor(static_cast<float>(i) * du));
    const uint32_t u1 = static_cast<uint32_t>(std::floor(static_cast<float>(i + 1) * du));
    const uint32_t i0 = emit_vertex(b0, n0, {static_cast<float>(u0), 0.0f}, material, instance_id);
    const uint32_t i1 = emit_vertex(b1, n1, {static_cast<float>(u1), 0.0f}, material, instance_id);
    const uint32_t i2 = emit_vertex(t1, n1, {static_cast<float>(u1), height}, material, instance_id);
    const uint32_t i3 = emit_vertex(t0, n0, {static_cast<float>(u0), height}, material, instance_id);
    // CCW 环 + 沿 +Y 上升 ⇒ 外表面 CW：(i0,i1,i2)(i0,i2,i3)（与球阵同号）。
    pending_indices_.push_back(i0);
    pending_indices_.push_back(i1);
    pending_indices_.push_back(i2);
    pending_indices_.push_back(i0);
    pending_indices_.push_back(i2);
    pending_indices_.push_back(i3);
    if (cap_top) {
      const uint32_t c = emit_vertex(top, {0, 1, 0}, {(t0.x + t1.x) * 0.5f, (t0.z + t1.z) * 0.5f},
                                     material, instance_id);
      const uint32_t a = emit_vertex(t0, {0, 1, 0}, {t0.x, t0.z}, material, instance_id);
      const uint32_t b = emit_vertex(t1, {0, 1, 0}, {t1.x, t1.z}, material, instance_id);
      // 顶盖（+Y 朝外）：CCW 环参数化 ⇒ (c,a,b) 为 CW。
      pending_indices_.push_back(c);
      pending_indices_.push_back(a);
      pending_indices_.push_back(b);
    }
    if (cap_bottom) {
      const uint32_t c = emit_vertex(base, {0, -1, 0}, {base.x, base.z}, material, instance_id);
      const uint32_t a = emit_vertex(b0, {0, -1, 0}, {b0.x, b0.z}, material, instance_id);
      const uint32_t b = emit_vertex(b1, {0, -1, 0}, {b1.x, b1.z}, material, instance_id);
      // 底盖（-Y 朝外）：(c,b,a) 为 CW。
      pending_indices_.push_back(c);
      pending_indices_.push_back(b);
      pending_indices_.push_back(a);
    }
  }
}

// ====================================================================== 材质
namespace {

Material mat(std::initializer_list<float> albedo, float roughness, float metallic,
             uint16_t texture_set, uint32_t flags, float emissive_strength = 0.0f,
             float ior = 1.0f, float transmission = 0.0f) {
  Material m{};
  const float* a = albedo.begin();
  m.albedo = {a[0], a[1], a[2]};
  m.roughness = roughness;
  m.metallic = metallic;
  m.emissive_strength = emissive_strength;
  m.ior = ior;
  m.transmission = transmission;
  m.flags = flags;
  m.texture_set = texture_set;
  return m;
}

constexpr uint16_t tex_marble = 0, tex_brick = 1, tex_metal = 2, tex_plaster = 3;

}  // namespace

void SceneData::build_materials() {
  materials.assign(kMaterialCount, Material{});
  for (uint32_t mid = 0; mid < kMaterialCount; ++mid) {
    switch (static_cast<MaterialId>(mid)) {
      case MaterialId::kMarbleFloor:
        materials[mid] = mat({0.72f, 0.70f, 0.67f}, 0.14f, 0.0f, tex_marble, kMatFlagCoat);
        break;
      case MaterialId::kMarbleStep:
        materials[mid] = mat({0.28f, 0.26f, 0.24f}, 0.22f, 0.0f, tex_marble, kMatFlagNone);
        break;
      case MaterialId::kRedWall:
        materials[mid] = mat({0.58f, 0.045f, 0.030f}, 0.72f, 0.0f, tex_plaster, kMatFlagNone);
        break;
      case MaterialId::kGreenWall:
        materials[mid] = mat({0.035f, 0.30f, 0.055f}, 0.72f, 0.0f, tex_plaster, kMatFlagNone);
        break;
      case MaterialId::kStoneTiles:
        materials[mid] = mat({0.66f, 0.63f, 0.58f}, 0.62f, 0.0f, tex_brick, kMatFlagNone);
        break;
      case MaterialId::kMetalBrushed:
        materials[mid] = mat({0.94f, 0.93f, 0.91f}, 0.18f, 1.0f, tex_metal, kMatFlagMetal);
        break;
      case MaterialId::kEmissiveLamp:
        materials[mid] = mat({0.95f, 0.95f, 0.95f}, 0.6f, 0.0f, tex_plaster,
                             kMatFlagEmissive, 7.0f);
        break;
      case MaterialId::kCausticEmitter:
        materials[mid] = mat({0.70f, 0.95f, 1.00f}, 0.25f, 0.0f, tex_plaster,
                             kMatFlagEmissive, 0.9f);
        break;
      case MaterialId::kGlazing:
        materials[mid] = mat({0.85f, 0.90f, 0.95f}, 0.06f, 0.0f, tex_plaster,
                             kMatFlagThinGlass, 0.0f, 1.5f, 1.0f);
        break;
      case MaterialId::kJade:
        materials[mid] = mat({0.16f, 0.32f, 0.22f}, 0.16f, 0.0f, tex_plaster, kMatFlagCoat,
                             0.0f, 1.5f);
        break;
      case MaterialId::kCeramic:
        materials[mid] = mat({0.92f, 0.92f, 0.90f}, 0.10f, 0.0f, tex_plaster, kMatFlagCoat);
        break;
      case MaterialId::kChrome:
        materials[mid] = mat({0.96f, 0.96f, 0.96f}, 0.04f, 1.0f, tex_metal, kMatFlagMetal);
        break;
      case MaterialId::kGold:
        materials[mid] = mat({1.00f, 0.78f, 0.34f}, 0.32f, 1.0f, tex_metal, kMatFlagMetal);
        break;
      case MaterialId::kCopper:
        materials[mid] = mat({0.95f, 0.55f, 0.40f}, 0.58f, 1.0f, tex_metal, kMatFlagMetal);
        break;
      case MaterialId::kBrass:
        materials[mid] = mat({0.86f, 0.68f, 0.32f}, 0.90f, 1.0f, tex_metal, kMatFlagMetal);
        break;
      case MaterialId::kStatue:
        materials[mid] = mat({0.78f, 0.76f, 0.72f}, 0.42f, 0.0f, tex_marble, kMatFlagNone);
        break;
      case MaterialId::kSkylightBar:
        materials[mid] = mat({0.30f, 0.30f, 0.30f}, 0.55f, 1.0f, tex_metal, kMatFlagMetal);
        break;
      default:
        materials[mid] = mat({0.5f, 0.5f, 0.5f}, 0.5f, 0.0f, tex_plaster, kMatFlagNone);
        break;
    }
  }
}

// ====================================================================== 外壳（地面/侧墙/回廊/顶棚/阶梯）
namespace {

}  // namespace

// 以单位变换（顶点即世界坐标）注册一个已提交的静态实例。
static Instance unit_instance(uint32_t mesh_index, const std::vector<MeshRef>& meshes) {
  Instance in{};
  const float id[12] = {1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0};
  std::memcpy(in.transform, id, sizeof(id));
  in.mesh_index = mesh_index;
  in.first_vertex = meshes[mesh_index].first_vertex;
  in.vertex_count = meshes[mesh_index].vertex_count;
  in.index_count = meshes[mesh_index].index_count;
  in.material = 0xFFFFFFFFu;
  in.flags = kInstanceFlagNone;
  return in;
}

void SceneData::build_shell() {
  const uint32_t inst = static_cast<uint32_t>(instances.size());

  // ---- 棋盘中庭地面（贴图 4x4 一块 ⇒ uv 放大 0.25，1 米 = 0.25 UV）
  {
    begin_mesh();
    const Vec3 p[4] = {{-kAtriumHalfX, 0.0f, -kAtriumHalfZ},
                       {kAtriumHalfX, 0.0f, -kAtriumHalfZ},
                       {kAtriumHalfX, 0.0f, kAtriumHalfZ},
                       {-kAtriumHalfX, 0.0f, kAtriumHalfZ}};
    add_quad(p, {0, 1, 0}, static_cast<uint32_t>(MaterialId::kMarbleFloor), inst, 0.25f);
    const uint32_t m = commit_mesh();
    instances.push_back(unit_instance(m, meshes));
  }

  // ---- 红（-X）/ 绿（+X）侧墙：整面朝内的墙
  {
    const uint32_t materials_side[2] = {static_cast<uint32_t>(MaterialId::kRedWall),
                                        static_cast<uint32_t>(MaterialId::kGreenWall)};
    for (int side = 0; side < 2; ++side) {
      const float xs = (side == 0) ? -kGalleryOuterX : kGalleryOuterX;
      const Vec3 outward = (side == 0) ? Vec3{1, 0, 0} : Vec3{-1, 0, 0};
      begin_mesh();
      const Vec3 wall[4] = {{xs, 0.0f, -kAtriumHalfZ},
                            {xs, kSkylightY, -kAtriumHalfZ},
                            {xs, kSkylightY, kAtriumHalfZ},
                            {xs, 0.0f, kAtriumHalfZ}};
      add_quad(wall, outward, materials_side[side], inst, 0.5f);
      const uint32_t gid = static_cast<uint32_t>(MaterialId::kMarbleStep);
      // 踢脚：0.35m 高的深色大理石带
      const Vec3 sk[4] = {{xs - outward.x * 0.04f, 0.0f, -kAtriumHalfZ},
                          {xs - outward.x * 0.04f, 0.35f, -kAtriumHalfZ},
                          {xs - outward.x * 0.04f, 0.35f, kAtriumHalfZ},
                          {xs - outward.x * 0.04f, 0.0f, kAtriumHalfZ}};
      add_quad(sk, outward, gid, inst, 0.5f);
      const uint32_t m = commit_mesh();
      instances.push_back(unit_instance(m, meshes));
    }
  }

  // ---- 回廊楼板（两层回廊：Y=5.5 的板，上表面 + 朝内的侧壁）
  {
    const uint32_t floor_mat = static_cast<uint32_t>(MaterialId::kMarbleFloor);
    const uint32_t wall_mat = static_cast<uint32_t>(MaterialId::kStoneTiles);
    for (int side = 0; side < 2; ++side) {
      for (int end = 0; end < 2; ++end) {
        const float sx = (side == 0) ? -1.0f : 1.0f;
        const float sz = (end == 0) ? -1.0f : 1.0f;
        const float x_in = sx * kGalleryInnerX;
        const float x_out = sx * kGalleryOuterX;
        const float z_in = sz * kGalleryInnerZ;
        const float z_out = sz * kAtriumHalfZ;
        const Vec3 outward_x{-sx, 0.0f, 0.0f};  // 朝中庭
        const Vec3 outward_z{-0.0f, 0.0f, -sz}; // 朝中庭
        // 东/西侧回廊（沿 Z）
        if (end == 0) {
          const Vec3 slab[4] = {{x_in, kGalleryFloorY, z_in},
                                {x_out, kGalleryFloorY, z_in},
                                {x_out, kGalleryFloorY, z_out},
                                {x_in, kGalleryFloorY, z_out}};
          begin_mesh();
          add_quad(slab, {0, 1, 0}, floor_mat, inst, 0.25f);
          // 板底（朝下）与朝中庭的侧壁
          const Vec3 under[4] = {{x_in, kGalleryFloorY - 0.4f, z_in},
                                 {x_out, kGalleryFloorY - 0.4f, z_in},
                                 {x_out, kGalleryFloorY - 0.4f, z_out},
                                 {x_in, kGalleryFloorY - 0.4f, z_out}};
          add_quad(under, {0, -1, 0}, wall_mat, inst, 0.5f);
          const Vec3 face[4] = {{x_in, kGalleryFloorY - 0.4f, z_in},
                                {x_in, kGalleryFloorY, z_in},
                                {x_in, kGalleryFloorY, z_out},
                                {x_in, kGalleryFloorY - 0.4f, z_out}};
          add_quad(face, outward_x, wall_mat, inst, 0.5f);
          const uint32_t m = commit_mesh();
          instances.push_back(unit_instance(m, meshes));
        } else {
          // 北/南侧回廊（沿 X），不重复侧回廊已覆盖的四角
          const Vec3 slab[4] = {{-kGalleryInnerX, kGalleryFloorY, z_in},
                                {kGalleryInnerX, kGalleryFloorY, z_in},
                                {kGalleryInnerX, kGalleryFloorY, sz * kAtriumHalfZ},
                                {-kGalleryInnerX, kGalleryFloorY, sz * kAtriumHalfZ}};
          begin_mesh();
          add_quad(slab, {0, 1, 0}, floor_mat, inst, 0.25f);
          const Vec3 under[4] = {{-kGalleryInnerX, kGalleryFloorY - 0.4f, z_in},
                                 {kGalleryInnerX, kGalleryFloorY - 0.4f, z_in},
                                 {kGalleryInnerX, kGalleryFloorY - 0.4f, sz * kAtriumHalfZ},
                                 {-kGalleryInnerX, kGalleryFloorY - 0.4f, sz * kAtriumHalfZ}};
          add_quad(under, {0, -1, 0}, wall_mat, inst, 0.5f);
          const Vec3 face[4] = {{-kGalleryInnerX, kGalleryFloorY - 0.4f, z_in},
                                {kGalleryInnerX, kGalleryFloorY - 0.4f, z_in},
                                {kGalleryInnerX, kGalleryFloorY, z_in},
                                {-kGalleryInnerX, kGalleryFloorY, z_in}};
          add_quad(face, outward_z, wall_mat, inst, 0.5f);
          const uint32_t m = commit_mesh();
          instances.push_back(unit_instance(m, meshes));
        }
      }
    }
  }

  // ---- 回廊顶棚（Y = 10，朝下）+ 檐口
  {
    const uint32_t ceil_mat = static_cast<uint32_t>(MaterialId::kStoneTiles);
    begin_mesh();
    for (int side = 0; side < 2; ++side) {
      const float sx = (side == 0) ? -1.0f : 1.0f;
      const float x_in = sx * kGalleryInnerX;
      const float x_out = sx * kGalleryOuterX;
      const Vec3 c[4] = {{x_in, kCeilingY, -kAtriumHalfZ},
                         {x_out, kCeilingY, -kAtriumHalfZ},
                         {x_out, kCeilingY, kAtriumHalfZ},
                         {x_in, kCeilingY, kAtriumHalfZ}};
      add_quad(c, {0, -1, 0}, ceil_mat, inst, 0.5f);
      // 檐口（0.3m 厚）
      const Vec3 corn[4] = {{x_in, kCeilingY - 0.3f, -kAtriumHalfZ},
                            {x_in, kCeilingY, -kAtriumHalfZ},
                            {x_in, kCeilingY, kAtriumHalfZ},
                            {x_in, kCeilingY - 0.3f, kAtriumHalfZ}};
      add_quad(corn, {-sx, 0.0f, 0.0f}, ceil_mat, inst, 0.5f);
    }
    for (int end = 0; end < 2; ++end) {
      const float sz = (end == 0) ? -1.0f : 1.0f;
      const Vec3 c[4] = {{-kGalleryInnerX, kCeilingY, sz * kGalleryInnerZ},
                         {kGalleryInnerX, kCeilingY, sz * kGalleryInnerZ},
                         {kGalleryInnerX, kCeilingY, sz * kAtriumHalfZ},
                         {-kGalleryInnerX, kCeilingY, sz * kAtriumHalfZ}};
      add_quad(c, {0, -1, 0}, ceil_mat, inst, 0.5f);
      const Vec3 corn[4] = {{-kGalleryInnerX, kCeilingY - 0.3f, sz * kGalleryInnerZ},
                            {kGalleryInnerX, kCeilingY - 0.3f, sz * kGalleryInnerZ},
                            {kGalleryInnerX, kCeilingY, sz * kGalleryInnerZ},
                            {-kGalleryInnerX, kCeilingY, sz * kGalleryInnerZ}};
      add_quad(corn, {0.0f, 0.0f, -sz}, ceil_mat, inst, 0.5f);
    }
    const uint32_t m = commit_mesh();
    instances.push_back(unit_instance(m, meshes));
  }

  // ---- 阶梯：回廊楼板内缘通往地面（每侧 4 级 × 5 块/级）
  {
    const uint32_t step_mat = static_cast<uint32_t>(MaterialId::kMarbleStep);
    begin_mesh();
    constexpr int kSteps = 4;
    constexpr float kStepH = kGalleryFloorY / static_cast<float>(kSteps + 1);
    constexpr float kStepD = 0.5f;
    constexpr int kBlocks = 5;
    const float block_span = 2.0f * (kAtriumHalfZ - kGalleryInnerZ) / static_cast<float>(kBlocks);
    for (int side = 0; side < 2; ++side) {
      const float sx = (side == 0) ? -1.0f : 1.0f;
      const float x_hi = sx * (kGalleryInnerX + kStepD * static_cast<float>(kSteps));
      const float x_lo = sx * kGalleryInnerX;
      for (int b = 0; b < kBlocks; ++b) {
        const float z0 = -kAtriumHalfZ + block_span * static_cast<float>(b) + 0.3f;
        const float z1 = z0 + block_span - 0.6f;
        for (int k = 0; k < kSteps; ++k) {
          const float y = kStepH * static_cast<float>(k + 1);
          // 每级台阶：顶面 + 朝向中庭的立面（朝下、朝外的面不需要）
          const float xa = sx * (kGalleryInnerX + kStepD * static_cast<float>(k));
          const float xb = sx * (kGalleryInnerX + kStepD * static_cast<float>(k + 1));
          const Vec3 top[4] = {{xa, y, z0}, {xb, y, z0}, {xb, y, z1}, {xa, y, z1}};
          add_quad(top, {0, 1, 0}, step_mat, inst, 0.5f);
          const Vec3 riser[4] = {{xa, y - kStepH, z0},
                                 {xa, y, z0},
                                 {xa, y, z1},
                                 {xa, y - kStepH, z1}};
          add_quad(riser, {-sx, 0.0f, 0.0f}, step_mat, inst, 0.5f);
        }
      }
      (void)x_hi;
      (void)x_lo;
    }
    const uint32_t m = commit_mesh();
    instances.push_back(unit_instance(m, meshes));
  }
}

// ====================================================================== 柱列与拱券
namespace {
constexpr uint32_t kColSegments = 12;
constexpr float kColRadius = 0.45f;
constexpr float kSpringY[2] = {5.0f, kCeilingY};   // 底层拱脚 Y=5.0，二层拱脚 Y=10.0
constexpr float kCapHalf[2] = {0.60f, 0.56f};       // 柱头半宽（底层/二层）
constexpr float kCapHeight = 0.30f;                 // 柱头高（其顶 = 拱脚标高）
constexpr float kPlaneX = kGalleryInnerX - kColRadius;  // 柱列平面（拱券所在平面）：x = 5.55
constexpr float kArchThickness = 0.40f;
constexpr int kVoussoirs = 14;
constexpr int kSoffit = 3;
constexpr int kSpandrel = 6;

struct Bay {
  float z_prev, z_next;  // 相邻柱中心
};
constexpr float kColumnZ[5] = {-8.0f, -4.0f, 0.0f, 4.0f, 8.0f};

// 柱列外侧（远离中庭）的 spandrel 墙在 z 上的缺口：每跨一个拱。
}  // namespace

void SceneData::build_columns_and_arches() {
  const uint32_t inst = static_cast<uint32_t>(instances.size());
  const uint32_t stone = static_cast<uint32_t>(MaterialId::kStoneTiles);
  const uint32_t marble = static_cast<uint32_t>(MaterialId::kMarbleStep);

  // ---- 柱（底层 Y 0..5.0，二层 Y 5.5..10.0；柱头延伸到拱脚）
  begin_mesh();
  for (int side = 0; side < 2; ++side) {
    const float x = (side == 0) ? -kGalleryInnerX : kGalleryInnerX;
    for (float z : kColumnZ) {
      // 底层：柱础 0.30 + 柱身到 4.70 + 柱头 0.30（顶 = 5.00）
      add_box({x, 0.15f, z}, {0.62f, 0.15f, 0.62f}, marble, inst, 0.5f);
      add_cylinder({x, 0.30f, z}, kColRadius, kSpringY[0] - kCapHeight - 0.30f, kColSegments,
                   stone, inst, false, false);
      add_box({x, 4.85f, z}, {kCapHalf[0], 0.5f * kCapHeight, kCapHalf[0]}, stone, inst, 0.5f);
      // 二层：柱础 5.50..5.80 + 柱身到 9.70 + 柱头 9.70..10.00
      add_box({x, kGalleryFloorY + 0.15f, z}, {0.58f, 0.15f, 0.58f}, marble, inst, 0.5f);
      add_cylinder({x, kGalleryFloorY + 0.30f, z}, kColRadius * 0.92f,
                   kSpringY[1] - kCapHeight - (kGalleryFloorY + 0.30f), kColSegments, stone, inst,
                   false, false);
      add_box({x, kSpringY[1] - 0.5f * kCapHeight, z}, {kCapHalf[1], 0.5f * kCapHeight, kCapHalf[1]},
              stone, inst, 0.5f);
      // 柱间侧回廊的楼板边（二层：柱子之间的栏杆矮墙，0.9m）
    }
  }
  const uint32_t columns_mesh = commit_mesh();
  instances.push_back(unit_instance(columns_mesh, meshes));

  // ---- 拱券 + 拱腹 + 楔石 + 拱肩（每层每侧 4 跨）
  begin_mesh();
  for (int tier = 0; tier < 2; ++tier) {
    const float sy = kSpringY[tier];
    const float rise = (kSpringY[1] - kSpringY[0]) - kArchThickness;
    const float span = 4.0f;
    const Arc arc = solve_arc(span, rise);
    const float half = 0.5f * span;
    for (int side = 0; side < 2; ++side) {
      const float sx = (side == 0) ? -1.0f : 1.0f;
      const float x = sx * kPlaneX;
      const Vec3 nrm_x{sx, 0.0f, 0.0f};
      for (int bay = 0; bay < 4; ++bay) {
        const float zc = 0.5f * (kColumnZ[bay] + kColumnZ[bay + 1]);
        // 近面（朝向 zc - ：从 -Z 方向看到的面）与远面（zc +）
        for (int s = 0; s < 2; ++s) {
          const float dz = (s == 0) ? -0.5f * kArchThickness : 0.5f * kArchThickness;
          const Vec3 face_n{sx, 0.0f, 0.0f};
          // 楔石：每块是一个四边形（内弧点 → 外弧点）
          for (int k = 0; k < kVoussoirs; ++k) {
            const float t0 = static_cast<float>(k) / static_cast<float>(kVoussoirs);
            const float t1 = static_cast<float>(k + 1) / static_cast<float>(kVoussoirs);
            const ArchPoint a = arch_point(arc, half, rise, x, sy, zc + dz, -kArchThickness, t0);
            const ArchPoint b = arch_point(arc, half, rise, x, sy, zc + dz, kArchThickness, t1);
            const Vec3 q[4] = {a.inner, b.inner, b.outer, a.outer};
            // UV 用弧长/半径（正面纹理不拉花）
            add_quad(q, face_n, stone, inst, 0.5f);
          }
          // 拱肩：拱背到下一层标高之间的竖向填充（每跨 3 段竖条）
          const float y_top = (tier == 0) ? kSpringY[1] : kSkylightY;
          for (int k = 0; k < kSpandrel; ++k) {
            const float t0 = static_cast<float>(k) / static_cast<float>(kSpandrel);
            const float t1 = static_cast<float>(k + 1) / static_cast<float>(kSpandrel);
            const ArchPoint a = arch_point(arc, half, rise, x, sy, zc + dz, 0.0f, t0);
            const ArchPoint b = arch_point(arc, half, rise, x, sy, zc + dz, 0.0f, t1);
            const Vec3 q[4] = {{a.outer.x, a.outer.y, zc + dz},
                               {b.outer.x, b.outer.y, zc + dz},
                               {b.outer.x, y_top, zc + dz},
                               {a.outer.x, y_top, zc + dz}};
            add_quad(q, face_n, stone, inst, 0.5f);
          }
        }
        // 拱腹（内弧曲面，朝下朝向中庭）：每跨 kSoffit 条带
        for (int k = 0; k < kSoffit; ++k) {
          const float t0 = static_cast<float>(k) / static_cast<float>(kSoffit);
          const float t1 = static_cast<float>(k + 1) / static_cast<float>(kSoffit);
          const ArchPoint a = arch_point(arc, half, rise, x, sy, zc, 0.0f, t0);
          const ArchPoint b = arch_point(arc, half, rise, x, sy, zc, 0.0f, t1);
          const float z0 = zc - 0.5f * kArchThickness, z1 = zc + 0.5f * kArchThickness;
          const uint32_t v0 = emit_vertex({x, a.inner.y, z0}, a.in_nrm, {t0 * 2.0f, 0.0f}, stone, inst);
          const uint32_t v1 = emit_vertex({x, a.inner.y, z1}, a.in_nrm, {t0 * 2.0f, 0.4f}, stone, inst);
          const uint32_t v2 = emit_vertex({x, b.inner.y, z1}, b.in_nrm, {t1 * 2.0f, 0.4f}, stone, inst);
          const uint32_t v3 = emit_vertex({x, b.inner.y, z0}, b.in_nrm, {t1 * 2.0f, 0.0f}, stone, inst);
          // 内弧面朝向圆心（朝下/朝中庭），从室内看是正面 ⇒ 用几何判号的统一绕序
          emit_winding_cw(v0, v1, v2, v3, a.in_nrm);
        }
        // 拱脚线脚（imposts）：柱头两侧的水平线脚块
        for (int s = 0; s < 2; ++s) {
          const float zedge = (s == 0) ? kColumnZ[bay] : kColumnZ[bay + 1];
          const float dir = (s == 0) ? 1.0f : -1.0f;
          add_box({x, sy - 0.02f, zedge + dir * (kCapHalf[tier] + 0.02f)},
                  {0.02f, 0.06f, 0.02f}, stone, inst, 1.0f);
        }
      }
      // 楼层边框 / 檐口（在各层拱脚标高，朝中庭的水平线脚）
      for (int tier = 0; tier < 2; ++tier) {
        const float y = kSpringY[tier];
        for (int s = 0; s < 2; ++s) {  // 上和下两面（小尺寸盒）
          add_box({x, y + (s == 0 ? -0.06f : 0.06f), 0.0f},
                  {0.03f, 0.06f, kAtriumHalfZ}, stone, inst, 0.5f);
        }
      }
      (void)nrm_x;
    }
  }
  const uint32_t arch_mesh = commit_mesh();
  instances.push_back(unit_instance(arch_mesh, meshes));

  // ---- 东端入口拱门（Z = +14，半圆拱，跨度 X ∈ [-8, 8]，深 0.6，从室内看）
  begin_mesh();
  {
    const float zp = kAtriumHalfZ - 0.6f;  // 拱墙面（朝 -Z，从室内可见）
    // 入口拱：跨度 16、矢高 7（劣弧，拱脚 Y=5、拱顶 Y=12，恰好落在天窗线下；拱脚切线竖直）。
    const Arc arc2 = solve_arc(2.0f * kAtriumHalfX, 7.0f);
    const float half = kAtriumHalfX;
    // 拱腹（朝下）
    for (int k = 0; k < kSoffit * 3; ++k) {
      const float t0 = static_cast<float>(k) / static_cast<float>(kSoffit * 3);
      const float t1 = static_cast<float>(k + 1) / static_cast<float>(kSoffit * 3);
      const ArchPoint a = arch_point(arc2, half, 7.0f, 0.0f, 5.0f, zp + 0.3f, 0.0f, t0);
      const ArchPoint b = arch_point(arc2, half, 7.0f, 0.0f, 5.0f, zp + 0.3f, 0.0f, t1);
      const uint32_t v0 = emit_vertex({a.inner.x, a.inner.y, zp}, a.in_nrm, {t0 * 6.0f, 0.0f}, stone, inst);
      const uint32_t v1 = emit_vertex({a.inner.x, a.inner.y, zp + 0.6f}, a.in_nrm, {t0 * 6.0f, 0.6f}, stone, inst);
      const uint32_t v2 = emit_vertex({b.inner.x, b.inner.y, zp + 0.6f}, b.in_nrm, {t1 * 6.0f, 0.6f}, stone, inst);
      const uint32_t v3 = emit_vertex({b.inner.x, b.inner.y, zp}, b.in_nrm, {t1 * 6.0f, 0.0f}, stone, inst);
      emit_winding_cw(v0, v1, v2, v3, a.in_nrm);
    }
    // 拱肩（拱背到天窗线，朝 -Z）
    for (int side = 0; side < 2; ++side) {
      for (int k = 0; k < 6; ++k) {
        const float t0 = static_cast<float>(k) / 6.0f;
        const float t1 = static_cast<float>(k + 1) / 6.0f;
        const float ta = (side == 0) ? t0 * 0.5f : 0.5f + t0 * 0.5f;
        const float tb = (side == 0) ? t1 * 0.5f : 0.5f + t1 * 0.5f;
        const ArchPoint a = arch_point(arc2, half, 7.0f, 0.0f, 5.0f, zp, 0.0f, ta);
        const ArchPoint b = arch_point(arc2, half, 7.0f, 0.0f, 5.0f, zp, 0.0f, tb);
        const Vec3 q[4] = {{a.outer.x, a.outer.y, zp},
                           {b.outer.x, b.outer.y, zp},
                           {b.outer.x, kSkylightY, zp},
                           {a.outer.x, kSkylightY, zp}};
        add_quad(q, {0.0f, 0.0f, 1.0f}, stone, inst, 0.5f);
      }
    }
  }
  {
    // 入口拱两侧的墙墩（X ∈ ±[6, 8]，Y 0..5）与拱跨两端的矮墙
    for (int side = 0; side < 2; ++side) {
      const float sx = (side == 0) ? -1.0f : 1.0f;
      add_box({sx * 0.5f * (kAtriumHalfX + kGalleryInnerX), 2.5f, kAtriumHalfZ - 0.3f},
              {0.5f * (kAtriumHalfX - kGalleryInnerX), 2.5f, 0.3f}, stone, inst, 0.5f);
    }
  }
  const uint32_t east_mesh = commit_mesh();
  instances.push_back(unit_instance(east_mesh, meshes));
}

// ====================================================================== 二层回廊（拱廊后墙/楼板边缘）
void SceneData::build_gallery() {
  // 二层回廊后墙：X = ±9 的侧墙已覆盖；此处补「回廊顶与天窗之间的端墙」
  // （X ∈ ±[6, 9]、Z = ±14 处朝中庭的墙，让回廊成为封闭空间）。
  const uint32_t inst = static_cast<uint32_t>(instances.size());
  const uint32_t stone = static_cast<uint32_t>(MaterialId::kStoneTiles);
  const uint32_t red = static_cast<uint32_t>(MaterialId::kRedWall);
  const uint32_t green = static_cast<uint32_t>(MaterialId::kGreenWall);
  begin_mesh();
  for (int end = 0; end < 2; ++end) {
    const float sz = (end == 0) ? -1.0f : 1.0f;
    const Vec3 nrm{0.0f, 0.0f, -sz};
    for (int side = 0; side < 2; ++side) {
      const float x0 = (side == 0) ? -kGalleryOuterX : kGalleryInnerX;
      const float x1 = (side == 0) ? -kGalleryInnerX : kGalleryOuterX;
      const Vec3 q[4] = {{x0, 0.0f, sz * kAtriumHalfZ},
                         {x1, 0.0f, sz * kAtriumHalfZ},
                         {x1, kCeilingY, sz * kAtriumHalfZ},
                         {x0, kCeilingY, sz * kAtriumHalfZ}};
      add_quad(q, nrm, (side == 0) ? red : green, inst, 0.5f);
      // 二层回廊顶棚
      const Vec3 c[4] = {{x0, kCeilingY, sz * kGalleryInnerZ},
                         {x1, kCeilingY, sz * kGalleryInnerZ},
                         {x1, kCeilingY, sz * kAtriumHalfZ},
                         {x0, kCeilingY, sz * kAtriumHalfZ}};
      add_quad(c, {0, -1, 0}, stone, inst, 0.5f);
    }
    // 北端墙：中庭 X ∈ [-6, 6] 的整面红墙（+Z 端为入口拱门）
    if (end == 0) {
      const Vec3 w[4] = {{-kGalleryInnerX, 0.0f, -kAtriumHalfZ + 0.6f},
                         {kGalleryInnerX, 0.0f, -kAtriumHalfZ + 0.6f},
                         {kGalleryInnerX, kSkylightY, -kAtriumHalfZ + 0.6f},
                         {-kGalleryInnerX, kSkylightY, -kAtriumHalfZ + 0.6f}};
      add_quad(w, {0.0f, 0.0f, 1.0f}, red, inst, 0.5f);  // 北端墙（红墙半，朝 +Z）
    }
  }
  const uint32_t m = commit_mesh();
  instances.push_back(unit_instance(m, meshes));
}

// ====================================================================== 天窗 + 窗格梁
void SceneData::build_skylight() {
  const uint32_t inst = static_cast<uint32_t>(instances.size());
  const uint32_t bar = static_cast<uint32_t>(MaterialId::kSkylightBar);
  const uint32_t glaze = static_cast<uint32_t>(MaterialId::kGlazing);
  const uint32_t emit = static_cast<uint32_t>(MaterialId::kCausticEmitter);
  constexpr int kBays = 3;
  const float bay_len = (2.0f * kAtriumHalfZ) / static_cast<float>(kBays);
  const float bar_half = 0.07f;              // 窗格梁半宽（0.14m 厚）
  const float bar_half_y = 0.16f;            // 梁截面半高
  begin_mesh();
  for (int b = 0; b < kBays; ++b) {
    const float z0 = -kAtriumHalfZ + bay_len * static_cast<float>(b);
    const float z1 = z0 + bay_len;
    const float zc = 0.5f * (z0 + z1);
    // 玻璃（朝下，透射材质）：四边略缩进，避免与梁共面 z-fighting
    const float inset = 0.02f;
    const Vec3 g[4] = {{-kAtriumHalfX + inset, kSkylightY, z0 + inset},
                       {kAtriumHalfX - inset, kSkylightY, z0 + inset},
                       {kAtriumHalfX - inset, kSkylightY, z1 - inset},
                       {-kAtriumHalfX + inset, kSkylightY, z1 - inset}};
    add_quad(g, {0, -1, 0}, glaze, inst, 0.25f);
    // 天窗格发光面（直射光近似，CPU 后端可控方差）：位于玻璃上方 5cm
    const Vec3 e[4] = {{-kAtriumHalfX + 0.3f, kSkylightY + 0.05f, z0 + 0.3f},
                       {kAtriumHalfX - 0.3f, kSkylightY + 0.05f, z0 + 0.3f},
                       {kAtriumHalfX - 0.3f, kSkylightY + 0.05f, z1 - 0.3f},
                       {-kAtriumHalfX + 0.3f, kSkylightY + 0.05f, z1 - 0.3f}};
    // 法线朝下（室内侧）
    add_quad(e, {0, -1, 0}, emit, inst, 0.25f);
    // 矩形面积光清单
    LightSampleRect ls{};
    ls.center = {0.0f, kSkylightY + 0.05f, zc};
    ls.axis_u = {kAtriumHalfX - 0.3f, 0.0f, 0.0f};
    ls.axis_v = {0.0f, 0.0f, (z1 - z0) * 0.5f - 0.3f};
    ls.normal = {0.0f, -1.0f, 0.0f};
    ls.radiance = kSunIrradiance * (kSunStrength * 0.30f);  // 斜射太阳的直射分量近似
    ls.area = 4.0f * ls.axis_u.x * ls.axis_v.z;
    ls.material = emit;
    if (skylight_light_base_ == 0) skylight_light_base_ = static_cast<uint32_t>(light_samples.size());
    light_samples.push_back(ls);
  }
  // 窗格梁：3 条横向 + 2 条纵向（上表面略高于玻璃，截面 0.14 x 0.32）
  for (int b = 0; b <= kBays; ++b) {
    const float z = -kAtriumHalfZ + bay_len * static_cast<float>(b);
    add_box({0.0f, kSkylightY + 0.10f, z}, {kAtriumHalfX + 0.2f, bar_half_y, bar_half}, bar, inst,
            0.5f);
  }
  const float x_bars[3] = {-4.0f, 0.0f, 4.0f};
  for (float x : x_bars) {
    add_box({x, kSkylightY + 0.10f, 0.0f}, {bar_half, bar_half_y, kAtriumHalfZ + 0.2f}, bar, inst,
            0.5f);
  }
  // 天窗井（洞口四周的短墙，朝内）：让开口有厚度，斜射光产生清晰的软阴影边界
  const float well = 0.8f;  // 井深
  for (int side = 0; side < 2; ++side) {
    const float x = (side == 0) ? -kAtriumHalfX : kAtriumHalfX;
    const Vec3 q[4] = {{x, kSkylightY - well, -kAtriumHalfZ},
                       {x, kSkylightY, -kAtriumHalfZ},
                       {x, kSkylightY, kAtriumHalfZ},
                       {x, kSkylightY - well, kAtriumHalfZ}};
    add_quad(q, {(side == 0) ? 1.0f : -1.0f, 0.0f, 0.0f}, bar, inst, 0.5f);
  }
  const uint32_t m = commit_mesh();
  instances.push_back(unit_instance(m, meshes));
}

// ====================================================================== 发光灯板（4 块）
void SceneData::build_lamps() {
  const uint32_t inst = static_cast<uint32_t>(instances.size());
  const uint32_t lamp = static_cast<uint32_t>(MaterialId::kEmissiveLamp);
  const uint32_t frame = static_cast<uint32_t>(MaterialId::kSkylightBar);
  struct LampSpec {
    float x, z, y0, y1;
    int facing;  // +1 = 向上（照亮顶棚/拱廊）, -1 = 向下（照亮中庭地面与球阵）
  };
  const LampSpec specs[4] = {
      {-3.6f, -5.0f, kLampY, kLampY + 0.6f, 1},  {3.6f, -5.0f, kLampY + 1.0f, kLampY + 1.6f, -1},
      {-3.6f, 5.0f, kLampY, kLampY + 0.6f, -1}, {3.6f, 5.0f, kLampY + 1.0f, kLampY + 1.6f, 1}};
  begin_mesh();
  for (const LampSpec& s : specs) {
    const float cx = s.x, cz = s.z;
    const float hw = 1.0f, hd = 0.5f;
    if (s.facing > 0) {
      const Vec3 e[4] = {{cx - hw, s.y1, cz - hd},
                         {cx + hw, s.y1, cz - hd},
                         {cx + hw, s.y1, cz + hd},
                         {cx - hw, s.y1, cz + hd}};
      add_quad(e, {0, 1, 0}, lamp, inst, 1.0f);
    } else {
      const Vec3 e[4] = {{cx - hw, s.y0, cz - hd},
                         {cx + hw, s.y0, cz - hd},
                         {cx + hw, s.y0, cz + hd},
                         {cx - hw, s.y0, cz + hd}};
      add_quad(e, {0, -1, 0}, lamp, inst, 1.0f);
    }
    // 灯框（四条窄边，金属）
    const float fy0 = s.y0 - 0.06f, fy1 = s.y1 + 0.06f;
    add_box({cx - hw - 0.05f, 0.5f * (fy0 + fy1), cz}, {0.05f, 0.5f * (fy1 - fy0), hd + 0.05f},
            frame, inst, 1.0f);
    add_box({cx + hw + 0.05f, 0.5f * (fy0 + fy1), cz}, {0.05f, 0.5f * (fy1 - fy0), hd + 0.05f},
            frame, inst, 1.0f);
    add_box({cx, 0.5f * (fy0 + fy1), cz - hd - 0.05f}, {hw, 0.5f * (fy1 - fy0), 0.05f}, frame, inst,
            1.0f);
    add_box({cx, 0.5f * (fy0 + fy1), cz + hd + 0.05f}, {hw, 0.5f * (fy1 - fy0), 0.05f}, frame, inst,
            1.0f);
    // 吊杆（顶棚 Y=10 到灯具）
    const float rod_top = kCeilingY;
    if (fy1 < rod_top) {
      add_box({cx, 0.5f * (fy1 + rod_top), cz}, {0.02f, 0.5f * (rod_top - fy1), 0.02f}, frame, inst,
              1.0f);
    }
    // 面积光清单
    LightSampleRect ls{};
    // 发光面位于灯板的出光侧（facing = +1 时取上表面）。
    ls.center = {cx, (s.facing > 0) ? s.y1 : s.y0, cz};
    ls.axis_u = {hw, 0.0f, 0.0f};
    ls.axis_v = {0.0f, 0.0f, hd};
    ls.normal = {0.0f, static_cast<float>(s.facing), 0.0f};
    ls.radiance = Vec3{0.98f, 0.94f, 0.88f} * 7.0f;  // ≈ 7 × 太阳 irradiance（灯板比天窗亮）
    ls.area = 4.0f * hw * hd;
    ls.material = lamp;
    light_samples.push_back(ls);
  }
  const uint32_t m = commit_mesh();
  instances.push_back(unit_instance(m, meshes));
}

// ====================================================================== 球阵（粗糙度梯度）
void SceneData::build_balls() {
  // 沿 -X → +X 粗糙度 0.04 → 0.90；金属/电介质交替；中央清漆陶瓷球。
  struct BallSpec {
    float x, z, radius;
    float roughness;
    MaterialId id;
  };
  const BallSpec specs[9] = {
      {-5.0f, 5.0f, 0.45f, 0.04f, MaterialId::kChrome},
      {-3.75f, 4.6f, 0.45f, 0.10f, MaterialId::kJade},
      {-2.5f, 5.0f, 0.45f, 0.18f, MaterialId::kGold},
      {-1.25f, 4.6f, 0.45f, 0.26f, MaterialId::kCeramic},
      {0.0f, 4.4f, 0.60f, 0.30f, MaterialId::kCeramic},
      {1.25f, 4.6f, 0.45f, 0.40f, MaterialId::kGold},
      {2.5f, 5.0f, 0.45f, 0.58f, MaterialId::kCopper},
      {3.75f, 4.6f, 0.45f, 0.70f, MaterialId::kBrass},
      {5.0f, 5.0f, 0.45f, 0.90f, MaterialId::kBrass},
  };
  // 9 只测试球（粗糙度梯度 + 金属/电介质交替）+ 各自底座，合并为一个网格段。
  constexpr uint32_t kSegU = 24, kSegV = 24;
  const float base_h = 0.12f;
  const uint32_t inst = static_cast<uint32_t>(instances.size());
  begin_mesh();
  for (const BallSpec& b : specs) {
    const uint32_t mat = static_cast<uint32_t>(b.id);
    const float R = b.radius;
    // 球：片段 (i,j) 四边形，外法线 = 径向，UV = (λ, φ)。
    // 全局三角面绕序规划（与 scene.hpp 的 CW 约定一致）：
    //   地面/墙面/顶棚/拱/盒子/圆柱/球/雕塑全部 CW；此处在参数化方向上统一处理（见各分支）。
    for (uint32_t j = 0; j < kSegV; ++j) {
      const float v0 = static_cast<float>(j) / static_cast<float>(kSegV);
      const float v1 = static_cast<float>(j + 1) / static_cast<float>(kSegV);
      const float phi0 = kPi * v0, phi1 = kPi * v1;
      for (uint32_t i = 0; i < kSegU; ++i) {
        const float u0 = static_cast<float>(i) / static_cast<float>(kSegU);
        const float u1 = static_cast<float>(i + 1) / static_cast<float>(kSegU);
        const float th0 = 2.0f * kPi * u0, th1 = 2.0f * kPi * u1;
        // 环向映射 (cos θ, 0, +sin θ)：与圆柱截面同一方向（从 +Y 俯视逆时针）。
        const auto ring_dir = [](float q) { return Vec3{std::cos(q), 0.0f, std::sin(q)}; };
        const auto sph_q = [&](float th, float ph) {
          const Vec3 ring = ring_dir(th);
          return Vec3{b.x + R * std::sin(ph) * ring.x, R + R * std::cos(ph),
                      b.z + R * std::sin(ph) * ring.z};
        };
        const Vec3 p00 = sph_q(th0, phi0), p10 = sph_q(th1, phi0), p11 = sph_q(th1, phi1),
                   p01 = sph_q(th0, phi1);
        const Vec3 c{b.x, R, b.z};
        const Vec3 nrm = normalize((p00 + p10 + p11 + p01) * 0.25f - c);
        // 极点环：j=0 的整环退化成扇面 ⇒ 改用 (极点, 本环) 三角形对，避免退化和缺失的球顶。
        const Vec3 north = c + Vec3{0.0f, R, 0.0f};
        const Vec3 south = c - Vec3{0.0f, R, 0.0f};
        if (j == 0) {
          // 北极环：扇面 (北极, p10, p01)
          const uint32_t pn = emit_vertex(north, {0, 1, 0}, {u0, 0.0f}, mat, inst);
          const uint32_t d = emit_vertex(p01, nrm, {u0, v1}, mat, inst);
          const uint32_t a = emit_vertex(p10, nrm, {u1, v1}, mat, inst);
          pending_indices_.push_back(pn);
          pending_indices_.push_back(a);
          pending_indices_.push_back(d);
          continue;
        }
        if (j == kSegV - 1) {
          // 南极环：扇面 (南极, p00, p10)
          const uint32_t ps = emit_vertex(south, {0, -1, 0}, {u0, 1.0f}, mat, inst);
          const uint32_t bb = emit_vertex(p10, nrm, {u1, v0}, mat, inst);
          const uint32_t a = emit_vertex(p00, nrm, {u0, v0}, mat, inst);
          pending_indices_.push_back(ps);
          pending_indices_.push_back(a);
          pending_indices_.push_back(bb);
          continue;
        }
        const uint32_t a = emit_vertex(p00, nrm, {u0, v0}, mat, inst);
        const uint32_t bb = emit_vertex(p10, nrm, {u1, v0}, mat, inst);
        const uint32_t c1 = emit_vertex(p11, nrm, {u1, v1}, mat, inst);
        const uint32_t d = emit_vertex(p01, nrm, {u0, v1}, mat, inst);
        // 球面片段：CCW 环 + φ 自北极向下 ⇒ 外表面 CW 为 (a,b,c)(a,c,d)
        pending_indices_.push_back(a);
        pending_indices_.push_back(bb);
        pending_indices_.push_back(c1);
        pending_indices_.push_back(a);
        pending_indices_.push_back(c1);
        pending_indices_.push_back(d);
      }
    }
    // 底座：8 段圆柱，半径 R*0.8，高 base_h
    add_cylinder({b.x, 0.0f, b.z}, R * 0.8f, base_h, 8,
                 static_cast<uint32_t>(MaterialId::kMarbleStep), inst, true, false);
  }
  const uint32_t m = commit_mesh();
  instances.push_back(unit_instance(m, meshes));
}

// ====================================================================== 旋转动态雕塑
void SceneData::build_sculpture() {
  // 模板（局部空间）：扭扭头（28 环 × 12 段）+ 中心轴杆（6 段圆柱）+ 三级圆基座。
  constexpr uint32_t kRingSeg = 12;
  constexpr uint32_t kRings = 28;
  constexpr float kHeight = 3.2f;
  constexpr float kMaxRadius = 0.70f;
  sculpture_template_.clear();
  sculpture_local_indices_.clear();

  auto push_vertex = [&](Vec3 pos, Vec3 nrm, Vec2 uv, uint32_t material) {
    Vertex v{};
    v.px = pos.x;
    v.py = pos.y;
    v.pz = pos.z;
    v.nx = nrm.x;
    v.ny = nrm.y;
    v.nz = nrm.z;
    v.u = uv.x;
    v.v = uv.y;
    v.material = material;
    v.prev_row = 0;
    sculpture_template_.push_back(v);
    return static_cast<uint32_t>(sculpture_template_.size() - 1);
  };
  const uint32_t statue = static_cast<uint32_t>(MaterialId::kStatue);
  const uint32_t brass = static_cast<uint32_t>(MaterialId::kBrass);
  // 基座（静态，不进动态实例）：0.9m 半径、0.40m 高的三级台阶圆盘
  {
    const uint32_t steps = static_cast<uint32_t>(MaterialId::kStatue);
    constexpr uint32_t kPlinthSeg = 24;
    auto plinth_ring = [&](float y, float r) {
      std::vector<uint32_t> ring;
      for (uint32_t i = 0; i < kPlinthSeg; ++i) {
        const float th = 2.0f * kPi * static_cast<float>(i) / static_cast<float>(kPlinthSeg);
        ring.push_back(push_vertex({r * std::cos(th), y, r * std::sin(th)}, {0, 1, 0},
                                   {static_cast<float>(i) / static_cast<float>(kPlinthSeg), y},
                                   steps));
      }
      return ring;
    };
    const float ys[4] = {0.0f, 0.09f, 0.18f, 0.27f};
    const float rs[4] = {1.05f, 0.90f, 0.78f, 0.66f};
    for (int k = 0; k < 3; ++k) {
      std::vector<uint32_t> outer = plinth_ring(ys[k], rs[k]);
      std::vector<uint32_t> outer_top = plinth_ring(ys[k + 1], rs[k]);
      std::vector<uint32_t> inner_top = plinth_ring(ys[k + 1], rs[k + 1]);
      for (uint32_t i = 0; i < kPlinthSeg; ++i) {
        const uint32_t j = (i + 1) % kPlinthSeg;
        // 外侧环带（CCW 环 + 沿 +Y 上升 ⇒ CW 为 (i, 上j, j)(i, 上i, 上j)）
        sculpture_local_indices_.push_back(outer[i]);
        sculpture_local_indices_.push_back(outer_top[j]);
        sculpture_local_indices_.push_back(outer[j]);
        sculpture_local_indices_.push_back(outer[i]);
        sculpture_local_indices_.push_back(outer_top[i]);
        sculpture_local_indices_.push_back(outer_top[j]);
        // 顶部环带（朝上，CCW 环 ⇒ (外i, 内j, 外j)）
        sculpture_local_indices_.push_back(outer_top[i]);
        sculpture_local_indices_.push_back(inner_top[j]);
        sculpture_local_indices_.push_back(outer_top[j]);
        sculpture_local_indices_.push_back(outer_top[i]);
        sculpture_local_indices_.push_back(inner_top[i]);
        sculpture_local_indices_.push_back(inner_top[j]);
      }
    }
  }
  for (uint32_t j = 0; j < kRings; ++j) {
    const float t0 = static_cast<float>(j) / static_cast<float>(kRings);
    const float t1 = static_cast<float>(j + 1) / static_cast<float>(kRings);
    // 腰鼓形轮廓（中间粗、两端收细但不退化）+ 跟随 t 的扭转。
    // 用 sqrt(sin(πt)) 而非 sin(πt)：sin 在 t=0/1 处把首末两环压成同一点 ⇒ 整圈退化三角形。
    const auto profile = [&](float t) {
      const float s = std::sin(kPi * t);
      return kMaxRadius * (0.35f + 0.65f * std::sqrt(std::max(s, 0.0f)));
    };
    const float twist0 = t0 * kPi * 1.5f, twist1 = t1 * kPi * 1.5f;
    for (uint32_t i = 0; i < kRingSeg; ++i) {
      const float u0 = static_cast<float>(i) / static_cast<float>(kRingSeg);
      const float u1 = static_cast<float>(i + 1) / static_cast<float>(kRingSeg);
      const float th0 = 2.0f * kPi * u0, th1 = 2.0f * kPi * u1;
      const float r0 = profile(t0), r1 = profile(t1);
      const Vec3 p00{r0 * std::cos(th0 + twist0), t0 * kHeight, r0 * std::sin(th0 + twist0)};
      const Vec3 p10{r0 * std::cos(th1 + twist0), t0 * kHeight, r0 * std::sin(th1 + twist0)};
      const Vec3 p11{r1 * std::cos(th1 + twist1), t1 * kHeight, r1 * std::sin(th1 + twist1)};
      const Vec3 p01{r1 * std::cos(th0 + twist1), t1 * kHeight, r1 * std::sin(th0 + twist1)};
      const Vec3 mid = (p00 + p10 + p11 + p01) * 0.25f;
      const Vec3 nrm = normalize(Vec3{mid.x, (mid.y - 0.5f * kHeight) * 0.25f, mid.z});
      const uint32_t a = push_vertex(p00, nrm, {u0, t0}, statue);
      const uint32_t b = push_vertex(p10, nrm, {u1, t0}, statue);
      const uint32_t c = push_vertex(p11, nrm, {u1, t1}, statue);
      const uint32_t d = push_vertex(p01, nrm, {u0, t1}, statue);
      // 同圆柱侧壁（CCW 环 + 沿 +Y 上升）⇒ 外表面 CW 为 (a,d,c)(a,c,b)。
      sculpture_local_indices_.push_back(a);
      sculpture_local_indices_.push_back(d);
      sculpture_local_indices_.push_back(c);
      sculpture_local_indices_.push_back(a);
      sculpture_local_indices_.push_back(c);
      sculpture_local_indices_.push_back(b);
    }
  }
  // 轴杆：6 段圆柱（半径 0.08），自 -0.4 到 kHeight*0.2
  {
    constexpr uint32_t kSeg = 6;
    const float r = 0.08f;
    const float y0 = -0.2f, y1 = 0.55f;
    for (uint32_t i = 0; i < kSeg; ++i) {
      const float a0 = 2.0f * kPi * static_cast<float>(i) / static_cast<float>(kSeg);
      const float a1 = 2.0f * kPi * static_cast<float>(i + 1) / static_cast<float>(kSeg);
      // 与圆柱同一「CCW 环」参数化，外表面 CW。
      const Vec3 d0{std::cos(a0), 0.0f, -std::sin(a0)}, d1{std::cos(a1), 0.0f, -std::sin(a1)};
      const uint32_t v0 = push_vertex(d0 * r + Vec3{0, y0, 0}, d0, {0.0f, 0.0f}, brass);
      const uint32_t v1 = push_vertex(d1 * r + Vec3{0, y0, 0}, d1, {1.0f, 0.0f}, brass);
      const uint32_t v2 = push_vertex(d1 * r + Vec3{0, y1, 0}, d1, {1.0f, 1.0f}, brass);
      const uint32_t v3 = push_vertex(d0 * r + Vec3{0, y1, 0}, d0, {0.0f, 1.0f}, brass);
      // 圆柱外侧（θ 逆时针）⇒ 外表面 CW：(v0,v3,v2)(v0,v2,v1)
      sculpture_local_indices_.push_back(v0);
      sculpture_local_indices_.push_back(v3);
      sculpture_local_indices_.push_back(v2);
      sculpture_local_indices_.push_back(v0);
      sculpture_local_indices_.push_back(v2);
      sculpture_local_indices_.push_back(v1);
    }
  }
  // 绕序/法线一致性自检：雕塑是封闭环形曲面，顶点被相邻三角形共享，故先按「每个三角形的
  // 几何法线」重建顶点参考法线（共享顶点上取面积加权几何法线），再统计与参考法线反向的三角形。
  {
    std::vector<Vec3> nsum(sculpture_template_.size(), Vec3{0.0f, 0.0f, 0.0f});
    for (size_t t = 0; t + 2 < sculpture_local_indices_.size(); t += 3) {
      const uint32_t ia = sculpture_local_indices_[t];
      const uint32_t ib = sculpture_local_indices_[t + 1];
      const uint32_t ic = sculpture_local_indices_[t + 2];
      const Vertex& va = sculpture_template_[ia];
      const Vertex& vb = sculpture_template_[ib];
      const Vertex& vc = sculpture_template_[ic];
      const Vec3 A{va.px, va.py, va.pz}, B{vb.px, vb.py, vb.pz}, C{vc.px, vc.py, vc.pz};
      const Vec3 g = cross(B - A, C - A);  // 面积加权（未归一化）
      nsum[ia] += g;
      nsum[ib] += g;
      nsum[ic] += g;
    }
    for (size_t k = 0; k < sculpture_template_.size(); ++k) {
      if (length(nsum[k]) > 1e-9f) {
        const Vec3 n = normalize(nsum[k]);
        sculpture_template_[k].nx = n.x;
        sculpture_template_[k].ny = n.y;
        sculpture_template_[k].nz = n.z;
      }
    }
    uint32_t bad = 0;
    for (size_t t = 0; t + 2 < sculpture_local_indices_.size(); t += 3) {
      const Vertex& va = sculpture_template_[sculpture_local_indices_[t]];
      const Vertex& vb = sculpture_template_[sculpture_local_indices_[t + 1]];
      const Vertex& vc = sculpture_template_[sculpture_local_indices_[t + 2]];
      const Vec3 A{va.px, va.py, va.pz}, B{vb.px, vb.py, vb.pz}, C{vc.px, vc.py, vc.pz};
      const Vec3 g = cross(B - A, C - A);
      if (length(g) < 1e-9f) continue;  // 首末环接缝处的退化三角形不计
      if (dot(g, Vec3{va.nx, va.ny, va.nz}) < 0.0f) ++bad;
    }
    sculpture_winding_errors_ = bad;
  }
  // 记录模板信息并预留顶点段。
  sculpture_first_vertex_ = static_cast<uint32_t>(vertices.size());
  sculpture_vertex_count_ = static_cast<uint32_t>(sculpture_template_.size());
  sculpture_first_index_ = static_cast<uint32_t>(indices.size());
  sculpture_index_count_ = static_cast<uint32_t>(sculpture_local_indices_.size());
  vertices.resize(vertices.size() + sculpture_template_.size());
  for (uint32_t idx : sculpture_local_indices_) {
    indices.push_back(idx - sculpture_first_vertex_);
  }
  const uint32_t dynamic_index = static_cast<uint32_t>(instances.size());
  sculpture_instance_ = dynamic_index;
  // 模板网格（局部空间包围盒），供 TLAS 的 mesh bounds 与 CPU 后端取模板顶点。
  MeshRef mref{};
  mref.first_vertex = sculpture_first_vertex_;
  mref.vertex_count = sculpture_vertex_count_;
  mref.first_index = sculpture_first_index_;
  mref.index_count = sculpture_index_count_;
  mref.material = 0xFFFFFFFFu;
  {
    Vec3 lo{kInf, kInf, kInf}, hi{-kInf, -kInf, -kInf};
    for (const Vertex& v : sculpture_template_) {
      const Vec3 p{v.px, v.py, v.pz};
      lo = vmin(lo, p);
      hi = vmax(hi, p);
    }
    set3(mref.bounds_min, lo);
    set3(mref.bounds_max, hi);
  }
  meshes.push_back(mref);
  sculpture_mesh_ = static_cast<uint32_t>(meshes.size() - 1);

  Instance in{};
  in.mesh_index = sculpture_mesh_;
  in.first_vertex = sculpture_first_vertex_;
  in.vertex_count = sculpture_vertex_count_;
  in.index_count = sculpture_index_count_;
  in.material = 0xFFFFFFFFu;
  in.flags = kInstanceFlagDynamic;
  instances.push_back(in);
  prev_transforms.resize(instances.size());
  update_sculpture(true);
}

void SceneData::update_sculpture(bool rebuild_prev) {
  if (sculpture_instance_ == 0xFFFFFFFFu) return;
  const float t = static_cast<float>(anim_time_);
  // 自转（2.0 rad/s）+ 绕中庭中心公转（i/7 rad/s）+ 倾斜 0.18 rad。
  const float yaw = 2.0f * t;
  const float orbit = 0.14f * t;
  const Vec3 orbit_center{0.0f, 0.0f, -2.0f};
  const Mat4 tilt = rotation_z(0.18f);
  const Mat4 spin = rotation_y(yaw + orbit);
  const Mat4 place = translation({orbit_center.x + 2.2f * std::sin(orbit), 4.6f,
                                  orbit_center.z - 2.2f * std::cos(orbit) * 0.6f});
  const Mat4 world = mul(place, mul(spin, tilt));
  const Mat3 nmat = normal_matrix(world);
  for (uint32_t k = 0; k < sculpture_template_.size(); ++k) {
    const Vertex& tpl = sculpture_template_[k];
    Vertex v = tpl;
    const Vec3 p = transform_point(world, Vec3{tpl.px, tpl.py, tpl.pz});
    const Vec3 n = normalize(mul(nmat, Vec3{tpl.nx, tpl.ny, tpl.nz}));
    v.px = p.x;
    v.py = p.y;
    v.pz = p.z;
    v.nx = n.x;
    v.ny = n.y;
    v.nz = n.z;
    v.prev_row = sculpture_instance_;
    vertices[sculpture_first_vertex_ + k] = v;
  }
  Instance& in = instances[sculpture_instance_];
  // mat3x4（列主序）：3 列旋转/缩放 + 平移。
  for (int c = 0; c < 3; ++c)
    for (int r = 0; r < 3; ++r) in.transform[c * 4 + r] = world.m[c][r];
  in.transform[3] = world.m[3][0];
  in.transform[7] = world.m[3][1];
  in.transform[11] = world.m[3][2];
  if (rebuild_prev) {
    // 上一帧变换暂取当前帧（build()/首帧），之后由 update(delta) 维护。
    std::memcpy(prev_transforms[sculpture_instance_].m, in.transform, sizeof(in.transform));
  }
}

void SceneData::update(double delta_seconds) {
  if (sculpture_instance_ == 0xFFFFFFFFu) return;
  if (delta_seconds < 0.0) delta_seconds = 0.0;
  if (delta_seconds == 0.0) {
    // 不推进时间：仅保证 prev_transforms 与当前一致（首帧无运动矢量）。
    std::memcpy(prev_transforms[sculpture_instance_].m, instances[sculpture_instance_].transform,
                sizeof(instances[sculpture_instance_].transform));
    return;
  }
  // 旧变换 → 上一帧行
  std::memcpy(prev_transforms[sculpture_instance_].m, instances[sculpture_instance_].transform,
              sizeof(instances[sculpture_instance_].transform));
  anim_time_ += delta_seconds;
  update_sculpture(false);
}

// ====================================================================== 收尾
// 构建期审计：对「每个顶点只属于一个三角形」的实例，几何法线必须与顶点法线同向
// （CW 绕序下 N = -(B-A)×(C-A) 即外表面）。共享顶点网格（柱/拱/球/雕塑）与单面壁网格不参与。
void SceneData::audit_winding() {
  nonconforming_triangles_ = 0;
  for (const auto& in : instances) {
    if (in.flags & kInstanceFlagDynamic) continue;
    if (in.vertex_count < in.index_count) continue;  // 共享顶点或合并网格
    bool all_vertical = true;
    for (uint32_t k = 0; k < in.vertex_count; ++k) {
      if (std::fabs(vertices[in.first_vertex + k].ny) > 0.5f) {
        all_vertical = false;
        break;
      }
    }
    if (all_vertical) continue;  // 单面壁
    for (uint32_t p = 0; p < in.index_count / 3u; ++p) {
      const uint32_t b = in.first_index + p * 3u;
      const Vertex& va = vertices[indices[b]];
      const Vertex& vb = vertices[indices[b + 1]];
      const Vertex& vc = vertices[indices[b + 2]];
      const Vec3 g = cross(Vec3{vb.px, vb.py, vb.pz} - Vec3{va.px, va.py, va.pz},
                           Vec3{vc.px, vc.py, vc.pz} - Vec3{va.px, va.py, va.pz});
      if (dot(g, Vec3{va.nx, va.ny, va.nz}) > 0.0f) ++nonconforming_triangles_;
    }
  }
}

void SceneData::finalize() {
  // 单面竖直壁实例（仅两侧主墙）：全部顶点法线水平。必须在 emissive 扫描（会向各 vector
  // 追加数据，可能触发重分配）之前判定，避免后续使用失效引用。
  // 注意：四边形的第 1 个顶点属于水平边（曲边盒子的侧壁），只有第 2 个顶点必然是竖直面
  // 的角点。因此对共享顶点网格用「顶点法线」统计，而不是「三角形首顶点」。
  open_instances.clear();
  for (uint32_t inst = 0; inst < instances.size(); ++inst) {
    const Instance& in = instances[inst];
    if (in.flags & kInstanceFlagDynamic) continue;
    uint32_t horizontal = 0, non_horizontal = 0;
    for (uint32_t k = 0; k < in.vertex_count; ++k) {
      (std::fabs(vertices[in.first_vertex + k].ny) > 0.5f) ? ++horizontal : ++non_horizontal;
    }
    if (non_horizontal >= 2u && horizontal == 0) open_instances.push_back(inst);
  }
  // 上一帧变换：静态实例 = 当前帧；动态实例已由 update_sculpture 维护。
  prev_transforms.resize(instances.size());
  for (size_t i = 0; i < instances.size(); ++i) {
    if (static_cast<uint32_t>(i) == sculpture_instance_) continue;
    std::memcpy(prev_transforms[i].m, instances[i].transform, sizeof(instances[i].transform));
  }
  // 发光三角形列表：按实例的索引范围扫描顶点材质（发光材质 ⇒ 该三角形进入 NEE 列表）。
  emissive_triangles.clear();
  Vec3 lo{kInf, kInf, kInf}, hi{-kInf, -kInf, -kInf};
  for (size_t i = 0; i < vertices.size(); ++i) {
    const Vertex& v = vertices[i];
    lo = vmin(lo, Vec3{v.px, v.py, v.pz});
    hi = vmax(hi, Vec3{v.px, v.py, v.pz});
  }
  bounds_min = lo;
  bounds_max = hi;
  for (uint32_t inst = 0; inst < instances.size(); ++inst) {
    const Instance& in = instances[inst];
    const uint32_t tri_count = in.index_count / 3u;
    for (uint32_t prim = 0; prim < tri_count; ++prim) {
      const uint32_t base = in.first_index + prim * 3u;
      const uint32_t ia = indices[base], ib = indices[base + 1], ic = indices[base + 2];
      const Vertex& va = vertices[ia];
      const Vertex& vb = vertices[ib];
      const Vertex& vc = vertices[ic];
      const uint32_t mid = (in.material != 0xFFFFFFFFu) ? in.material : va.material;
      if (!is_emissive_material(static_cast<MaterialId>(mid))) continue;
      EmissiveTriangle et{};
      et.v0 = {va.px, va.py, va.pz};
      const Vec3 v1{vb.px, vb.py, vb.pz};
      const Vec3 v2{vc.px, vc.py, vc.pz};
      et.e1 = v1 - et.v0;
      et.e2 = v2 - et.v0;
      et.normal = normalize(cross(et.e1, et.e2));
      et.instance = inst;
      et.primitive = in.first_index + prim * 3u;  // 全局索引起点（CPU 后端可直接索引）
      et.material = mid;
      emissive_triangles.push_back(et);
    }
  }
  static_instance_count = sculpture_instance_;
  audit_winding();
  // 薄片实例：包围盒最短边 < 0.05m（拼缝 0.008m、线脚 0.16m 厚但单面的不在此列；这里用
  // 最短边 < 0.05m 且 < 总三角形 1/20 的小网格判定，避免把楼板/顶棚误判）。
  thin_instances.clear();
  for (uint32_t inst = 0; inst < instances.size(); ++inst) {
    const Instance& in = instances[inst];
    if (in.flags & kInstanceFlagDynamic) continue;
    const auto& mr = meshes[in.mesh_index];
    const float ex = mr.bounds_max[0] - mr.bounds_min[0];
    const float ey = mr.bounds_max[1] - mr.bounds_min[1];
    const float ez = mr.bounds_max[2] - mr.bounds_min[2];
    const float mn = std::min(ex, std::min(ey, ez));
    if (mn < 0.05f) thin_instances.push_back(inst);
  }
  // 静态单材质网格清单（按实例顺序；动态雕塑不进此表 —— 它每帧变换）。
  static_meshes.clear();
  for (uint32_t inst = 0; inst < instances.size(); ++inst) {
    const Instance& in = instances[inst];
    if (in.flags & kInstanceFlagDynamic) continue;
    StaticMeshRecord r{};
    r.first_vertex = in.first_vertex;
    r.vertex_count = in.vertex_count;
    r.first_index = in.first_index;
    r.index_count = in.index_count;
    r.material = in.material;
    r.instance_index = inst;
    static_meshes.push_back(r);
  }
}

bool SceneData::build() {
  vertices.clear();
  indices.clear();
  materials.clear();
  instances.clear();
  prev_transforms.clear();
  meshes.clear();
  emissive_triangles.clear();
  light_samples.clear();
  sculpture_template_.clear();
  sculpture_local_indices_.clear();
  pending_indices_.clear();
  anim_time_ = 0.0;
  sculpture_instance_ = 0xFFFFFFFFu;
  sculpture_mesh_ = 0xFFFFFFFFu;
  skylight_light_base_ = 0;
  mesh_first_vertex_ = 0;

  build_materials();
  build_shell();
  build_columns_and_arches();
  build_gallery();
  build_skylight();
  build_lamps();
  build_balls();
  build_sculpture();
  finalize();
  return triangle_count() > 0 && !emissive_triangles.empty();
}

}  // namespace vkpt::scene
