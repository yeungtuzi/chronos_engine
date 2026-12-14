#include "cpu/bvh.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <numeric>

namespace vkpt::cpu {
namespace {

constexpr uint32_t kMaxLeafTris = 4;

struct TriBounds {
  shared::Aabb box;
  shared::Vec3 centroid;
};

inline shared::Vec3 load_pos(const shared::SceneData& scene, uint32_t idx) {
  const auto& v = scene.vertices[idx];
  return {v.pos[0], v.pos[1], v.pos[2]};
}

inline shared::Vec3 safe_inv_dir(const shared::Vec3& d) {
  auto inv = [](float c) -> float {
    if (std::abs(c) > 1e-12f) return 1.0f / c;
    return (c >= 0.0f) ? 1e30f : -1e30f;
  };
  return {inv(d.x), inv(d.y), inv(d.z)};
}

inline bool intersect_aabb(const Bvh2Node& node, const shared::Vec3& origin,
                           const shared::Vec3& inv_dir, float tmin, float tmax, float& out_tnear) {
  const float tx0 = (node.min_x - origin.x) * inv_dir.x;
  const float tx1 = (node.max_x - origin.x) * inv_dir.x;
  float t0 = std::min(tx0, tx1);
  float t1 = std::max(tx0, tx1);

  const float ty0 = (node.min_y - origin.y) * inv_dir.y;
  const float ty1 = (node.max_y - origin.y) * inv_dir.y;
  t0 = std::max(t0, std::min(ty0, ty1));
  t1 = std::min(t1, std::max(ty0, ty1));

  const float tz0 = (node.min_z - origin.z) * inv_dir.z;
  const float tz1 = (node.max_z - origin.z) * inv_dir.z;
  t0 = std::max(t0, std::min(tz0, tz1));
  t1 = std::min(t1, std::max(tz0, tz1));

  out_tnear = std::max(t0, tmin);
  return t1 >= std::max(t0, tmin) && t0 <= tmax;
}

inline bool intersect_triangle_mt(const shared::Ray& ray, const shared::Vec3& p0,
                                  const shared::Vec3& p1, const shared::Vec3& p2, float tmax,
                                  float& out_t, float& out_u, float& out_v) {
  const shared::Vec3 e1 = p1 - p0;
  const shared::Vec3 e2 = p2 - p0;
  const shared::Vec3 h = shared::cross(ray.dir, e2);
  const float a = shared::dot(e1, h);
  if (std::abs(a) < 1e-9f) return false;
  const float f = 1.0f / a;
  const shared::Vec3 s = ray.origin - p0;
  const float u = f * shared::dot(s, h);
  if (u < 0.0f || u > 1.0f) return false;
  const shared::Vec3 q = shared::cross(s, e1);
  const float v = f * shared::dot(ray.dir, q);
  if (v < 0.0f || u + v > 1.0f) return false;
  const float t = f * shared::dot(e2, q);
  if (t < ray.tmin || t >= tmax) return false;
  out_t = t;
  out_u = u;
  out_v = v;
  return true;
}

void build_recursive(std::vector<Bvh2Node>& nodes, std::vector<uint32_t>& tri_indices,
                     const std::vector<TriBounds>& bounds, uint32_t node_idx, uint32_t start,
                     uint32_t count) {
  shared::Aabb node_box = shared::Aabb::empty();
  shared::Aabb cent_box = shared::Aabb::empty();
  for (uint32_t i = 0; i < count; ++i) {
    const TriBounds& tb = bounds[tri_indices[start + i]];
    node_box.expand(tb.box);
    cent_box.expand(tb.centroid);
  }

  nodes[node_idx].min_x = node_box.bmin.x;
  nodes[node_idx].min_y = node_box.bmin.y;
  nodes[node_idx].min_z = node_box.bmin.z;
  nodes[node_idx].max_x = node_box.bmax.x;
  nodes[node_idx].max_y = node_box.bmax.y;
  nodes[node_idx].max_z = node_box.bmax.z;

  if (count <= kMaxLeafTris) {
    nodes[node_idx].left_first = start;
    nodes[node_idx].tri_count = count;
    return;
  }

  const int axis = cent_box.longest_axis();
  const float cent_span = cent_box.bmax[static_cast<size_t>(axis)] -
                          cent_box.bmin[static_cast<size_t>(axis)];
  if (cent_span <= 1e-7f) {
    // Degenerate coincident centroids: still split evenly unless small enough.
    if (count <= kMaxLeafTris * 2u) {
      nodes[node_idx].left_first = start;
      nodes[node_idx].tri_count = count;
      return;
    }
  }

  const uint32_t mid = count / 2u;
  if (cent_span > 1e-7f) {
    auto begin_it = tri_indices.begin() + static_cast<std::ptrdiff_t>(start);
    auto mid_it = begin_it + static_cast<std::ptrdiff_t>(mid);
    auto end_it = begin_it + static_cast<std::ptrdiff_t>(count);
    std::nth_element(begin_it, mid_it, end_it, [&](uint32_t a, uint32_t b) {
      return bounds[a].centroid[static_cast<size_t>(axis)] <
             bounds[b].centroid[static_cast<size_t>(axis)];
    });
  }

  // Allocate left and right children as adjacent pair so right = left + 1.
  const uint32_t left_idx = static_cast<uint32_t>(nodes.size());
  nodes.emplace_back();
  nodes.emplace_back();

  nodes[node_idx].left_first = left_idx;
  nodes[node_idx].tri_count = 0;

  build_recursive(nodes, tri_indices, bounds, left_idx, start, mid);
  build_recursive(nodes, tri_indices, bounds, left_idx + 1u, start + mid, count - mid);
}

}  // namespace

void Bvh2::build(const shared::SceneData& scene) {
  nodes_.clear();
  tri_indices_.clear();
  const uint32_t n = static_cast<uint32_t>(scene.triangles.size());
  if (n == 0) return;

  std::vector<TriBounds> bounds(n);
  for (uint32_t i = 0; i < n; ++i) {
    const auto& tri = scene.triangles[i];
    const shared::Vec3 p0 = load_pos(scene, tri.i0);
    const shared::Vec3 p1 = load_pos(scene, tri.i1);
    const shared::Vec3 p2 = load_pos(scene, tri.i2);
    shared::Aabb b = shared::Aabb::empty();
    b.expand(p0);
    b.expand(p1);
    b.expand(p2);
    bounds[i].box = b;
    bounds[i].centroid = (p0 + p1 + p2) * (1.0f / 3.0f);
  }

  tri_indices_.resize(n);
  std::iota(tri_indices_.begin(), tri_indices_.end(), 0u);
  nodes_.reserve(2u * n);
  nodes_.emplace_back();  // root node 0

  build_recursive(nodes_, tri_indices_, bounds, 0u, 0u, n);
}

bool Bvh2::intersect(const shared::Ray& ray, const shared::SceneData& scene,
                     HitRecord& out_hit) const {
  out_hit = HitRecord{};
  if (nodes_.empty()) return false;

  const shared::Vec3 inv_dir = safe_inv_dir(ray.dir);
  float root_t = 0.0f;
  float closest_t = ray.tmax;
  if (!intersect_aabb(nodes_[0], ray.origin, inv_dir, ray.tmin, closest_t, root_t)) {
    return false;
  }

  std::array<uint32_t, 64> stack{};
  int sp = 0;
  stack[static_cast<size_t>(sp++)] = 0u;

  while (sp > 0) {
    const uint32_t idx = stack[static_cast<size_t>(--sp)];
    const Bvh2Node& node = nodes_[idx];

    if (node.tri_count > 0) {
      for (uint32_t i = 0; i < node.tri_count; ++i) {
        const uint32_t tri_idx = tri_indices_[node.left_first + i];
        const auto& tri = scene.triangles[tri_idx];
        const shared::Vec3 p0 = load_pos(scene, tri.i0);
        const shared::Vec3 p1 = load_pos(scene, tri.i1);
        const shared::Vec3 p2 = load_pos(scene, tri.i2);
        float t = 0.0f, u = 0.0f, v = 0.0f;
        if (intersect_triangle_mt(ray, p0, p1, p2, closest_t, t, u, v)) {
          if (tri.mat_id < scene.materials.size()) {
            const uint32_t mflags = scene.materials[tri.mat_id].flags;
            if ((mflags & shared::kSharedMatFlagBackfaceCull) != 0u) {
              const auto& n0 = scene.vertices[tri.i0].normal;
              const auto& n1 = scene.vertices[tri.i1].normal;
              const auto& n2 = scene.vertices[tri.i2].normal;
              const float nx = n0[0] + n1[0] + n2[0];
              const float ny = n0[1] + n1[1] + n2[1];
              const float nz = n0[2] + n1[2] + n2[2];
              if (nx * ray.dir.x + ny * ray.dir.y + nz * ray.dir.z >= 0.0f) {
                continue;
              }
            }
          }
          closest_t = t;
          out_hit.t = t;
          out_hit.u = u;
          out_hit.v = v;
          out_hit.tri_index = tri_idx;
          out_hit.hit = true;
        }
      }
      continue;
    }

    const uint32_t left = node.left_first;
    const uint32_t right = left + 1u;
    float tl = 0.0f, tr = 0.0f;
    const bool hit_l = intersect_aabb(nodes_[left], ray.origin, inv_dir, ray.tmin, closest_t, tl);
    const bool hit_r = intersect_aabb(nodes_[right], ray.origin, inv_dir, ray.tmin, closest_t, tr);

    if (hit_l && hit_r) {
      // Push farther child first so nearer child is popped first.
      if (tl < tr) {
        if (sp < 62) {
          stack[static_cast<size_t>(sp++)] = right;
          stack[static_cast<size_t>(sp++)] = left;
        }
      } else {
        if (sp < 62) {
          stack[static_cast<size_t>(sp++)] = left;
          stack[static_cast<size_t>(sp++)] = right;
        }
      }
    } else if (hit_l) {
      if (sp < 63) stack[static_cast<size_t>(sp++)] = left;
    } else if (hit_r) {
      if (sp < 63) stack[static_cast<size_t>(sp++)] = right;
    }
  }
  return out_hit.hit;
}

bool Bvh2::intersect_any(const shared::Ray& ray, const shared::SceneData& scene) const {
  if (nodes_.empty()) return false;

  const shared::Vec3 inv_dir = safe_inv_dir(ray.dir);
  float root_t = 0.0f;
  if (!intersect_aabb(nodes_[0], ray.origin, inv_dir, ray.tmin, ray.tmax, root_t)) {
    return false;
  }

  std::array<uint32_t, 64> stack{};
  int sp = 0;
  stack[static_cast<size_t>(sp++)] = 0u;

  while (sp > 0) {
    const uint32_t idx = stack[static_cast<size_t>(--sp)];
    const Bvh2Node& node = nodes_[idx];

    if (node.tri_count > 0) {
      for (uint32_t i = 0; i < node.tri_count; ++i) {
        const uint32_t tri_idx = tri_indices_[node.left_first + i];
        const auto& tri = scene.triangles[tri_idx];
        const shared::Vec3 p0 = load_pos(scene, tri.i0);
        const shared::Vec3 p1 = load_pos(scene, tri.i1);
        const shared::Vec3 p2 = load_pos(scene, tri.i2);
        float t = 0.0f, u = 0.0f, v = 0.0f;
        if (intersect_triangle_mt(ray, p0, p1, p2, ray.tmax, t, u, v)) {
          if (tri.mat_id < scene.materials.size()) {
            const uint32_t mflags = scene.materials[tri.mat_id].flags;
            if ((mflags & shared::kSharedMatFlagNoShadow) != 0u) {
              continue;
            }
            if ((mflags & shared::kSharedMatFlagBackfaceCull) != 0u) {
              const auto& n0 = scene.vertices[tri.i0].normal;
              const auto& n1 = scene.vertices[tri.i1].normal;
              const auto& n2 = scene.vertices[tri.i2].normal;
              const float nx = n0[0] + n1[0] + n2[0];
              const float ny = n0[1] + n1[1] + n2[1];
              const float nz = n0[2] + n1[2] + n2[2];
              if (nx * ray.dir.x + ny * ray.dir.y + nz * ray.dir.z >= 0.0f) {
                continue;
              }
            }
          }
          return true;
        }
      }
      continue;
    }

    const uint32_t left = node.left_first;
    const uint32_t right = left + 1u;
    float tl = 0.0f, tr = 0.0f;
    if (intersect_aabb(nodes_[left], ray.origin, inv_dir, ray.tmin, ray.tmax, tl)) {
      if (sp < 63) stack[static_cast<size_t>(sp++)] = left;
    }
    if (intersect_aabb(nodes_[right], ray.origin, inv_dir, ray.tmin, ray.tmax, tr)) {
      if (sp < 63) stack[static_cast<size_t>(sp++)] = right;
    }
  }
  return false;
}

}  // namespace vkpt::cpu
