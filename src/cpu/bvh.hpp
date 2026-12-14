// bvh.hpp — Flat BVH2 acceleration structure with GPU std430-compatible node layout.
//
// GPU compute-BVH 回退布局说明（供 T5 shaders/include/bvh2.glsl 对齐）：
//   struct Bvh2Node {
//     vec4 bmin_left;   // xyz = AABB min, floatBitsToUint(w) = left_first
//     vec4 bmax_count;  // xyz = AABB max, floatBitsToUint(w) = tri_count
//   };
//   * 节点固定 32 字节（2 x vec4，16 字节对齐，std430 SSBO 零填充直接上传）；
//   * 内部节点 (tri_count == 0)：左子节点 = left_first，右子节点 = left_first + 1（成对分配）；
//   * 叶子节点 (tri_count >  0)：三角形索引切片为 tri_indices[left_first .. left_first + tri_count - 1]。
#pragma once

#include "shared/material.hpp"
#include "shared/math_types.hpp"

#include <cstdint>
#include <vector>

namespace vkpt::cpu {

struct alignas(16) Bvh2Node {
  float min_x = 0.0f;
  float min_y = 0.0f;
  float min_z = 0.0f;
  uint32_t left_first = 0;
  float max_x = 0.0f;
  float max_y = 0.0f;
  float max_z = 0.0f;
  uint32_t tri_count = 0;
};
static_assert(sizeof(Bvh2Node) == 32, "Bvh2Node must be 32 bytes for GPU std430 layout");

struct HitRecord {
  float t = 0.0f;
  float u = 0.0f;
  float v = 0.0f;
  uint32_t tri_index = 0;
  bool hit = false;
};

class Bvh2 {
 public:
  void build(const shared::SceneData& scene);

  bool intersect(const shared::Ray& ray, const shared::SceneData& scene, HitRecord& out_hit) const;
  bool intersect_any(const shared::Ray& ray, const shared::SceneData& scene) const;

  const std::vector<Bvh2Node>& nodes() const { return nodes_; }
  const std::vector<uint32_t>& tri_indices() const { return tri_indices_; }
  bool empty() const { return nodes_.empty(); }

 private:
  std::vector<Bvh2Node> nodes_;
  std::vector<uint32_t> tri_indices_;
};

}  // namespace vkpt::cpu
