#include "render/accel_struct.hpp"

#include <algorithm>
#include <bit>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>

namespace vkpt::render {
namespace {

constexpr uint32_t kShaderSlotCount = 32u;
constexpr uint32_t kSpirvMagic = 0x07230203u;

VkDeviceSize align_up(VkDeviceSize v, VkDeviceSize align) {
  if (align <= 1) return v;
  return (v + align - 1) & ~(align - 1);
}

void mat4_to_array(const scene::Mat4& m, float out[16]) {
  std::memcpy(out, &m.m[0][0], 16 * sizeof(float));
}

void mat3_to_mat4_array(const scene::Mat3& m3, float out[16]) {
  scene::Mat4 m4{};
  for (int c = 0; c < 3; ++c) {
    for (int r = 0; r < 3; ++r) {
      m4.m[c][r] = m3.m[c][r];
    }
  }
  mat4_to_array(m4, out);
}

// 将 SceneData::Instance::transform[12]（见 scene.cpp::update_sculpture）转为列主序 Mat4。
scene::Mat4 raw12_to_mat4(const float raw[12]) {
  scene::Mat4 m{};
  for (int c = 0; c < 3; ++c) {
    for (int r = 0; r < 3; ++r) {
      m.m[c][r] = raw[c * 4 + r];
    }
  }
  m.m[3][0] = raw[3];
  m.m[3][1] = raw[7];
  m.m[3][2] = raw[11];
  m.m[3][3] = 1.0f;
  return m;
}

VkTransformMatrixKHR mat4_to_vk_transform(const scene::Mat4& m) {
  VkTransformMatrixKHR t{};
  for (int r = 0; r < 3; ++r) {
    for (int c = 0; c < 4; ++c) {
      t.matrix[r][c] = m.m[c][r];
    }
  }
  return t;
}

scene::Mat4 identity_mat4() { return scene::Mat4{}; }

constexpr VkDeviceSize kMaxLightBufferBytes = 272u + 64u * 64u;

void pack_pd_lights(const scene::PdAsset& asset, float frame_f,
                    const shared::CameraParams& cam_for_camfill,
                    const scene::Vec3& room_min, const scene::Vec3& room_max,
                    std::vector<uint8_t>& blob) {
  shared::SceneData sc{};
  // Populate lights via asset helper without rebuilding full vertex arrays.
  sc.lights.clear();
  const auto& src_lights = asset.lights();
  std::vector<shared::AnalyticLight> converted;
  converted.reserve(src_lights.size());
  for (const auto& ld : src_lights) {
    shared::AnalyticLight al{};
    al.type = static_cast<uint32_t>(ld.type);
    scene::Vec3 pos = ld.position;
    scene::Vec3 dir = ld.sample_direction(frame_f);
    if (ld.follow_camera) {
      pos = {cam_for_camfill.position.x, cam_for_camfill.position.y, cam_for_camfill.position.z};
      dir = scene::normalize(scene::Vec3{cam_for_camfill.look_at.x - cam_for_camfill.position.x,
                                         cam_for_camfill.look_at.y - cam_for_camfill.position.y,
                                         cam_for_camfill.look_at.z - cam_for_camfill.position.z});
    } else {
      // Skip static lights permanently outside the closed room shell (occluded in Cycles).
      const float pad = 0.05f;
      const bool inside_room = (pos.x >= room_min.x - pad && pos.x <= room_max.x + pad &&
                                pos.y >= room_min.y - pad && pos.y <= room_max.y + pad &&
                                pos.z >= room_min.z - pad && pos.z <= room_max.z + pad);
      if (!inside_room) continue;
    }
    al.pos[0] = pos.x;
    al.pos[1] = pos.y;
    al.pos[2] = pos.z;
    al.dir[0] = dir.x;
    al.dir[1] = dir.y;
    al.dir[2] = dir.z;

    scene::Vec3 col = ld.color;
    float en = ld.energy;
    if (ld.animated && ld.anim_track_id >= 0) {
      const scene::PdLightKey lk = asset.anim().sample_light(ld.anim_track_id, frame_f);
      col = {lk.r, lk.g, lk.b};
      en = lk.energy;
    }
    al.color[0] = col.x;
    al.color[1] = col.y;
    al.color[2] = col.z;
    al.energy = en;

    if (ld.type == shared::AnalyticLightType::AreaDisk) {
      al.radius = 0.5f * ld.size;
      al.area = scene::kPi * al.radius * al.radius;
    } else {
      al.radius = ld.radius;
      al.area = 4.0f * scene::kPi * ld.radius * ld.radius;
    }
    if (ld.type == shared::AnalyticLightType::Spot) {
      al.spot_cos_outer = std::cos(0.5f * ld.spot_outer_rad);
      al.spot_cos_inner = std::cos(0.5f * ld.spot_inner_rad);
    } else {
      al.spot_cos_outer = -1.0f;
      al.spot_cos_inner = 1.0f;
    }
    converted.push_back(al);
  }

  std::vector<const shared::AnalyticLight*> active;
  std::vector<float> weights;
  double total_w = 0.0;
  // Partition AreaDisk lights first so lightHeader.y gives exact count for fast ray intersection.
  for (int pass = 0; pass < 2; ++pass) {
    for (const auto& l : converted) {
      const bool is_area = (l.type == static_cast<uint32_t>(shared::AnalyticLightType::AreaDisk));
      if ((pass == 0) != is_area) continue;
      const float lum = 0.2126f * l.color[0] + 0.7152f * l.color[1] + 0.0722f * l.color[2];
      const float w = l.energy * std::max(0.05f, lum);
      if (w <= 1e-5f) continue;
      active.push_back(&l);
      weights.push_back(w);
      total_w += w;
    }
  }

  const uint32_t n = std::min<uint32_t>(static_cast<uint32_t>(active.size()), 64u);
  uint32_t area_count = 0u;
  while (area_count < n &&
         active[area_count]->type == static_cast<uint32_t>(shared::AnalyticLightType::AreaDisk)) {
    ++area_count;
  }
  blob.assign(static_cast<size_t>(kMaxLightBufferBytes), 0u);
  std::memcpy(&blob[0], &n, sizeof(n));
  std::memcpy(&blob[4], &area_count, sizeof(area_count));
  float acc = 0.0f;
  const float inv = total_w > 1e-8 ? 1.0f / static_cast<float>(total_w) : 0.0f;
  for (uint32_t i = 0; i < n; ++i) {
    acc += weights[i] * inv;
    std::memcpy(&blob[16u + 4u * i], &acc, sizeof(float));
  }
  if (n > 0u) {
    const float one = 1.0f;
    std::memcpy(&blob[16u + 4u * (n - 1u)], &one, sizeof(float));
  }
  for (uint32_t i = 0; i < n; ++i) {
    std::memcpy(&blob[272u + 64u * i], active[i], sizeof(shared::AnalyticLight));
  }
}

shared::Material convert_material(const scene::Material& sm) {
  shared::Material out{};
  out.base_color[0] = sm.albedo.x;
  out.base_color[1] = sm.albedo.y;
  out.base_color[2] = sm.albedo.z;
  out.metallic = sm.metallic;
  if ((sm.flags & scene::kMatFlagEmissive) != 0u && sm.emissive_strength > 0.0f) {
    out.emissive[0] = sm.albedo.x * sm.emissive_strength;
    out.emissive[1] = sm.albedo.y * sm.emissive_strength;
    out.emissive[2] = sm.albedo.z * sm.emissive_strength;
  }
  out.roughness = sm.roughness;
  out.ior = sm.ior;
  out.clearcoat = ((sm.flags & scene::kMatFlagCoat) != 0u) ? 1.0f : 0.0f;
  out.clearcoat_roughness = 0.08f;
  out.flags = sm.flags;
  out.albedo_tex = -1;
  out.normal_tex = -1;
  out.roughness_tex = -1;
  out.emissive_tex = -1;
  return out;
}

shared::Vertex convert_vertex(const scene::Vertex& sv, uint32_t mat_id) {
  shared::Vertex out{};
  out.pos[0] = sv.px;
  out.pos[1] = sv.py;
  out.pos[2] = sv.pz;
  out.u = sv.u;
  out.normal[0] = sv.nx;
  out.normal[1] = sv.ny;
  out.normal[2] = sv.nz;
  out.v = sv.v;

  const scene::Vec3 n = scene::normalize(scene::Vec3{sv.nx, sv.ny, sv.nz});
  const scene::Vec3 up = (scene::length(scene::cross(n, scene::Vec3{0.0f, 1.0f, 0.0f})) < 1e-3f)
                             ? scene::Vec3{0.0f, 0.0f, 1.0f}
                             : scene::Vec3{0.0f, 1.0f, 0.0f};
  const scene::Vec3 t = scene::normalize(scene::cross(up, n));
  out.tangent[0] = t.x;
  out.tangent[1] = t.y;
  out.tangent[2] = t.z;
  out.tangent[3] = std::bit_cast<float>(mat_id);
  return out;
}

}  // namespace

std::string resolve_shader_path(const std::string& filename) {
  namespace fs = std::filesystem;
  std::error_code ec;
  const fs::path local = fs::path("shaders") / filename;
  if (fs::exists(local, ec)) return local.string();
#ifdef VKPT_SHADER_DIR
  const fs::path build_dir = fs::path(VKPT_SHADER_DIR) / filename;
  if (fs::exists(build_dir, ec)) return build_dir.string();
#endif
  return local.string();
}

bool verify_spirv_file(const std::string& path, size_t* out_bytes) {
  std::ifstream ifs(path, std::ios::binary | std::ios::ate);
  if (!ifs.is_open()) return false;
  const std::streamsize bytes = ifs.tellg();
  if (bytes < 20 || (bytes % 4) != 0) return false;
  ifs.seekg(0, std::ios::beg);
  uint32_t magic = 0;
  if (!ifs.read(reinterpret_cast<char*>(&magic), sizeof(magic))) return false;
  if (magic != kSpirvMagic) return false;
  if (out_bytes) *out_bytes = static_cast<size_t>(bytes);
  return true;
}

AccelStruct::~AccelStruct() { destroy(); }

void AccelStruct::convert_scene(const scene::SceneData& scene) {
  gpu_vertices_.clear();
  gpu_indices_.clear();
  gpu_triangles_.clear();
  gpu_materials_.clear();
  gpu_instances_.clear();
  draw_ranges_.clear();
  bvh_scene_ = shared::SceneData{};
  dynamic_instance_id_ = 0xFFFFFFFFu;
  dynamic_first_vert_ = 0;
  dynamic_vert_count_ = 0;
  dynamic_first_tri_ = 0;
  dynamic_tri_count_ = 0;

  gpu_materials_.reserve(scene.materials.size());
  for (const auto& sm : scene.materials) {
    gpu_materials_.push_back(convert_material(sm));
  }
  bvh_scene_.materials = gpu_materials_;

  const auto& tpl_verts = scene.sculpture_template();
  const auto& tpl_indices = scene.sculpture_indices();

  for (uint32_t inst_idx = 0; inst_idx < static_cast<uint32_t>(scene.instances.size()); ++inst_idx) {
    const auto& in = scene.instances[inst_idx];
    const bool is_dyn = (in.flags & scene::kInstanceFlagDynamic) != 0u;

    const uint32_t out_first_vert = static_cast<uint32_t>(gpu_vertices_.size());
    const uint32_t out_first_idx = static_cast<uint32_t>(gpu_indices_.size());
    const uint32_t out_first_tri = static_cast<uint32_t>(gpu_triangles_.size());

    uint32_t vert_count = 0;
    uint32_t index_count = 0;
    float lbmin[3]{1e30f, 1e30f, 1e30f};
    float lbmax[3]{-1e30f, -1e30f, -1e30f};

    if (is_dyn) {
      dynamic_instance_id_ = inst_idx;
      dynamic_first_vert_ = out_first_vert;
      dynamic_vert_count_ = static_cast<uint32_t>(tpl_verts.size());
      dynamic_first_tri_ = out_first_tri;
      dynamic_tri_count_ = static_cast<uint32_t>(tpl_indices.size() / 3u);

      vert_count = dynamic_vert_count_;
      index_count = static_cast<uint32_t>(tpl_indices.size());

      gpu_vertices_.reserve(gpu_vertices_.size() + vert_count);
      for (const auto& sv : tpl_verts) {
        const uint32_t mat_id = (in.material != 0xFFFFFFFFu) ? in.material : sv.material;
        const shared::Vertex gv = convert_vertex(sv, mat_id);
        for (int k = 0; k < 3; ++k) {
          lbmin[k] = std::min(lbmin[k], gv.pos[k]);
          lbmax[k] = std::max(lbmax[k], gv.pos[k]);
        }
        gpu_vertices_.push_back(gv);
      }

      gpu_indices_.reserve(gpu_indices_.size() + index_count);
      for (uint32_t local_idx : tpl_indices) {
        gpu_indices_.push_back(out_first_vert + local_idx);
      }
    } else {
      const auto& mr = scene.meshes[in.mesh_index];
      vert_count = mr.vertex_count;
      index_count = mr.index_count;

      gpu_vertices_.reserve(gpu_vertices_.size() + vert_count);
      for (uint32_t k = 0; k < vert_count; ++k) {
        const auto& sv = scene.vertices[mr.first_vertex + k];
        const uint32_t mat_id = (in.material != 0xFFFFFFFFu) ? in.material : sv.material;
        const shared::Vertex gv = convert_vertex(sv, mat_id);
        for (int c = 0; c < 3; ++c) {
          lbmin[c] = std::min(lbmin[c], gv.pos[c]);
          lbmax[c] = std::max(lbmax[c], gv.pos[c]);
        }
        gpu_vertices_.push_back(gv);
      }

      gpu_indices_.reserve(gpu_indices_.size() + index_count);
      for (uint32_t k = 0; k < index_count; ++k) {
        const uint32_t src_v = scene.indices[mr.first_index + k];
        const uint32_t local_v = src_v - mr.first_vertex;
        gpu_indices_.push_back(out_first_vert + local_v);
      }
    }

    const uint32_t tri_count = index_count / 3u;
    gpu_triangles_.reserve(gpu_triangles_.size() + tri_count);
    for (uint32_t t = 0; t < tri_count; ++t) {
      const uint32_t i0 = gpu_indices_[out_first_idx + t * 3u + 0u];
      const uint32_t i1 = gpu_indices_[out_first_idx + t * 3u + 1u];
      const uint32_t i2 = gpu_indices_[out_first_idx + t * 3u + 2u];
      const uint32_t vmat = std::bit_cast<uint32_t>(gpu_vertices_[i0].tangent[3]);
      const uint32_t mat_id = (in.material != 0xFFFFFFFFu) ? in.material : vmat;
      gpu_triangles_.push_back(shared::Triangle{i0, i1, i2, mat_id});
    }

    GpuInstance gi{};
    const scene::Mat4 model = is_dyn ? raw12_to_mat4(in.transform) : identity_mat4();
    const scene::Mat4 prev_model =
        (is_dyn && inst_idx < scene.prev_transforms.size())
            ? raw12_to_mat4(scene.prev_transforms[inst_idx].m)
            : model;
    const scene::Mat3 nmat = scene::normal_matrix(model);
    const scene::Mat4 prev_from_world = scene::mul(prev_model, scene::inverse(model));

    mat4_to_array(model, gi.model);
    mat4_to_array(prev_model, gi.prev_model);
    mat3_to_mat4_array(nmat, gi.normal_mat);
    mat4_to_array(prev_from_world, gi.prev_from_world);
    gi.first_triangle = out_first_tri;
    gi.first_vertex = out_first_vert;
    gi.mat_override = in.material;
    gi.flags = in.flags;
    gpu_instances_.push_back(gi);

    DrawRange dr{};
    dr.instance_id = inst_idx;
    dr.first_vertex = out_first_vert;
    dr.vertex_count = vert_count;
    dr.first_index = out_first_idx;
    dr.index_count = index_count;
    dr.first_triangle = out_first_tri;
    dr.mat_override = in.material;
    dr.is_dynamic = is_dyn;
    dr.is_static_node = !is_dyn;
    if (vert_count > 0u) {
      dr.has_bounds = true;
      for (int c = 0; c < 3; ++c) {
        dr.bounds_min[c] = lbmin[c];
        dr.bounds_max[c] = lbmax[c];
        if (!is_dyn) {
          dr.world_min[c] = lbmin[c];
          dr.world_max[c] = lbmax[c];
        }
      }
      dr.world_bounds_valid = !is_dyn;
    }
    draw_ranges_.push_back(dr);
  }

  // 构建世界空间 BVH 快照，并生成对齐 CPU 后端的 NEE 发光三角面列表。
  bvh_scene_.vertices = gpu_vertices_;
  bvh_scene_.triangles = gpu_triangles_;
  refresh_dynamic_cpu_state(scene);
  shared::rebuild_emissive_table(bvh_scene_);
}

void AccelStruct::refresh_dynamic_cpu_state(const scene::SceneData& scene) {
  if (dynamic_instance_id_ == 0xFFFFFFFFu ||
      dynamic_instance_id_ >= gpu_instances_.size() ||
      dynamic_instance_id_ >= scene.instances.size()) {
    return;
  }

  const auto& in = scene.instances[dynamic_instance_id_];
  const scene::Mat4 model = raw12_to_mat4(in.transform);
  const scene::Mat4 prev_model =
      (dynamic_instance_id_ < scene.prev_transforms.size())
          ? raw12_to_mat4(scene.prev_transforms[dynamic_instance_id_].m)
          : model;
  const scene::Mat3 nmat = scene::normal_matrix(model);
  const scene::Mat4 prev_from_world = scene::mul(prev_model, scene::inverse(model));

  GpuInstance& gi = gpu_instances_[dynamic_instance_id_];
  mat4_to_array(model, gi.model);
  mat4_to_array(prev_model, gi.prev_model);
  mat3_to_mat4_array(nmat, gi.normal_mat);
  mat4_to_array(prev_from_world, gi.prev_from_world);

  // 将模板顶点同步变换到世界空间供 Compute-BVH 使用
  for (uint32_t k = 0; k < dynamic_vert_count_; ++k) {
    const shared::Vertex& tpl = gpu_vertices_[dynamic_first_vert_ + k];
    shared::Vertex& dst = bvh_scene_.vertices[dynamic_first_vert_ + k];
    dst = tpl;
    const scene::Vec3 wp =
        scene::transform_point(model, scene::Vec3{tpl.pos[0], tpl.pos[1], tpl.pos[2]});
    const scene::Vec3 wn =
        scene::normalize(scene::mul(nmat, scene::Vec3{tpl.normal[0], tpl.normal[1], tpl.normal[2]}));
    dst.pos[0] = wp.x;
    dst.pos[1] = wp.y;
    dst.pos[2] = wp.z;
    dst.normal[0] = wn.x;
    dst.normal[1] = wn.y;
    dst.normal[2] = wn.z;
  }
}

bool AccelStruct::init(const Context& ctx, const scene::SceneData& scene,
                       float mip_bias, float max_anisotropy) {
  destroy();
  ctx_ = &ctx;
  is_pipedream_ = false;
  use_hw_rt_ = ctx.is_valid() && ctx.caps().has_hw_rt;

  convert_scene(scene);
  bvh_.build(bvh_scene_);

  if (!ctx.is_valid()) {
    initialized_ = true;
    std::printf(
        "[accel] null-device CPU BVH ready: verts=%u tris=%u instances=%zu emissive=%u bvh_nodes=%u\n",
        vertex_count(), triangle_count(), gpu_instances_.size(), emissive_count(), bvh_node_count());
    return true;
  }

  // 上传公共 GPU 几何/材质/实例缓冲
  const VkBufferUsageFlags ssbo_usage =
      VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
  const VkBufferUsageFlags rt_input_usage =
      use_hw_rt_ ? VkBufferUsageFlags(VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR)
                 : VkBufferUsageFlags(0u);

  vertex_buffer_ = create_device_local_buffer(
      ctx, gpu_vertices_.size() * sizeof(shared::Vertex),
      VK_BUFFER_USAGE_VERTEX_BUFFER_BIT | ssbo_usage | rt_input_usage);
  index_buffer_ = create_device_local_buffer(
      ctx, gpu_indices_.size() * sizeof(uint32_t),
      VK_BUFFER_USAGE_INDEX_BUFFER_BIT | ssbo_usage | rt_input_usage);
  triangle_buffer_ = create_device_local_buffer(
      ctx, gpu_triangles_.size() * sizeof(shared::Triangle), ssbo_usage);
  material_buffer_ = create_device_local_buffer(
      ctx, gpu_materials_.size() * sizeof(shared::Material), ssbo_usage);
  material_staging_ = create_staging_buffer(ctx, gpu_materials_.size() * sizeof(shared::Material));
  const VkDeviceSize emissive_bytes =
      std::max<VkDeviceSize>(sizeof(shared::EmissiveTriangle),
                             bvh_scene_.emissive_triangles.size() * sizeof(shared::EmissiveTriangle));
  emissive_buffer_ = create_device_local_buffer(ctx, emissive_bytes, ssbo_usage);
  instance_buffer_ = create_device_local_buffer(
      ctx, gpu_instances_.size() * sizeof(GpuInstance), ssbo_usage);
  instance_staging_ = create_staging_buffer(ctx, gpu_instances_.size() * sizeof(GpuInstance));

  if (!vertex_buffer_.valid() || !index_buffer_.valid() || !triangle_buffer_.valid() ||
      !material_buffer_.valid() || !material_staging_.valid() || !emissive_buffer_.valid() ||
      !instance_buffer_.valid() || !instance_staging_.valid()) {
    destroy();
    return false;
  }

  bool ok = true;
  ok &= upload_buffer_staged(ctx, vertex_buffer_, gpu_vertices_.data(),
                             gpu_vertices_.size() * sizeof(shared::Vertex));
  ok &= upload_buffer_staged(ctx, index_buffer_, gpu_indices_.data(),
                             gpu_indices_.size() * sizeof(uint32_t));
  ok &= upload_buffer_staged(ctx, triangle_buffer_, gpu_triangles_.data(),
                             gpu_triangles_.size() * sizeof(shared::Triangle));
  ok &= upload_buffer_staged(ctx, material_buffer_, gpu_materials_.data(),
                             gpu_materials_.size() * sizeof(shared::Material));
  if (!bvh_scene_.emissive_triangles.empty()) {
    ok &= upload_buffer_staged(
        ctx, emissive_buffer_, bvh_scene_.emissive_triangles.data(),
        bvh_scene_.emissive_triangles.size() * sizeof(shared::EmissiveTriangle));
  }
  {
    // init 回退路径：scene::SceneData 无探针体 ⇒ 写 48B 全零头（grid_valid.w=0，
    // sampleProbeIrradiance 返回 0）。真实数据在 pd_asset 路径（init_from_pd_asset）。
    probe_buffer_ = create_device_local_buffer(ctx, 48u, ssbo_usage);
    if (probe_buffer_.valid()) {
      const std::vector<uint32_t> probe_data(12, 0u);
      ok &= upload_buffer_staged(ctx, probe_buffer_, probe_data.data(), 48u);
    } else {
      ok = false;
    }
  }
  {
    // init 回退路径：scene::SceneData 无灯表 ⇒ 272B 全零头（count=0，light.glsl
    // NEE3 循环不执行）。真实数据在 pd_asset 路径（init_from_pd_asset）。
    light_buffer_ = create_device_local_buffer(ctx, 272u, ssbo_usage);
    if (light_buffer_.valid()) {
      const std::vector<uint32_t> zero_hdr(68, 0u);  // 16B 头 + 256B cdf[64]
      ok &= upload_buffer_staged(ctx, light_buffer_, zero_hdr.data(), 272u);
    } else {
      ok = false;
    }
  }
  ok &= upload_buffer_staged(ctx, instance_buffer_, gpu_instances_.data(),
                             gpu_instances_.size() * sizeof(GpuInstance));

  if (!ok || !create_fallback_textures(mip_bias, max_anisotropy)) {
    destroy();
    return false;
  }

  if (use_hw_rt_) {
    if (!build_hw_rt()) {
      destroy();
      return false;
    }
  } else {
    if (!build_compute_bvh_buffers()) {
      destroy();
      return false;
    }
  }

  initialized_ = true;
  std::printf("[accel] initialized (%s): verts=%u tris=%u instances=%zu emissive=%u bvh_nodes=%u\n",
              use_hw_rt_ ? "HW-BLAS/TLAS" : "Compute-BVH2",
              vertex_count(), triangle_count(), gpu_instances_.size(),
              emissive_count(), bvh_node_count());
  return true;
}

bool AccelStruct::create_fallback_textures(float mip_bias, float max_anisotropy) {
  sampler_ = create_sampler(*ctx_, VK_FILTER_LINEAR, VK_SAMPLER_ADDRESS_MODE_REPEAT,
                            max_anisotropy, mip_bias, VK_LOD_CLAMP_NONE);
  if (sampler_ == VK_NULL_HANDLE) return false;

  fallback_textures_.resize(kShaderSlotCount);
  texture_infos_.resize(kShaderSlotCount);
  const uint8_t white_pixel[4] = {255u, 255u, 255u, 255u};

  for (uint32_t i = 0; i < kShaderSlotCount; ++i) {
    ImageCreateDesc desc{};
    desc.width = 1;
    desc.height = 1;
    desc.mip_levels = 1;
    desc.format = VK_FORMAT_R8G8B8A8_UNORM;
    desc.usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    fallback_textures_[i] = create_image_2d(*ctx_, desc);
    if (!fallback_textures_[i].valid()) return false;
    if (!upload_image_2d_staged(*ctx_, fallback_textures_[i], white_pixel, sizeof(white_pixel),
                                false, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL)) {
      return false;
    }
    texture_infos_[i].sampler = sampler_;
    texture_infos_[i].imageView = fallback_textures_[i].view;
    texture_infos_[i].imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
  }
  return true;
}

bool AccelStruct::update_sampler(float mip_bias, float max_anisotropy) {
  if (!ctx_ || !ctx_->is_valid()) return true;
  VkSampler new_sampler = create_sampler(*ctx_, VK_FILTER_LINEAR, VK_SAMPLER_ADDRESS_MODE_REPEAT,
                                         max_anisotropy, mip_bias, VK_LOD_CLAMP_NONE);
  if (new_sampler == VK_NULL_HANDLE) return false;
  if (sampler_ != VK_NULL_HANDLE) {
    vkDestroySampler(ctx_->device(), sampler_, nullptr);
  }
  sampler_ = new_sampler;
  for (auto& info : texture_infos_) {
    info.sampler = sampler_;
  }
  return true;
}

bool AccelStruct::build_hw_rt() {
  const VkDeviceSize scratch_align =
      std::max<VkDeviceSize>(256u, ctx_->caps().as_props.minAccelerationStructureScratchOffsetAlignment);

  blas_list_.resize(draw_ranges_.size());
  instance_to_blas_.resize(draw_ranges_.size());

  VkDeviceSize max_blas_scratch = 0;
  std::vector<VkAccelerationStructureGeometryKHR> geoms(draw_ranges_.size());
  std::vector<VkAccelerationStructureBuildGeometryInfoKHR> build_infos(draw_ranges_.size());
  std::vector<VkAccelerationStructureBuildRangeInfoKHR> range_infos(draw_ranges_.size());

  for (size_t i = 0; i < draw_ranges_.size(); ++i) {
    const DrawRange& dr = draw_ranges_[i];
    instance_to_blas_[i] = static_cast<uint32_t>(i);
    BlasEntry& entry = blas_list_[i];
    entry.mesh_index = i;
    entry.first_vertex = dr.first_vertex;
    entry.vertex_count = dr.vertex_count;
    entry.first_index = dr.first_index;
    entry.index_count = dr.index_count;

    VkAccelerationStructureGeometryTrianglesDataKHR tri_data{};
    tri_data.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_TRIANGLES_DATA_KHR;
    tri_data.vertexFormat = VK_FORMAT_R32G32B32_SFLOAT;
    tri_data.vertexData.deviceAddress = vertex_buffer_.device_address;
    tri_data.vertexStride = sizeof(shared::Vertex);
    tri_data.maxVertex = vertex_count() > 0 ? (vertex_count() - 1u) : 0u;
    tri_data.indexType = VK_INDEX_TYPE_UINT32;
    tri_data.indexData.deviceAddress =
        index_buffer_.device_address + static_cast<VkDeviceSize>(dr.first_index) * sizeof(uint32_t);

    geoms[i] = VkAccelerationStructureGeometryKHR{};
    geoms[i].sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR;
    geoms[i].geometryType = VK_GEOMETRY_TYPE_TRIANGLES_KHR;
    geoms[i].flags = VK_GEOMETRY_OPAQUE_BIT_KHR;
    geoms[i].geometry.triangles = tri_data;

    build_infos[i] = VkAccelerationStructureBuildGeometryInfoKHR{};
    build_infos[i].sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR;
    build_infos[i].type = VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR;
    build_infos[i].flags = VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR;
    build_infos[i].mode = VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR;
    build_infos[i].geometryCount = 1;
    build_infos[i].pGeometries = &geoms[i];

    const uint32_t prim_count = dr.index_count / 3u;
    VkAccelerationStructureBuildSizesInfoKHR size_info{};
    size_info.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR;
    vkGetAccelerationStructureBuildSizesKHR(
        ctx_->device(), VK_ACCELERATION_STRUCTURE_BUILD_TYPE_DEVICE_KHR,
        &build_infos[i], &prim_count, &size_info);

    entry.buffer = create_device_local_buffer(
        *ctx_, size_info.accelerationStructureSize,
        VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR);
    if (!entry.buffer.valid()) return false;

    VkAccelerationStructureCreateInfoKHR asci{};
    asci.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_CREATE_INFO_KHR;
    asci.buffer = entry.buffer.handle;
    asci.offset = 0;
    asci.size = size_info.accelerationStructureSize;
    asci.type = VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR;
    if (vkCreateAccelerationStructureKHR(ctx_->device(), &asci, nullptr, &entry.handle) != VK_SUCCESS) {
      return false;
    }

    VkAccelerationStructureDeviceAddressInfoKHR addr_info{};
    addr_info.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_DEVICE_ADDRESS_INFO_KHR;
    addr_info.accelerationStructure = entry.handle;
    entry.device_address = vkGetAccelerationStructureDeviceAddressKHR(ctx_->device(), &addr_info);

    build_infos[i].dstAccelerationStructure = entry.handle;
    max_blas_scratch = std::max(max_blas_scratch, size_info.buildScratchSize);

    range_infos[i] = VkAccelerationStructureBuildRangeInfoKHR{};
    range_infos[i].primitiveCount = prim_count;
    range_infos[i].primitiveOffset = 0;
    range_infos[i].firstVertex = 0;
    range_infos[i].transformOffset = 0;
  }

  Buffer scratch = create_device_local_buffer(
      *ctx_, align_up(max_blas_scratch, scratch_align) + scratch_align,
      VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
  if (!scratch.valid()) return false;
  const VkDeviceAddress scratch_addr = align_up(scratch.device_address, scratch_align);

  for (size_t i = 0; i < build_infos.size(); ++i) {
    build_infos[i].scratchData.deviceAddress = scratch_addr;
    const VkAccelerationStructureBuildRangeInfoKHR* p_range = &range_infos[i];
    const bool built = ctx_->immediate_submit([&](VkCommandBuffer cmd) {
      vkCmdBuildAccelerationStructuresKHR(cmd, 1, &build_infos[i], &p_range);
    });
    if (!built) {
      destroy_buffer(*ctx_, scratch);
      return false;
    }
  }
  destroy_buffer(*ctx_, scratch);

  // Build TLAS
  std::vector<VkAccelerationStructureInstanceKHR> tlas_instances(draw_ranges_.size());
  for (size_t i = 0; i < draw_ranges_.size(); ++i) {
    scene::Mat4 m{};
    std::memcpy(&m.m[0][0], gpu_instances_[i].model, 16 * sizeof(float));
    VkAccelerationStructureInstanceKHR inst{};
    inst.transform = mat4_to_vk_transform(m);
    inst.instanceCustomIndex = static_cast<uint32_t>(i);
    const bool hidden = ((gpu_instances_[i].flags & 0x80000000u) != 0u) || draw_ranges_[i].no_shadow;
    inst.mask = hidden ? 0x00u : 0xFFu;
    inst.instanceShaderBindingTableRecordOffset = 0;
    inst.flags = (is_pipedream_ && !draw_ranges_[i].double_sided)
                     ? 0u
                     : VK_GEOMETRY_INSTANCE_TRIANGLE_FACING_CULL_DISABLE_BIT_KHR;
    inst.accelerationStructureReference = blas_list_[instance_to_blas_[i]].device_address;
    tlas_instances[i] = inst;
  }

  const VkDeviceSize inst_bytes =
      std::max<VkDeviceSize>(sizeof(VkAccelerationStructureInstanceKHR),
                             tlas_instances.size() * sizeof(VkAccelerationStructureInstanceKHR));
  tlas_instance_buffer_ = create_buffer(
      *ctx_, inst_bytes,
      VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT |
          VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR,
      VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
      true);
  if (!tlas_instance_buffer_.valid() || !tlas_instance_buffer_.mapped) return false;
  std::memcpy(tlas_instance_buffer_.mapped, tlas_instances.data(),
              tlas_instances.size() * sizeof(VkAccelerationStructureInstanceKHR));

  VkAccelerationStructureGeometryInstancesDataKHR inst_data{};
  inst_data.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_INSTANCES_DATA_KHR;
  inst_data.arrayOfPointers = VK_FALSE;
  inst_data.data.deviceAddress = tlas_instance_buffer_.device_address;

  VkAccelerationStructureGeometryKHR tlas_geom{};
  tlas_geom.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR;
  tlas_geom.geometryType = VK_GEOMETRY_TYPE_INSTANCES_KHR;
  tlas_geom.flags = VK_GEOMETRY_OPAQUE_BIT_KHR;
  tlas_geom.geometry.instances = inst_data;

  VkAccelerationStructureBuildGeometryInfoKHR tlas_build{};
  tlas_build.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR;
  tlas_build.type = VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR;
  tlas_build.flags = VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR |
                     VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_UPDATE_BIT_KHR;
  tlas_build.mode = VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR;
  tlas_build.geometryCount = 1;
  tlas_build.pGeometries = &tlas_geom;

  const uint32_t inst_count = static_cast<uint32_t>(tlas_instances.size());
  VkAccelerationStructureBuildSizesInfoKHR tlas_sizes{};
  tlas_sizes.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR;
  vkGetAccelerationStructureBuildSizesKHR(
      ctx_->device(), VK_ACCELERATION_STRUCTURE_BUILD_TYPE_DEVICE_KHR,
      &tlas_build, &inst_count, &tlas_sizes);

  tlas_buffer_ = create_device_local_buffer(
      *ctx_, tlas_sizes.accelerationStructureSize,
      VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR);
  if (!tlas_buffer_.valid()) return false;

  VkAccelerationStructureCreateInfoKHR tlas_ci{};
  tlas_ci.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_CREATE_INFO_KHR;
  tlas_ci.buffer = tlas_buffer_.handle;
  tlas_ci.offset = 0;
  tlas_ci.size = tlas_sizes.accelerationStructureSize;
  tlas_ci.type = VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR;
  if (vkCreateAccelerationStructureKHR(ctx_->device(), &tlas_ci, nullptr, &tlas_) != VK_SUCCESS) {
    return false;
  }

  const VkDeviceSize scratch_bytes =
      std::max(tlas_sizes.buildScratchSize, tlas_sizes.updateScratchSize) + scratch_align;
  tlas_update_scratch_size_ = scratch_bytes;
  tlas_scratch_buffer_ = create_device_local_buffer(
      *ctx_, scratch_bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
  if (!tlas_scratch_buffer_.valid()) return false;

  tlas_build.dstAccelerationStructure = tlas_;
  tlas_build.scratchData.deviceAddress = align_up(tlas_scratch_buffer_.device_address, scratch_align);

  VkAccelerationStructureBuildRangeInfoKHR tlas_range{};
  tlas_range.primitiveCount = inst_count;
  const VkAccelerationStructureBuildRangeInfoKHR* p_tlas_range = &tlas_range;

  return ctx_->immediate_submit([&](VkCommandBuffer cmd) {
    vkCmdBuildAccelerationStructuresKHR(cmd, 1, &tlas_build, &p_tlas_range);
  });
}

bool AccelStruct::build_compute_bvh_buffers() {
  const VkBufferUsageFlags ssbo_usage =
      VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
  const VkDeviceSize max_nodes_bytes =
      std::max<VkDeviceSize>(sizeof(cpu::Bvh2Node),
                             static_cast<VkDeviceSize>(2u * triangle_count() + 16u) *
                                 sizeof(cpu::Bvh2Node));
  const VkDeviceSize tri_idx_bytes =
      std::max<VkDeviceSize>(sizeof(uint32_t), bvh_.tri_indices().size() * sizeof(uint32_t));
  const VkDeviceSize vert_bytes =
      std::max<VkDeviceSize>(sizeof(shared::Vertex),
                             bvh_scene_.vertices.size() * sizeof(shared::Vertex));

  bvh_vertex_buffer_ = create_device_local_buffer(*ctx_, vert_bytes, ssbo_usage);
  bvh_node_buffer_ = create_device_local_buffer(*ctx_, max_nodes_bytes, ssbo_usage);
  bvh_tri_index_buffer_ = create_device_local_buffer(*ctx_, tri_idx_bytes, ssbo_usage);

  bvh_vert_staging_ = create_staging_buffer(*ctx_, vert_bytes);
  bvh_node_staging_ = create_staging_buffer(*ctx_, max_nodes_bytes);
  bvh_tri_staging_ = create_staging_buffer(*ctx_, tri_idx_bytes);

  if (!bvh_vertex_buffer_.valid() || !bvh_node_buffer_.valid() ||
      !bvh_tri_index_buffer_.valid() || !bvh_vert_staging_.valid() ||
      !bvh_node_staging_.valid() || !bvh_tri_staging_.valid()) {
    return false;
  }

  bool ok = true;
  ok &= upload_buffer_staged(*ctx_, bvh_vertex_buffer_, bvh_scene_.vertices.data(), vert_bytes);
  if (!bvh_.nodes().empty()) {
    ok &= upload_buffer_staged(*ctx_, bvh_node_buffer_, bvh_.nodes().data(),
                               bvh_.nodes().size() * sizeof(cpu::Bvh2Node));
  }
  if (!bvh_.tri_indices().empty()) {
    ok &= upload_buffer_staged(*ctx_, bvh_tri_index_buffer_, bvh_.tri_indices().data(),
                               bvh_.tri_indices().size() * sizeof(uint32_t));
  }
  return ok;
}

bool AccelStruct::update_dynamic_instances(VkCommandBuffer cmd, const scene::SceneData& scene) {
  if (!initialized_ || dynamic_instance_id_ == 0xFFFFFFFFu) return true;

  refresh_dynamic_cpu_state(scene);
  if (!use_hw_rt_) {
    bvh_.build(bvh_scene_);
  }

  if (!ctx_ || !ctx_->is_valid() || cmd == VK_NULL_HANDLE) {
    return true;
  }

  if (instance_staging_.mapped) {
    const VkDeviceSize offset =
        static_cast<VkDeviceSize>(dynamic_instance_id_) * sizeof(GpuInstance);
    std::memcpy(static_cast<uint8_t*>(instance_staging_.mapped) + offset,
                &gpu_instances_[dynamic_instance_id_], sizeof(GpuInstance));
    VkBufferCopy region{offset, offset, sizeof(GpuInstance)};
    vkCmdCopyBuffer(cmd, instance_staging_.handle, instance_buffer_.handle, 1, &region);
    cmd_buffer_barrier(cmd, instance_buffer_.handle, offset, sizeof(GpuInstance),
                       VK_PIPELINE_STAGE_TRANSFER_BIT,
                       VK_PIPELINE_STAGE_VERTEX_SHADER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                       VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT);
  }

  if (use_hw_rt_) {
    if (tlas_instance_buffer_.mapped && tlas_ != VK_NULL_HANDLE) {
      scene::Mat4 m{};
      std::memcpy(&m.m[0][0], gpu_instances_[dynamic_instance_id_].model, 16 * sizeof(float));
      auto* dst_instances =
          static_cast<VkAccelerationStructureInstanceKHR*>(tlas_instance_buffer_.mapped);
      dst_instances[dynamic_instance_id_].transform = mat4_to_vk_transform(m);

      cmd_memory_barrier(cmd, VK_PIPELINE_STAGE_HOST_BIT,
                         VK_PIPELINE_STAGE_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,
                         VK_ACCESS_HOST_WRITE_BIT, VK_ACCESS_ACCELERATION_STRUCTURE_READ_BIT_KHR);

      const VkDeviceSize scratch_align = std::max<VkDeviceSize>(
          256u, ctx_->caps().as_props.minAccelerationStructureScratchOffsetAlignment);

      VkAccelerationStructureGeometryInstancesDataKHR inst_data{};
      inst_data.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_INSTANCES_DATA_KHR;
      inst_data.arrayOfPointers = VK_FALSE;
      inst_data.data.deviceAddress = tlas_instance_buffer_.device_address;

      VkAccelerationStructureGeometryKHR tlas_geom{};
      tlas_geom.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR;
      tlas_geom.geometryType = VK_GEOMETRY_TYPE_INSTANCES_KHR;
      tlas_geom.flags = VK_GEOMETRY_OPAQUE_BIT_KHR;
      tlas_geom.geometry.instances = inst_data;

      VkAccelerationStructureBuildGeometryInfoKHR tlas_build{};
      tlas_build.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR;
      tlas_build.type = VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR;
      tlas_build.flags = VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR |
                         VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_UPDATE_BIT_KHR;
      tlas_build.mode = VK_BUILD_ACCELERATION_STRUCTURE_MODE_UPDATE_KHR;
      tlas_build.srcAccelerationStructure = tlas_;
      tlas_build.dstAccelerationStructure = tlas_;
      tlas_build.geometryCount = 1;
      tlas_build.pGeometries = &tlas_geom;
      tlas_build.scratchData.deviceAddress =
          align_up(tlas_scratch_buffer_.device_address, scratch_align);

      VkAccelerationStructureBuildRangeInfoKHR tlas_range{};
      tlas_range.primitiveCount = static_cast<uint32_t>(gpu_instances_.size());
      const VkAccelerationStructureBuildRangeInfoKHR* p_tlas_range = &tlas_range;

      vkCmdBuildAccelerationStructuresKHR(cmd, 1, &tlas_build, &p_tlas_range);

      cmd_memory_barrier(cmd, VK_PIPELINE_STAGE_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,
                         VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                         VK_ACCESS_ACCELERATION_STRUCTURE_WRITE_BIT_KHR,
                         VK_ACCESS_ACCELERATION_STRUCTURE_READ_BIT_KHR);
    }
  } else {
    // Compute-BVH 回退：同步动态顶点与重建后的 BVH2 缓冲
    const VkDeviceSize dyn_v_off =
        static_cast<VkDeviceSize>(dynamic_first_vert_) * sizeof(shared::Vertex);
    const VkDeviceSize dyn_v_bytes =
        static_cast<VkDeviceSize>(dynamic_vert_count_) * sizeof(shared::Vertex);
    if (bvh_vert_staging_.mapped && dyn_v_bytes > 0) {
      std::memcpy(static_cast<uint8_t*>(bvh_vert_staging_.mapped) + dyn_v_off,
                  &bvh_scene_.vertices[dynamic_first_vert_], static_cast<size_t>(dyn_v_bytes));
      VkBufferCopy vcopy{dyn_v_off, dyn_v_off, dyn_v_bytes};
      vkCmdCopyBuffer(cmd, bvh_vert_staging_.handle, bvh_vertex_buffer_.handle, 1, &vcopy);
    }

    const VkDeviceSize node_bytes = bvh_.nodes().size() * sizeof(cpu::Bvh2Node);
    if (bvh_node_staging_.mapped && node_bytes > 0 && node_bytes <= bvh_node_buffer_.size) {
      std::memcpy(bvh_node_staging_.mapped, bvh_.nodes().data(), static_cast<size_t>(node_bytes));
      VkBufferCopy ncopy{0, 0, node_bytes};
      vkCmdCopyBuffer(cmd, bvh_node_staging_.handle, bvh_node_buffer_.handle, 1, &ncopy);
    }

    const VkDeviceSize tidx_bytes = bvh_.tri_indices().size() * sizeof(uint32_t);
    if (bvh_tri_staging_.mapped && tidx_bytes > 0 && tidx_bytes <= bvh_tri_index_buffer_.size) {
      std::memcpy(bvh_tri_staging_.mapped, bvh_.tri_indices().data(),
                  static_cast<size_t>(tidx_bytes));
      VkBufferCopy tcopy{0, 0, tidx_bytes};
      vkCmdCopyBuffer(cmd, bvh_tri_staging_.handle, bvh_tri_index_buffer_.handle, 1, &tcopy);
    }

    cmd_memory_barrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                       VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT);
  }
  return true;
}

void AccelStruct::destroy_hw_rt() {
  if (ctx_ && ctx_->is_valid()) {
    if (tlas_ != VK_NULL_HANDLE) {
      vkDestroyAccelerationStructureKHR(ctx_->device(), tlas_, nullptr);
      tlas_ = VK_NULL_HANDLE;
    }
    for (auto& b : blas_list_) {
      if (b.handle != VK_NULL_HANDLE) {
        vkDestroyAccelerationStructureKHR(ctx_->device(), b.handle, nullptr);
      }
      destroy_buffer(*ctx_, b.buffer);
    }
    destroy_buffer(*ctx_, tlas_buffer_);
    destroy_buffer(*ctx_, tlas_instance_buffer_);
    destroy_buffer(*ctx_, tlas_scratch_buffer_);
  }
  blas_list_.clear();
  instance_to_blas_.clear();
  tlas_update_scratch_size_ = 0;
}

void AccelStruct::destroy_textures() {
  if (ctx_ && ctx_->is_valid()) {
    if (sampler_ != VK_NULL_HANDLE) {
      vkDestroySampler(ctx_->device(), sampler_, nullptr);
    }
    for (auto& img : fallback_textures_) {
      destroy_image(*ctx_, img);
    }
  }
  sampler_ = VK_NULL_HANDLE;
  fallback_textures_.clear();
  texture_infos_.clear();
}

void AccelStruct::destroy() {
  destroy_hw_rt();
  destroy_textures();
  if (ctx_ && ctx_->is_valid()) {
    destroy_buffer(*ctx_, vertex_buffer_);
    destroy_buffer(*ctx_, bvh_vertex_buffer_);
    destroy_buffer(*ctx_, index_buffer_);
    destroy_buffer(*ctx_, triangle_buffer_);
    destroy_buffer(*ctx_, material_buffer_);
    destroy_buffer(*ctx_, material_staging_);
    destroy_buffer(*ctx_, emissive_buffer_);
    destroy_buffer(*ctx_, probe_buffer_);
    destroy_buffer(*ctx_, light_buffer_);
    destroy_buffer(*ctx_, light_staging_);
    destroy_buffer(*ctx_, instance_buffer_);
    destroy_buffer(*ctx_, instance_staging_);
    destroy_buffer(*ctx_, bvh_node_buffer_);
    destroy_buffer(*ctx_, bvh_tri_index_buffer_);
    destroy_buffer(*ctx_, bvh_node_staging_);
    destroy_buffer(*ctx_, bvh_tri_staging_);
    destroy_buffer(*ctx_, bvh_vert_staging_);
  }
  gpu_vertices_.clear();
  gpu_indices_.clear();
  gpu_triangles_.clear();
  gpu_materials_.clear();
  gpu_instances_.clear();
  draw_ranges_.clear();
  palette_.clear();
  prev_palette_.clear();
  pd_prev_hidden_.clear();
  pd_static_baked_ = false;
  pd_prev_frame_f_ = -1.0f;
  bvh_scene_ = shared::SceneData{};
  bvh_ = cpu::Bvh2{};
  ctx_ = nullptr;
  initialized_ = false;
  use_hw_rt_ = false;
}

// ============================================================ Pipe Dream PdAsset support
void AccelStruct::convert_pd_asset(const scene::PdAsset& asset, float frame_f,
                                   bool use_hd_textures) {
  gpu_vertices_.clear();
  gpu_indices_.clear();
  gpu_triangles_.clear();
  gpu_materials_.clear();
  gpu_instances_.clear();
  draw_ranges_.clear();
  pd_prev_hidden_.clear();
  pd_static_baked_ = false;
  pd_prev_frame_f_ = -1.0f;
  bvh_scene_ = shared::SceneData{};
  dynamic_instance_id_ = 0xFFFFFFFFu;
  dynamic_first_vert_ = 0;
  dynamic_vert_count_ = 0;
  dynamic_first_tri_ = 0;
  dynamic_tri_count_ = 0;
  hd_normal_slot_.fill(-1);
  hd_rough_slot_.fill(-1);
  has_hd_normals_ = false;

  if (use_hd_textures && !asset.hd_textures().empty()) {
    uint32_t next_slot = 14u;
    for (const auto& hdt : asset.hd_textures()) {
      if (hdt.base_slot >= 11u || next_slot >= kShaderSlotCount) continue;
      if (hdt.kind == 1u && hd_normal_slot_[hdt.base_slot] < 0) {
        hd_normal_slot_[hdt.base_slot] = static_cast<int32_t>(next_slot++);
        has_hd_normals_ = true;
      } else if (hdt.kind == 2u && hd_rough_slot_[hdt.base_slot] < 0) {
        hd_rough_slot_[hdt.base_slot] = static_cast<int32_t>(next_slot++);
      }
    }
  }

  const uint32_t vcnt = asset.vertex_count();
  const auto* src_verts = asset.vertices();
  gpu_vertices_.resize(vcnt);
  for (uint32_t i = 0; i < vcnt; ++i) {
    const auto& sv = src_verts[i];
    shared::Vertex gv{};
    gv.pos[0] = sv.pos[0];
    gv.pos[1] = sv.pos[1];
    gv.pos[2] = sv.pos[2];
    gv.u = sv.u;
    gv.normal[0] = sv.normal[0];
    gv.normal[1] = sv.normal[1];
    gv.normal[2] = sv.normal[2];
    gv.v = sv.v;
    gv.tangent[0] = sv.tangent[0];
    gv.tangent[1] = sv.tangent[1];
    gv.tangent[2] = sv.tangent[2];
    gv.tangent[3] = sv.tangent[3];
    gpu_vertices_[i] = gv;
  }

  const uint32_t icnt = asset.index_count();
  const auto* src_idx = asset.indices();
  gpu_indices_.assign(src_idx, src_idx + icnt);

  const uint32_t scnt = asset.submesh_count();
  const auto* subs = asset.submeshes();
  gpu_triangles_.reserve(icnt / 3u);
  gpu_instances_.reserve(scnt);
  draw_ranges_.reserve(scnt);

  for (uint32_t si = 0; si < scnt; ++si) {
    const auto& sm = subs[si];
    const uint32_t first_tri = static_cast<uint32_t>(gpu_triangles_.size());
    const uint32_t tri_cnt = sm.index_count / 3u;
    for (uint32_t t = 0; t < tri_cnt; ++t) {
      const uint32_t i0 = gpu_indices_[sm.first_index + t * 3u + 0u];
      const uint32_t i1 = gpu_indices_[sm.first_index + t * 3u + 1u];
      const uint32_t i2 = gpu_indices_[sm.first_index + t * 3u + 2u];
      gpu_triangles_.push_back(shared::Triangle{i0, i1, i2, sm.material_id});
    }

    // Compute tight local AABB and tag vertex tangent[3] with material_id
    float lbmin[3]{1e30f, 1e30f, 1e30f};
    float lbmax[3]{-1e30f, -1e30f, -1e30f};
    for (uint32_t k = 0; k < sm.vertex_count; ++k) {
      shared::Vertex& gv = gpu_vertices_[sm.first_vertex + k];
      gv.tangent[3] = std::bit_cast<float>(sm.material_id);
      for (int c = 0; c < 3; ++c) {
        lbmin[c] = std::min(lbmin[c], gv.pos[c]);
        lbmax[c] = std::max(lbmax[c], gv.pos[c]);
      }
    }

    const bool is_dyn = (sm.node_index >= 0) || (sm.vis_track_id >= 0);
    if (is_dyn && dynamic_instance_id_ == 0xFFFFFFFFu) {
      dynamic_instance_id_ = si;
    }

    const auto& pd_mats_ref = asset.materials();
    bool is_halo_mat = false;
    bool mat_double_sided = (sm.flags & 2u) != 0u;
    if (sm.material_id < pd_mats_ref.size()) {
      const auto& pm_ref = pd_mats_ref[sm.material_id];
      mat_double_sided = pm_ref.double_sided;
      is_halo_mat = (pm_ref.alpha_mode == "BLEND" ||
                     pm_ref.name.find("_halo") != std::string::npos);
    }

    GpuInstance gi{};
    const scene::Mat4 id = identity_mat4();
    mat4_to_array(id, gi.model);
    mat4_to_array(id, gi.prev_model);
    mat4_to_array(id, gi.normal_mat);
    mat4_to_array(id, gi.prev_from_world);
    gi.first_triangle = first_tri;
    gi.first_vertex = sm.first_vertex;
    gi.mat_override = sm.material_id;
    gi.flags = (is_dyn ? scene::kInstanceFlagDynamic : scene::kInstanceFlagNone) |
               (is_halo_mat ? 0x80000000u : 0u);
    gpu_instances_.push_back(gi);

    DrawRange dr{};
    dr.instance_id = si;
    dr.first_vertex = sm.first_vertex;
    dr.vertex_count = sm.vertex_count;
    dr.first_index = sm.first_index;
    dr.index_count = sm.index_count;
    dr.first_triangle = first_tri;
    dr.mat_override = sm.material_id;
    dr.is_dynamic = is_dyn;
    dr.double_sided = mat_double_sided;
    dr.no_shadow = is_halo_mat;
    dr.is_static_node =
        (sm.node_index < 0) ||
        (static_cast<uint32_t>(sm.node_index) < asset.anim().node_count() &&
         asset.anim().nodes()[sm.node_index].dynamic_index < 0);
    if (sm.vertex_count > 0u) {
      dr.has_bounds = true;
      for (int c = 0; c < 3; ++c) {
        dr.bounds_min[c] = lbmin[c];
        dr.bounds_max[c] = lbmax[c];
        if (sm.node_index < 0) {
          dr.world_min[c] = lbmin[c];
          dr.world_max[c] = lbmax[c];
        }
      }
      dr.world_bounds_valid = (sm.node_index < 0);
    }
    draw_ranges_.push_back(dr);
  }

  // Materials
  const auto& pd_mats = asset.materials();
  gpu_materials_.resize(pd_mats.size());
  for (size_t i = 0; i < pd_mats.size(); ++i) {
    const auto& pm = pd_mats[i];
    shared::Material gm{};
    gm.base_color[0] = pm.base_color.x;
    gm.base_color[1] = pm.base_color.y;
    gm.base_color[2] = pm.base_color.z;
    gm.metallic = pm.metallic;
    const float em_s = asset.sample_material_emission(static_cast<uint32_t>(i), frame_f);
    gm.emissive[0] = pm.emission_color.x * em_s;
    gm.emissive[1] = pm.emission_color.y * em_s;
    gm.emissive[2] = pm.emission_color.z * em_s;
    gm.roughness = std::clamp(pm.roughness, 0.04f, 1.0f);
    gm.ior = pm.ior;
    // Clearcoat weights synced from final_lib.py material recipes (gated by clearcoat enable flag)
    gm.clearcoat_roughness = 0.08f;
    if (em_s > 1e-4f || pm.name.find("Chrome") != std::string::npos ||
        pm.name.find("Rubber") != std::string::npos || pm.name.find("glow") != std::string::npos ||
        pm.name.find("Glow") != std::string::npos || pm.name.find("Cymbal") != std::string::npos) {
      gm.clearcoat = 0.0f;
    } else if (pm.name.find("cedfence") != std::string::npos) {
      gm.clearcoat = 0.08f;
    } else if (pm.name.find("Marimba") != std::string::npos ||
               pm.name.find("Horn") != std::string::npos) {
      gm.clearcoat = 0.45f;
    } else if (pm.name.find("BaseSpec") != std::string::npos ||
               pm.name.find("steelplt") != std::string::npos) {
      gm.clearcoat = 0.15f;
    } else if (pm.name.find("Base") != std::string::npos || pm.metallic < 0.9f) {
      gm.clearcoat = 0.20f;
    }
    gm.flags = 0u;
    if (em_s > 1e-4f) gm.flags |= shared::kSharedMatFlagEmissive;
    if (pm.metallic > 0.5f) gm.flags |= shared::kSharedMatFlagMetal;
    if (pm.transmission > 0.5f) gm.flags |= shared::kSharedMatFlagThinGlass;
    if (!pm.double_sided) gm.flags |= shared::kSharedMatFlagBackfaceCull;
    if (pm.alpha_mode == "BLEND") gm.flags |= shared::kSharedMatFlagNoShadow;
    gm.albedo_tex = (pm.albedo_tex >= 0 && pm.albedo_tex < static_cast<int32_t>(kShaderSlotCount))
                        ? pm.albedo_tex
                        : -1;
    gm.normal_tex = (pm.normal_tex >= 0 && pm.normal_tex < static_cast<int32_t>(kShaderSlotCount))
                        ? pm.normal_tex
                        : -1;
    gm.roughness_tex =
        (pm.roughness_tex >= 0 && pm.roughness_tex < static_cast<int32_t>(kShaderSlotCount))
            ? pm.roughness_tex
            : -1;
    if (use_hd_textures && pm.albedo_tex >= 0 && pm.albedo_tex < 11) {
      if (hd_normal_slot_[static_cast<size_t>(pm.albedo_tex)] >= 0) {
        gm.normal_tex = hd_normal_slot_[static_cast<size_t>(pm.albedo_tex)];
      }
      if (hd_rough_slot_[static_cast<size_t>(pm.albedo_tex)] >= 0) {
        gm.roughness_tex = hd_rough_slot_[static_cast<size_t>(pm.albedo_tex)];
      }
    }
    gm.emissive_tex =
        (pm.emissive_tex >= 0 && pm.emissive_tex < static_cast<int32_t>(kShaderSlotCount))
            ? pm.emissive_tex
            : -1;
    if (pm.env_reflect) {
      const bool has_env = (gm.emissive_tex >= 11 &&
                            static_cast<size_t>(gm.emissive_tex - 11) < asset.env_maps().size());
      if (has_env) {
        gm.flags |= shared::kSharedMatFlagEnvReflect;
      } else {
        gm.emissive_tex = -1;
        if (pm.emission_keyframes.empty()) {
          gm.emissive[0] = gm.emissive[1] = gm.emissive[2] = 0.0f;
          gm.flags &= ~shared::kSharedMatFlagEmissive;
        }
      }
    }
    gpu_materials_[i] = gm;
  }

  bvh_scene_.materials = gpu_materials_;
  bvh_scene_.textures = asset.textures();
  bvh_scene_.world = asset.world();
  bvh_scene_.vertices = gpu_vertices_;
  bvh_scene_.triangles = gpu_triangles_;
  refresh_pd_cpu_state(asset, frame_f);
  // Skip emissive triangle NEE1 for Pipe Dream (uVertices are local-space in HW-RT,
  // and 76k low-emission reflection-faked metal tris would flood NEE variance).
  // Surface/bounce hits still evaluate mat.emissive directly with misW=1.0.
  bvh_scene_.emissive_triangles.clear();
  bvh_scene_.total_emissive_power = 0.0f;
}

void AccelStruct::refresh_pd_cpu_state(const scene::PdAsset& asset, float frame_f) {
  asset.anim().build_deform_palette(frame_f, palette_);
  const float prev_frame =
      (pd_prev_frame_f_ >= 0.0f && std::abs(frame_f - pd_prev_frame_f_) < 12.0f)
          ? pd_prev_frame_f_
          : frame_f;
  pd_prev_frame_f_ = frame_f;
  asset.anim().build_deform_palette(prev_frame, prev_palette_);

  const uint32_t fi = static_cast<uint32_t>(
      std::clamp(static_cast<int>(std::round(frame_f)), 0,
                 static_cast<int>(asset.frame_count()) - 1));
  const uint32_t scnt = asset.submesh_count();
  const auto* subs = asset.submeshes();
  if (pd_prev_hidden_.size() != scnt) {
    pd_prev_hidden_.assign(scnt, 0u);
    pd_static_baked_ = false;
  }

  for (uint32_t si = 0; si < scnt; ++si) {
    const auto& sm = subs[si];
    DrawRange& dr = draw_ranges_[si];
    const bool vis = !dr.no_shadow && asset.anim().is_visible(sm.vis_track_id, fi);
    GpuInstance& gi = gpu_instances_[si];
    gi.flags = ((sm.node_index >= 0 || sm.vis_track_id >= 0) ? scene::kInstanceFlagDynamic : 0u) |
               (vis ? 0u : 0x80000000u);  // bit31 = hidden

    if (!vis) {
      if (!use_hw_rt_ && (pd_prev_hidden_[si] == 0u || !pd_static_baked_)) {
        for (uint32_t k = 0; k < sm.vertex_count; ++k) {
          shared::Vertex& dst = bvh_scene_.vertices[sm.first_vertex + k];
          dst = gpu_vertices_[sm.first_vertex + k];
          dst.pos[0] = dst.pos[1] = dst.pos[2] = 0.0f;
        }
      }
      pd_prev_hidden_[si] = 1u;
      continue;
    }

    const bool was_hidden = (pd_prev_hidden_[si] != 0u);
    pd_prev_hidden_[si] = 0u;
    if (pd_static_baked_ && dr.is_static_node && !was_hidden) {
      continue;
    }

    if (sm.node_index >= 0 && static_cast<uint32_t>(sm.node_index) < palette_.size()) {
      const scene::Mat4& model = palette_[static_cast<uint32_t>(sm.node_index)];
      const scene::Mat4& prev_model = prev_palette_[static_cast<uint32_t>(sm.node_index)];
      const scene::Mat3 nmat = scene::normal_matrix(model);
      const scene::Mat4 prev_from_world = scene::mul(prev_model, scene::inverse(model));
      mat4_to_array(model, gi.model);
      mat4_to_array(prev_model, gi.prev_model);
      mat3_to_mat4_array(nmat, gi.normal_mat);
      mat4_to_array(prev_from_world, gi.prev_from_world);

      if (dr.is_static_node && dr.has_bounds && !dr.world_bounds_valid) {
        for (int r = 0; r < 3; ++r) {
          float mn = model.m[3][r];
          float mx = model.m[3][r];
          for (int c = 0; c < 3; ++c) {
            const float e = model.m[c][r] * dr.bounds_min[c];
            const float f = model.m[c][r] * dr.bounds_max[c];
            mn += std::min(e, f);
            mx += std::max(e, f);
          }
          dr.world_min[r] = mn;
          dr.world_max[r] = mx;
        }
        dr.world_bounds_valid = true;
      }

      if (!use_hw_rt_) {
        for (uint32_t k = 0; k < sm.vertex_count; ++k) {
          const shared::Vertex& tpl = gpu_vertices_[sm.first_vertex + k];
          shared::Vertex& dst = bvh_scene_.vertices[sm.first_vertex + k];
          dst = tpl;
          const scene::Vec3 wp =
              scene::transform_point(model, scene::Vec3{tpl.pos[0], tpl.pos[1], tpl.pos[2]});
          const scene::Vec3 wn = scene::normalize(
              scene::mul(nmat, scene::Vec3{tpl.normal[0], tpl.normal[1], tpl.normal[2]}));
          dst.pos[0] = wp.x;
          dst.pos[1] = wp.y;
          dst.pos[2] = wp.z;
          dst.normal[0] = wn.x;
          dst.normal[1] = wn.y;
          dst.normal[2] = wn.z;
        }
      }
    } else if (!use_hw_rt_ && sm.vis_track_id >= 0 && (was_hidden || !pd_static_baked_)) {
      for (uint32_t k = 0; k < sm.vertex_count; ++k) {
        bvh_scene_.vertices[sm.first_vertex + k] = gpu_vertices_[sm.first_vertex + k];
      }
    }
  }
  pd_static_baked_ = true;
}

bool AccelStruct::upload_pd_textures(const scene::PdAsset& asset, float mip_bias,
                                     float max_anisotropy, bool use_hd_textures) {
  sampler_ = create_sampler(*ctx_, VK_FILTER_LINEAR, VK_SAMPLER_ADDRESS_MODE_REPEAT,
                            max_anisotropy, mip_bias, VK_LOD_CLAMP_NONE);
  if (sampler_ == VK_NULL_HANDLE) return false;

  fallback_textures_.resize(kShaderSlotCount);
  texture_infos_.resize(kShaderSlotCount);
  const uint8_t white_pixel[4] = {255u, 255u, 255u, 255u};
  const auto& pd_tex = asset.textures();
  const auto& hd_tex = asset.hd_textures();

  auto find_hd = [&](uint32_t slot, uint32_t kind) -> const scene::PdAsset::PdHdTexture* {
    if (!use_hd_textures) return nullptr;
    for (const auto& h : hd_tex) {
      if (h.base_slot == slot && h.kind == kind) return &h;
    }
    return nullptr;
  };

  // Map extra slots 14..31 identically to convert_pd_asset()
  std::array<const scene::PdAsset::PdHdTexture*, kShaderSlotCount> extra_slots{};
  for (uint32_t b = 0; b < 11u; ++b) {
    if (hd_normal_slot_[b] >= 14 && hd_normal_slot_[b] < static_cast<int32_t>(kShaderSlotCount)) {
      extra_slots[static_cast<size_t>(hd_normal_slot_[b])] = find_hd(b, 1u);
    }
    if (hd_rough_slot_[b] >= 14 && hd_rough_slot_[b] < static_cast<int32_t>(kShaderSlotCount)) {
      extra_slots[static_cast<size_t>(hd_rough_slot_[b])] = find_hd(b, 2u);
    }
  }

  for (uint32_t i = 0; i < kShaderSlotCount; ++i) {
    if (i < 11u) {
      if (const auto* hd_alb = find_hd(i, 0u)) {
        ImageCreateDesc desc{};
        desc.width = hd_alb->width;
        desc.height = hd_alb->height;
        desc.mip_levels = calc_mip_levels(hd_alb->width, hd_alb->height);
        desc.format = hd_alb->is_srgb ? VK_FORMAT_R8G8B8A8_SRGB : VK_FORMAT_R8G8B8A8_UNORM;
        desc.usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT |
                     (desc.mip_levels > 1u ? VK_IMAGE_USAGE_TRANSFER_SRC_BIT : 0u);
        fallback_textures_[i] = create_image_2d(*ctx_, desc);
        if (!fallback_textures_[i].valid()) return false;
        if (!upload_image_2d_staged(*ctx_, fallback_textures_[i], hd_alb->rgba.data(),
                                    hd_alb->rgba.size(), desc.mip_levels > 1u,
                                    VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL)) {
          return false;
        }
      } else if (i < pd_tex.size() && !pd_tex[i].mips.empty()) {
        const auto& chain = pd_tex[i];
        ImageCreateDesc desc{};
        desc.width = chain.mips[0].width;
        desc.height = chain.mips[0].height;
        desc.mip_levels = static_cast<uint32_t>(chain.mips.size());
        desc.format = chain.is_srgb ? VK_FORMAT_R8G8B8A8_SRGB : VK_FORMAT_R8G8B8A8_UNORM;
        desc.usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
        fallback_textures_[i] = create_image_2d(*ctx_, desc);
        if (!fallback_textures_[i].valid()) return false;

        std::vector<const void*> ptrs(chain.mips.size());
        std::vector<VkDeviceSize> sizes(chain.mips.size());
        for (size_t m = 0; m < chain.mips.size(); ++m) {
          ptrs[m] = chain.mips[m].rgba8.data();
          sizes[m] = chain.mips[m].rgba8.size();
        }
        if (!upload_image_mip_staged(*ctx_, fallback_textures_[i], ptrs, sizes,
                                     VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL)) {
          return false;
        }
      } else {
        ImageCreateDesc desc{};
        desc.width = 1;
        desc.height = 1;
        desc.mip_levels = 1;
        desc.format = VK_FORMAT_R8G8B8A8_UNORM;
        desc.usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
        fallback_textures_[i] = create_image_2d(*ctx_, desc);
        if (!fallback_textures_[i].valid()) return false;
        if (!upload_image_2d_staged(*ctx_, fallback_textures_[i], white_pixel, sizeof(white_pixel),
                                    false, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL)) {
          return false;
        }
      }
    } else if (i >= 11u && i <= 13u && !asset.env_maps().empty() &&
               (i - 11u) < asset.env_maps().size()) {
      const auto& emap = asset.env_maps()[i - 11u];
      ImageCreateDesc desc{};
      desc.width = emap.width;
      desc.height = emap.height;
      desc.mip_levels = calc_mip_levels(emap.width, emap.height);
      desc.format = VK_FORMAT_R8G8B8A8_SRGB;
      desc.usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT |
                   (desc.mip_levels > 1u ? VK_IMAGE_USAGE_TRANSFER_SRC_BIT : 0u);
      fallback_textures_[i] = create_image_2d(*ctx_, desc);
      if (!fallback_textures_[i].valid()) return false;
      if (!upload_image_2d_staged(*ctx_, fallback_textures_[i], emap.rgba.data(),
                                  emap.rgba.size(), desc.mip_levels > 1u,
                                  VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL)) {
        return false;
      }
    } else if (extra_slots[i] != nullptr) {
      const auto* hdt = extra_slots[i];
      ImageCreateDesc desc{};
      desc.width = hdt->width;
      desc.height = hdt->height;
      desc.mip_levels = calc_mip_levels(hdt->width, hdt->height);
      desc.format = hdt->is_srgb ? VK_FORMAT_R8G8B8A8_SRGB : VK_FORMAT_R8G8B8A8_UNORM;
      desc.usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT |
                   (desc.mip_levels > 1u ? VK_IMAGE_USAGE_TRANSFER_SRC_BIT : 0u);
      fallback_textures_[i] = create_image_2d(*ctx_, desc);
      if (!fallback_textures_[i].valid()) return false;
      if (!upload_image_2d_staged(*ctx_, fallback_textures_[i], hdt->rgba.data(),
                                  hdt->rgba.size(), desc.mip_levels > 1u,
                                  VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL)) {
        return false;
      }
    } else {
      ImageCreateDesc desc{};
      desc.width = 1;
      desc.height = 1;
      desc.mip_levels = 1;
      desc.format = VK_FORMAT_R8G8B8A8_UNORM;
      desc.usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
      fallback_textures_[i] = create_image_2d(*ctx_, desc);
      if (!fallback_textures_[i].valid()) return false;
      if (!upload_image_2d_staged(*ctx_, fallback_textures_[i], white_pixel, sizeof(white_pixel),
                                  false, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL)) {
        return false;
      }
    }
    texture_infos_[i].sampler = sampler_;
    texture_infos_[i].imageView = fallback_textures_[i].view;
    texture_infos_[i].imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
  }
  return true;
}

bool AccelStruct::init_from_pd_asset(const Context& ctx, const scene::PdAsset& asset, float frame_f,
                                     const shared::CameraParams& cam_for_camfill,
                                     float mip_bias, float max_anisotropy,
                                     bool use_hd_textures) {
  destroy();
  ctx_ = &ctx;
  is_pipedream_ = true;
  asset.compute_room_bounds(room_min_, room_max_);
  use_hw_rt_ = ctx.is_valid() && ctx.caps().has_hw_rt;

  convert_pd_asset(asset, frame_f, use_hd_textures);
  bvh_.build(bvh_scene_);

  if (!ctx.is_valid()) {
    initialized_ = true;
    std::printf(
        "[accel] null-device CPU BVH ready (pipedream): verts=%u tris=%u instances=%zu "
        "textures=%zu emissive=%u bvh_nodes=%u\n",
        vertex_count(), triangle_count(), gpu_instances_.size(), asset.textures().size(),
        emissive_count(), bvh_node_count());
    return true;
  }

  const VkBufferUsageFlags ssbo_usage =
      VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
  const VkBufferUsageFlags rt_input_usage =
      use_hw_rt_ ? VkBufferUsageFlags(VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR)
                 : VkBufferUsageFlags(0u);

  vertex_buffer_ = create_device_local_buffer(
      ctx, gpu_vertices_.size() * sizeof(shared::Vertex),
      VK_BUFFER_USAGE_VERTEX_BUFFER_BIT | ssbo_usage | rt_input_usage);
  index_buffer_ = create_device_local_buffer(
      ctx, gpu_indices_.size() * sizeof(uint32_t),
      VK_BUFFER_USAGE_INDEX_BUFFER_BIT | ssbo_usage | rt_input_usage);
  triangle_buffer_ = create_device_local_buffer(
      ctx, gpu_triangles_.size() * sizeof(shared::Triangle), ssbo_usage);
  material_buffer_ = create_device_local_buffer(
      ctx, gpu_materials_.size() * sizeof(shared::Material), ssbo_usage);
  material_staging_ = create_staging_buffer(ctx, gpu_materials_.size() * sizeof(shared::Material));
  const VkDeviceSize emissive_bytes =
      std::max<VkDeviceSize>(sizeof(shared::EmissiveTriangle),
                             bvh_scene_.emissive_triangles.size() * sizeof(shared::EmissiveTriangle));
  emissive_buffer_ = create_device_local_buffer(ctx, emissive_bytes, ssbo_usage);
  instance_buffer_ = create_device_local_buffer(
      ctx, gpu_instances_.size() * sizeof(GpuInstance), ssbo_usage);
  instance_staging_ = create_staging_buffer(ctx, gpu_instances_.size() * sizeof(GpuInstance));

  if (!vertex_buffer_.valid() || !index_buffer_.valid() || !triangle_buffer_.valid() ||
      !material_buffer_.valid() || !material_staging_.valid() || !emissive_buffer_.valid() ||
      !instance_buffer_.valid() || !instance_staging_.valid()) {
    destroy();
    return false;
  }

  bool ok = true;
  ok &= upload_buffer_staged(ctx, vertex_buffer_, gpu_vertices_.data(),
                             gpu_vertices_.size() * sizeof(shared::Vertex));
  ok &= upload_buffer_staged(ctx, index_buffer_, gpu_indices_.data(),
                             gpu_indices_.size() * sizeof(uint32_t));
  ok &= upload_buffer_staged(ctx, triangle_buffer_, gpu_triangles_.data(),
                             gpu_triangles_.size() * sizeof(shared::Triangle));
  ok &= upload_buffer_staged(ctx, material_buffer_, gpu_materials_.data(),
                             gpu_materials_.size() * sizeof(shared::Material));
  if (!bvh_scene_.emissive_triangles.empty()) {
    ok &= upload_buffer_staged(
        ctx, emissive_buffer_, bvh_scene_.emissive_triangles.data(),
        bvh_scene_.emissive_triangles.size() * sizeof(shared::EmissiveTriangle));
  }
  {
    // 探针体：48B 自描述头（grid_and_valid/bbox_min/bbox_max）+ float rgb[]（probe.glsl）。
    const auto& probes = asset.probes();
    const bool probes_ok = probes.valid();
    const VkDeviceSize probe_bytes = 48u + (probes_ok ? probes.rgb.size() * sizeof(float) : 0u);
    probe_buffer_ = create_device_local_buffer(ctx, probe_bytes, ssbo_usage);
    if (probe_buffer_.valid()) {
      std::vector<uint32_t> probe_data(12 + (probes_ok ? probes.rgb.size() : 0u));
      if (probes_ok) {
        probe_data[0] = probes.grid[0];
        probe_data[1] = probes.grid[1];
        probe_data[2] = probes.grid[2];
        probe_data[3] = 1u;
        std::memcpy(&probe_data[4], probes.bbox_min, sizeof(float) * 3);
        std::memcpy(&probe_data[8], probes.bbox_max, sizeof(float) * 3);
        std::memcpy(&probe_data[12], probes.rgb.data(), probes.rgb.size() * sizeof(float));
      }
      ok &= upload_buffer_staged(ctx, probe_buffer_, probe_data.data(), probe_bytes);
    } else {
      ok = false;
    }
  }
  {
    // Analytic light SSBO (fixed max capacity 4368B for per-frame dynamic light updates)
    std::vector<uint8_t> blob;
    pack_pd_lights(asset, frame_f, cam_for_camfill, room_min_, room_max_, blob);
    light_buffer_ = create_device_local_buffer(ctx, kMaxLightBufferBytes, ssbo_usage);
    light_staging_ = create_staging_buffer(ctx, kMaxLightBufferBytes);
    if (light_buffer_.valid() && light_staging_.valid()) {
      ok &= upload_buffer_staged(ctx, light_buffer_, blob.data(), kMaxLightBufferBytes);
    } else {
      ok = false;
    }
  }
  ok &= upload_buffer_staged(ctx, instance_buffer_, gpu_instances_.data(),
                             gpu_instances_.size() * sizeof(GpuInstance));

  if (!ok || !upload_pd_textures(asset, mip_bias, max_anisotropy, use_hd_textures)) {
    destroy();
    return false;
  }

  if (use_hw_rt_) {
    if (!build_hw_rt()) {
      destroy();
      return false;
    }
  } else {
    if (!build_compute_bvh_buffers()) {
      destroy();
      return false;
    }
  }

  initialized_ = true;
  std::printf("[accel] initialized pipedream (%s): verts=%u tris=%u instances=%zu textures=%zu "
              "emissive=%u bvh_nodes=%u\n",
              use_hw_rt_ ? "HW-BLAS/TLAS" : "Compute-BVH2",
              vertex_count(), triangle_count(), gpu_instances_.size(), asset.textures().size(),
              emissive_count(), bvh_node_count());
  return true;
}

bool AccelStruct::update_from_pd_asset(VkCommandBuffer cmd, const scene::PdAsset& asset, float frame_f,
                                        const shared::CameraParams& cam_for_camfill) {
  if (!initialized_) return true;
  refresh_pd_cpu_state(asset, frame_f);

  // Refresh animated material emissions (e.g. Marimba key glow)
  const auto& pd_mats = asset.materials();
  const size_t mcnt = std::min(pd_mats.size(), gpu_materials_.size());
  for (size_t i = 0; i < mcnt; ++i) {
    const float em_s = asset.sample_material_emission(static_cast<uint32_t>(i), frame_f);
    gpu_materials_[i].emissive[0] = pd_mats[i].emission_color.x * em_s;
    gpu_materials_[i].emissive[1] = pd_mats[i].emission_color.y * em_s;
    gpu_materials_[i].emissive[2] = pd_mats[i].emission_color.z * em_s;
    if (em_s > 1e-4f) gpu_materials_[i].flags |= shared::kSharedMatFlagEmissive;
    else gpu_materials_[i].flags &= ~shared::kSharedMatFlagEmissive;
  }

  if (!use_hw_rt_) {
    bvh_scene_.materials = gpu_materials_;
    bvh_.build(bvh_scene_);
  }
  if (!ctx_ || !ctx_->is_valid() || cmd == VK_NULL_HANDLE) {
    return true;
  }

  if (instance_staging_.mapped) {
    const VkDeviceSize bytes = gpu_instances_.size() * sizeof(GpuInstance);
    std::memcpy(instance_staging_.mapped, gpu_instances_.data(), static_cast<size_t>(bytes));
    VkBufferCopy region{0, 0, bytes};
    vkCmdCopyBuffer(cmd, instance_staging_.handle, instance_buffer_.handle, 1, &region);
    cmd_buffer_barrier(cmd, instance_buffer_.handle, 0, bytes,
                       VK_PIPELINE_STAGE_TRANSFER_BIT,
                       VK_PIPELINE_STAGE_VERTEX_SHADER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                       VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT);
  }

  if (material_staging_.mapped && !gpu_materials_.empty()) {
    const VkDeviceSize mbytes = gpu_materials_.size() * sizeof(shared::Material);
    std::memcpy(material_staging_.mapped, gpu_materials_.data(), static_cast<size_t>(mbytes));
    VkBufferCopy mregion{0, 0, mbytes};
    vkCmdCopyBuffer(cmd, material_staging_.handle, material_buffer_.handle, 1, &mregion);
    cmd_buffer_barrier(cmd, material_buffer_.handle, 0, mbytes,
                       VK_PIPELINE_STAGE_TRANSFER_BIT,
                       VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                       VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT);
  }

  if (light_staging_.mapped) {
    std::vector<uint8_t> blob;
    pack_pd_lights(asset, frame_f, cam_for_camfill, room_min_, room_max_, blob);
    std::memcpy(light_staging_.mapped, blob.data(), static_cast<size_t>(kMaxLightBufferBytes));
    VkBufferCopy lregion{0, 0, kMaxLightBufferBytes};
    vkCmdCopyBuffer(cmd, light_staging_.handle, light_buffer_.handle, 1, &lregion);
    cmd_buffer_barrier(cmd, light_buffer_.handle, 0, kMaxLightBufferBytes,
                       VK_PIPELINE_STAGE_TRANSFER_BIT,
                       VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                       VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT);
  }

  if (use_hw_rt_ && tlas_instance_buffer_.mapped && tlas_ != VK_NULL_HANDLE) {
    auto* dst = static_cast<VkAccelerationStructureInstanceKHR*>(tlas_instance_buffer_.mapped);
    for (size_t i = 0; i < gpu_instances_.size(); ++i) {
      scene::Mat4 m{};
      std::memcpy(&m.m[0][0], gpu_instances_[i].model, 16 * sizeof(float));
      dst[i].transform = mat4_to_vk_transform(m);
      const bool hidden = ((gpu_instances_[i].flags & 0x80000000u) != 0u) || draw_ranges_[i].no_shadow;
      dst[i].mask = hidden ? 0x00u : 0xFFu;
    }
    cmd_memory_barrier(cmd, VK_PIPELINE_STAGE_HOST_BIT,
                       VK_PIPELINE_STAGE_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,
                       VK_ACCESS_HOST_WRITE_BIT, VK_ACCESS_ACCELERATION_STRUCTURE_READ_BIT_KHR);
    const VkDeviceSize scratch_align = std::max<VkDeviceSize>(
        256u, ctx_->caps().as_props.minAccelerationStructureScratchOffsetAlignment);
    VkAccelerationStructureGeometryInstancesDataKHR inst_data{};
    inst_data.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_INSTANCES_DATA_KHR;
    inst_data.arrayOfPointers = VK_FALSE;
    inst_data.data.deviceAddress = tlas_instance_buffer_.device_address;
    VkAccelerationStructureGeometryKHR tlas_geom{};
    tlas_geom.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR;
    tlas_geom.geometryType = VK_GEOMETRY_TYPE_INSTANCES_KHR;
    tlas_geom.flags = VK_GEOMETRY_OPAQUE_BIT_KHR;
    tlas_geom.geometry.instances = inst_data;
    VkAccelerationStructureBuildGeometryInfoKHR tlas_build{};
    tlas_build.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR;
    tlas_build.type = VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR;
    tlas_build.flags = VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR |
                       VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_UPDATE_BIT_KHR;
    tlas_build.mode = VK_BUILD_ACCELERATION_STRUCTURE_MODE_UPDATE_KHR;
    tlas_build.srcAccelerationStructure = tlas_;
    tlas_build.dstAccelerationStructure = tlas_;
    tlas_build.geometryCount = 1;
    tlas_build.pGeometries = &tlas_geom;
    tlas_build.scratchData.deviceAddress =
        align_up(tlas_scratch_buffer_.device_address, scratch_align);
    VkAccelerationStructureBuildRangeInfoKHR tlas_range{};
    tlas_range.primitiveCount = static_cast<uint32_t>(gpu_instances_.size());
    const VkAccelerationStructureBuildRangeInfoKHR* p_tlas_range = &tlas_range;
    vkCmdBuildAccelerationStructuresKHR(cmd, 1, &tlas_build, &p_tlas_range);
    cmd_memory_barrier(cmd, VK_PIPELINE_STAGE_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,
                       VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                       VK_ACCESS_ACCELERATION_STRUCTURE_WRITE_BIT_KHR,
                       VK_ACCESS_ACCELERATION_STRUCTURE_READ_BIT_KHR);
  }
  return true;
}

}  // namespace vkpt::render
