#pragma once

#include "cpu/bvh.hpp"
#include "scene/math.hpp"
#include "scene/pd_asset.hpp"
#include "scene/scene.hpp"
#include "shared/material.hpp"
#include "vk/buffer_image.hpp"
#include "vk/context.hpp"

#include <array>
#include <cstdint>
#include <string>
#include <vector>

namespace vkpt::render {

// ============================================================ 共享 GPU 契约结构
// 与 shaders/include/material.glsl :: GpuInstance (272 bytes) 逐字节一致。
struct alignas(16) GpuInstance {
  float model[16]{};
  float prev_model[16]{};
  float normal_mat[16]{};
  float prev_from_world[16]{};
  uint32_t first_triangle = 0;
  uint32_t first_vertex = 0;
  uint32_t mat_override = 0xFFFFFFFFu;
  uint32_t flags = 0;
};
static_assert(sizeof(GpuInstance) == 272, "GpuInstance must be 272 bytes");

// 与 shaders/include/frame_ubo.glsl :: FrameUniforms (592 bytes) 逐字节一致。
struct alignas(16) FrameUniforms {
  float view[16]{};
  float proj[16]{};
  float view_proj[16]{};
  float view_proj_inv[16]{};
  float prev_view_proj[16]{};
  float camera_pos_near[4]{};     // xyz = pos, w = near
  float camera_fwd_far[4]{};      // xyz = fwd, w = far
  float camera_right_tanx[4]{};   // xyz = right, w = half_w
  float camera_up_tany[4]{};      // xyz = up, w = half_h
  float jitter_lens[4]{};         // xy = jitter_px, z = lens_radius_m, w = focus_dist_m
  float jitter_ndc_scale[4]{};    // xy = jitter_ndc, z = render_scale, w = mip_bias
  float sun_dir_cos[4]{};         // xyz = sun_dir, w = sun_cos_angle
  float sun_rad_sky_int[4]{};     // xyz = sun_radiance, w = sky_intensity
  float zenith_color_pow[4]{};    // xyz = zenith_color, w = total_emissive_power
  float horizon_color_pad[4]{};   // xyz = horizon_color, w = probe_weight
  float ground_color_pad[4]{};    // xyz = ground/bg_color, w = volume_density
  uint32_t render_params[4]{};    // x = w, y = h, z = frame_index, w = spp
  uint32_t trace_params[4]{};     // x = max_bounces, y = pipeline_mode (0=deferred,1=forward), z = flags (bit0=dof, bit1=taa_jitter, bit2=use_preetham_sky), w = emissive_count
  uint32_t bvh_params[4]{};       // x = bvh_node_count, y = dynamic_first_tri, z = dynamic_tri_count, w = dynamic_instance_id
  uint32_t quality_params[4]{};   // x = nee_samples, y = vol_steps, z = extra_flags (bit0=clearcoat, bit1=detail_bump, bit2=hd_normals), w = 0
  float effect_params[4]{};       // x = dof_fstop_override, y = dof_focus_override, z = detail_strength, w = clearcoat_scale
  float volume_color_aniso[4]{0.72f, 0.82f, 1.0f, 0.2f};  // xyz = volume_color, w = volume_anisotropy
};
static_assert(sizeof(FrameUniforms) == 592, "FrameUniforms must be 592 bytes");

struct DrawRange {
  uint32_t instance_id = 0;
  uint32_t first_vertex = 0;
  uint32_t vertex_count = 0;
  uint32_t first_index = 0;
  uint32_t index_count = 0;
  uint32_t first_triangle = 0;
  uint32_t mat_override = 0xFFFFFFFFu;
  bool is_dynamic = false;
  bool double_sided = true;
  bool no_shadow = false;
  bool has_bounds = false;
  float bounds_min[3]{};
  float bounds_max[3]{};
  bool world_bounds_valid = false;
  float world_min[3]{};
  float world_max[3]{};
  bool is_static_node = false;
};

// 解析运行期着色器路径（build-linux/shaders 或 VKPT_SHADER_DIR）并校对 SPIR-V magic。
std::string resolve_shader_path(const std::string& filename);
bool verify_spirv_file(const std::string& path, size_t* out_bytes = nullptr);

// ============================================================ 加速结构管理
class AccelStruct {
 public:
  AccelStruct() = default;
  ~AccelStruct();

  AccelStruct(const AccelStruct&) = delete;
  AccelStruct& operator=(const AccelStruct&) = delete;

  bool init(const Context& ctx, const scene::SceneData& scene,
            float mip_bias = 0.0f, float max_anisotropy = 8.0f);
  bool init_from_pd_asset(const Context& ctx, const scene::PdAsset& asset, float frame_f,
                          const shared::CameraParams& cam_for_camfill,
                          float mip_bias = 0.0f, float max_anisotropy = 8.0f,
                          bool use_hd_textures = false);
  bool has_hd_normals() const { return has_hd_normals_; }
  void destroy();

  // 每帧更新动态实例（如旋转雕塑）的 GPU 实例矩阵与 TLAS / Compute-BVH。
  bool update_dynamic_instances(VkCommandBuffer cmd, const scene::SceneData& scene);
  // 每帧更新 Pipe Dream 动画节点变换、可见性掩码、材质自发光强度与解析光表。
  bool update_from_pd_asset(VkCommandBuffer cmd, const scene::PdAsset& asset, float frame_f,
                            const shared::CameraParams& cam_for_camfill);

  bool is_instance_hidden(uint32_t instance_id) const {
    return instance_id < gpu_instances_.size() &&
           (gpu_instances_[instance_id].flags & 0x80000000u) != 0u;
  }
  bool is_material_emissive_active(uint32_t mat_id) const {
    if (mat_id >= gpu_materials_.size()) return false;
    const auto& em = gpu_materials_[mat_id].emissive;
    return (em[0] > 1e-4f || em[1] > 1e-4f || em[2] > 1e-4f);
  }

  // 当采样器参数（mip_bias / max_anisotropy）因质量预设切换变更时重建采样器。
  bool update_sampler(float mip_bias, float max_anisotropy);

  bool is_hw_rt() const { return use_hw_rt_; }
  bool is_valid() const { return initialized_; }

  VkAccelerationStructureKHR tlas() const { return tlas_; }
  const Buffer& vertex_buffer() const { return use_hw_rt_ ? vertex_buffer_ : bvh_vertex_buffer_; }
  const Buffer& raster_vertex_buffer() const { return vertex_buffer_; }
  const Buffer& index_buffer() const { return index_buffer_; }
  const Buffer& triangle_buffer() const { return triangle_buffer_; }
  const Buffer& material_buffer() const { return material_buffer_; }
  const Buffer& emissive_buffer() const { return emissive_buffer_; }
  const Buffer& probe_buffer() const { return probe_buffer_; }
  const Buffer& light_buffer() const { return light_buffer_; }
  const Buffer& instance_buffer() const { return instance_buffer_; }
  const Buffer& bvh_node_buffer() const { return bvh_node_buffer_; }
  const Buffer& bvh_tri_index_buffer() const { return bvh_tri_index_buffer_; }

  const std::vector<DrawRange>& draw_ranges() const { return draw_ranges_; }
  const GpuInstance& gpu_instance(uint32_t instance_id) const { return gpu_instances_[instance_id]; }
  const std::vector<VkDescriptorImageInfo>& texture_infos() const { return texture_infos_; }

  uint32_t vertex_count() const { return static_cast<uint32_t>(gpu_vertices_.size()); }
  uint32_t triangle_count() const { return static_cast<uint32_t>(gpu_triangles_.size()); }
  uint32_t emissive_count() const {
    return static_cast<uint32_t>(bvh_scene_.emissive_triangles.size());
  }
  float total_emissive_power() const { return bvh_scene_.total_emissive_power; }
  uint32_t bvh_node_count() const { return static_cast<uint32_t>(bvh_.nodes().size()); }
  uint32_t dynamic_first_tri() const { return dynamic_first_tri_; }
  uint32_t dynamic_tri_count() const { return dynamic_tri_count_; }
  uint32_t dynamic_instance_id() const { return dynamic_instance_id_; }

 private:
  struct BlasEntry {
    VkAccelerationStructureKHR handle = VK_NULL_HANDLE;
    Buffer buffer{};
    VkDeviceAddress device_address = 0;
    uint32_t mesh_index = 0;
    uint32_t first_vertex = 0;
    uint32_t vertex_count = 0;
    uint32_t first_index = 0;
    uint32_t index_count = 0;
  };

  void convert_scene(const scene::SceneData& scene);
  void convert_pd_asset(const scene::PdAsset& asset, float frame_f, bool use_hd_textures);
  void refresh_dynamic_cpu_state(const scene::SceneData& scene);
  void refresh_pd_cpu_state(const scene::PdAsset& asset, float frame_f);
  bool build_hw_rt();
  bool build_compute_bvh_buffers();
  bool create_fallback_textures(float mip_bias, float max_anisotropy);
  bool upload_pd_textures(const scene::PdAsset& asset, float mip_bias, float max_anisotropy,
                          bool use_hd_textures);
  void destroy_hw_rt();
  void destroy_textures();

  const Context* ctx_ = nullptr;
  bool initialized_ = false;
  bool use_hw_rt_ = false;

  // CPU 镜像数据（供 BVH 重建、动态更新和 GPU 上传复用）
  std::vector<shared::Vertex> gpu_vertices_;
  std::vector<uint32_t> gpu_indices_;
  std::vector<shared::Triangle> gpu_triangles_;
  std::vector<shared::Material> gpu_materials_;
  std::vector<GpuInstance> gpu_instances_;
  std::vector<DrawRange> draw_ranges_;
  std::vector<scene::Mat4> palette_{};
  std::vector<scene::Mat4> prev_palette_{};
  std::vector<uint8_t> pd_prev_hidden_{};
  bool pd_static_baked_ = false;
  float pd_prev_frame_f_ = -1.0f;

  // Compute-BVH 世界空间场景快照与平铺 BVH2
  shared::SceneData bvh_scene_{};
  cpu::Bvh2 bvh_{};
  uint32_t dynamic_instance_id_ = 0xFFFFFFFFu;
  uint32_t dynamic_first_vert_ = 0;
  uint32_t dynamic_vert_count_ = 0;
  uint32_t dynamic_first_tri_ = 0;
  uint32_t dynamic_tri_count_ = 0;

  // GPU Buffers
  Buffer vertex_buffer_{};      // 局部/静态模板顶点（光栅化 & HW BLAS）
  Buffer bvh_vertex_buffer_{};  // 世界空间顶点（Compute-BVH 回退用）
  Buffer index_buffer_{};
  Buffer triangle_buffer_{};
  Buffer material_buffer_{};
  Buffer material_staging_{};
  Buffer emissive_buffer_{};
  Buffer probe_buffer_{};  // 预烘辐照探针体（48B 头 + float rgb[]，见 probe.glsl）
  Buffer light_buffer_{};  // 解析光 SSBO：uvec4 头 + cdf[64] + AnalyticLight[64B]×N（light.glsl）
  Buffer light_staging_{};
  Buffer instance_buffer_{};
  Buffer instance_staging_{};
  bool is_pipedream_ = false;
  scene::Vec3 room_min_{-3.106f, 0.098f, -0.481f};
  scene::Vec3 room_max_{0.781f, 2.319f, 2.629f};

  // Compute-BVH GPU Buffers
  Buffer bvh_node_buffer_{};
  Buffer bvh_tri_index_buffer_{};
  Buffer bvh_node_staging_{};
  Buffer bvh_tri_staging_{};
  Buffer bvh_vert_staging_{};

  // HW RT 资源
  std::vector<BlasEntry> blas_list_;
  std::vector<uint32_t> instance_to_blas_;
  VkAccelerationStructureKHR tlas_ = VK_NULL_HANDLE;
  Buffer tlas_buffer_{};
  Buffer tlas_instance_buffer_{};
  Buffer tlas_scratch_buffer_{};
  VkDeviceSize tlas_update_scratch_size_ = 0;

  // 默认 32 槽纹理与采样器（0..10 albedo, 11..13 env, 14..31 HD normal/roughness）
  std::vector<Image> fallback_textures_;
  VkSampler sampler_ = VK_NULL_HANDLE;
  std::vector<VkDescriptorImageInfo> texture_infos_;
  bool has_hd_normals_ = false;
  std::array<int32_t, 16> hd_normal_slot_{};
  std::array<int32_t, 16> hd_rough_slot_{};
};

}  // namespace vkpt::render
