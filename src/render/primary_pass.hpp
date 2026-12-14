#pragma once

#include "core/quality_preset.hpp"
#include "render/accel_struct.hpp"
#include "vk/buffer_image.hpp"
#include "vk/context.hpp"

#include <cstdint>

namespace vkpt::render {

struct alignas(16) PrimaryPushConstants {
  uint32_t instance_id = 0;
  uint32_t mat_override = 0xFFFFFFFFu;
  uint32_t pad0 = 0;
  uint32_t pad1 = 0;
};
static_assert(sizeof(PrimaryPushConstants) == 16, "PrimaryPushConstants must be 16 bytes");

struct GBufferTargets {
  Image world_pos_depth;     // RGBA32F
  Image oct_normal;          // RG16F
  Image albedo_metallic;     // RGBA16F
  Image rough_emissive;      // RGBA16F
  Image motion_vector;       // RG16F
  Image forward_radiance;    // RGBA16F
  Image depth;               // D32_SFLOAT
};

class PrimaryPass {
 public:
  PrimaryPass() = default;
  ~PrimaryPass();

  PrimaryPass(const PrimaryPass&) = delete;
  PrimaryPass& operator=(const PrimaryPass&) = delete;

  bool init(const Context& ctx,
            uint32_t internal_w,
            uint32_t internal_h,
            const AccelStruct& accel,
            const Buffer& frame_ubo);
  void destroy();

  bool resize(uint32_t internal_w, uint32_t internal_h);
  bool update_descriptors(const AccelStruct& accel, const Buffer& frame_ubo);

  void record(VkCommandBuffer cmd,
              core::PipelineKind pipeline_kind,
              const AccelStruct& accel,
              const float* frustum_vp = nullptr,
              const float* cam_test_pt = nullptr,
              const float* cam_pos = nullptr,
              float tan_half_fov_y = 0.0f);

  const GBufferTargets& targets() const { return targets_; }
  VkSampler sampler() const { return point_sampler_; }
  uint32_t width() const { return width_; }
  uint32_t height() const { return height_; }
  bool is_valid() const { return initialized_; }

 private:
  bool create_targets(uint32_t w, uint32_t h);
  void destroy_targets();
  bool create_render_passes();
  bool create_framebuffers();
  void destroy_framebuffers();
  bool create_descriptor_layout_and_pool();
  bool create_pipelines();

  const Context* ctx_ = nullptr;
  uint32_t width_ = 0;
  uint32_t height_ = 0;
  bool initialized_ = false;

  GBufferTargets targets_{};
  VkSampler point_sampler_ = VK_NULL_HANDLE;

  VkDescriptorSetLayout desc_layout_ = VK_NULL_HANDLE;
  VkDescriptorPool desc_pool_ = VK_NULL_HANDLE;
  VkDescriptorSet desc_set_ = VK_NULL_HANDLE;
  VkPipelineLayout pipeline_layout_ = VK_NULL_HANDLE;

  VkRenderPass deferred_rp_ = VK_NULL_HANDLE;
  VkFramebuffer deferred_fb_ = VK_NULL_HANDLE;
  VkPipeline deferred_pipeline_nocull_ = VK_NULL_HANDLE;
  VkPipeline deferred_pipeline_cull_ = VK_NULL_HANDLE;

  VkRenderPass forward_rp_ = VK_NULL_HANDLE;
  VkFramebuffer forward_fb_ = VK_NULL_HANDLE;
  VkPipeline forward_pipeline_nocull_ = VK_NULL_HANDLE;
  VkPipeline forward_pipeline_cull_ = VK_NULL_HANDLE;
};

}  // namespace vkpt::render
