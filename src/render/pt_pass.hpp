#pragma once

#include "render/accel_struct.hpp"
#include "render/primary_pass.hpp"
#include "vk/buffer_image.hpp"
#include "vk/context.hpp"

#include <cstdint>

namespace vkpt::render {

struct PtOutputs {
  Image demod_diffuse;   // RGBA16F: rgb = demod diffuse, a = hit_mask
  Image specular;        // RGBA16F: rgb = specular, a = roughness
  Image emissive;        // RGBA16F: rgb = primary emissive/sky, a = secondary hit dist
  Image hit_distance;    // R32F: primary hit distance
  Image albedo;          // RGBA16F: rgb = safe_albedo, a = metallic
  Image normal;          // RG16F: octahedral normal
  Image linear_depth;    // R32F: linear depth
  Image motion_vector;   // RG16F: 2D motion vector
};

class PtPass {
 public:
  PtPass() = default;
  ~PtPass();

  PtPass(const PtPass&) = delete;
  PtPass& operator=(const PtPass&) = delete;

  bool init(const Context& ctx,
            uint32_t internal_w,
            uint32_t internal_h,
            const AccelStruct& accel,
            const PrimaryPass& primary,
            const Buffer& frame_ubo);
  void destroy();

  bool resize(uint32_t internal_w,
              uint32_t internal_h,
              const AccelStruct& accel,
              const PrimaryPass& primary,
              const Buffer& frame_ubo);
  bool update_descriptors(const AccelStruct& accel,
                          const PrimaryPass& primary,
                          const Buffer& frame_ubo);

  void record(VkCommandBuffer cmd, uint32_t internal_w, uint32_t internal_h);

  const PtOutputs& outputs() const { return outputs_; }
  uint32_t width() const { return width_; }
  uint32_t height() const { return height_; }
  bool is_valid() const { return initialized_; }

 private:
  bool create_outputs(uint32_t w, uint32_t h);
  void destroy_outputs();
  bool create_descriptors_and_pipeline(bool hw_rt);

  const Context* ctx_ = nullptr;
  uint32_t width_ = 0;
  uint32_t height_ = 0;
  bool use_hw_rt_ = false;
  bool initialized_ = false;

  PtOutputs outputs_{};
  VkDescriptorSetLayout set0_layout_ = VK_NULL_HANDLE;
  VkDescriptorSetLayout set1_layout_ = VK_NULL_HANDLE;
  VkDescriptorPool desc_pool_ = VK_NULL_HANDLE;
  VkDescriptorSet set0_ = VK_NULL_HANDLE;
  VkDescriptorSet set1_ = VK_NULL_HANDLE;
  VkPipelineLayout pipeline_layout_ = VK_NULL_HANDLE;
  VkPipeline pipeline_ = VK_NULL_HANDLE;
};

}  // namespace vkpt::render
