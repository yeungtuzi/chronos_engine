// taa_pass.hpp — SVGF temporal accumulation + multi-pass À-Trous denoiser (Denoise slot).
#pragma once

#include "vk/buffer_image.hpp"
#include "vk/context.hpp"  // volk must precede raw vulkan.h

#include <cstdint>

namespace vkpt::render {

// Current-frame inputs (descriptor bindings 0..5 + albedo for SVGF À-Trous).
struct TaaInputs {
  VkImageView cur[6]{};
  VkImageView albedo = VK_NULL_HANDLE;
};

class TaaPass {
 public:
  TaaPass() = default;
  ~TaaPass();
  TaaPass(const TaaPass&) = delete;
  TaaPass& operator=(const TaaPass&) = delete;

  bool init(const Context& ctx, uint32_t w, uint32_t h);
  void destroy();

  // Pre-bind both ping-pong descriptor sets + SVGF À-Trous ping-pong sets after init/resize
  // so record() never calls vkUpdateDescriptorSets on in-flight frames.
  void update_descriptors(const TaaInputs& in);

  void record(VkCommandBuffer cmd, uint32_t src_set, uint32_t dst_set,
              uint32_t w, uint32_t h, float max_len, bool reset = false);
  void record_atrous(VkCommandBuffer cmd, uint32_t dst_set,
                     uint32_t w, uint32_t h, uint32_t iterations);

  VkImageView hist_view(uint32_t set, uint32_t att) const;
  VkImageView zero_view() const;
  VkImageView atrous_diff_view() const { return atrous_diff_[0].view; }
  VkImageView atrous_spec_view() const { return atrous_spec_[0].view; }

  bool ready() const { return ready_; }
  bool atrous_ready() const { return atrous_ready_; }

 private:
  bool build_pipeline(const Context& ctx);
  bool build_atrous_pipeline(const Context& ctx);

  struct HistSet {
    VkImage images[4] = {};
    VkDeviceMemory mem[4] = {};
    VkImageView views[4] = {};
  };

  const Context* ctx_ = nullptr;
  static constexpr VkFormat kFmt = VK_FORMAT_R16G16B16A16_SFLOAT;
  HistSet hist_[2];
  Image atrous_diff_[2]{};
  Image atrous_spec_[2]{};
  VkImage zero_img_ = VK_NULL_HANDLE;
  VkDeviceMemory zero_mem_ = VK_NULL_HANDLE;
  VkImageView zero_view_ = VK_NULL_HANDLE;
  VkSampler sampler_ = VK_NULL_HANDLE;

  VkShaderModule vert_ = VK_NULL_HANDLE;
  VkShaderModule frag_ = VK_NULL_HANDLE;
  VkPipelineLayout layout_ = VK_NULL_HANDLE;
  VkPipeline pipeline_ = VK_NULL_HANDLE;
  VkDescriptorSetLayout set_layout_ = VK_NULL_HANDLE;
  VkDescriptorPool pool_ = VK_NULL_HANDLE;
  VkDescriptorSet sets_[2] = {};

  VkShaderModule atrous_comp_ = VK_NULL_HANDLE;
  VkDescriptorSetLayout atrous_set_layout_ = VK_NULL_HANDLE;
  VkPipelineLayout atrous_layout_ = VK_NULL_HANDLE;
  VkPipeline atrous_pipeline_ = VK_NULL_HANDLE;
  VkDescriptorPool atrous_pool_ = VK_NULL_HANDLE;
  VkDescriptorSet sets_atrous_init_[2][2] = {};
  VkDescriptorSet sets_atrous_ping_[2][2] = {};
  bool atrous_ready_ = false;
  bool ready_ = false;
};

}  // namespace vkpt::render
