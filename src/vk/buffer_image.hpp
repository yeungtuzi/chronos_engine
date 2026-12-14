#pragma once

#include "vk/context.hpp"

#include <cstddef>
#include <cstdint>
#include <vector>

namespace vkpt {

struct Buffer {
  VkBuffer handle = VK_NULL_HANDLE;
  VkDeviceMemory memory = VK_NULL_HANDLE;
  VkDeviceSize size = 0;
  VkDeviceAddress device_address = 0;
  void* mapped = nullptr;
  VkBufferUsageFlags usage = 0;
  VkMemoryPropertyFlags memory_flags = 0;

  bool valid() const { return handle != VK_NULL_HANDLE; }
};

struct Image {
  VkImage handle = VK_NULL_HANDLE;
  VkImageView view = VK_NULL_HANDLE;
  VkDeviceMemory memory = VK_NULL_HANDLE;
  VkFormat format = VK_FORMAT_UNDEFINED;
  uint32_t width = 0;
  uint32_t height = 0;
  uint32_t mip_levels = 1;
  VkImageAspectFlags aspect = VK_IMAGE_ASPECT_COLOR_BIT;
  VkImageLayout layout = VK_IMAGE_LAYOUT_UNDEFINED;
  VkImageUsageFlags usage = 0;

  bool valid() const { return handle != VK_NULL_HANDLE; }
};

struct ImageCreateDesc {
  uint32_t width = 1;
  uint32_t height = 1;
  uint32_t mip_levels = 1;
  VkFormat format = VK_FORMAT_R8G8B8A8_UNORM;
  VkImageUsageFlags usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
  VkImageAspectFlags aspect = VK_IMAGE_ASPECT_COLOR_BIT;
  VkMemoryPropertyFlags memory_flags = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
};

Buffer create_buffer(const Context& ctx,
                     VkDeviceSize size,
                     VkBufferUsageFlags usage,
                     VkMemoryPropertyFlags memory_flags,
                     bool map_persistent = false);

Buffer create_device_local_buffer(const Context& ctx,
                                  VkDeviceSize size,
                                  VkBufferUsageFlags usage);

Buffer create_staging_buffer(const Context& ctx, VkDeviceSize size);

void destroy_buffer(const Context& ctx, Buffer& buf);

bool upload_buffer_staged(const Context& ctx,
                          const Buffer& dst,
                          const void* data,
                          VkDeviceSize size,
                          VkDeviceSize dst_offset = 0);

bool download_buffer_staged(const Context& ctx,
                            const Buffer& src,
                            void* out_data,
                            VkDeviceSize size,
                            VkDeviceSize src_offset = 0);

uint32_t calc_mip_levels(uint32_t width, uint32_t height);

Image create_image_2d(const Context& ctx, const ImageCreateDesc& desc);
void destroy_image(const Context& ctx, Image& img);

bool upload_image_2d_staged(const Context& ctx,
                            Image& dst,
                            const void* pixels,
                            VkDeviceSize byte_size,
                            bool generate_mipmaps = false,
                            VkImageLayout final_layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);

bool upload_image_mip_staged(const Context& ctx,
                             Image& dst,
                             const std::vector<const void*>& mip_pixels,
                             const std::vector<VkDeviceSize>& mip_byte_sizes,
                             VkImageLayout final_layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);

VkSampler create_sampler(const Context& ctx,
                         VkFilter filter = VK_FILTER_LINEAR,
                         VkSamplerAddressMode address_mode = VK_SAMPLER_ADDRESS_MODE_REPEAT,
                         float anisotropy = 1.0f,
                         float mip_lod_bias = 0.0f,
                         float max_lod = VK_LOD_CLAMP_NONE);

void cmd_transition_image(VkCommandBuffer cmd,
                          VkImage image,
                          VkImageAspectFlags aspect,
                          VkImageLayout old_layout,
                          VkImageLayout new_layout,
                          uint32_t base_mip = 0,
                          uint32_t mip_count = 1);

void cmd_transition_image(VkCommandBuffer cmd,
                          Image& image,
                          VkImageLayout new_layout);

void cmd_memory_barrier(VkCommandBuffer cmd,
                        VkPipelineStageFlags src_stage,
                        VkPipelineStageFlags dst_stage,
                        VkAccessFlags src_access,
                        VkAccessFlags dst_access);

void cmd_buffer_barrier(VkCommandBuffer cmd,
                        VkBuffer buffer,
                        VkDeviceSize offset,
                        VkDeviceSize size,
                        VkPipelineStageFlags src_stage,
                        VkPipelineStageFlags dst_stage,
                        VkAccessFlags src_access,
                        VkAccessFlags dst_access);

}  // namespace vkpt
