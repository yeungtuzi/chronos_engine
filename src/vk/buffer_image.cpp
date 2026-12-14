#include "vk/buffer_image.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>

namespace vkpt {

namespace {

struct StageAccess {
  VkPipelineStageFlags stage = VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT;
  VkAccessFlags access = 0;
};

StageAccess stage_access_for_layout(VkImageLayout layout, bool is_src) {
  switch (layout) {
    case VK_IMAGE_LAYOUT_UNDEFINED:
      return {VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, 0};
    case VK_IMAGE_LAYOUT_GENERAL:
      return {VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT |
                  VK_PIPELINE_STAGE_ALL_GRAPHICS_BIT,
              VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT};
    case VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL:
      return {VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
              VK_ACCESS_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT};
    case VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL:
      return {VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT,
              VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT |
                  VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT};
    case VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL:
      return {VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
              VK_ACCESS_SHADER_READ_BIT};
    case VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL:
      return {VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_READ_BIT};
    case VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL:
      return {VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT};
    case VK_IMAGE_LAYOUT_PRESENT_SRC_KHR:
      return {is_src ? VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT : VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,
              0};
    default:
      return {VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
              VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT};
  }
}

}  // namespace

Buffer create_buffer(const Context& ctx,
                     VkDeviceSize size,
                     VkBufferUsageFlags usage,
                     VkMemoryPropertyFlags memory_flags,
                     bool map_persistent) {
  Buffer buf{};
  if (!ctx.is_valid() || size == 0) return buf;

  VkBufferCreateInfo ci{};
  ci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
  ci.size = size;
  ci.usage = usage;
  ci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;

  if (vkCreateBuffer(ctx.device(), &ci, nullptr, &buf.handle) != VK_SUCCESS) {
    return Buffer{};
  }

  VkMemoryRequirements req{};
  vkGetBufferMemoryRequirements(ctx.device(), buf.handle, &req);

  const auto mem_type = ctx.find_memory_type(req.memoryTypeBits, memory_flags);
  if (!mem_type.has_value()) {
    vkDestroyBuffer(ctx.device(), buf.handle, nullptr);
    return Buffer{};
  }

  VkMemoryAllocateFlagsInfo alloc_flags{};
  alloc_flags.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO;
  alloc_flags.flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT;

  VkMemoryAllocateInfo ai{};
  ai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
  ai.allocationSize = req.size;
  ai.memoryTypeIndex = *mem_type;
  if (usage & VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT) {
    ai.pNext = &alloc_flags;
  }

  if (vkAllocateMemory(ctx.device(), &ai, nullptr, &buf.memory) != VK_SUCCESS) {
    vkDestroyBuffer(ctx.device(), buf.handle, nullptr);
    return Buffer{};
  }

  if (vkBindBufferMemory(ctx.device(), buf.handle, buf.memory, 0) != VK_SUCCESS) {
    vkFreeMemory(ctx.device(), buf.memory, nullptr);
    vkDestroyBuffer(ctx.device(), buf.handle, nullptr);
    return Buffer{};
  }

  if (usage & VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT) {
    VkBufferDeviceAddressInfo bda{};
    bda.sType = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO;
    bda.buffer = buf.handle;
    buf.device_address = vkGetBufferDeviceAddress(ctx.device(), &bda);
  }

  if (map_persistent && (memory_flags & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT)) {
    if (vkMapMemory(ctx.device(), buf.memory, 0, size, 0, &buf.mapped) != VK_SUCCESS) {
      buf.mapped = nullptr;
    }
  }

  buf.size = size;
  buf.usage = usage;
  buf.memory_flags = memory_flags;
  return buf;
}

Buffer create_device_local_buffer(const Context& ctx,
                                  VkDeviceSize size,
                                  VkBufferUsageFlags usage) {
  const VkBufferUsageFlags full_usage =
      usage | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
  return create_buffer(ctx, size, full_usage, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, false);
}

Buffer create_staging_buffer(const Context& ctx, VkDeviceSize size) {
  return create_buffer(ctx,
                       size,
                       VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                       VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                       true);
}

void destroy_buffer(const Context& ctx, Buffer& buf) {
  if (ctx.is_valid()) {
    if (buf.mapped && buf.memory != VK_NULL_HANDLE) {
      vkUnmapMemory(ctx.device(), buf.memory);
    }
    if (buf.handle != VK_NULL_HANDLE) {
      vkDestroyBuffer(ctx.device(), buf.handle, nullptr);
    }
    if (buf.memory != VK_NULL_HANDLE) {
      vkFreeMemory(ctx.device(), buf.memory, nullptr);
    }
  }
  buf = Buffer{};
}

bool upload_buffer_staged(const Context& ctx,
                          const Buffer& dst,
                          const void* data,
                          VkDeviceSize size,
                          VkDeviceSize dst_offset) {
  if (!ctx.is_valid() || !dst.valid() || !data || size == 0 || dst_offset + size > dst.size) {
    return false;
  }

  Buffer staging = create_staging_buffer(ctx, size);
  if (!staging.valid() || !staging.mapped) {
    destroy_buffer(ctx, staging);
    return false;
  }
  std::memcpy(staging.mapped, data, static_cast<size_t>(size));

  const bool ok = ctx.immediate_submit([&](VkCommandBuffer cmd) {
    VkBufferCopy region{};
    region.srcOffset = 0;
    region.dstOffset = dst_offset;
    region.size = size;
    vkCmdCopyBuffer(cmd, staging.handle, dst.handle, 1, &region);
  });

  destroy_buffer(ctx, staging);
  return ok;
}

bool download_buffer_staged(const Context& ctx,
                            const Buffer& src,
                            void* out_data,
                            VkDeviceSize size,
                            VkDeviceSize src_offset) {
  if (!ctx.is_valid() || !src.valid() || !out_data || size == 0 || src_offset + size > src.size) {
    return false;
  }

  Buffer staging = create_staging_buffer(ctx, size);
  if (!staging.valid() || !staging.mapped) {
    destroy_buffer(ctx, staging);
    return false;
  }

  const bool ok = ctx.immediate_submit([&](VkCommandBuffer cmd) {
    VkBufferCopy region{};
    region.srcOffset = src_offset;
    region.dstOffset = 0;
    region.size = size;
    vkCmdCopyBuffer(cmd, src.handle, staging.handle, 1, &region);
  });

  if (ok) {
    std::memcpy(out_data, staging.mapped, static_cast<size_t>(size));
  }
  destroy_buffer(ctx, staging);
  return ok;
}

uint32_t calc_mip_levels(uint32_t width, uint32_t height) {
  const uint32_t m = std::max(width, height);
  if (m <= 1) return 1;
  return static_cast<uint32_t>(std::floor(std::log2(static_cast<double>(m)))) + 1u;
}

Image create_image_2d(const Context& ctx, const ImageCreateDesc& desc) {
  Image img{};
  if (!ctx.is_valid() || desc.width == 0 || desc.height == 0) return img;

  const uint32_t mips = std::max(1u, desc.mip_levels);

  VkImageCreateInfo ici{};
  ici.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
  ici.imageType = VK_IMAGE_TYPE_2D;
  ici.format = desc.format;
  ici.extent = {desc.width, desc.height, 1};
  ici.mipLevels = mips;
  ici.arrayLayers = 1;
  ici.samples = VK_SAMPLE_COUNT_1_BIT;
  ici.tiling = VK_IMAGE_TILING_OPTIMAL;
  ici.usage = desc.usage;
  ici.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
  ici.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;

  if (vkCreateImage(ctx.device(), &ici, nullptr, &img.handle) != VK_SUCCESS) {
    return Image{};
  }

  VkMemoryRequirements req{};
  vkGetImageMemoryRequirements(ctx.device(), img.handle, &req);

  const auto mem_type = ctx.find_memory_type(req.memoryTypeBits, desc.memory_flags);
  if (!mem_type.has_value()) {
    vkDestroyImage(ctx.device(), img.handle, nullptr);
    return Image{};
  }

  VkMemoryAllocateInfo ai{};
  ai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
  ai.allocationSize = req.size;
  ai.memoryTypeIndex = *mem_type;

  if (vkAllocateMemory(ctx.device(), &ai, nullptr, &img.memory) != VK_SUCCESS) {
    vkDestroyImage(ctx.device(), img.handle, nullptr);
    return Image{};
  }

  if (vkBindImageMemory(ctx.device(), img.handle, img.memory, 0) != VK_SUCCESS) {
    vkFreeMemory(ctx.device(), img.memory, nullptr);
    vkDestroyImage(ctx.device(), img.handle, nullptr);
    return Image{};
  }

  VkImageViewCreateInfo vci{};
  vci.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
  vci.image = img.handle;
  vci.viewType = VK_IMAGE_VIEW_TYPE_2D;
  vci.format = desc.format;
  vci.subresourceRange.aspectMask = desc.aspect;
  vci.subresourceRange.baseMipLevel = 0;
  vci.subresourceRange.levelCount = mips;
  vci.subresourceRange.baseArrayLayer = 0;
  vci.subresourceRange.layerCount = 1;

  if (vkCreateImageView(ctx.device(), &vci, nullptr, &img.view) != VK_SUCCESS) {
    vkFreeMemory(ctx.device(), img.memory, nullptr);
    vkDestroyImage(ctx.device(), img.handle, nullptr);
    return Image{};
  }

  img.format = desc.format;
  img.width = desc.width;
  img.height = desc.height;
  img.mip_levels = mips;
  img.aspect = desc.aspect;
  img.layout = VK_IMAGE_LAYOUT_UNDEFINED;
  img.usage = desc.usage;
  return img;
}

void destroy_image(const Context& ctx, Image& img) {
  if (ctx.is_valid()) {
    if (img.view != VK_NULL_HANDLE) {
      vkDestroyImageView(ctx.device(), img.view, nullptr);
    }
    if (img.handle != VK_NULL_HANDLE) {
      vkDestroyImage(ctx.device(), img.handle, nullptr);
    }
    if (img.memory != VK_NULL_HANDLE) {
      vkFreeMemory(ctx.device(), img.memory, nullptr);
    }
  }
  img = Image{};
}

bool upload_image_2d_staged(const Context& ctx,
                            Image& dst,
                            const void* pixels,
                            VkDeviceSize byte_size,
                            bool generate_mipmaps,
                            VkImageLayout final_layout) {
  if (!ctx.is_valid() || !dst.valid() || !pixels || byte_size == 0) return false;

  Buffer staging = create_staging_buffer(ctx, byte_size);
  if (!staging.valid() || !staging.mapped) {
    destroy_buffer(ctx, staging);
    return false;
  }
  std::memcpy(staging.mapped, pixels, static_cast<size_t>(byte_size));

  const bool do_mips = generate_mipmaps && dst.mip_levels > 1;
  const bool ok = ctx.immediate_submit([&](VkCommandBuffer cmd) {
    cmd_transition_image(cmd, dst.handle, dst.aspect, dst.layout,
                         VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 0, dst.mip_levels);

    VkBufferImageCopy region{};
    region.bufferOffset = 0;
    region.bufferRowLength = 0;
    region.bufferImageHeight = 0;
    region.imageSubresource.aspectMask = dst.aspect;
    region.imageSubresource.mipLevel = 0;
    region.imageSubresource.baseArrayLayer = 0;
    region.imageSubresource.layerCount = 1;
    region.imageOffset = {0, 0, 0};
    region.imageExtent = {dst.width, dst.height, 1};
    vkCmdCopyBufferToImage(cmd, staging.handle, dst.handle,
                           VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &region);

    if (do_mips) {
      int32_t mip_w = static_cast<int32_t>(dst.width);
      int32_t mip_h = static_cast<int32_t>(dst.height);
      for (uint32_t i = 1; i < dst.mip_levels; ++i) {
        cmd_transition_image(cmd, dst.handle, dst.aspect,
                             VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                             VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, i - 1, 1);

        const int32_t next_w = std::max(1, mip_w / 2);
        const int32_t next_h = std::max(1, mip_h / 2);

        VkImageBlit blit{};
        blit.srcOffsets[0] = {0, 0, 0};
        blit.srcOffsets[1] = {mip_w, mip_h, 1};
        blit.srcSubresource.aspectMask = dst.aspect;
        blit.srcSubresource.mipLevel = i - 1;
        blit.srcSubresource.baseArrayLayer = 0;
        blit.srcSubresource.layerCount = 1;
        blit.dstOffsets[0] = {0, 0, 0};
        blit.dstOffsets[1] = {next_w, next_h, 1};
        blit.dstSubresource.aspectMask = dst.aspect;
        blit.dstSubresource.mipLevel = i;
        blit.dstSubresource.baseArrayLayer = 0;
        blit.dstSubresource.layerCount = 1;

        vkCmdBlitImage(cmd, dst.handle, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                       dst.handle, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                       1, &blit, VK_FILTER_LINEAR);

        cmd_transition_image(cmd, dst.handle, dst.aspect,
                             VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, final_layout, i - 1, 1);

        mip_w = next_w;
        mip_h = next_h;
      }
      cmd_transition_image(cmd, dst.handle, dst.aspect,
                           VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, final_layout,
                           dst.mip_levels - 1, 1);
    } else {
      cmd_transition_image(cmd, dst.handle, dst.aspect,
                           VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, final_layout,
                           0, dst.mip_levels);
    }
  });

  if (ok) {
    dst.layout = final_layout;
  }
  destroy_buffer(ctx, staging);
  return ok;
}

bool upload_image_mip_staged(const Context& ctx,
                             Image& dst,
                             const std::vector<const void*>& mip_pixels,
                             const std::vector<VkDeviceSize>& mip_byte_sizes,
                             VkImageLayout final_layout) {
  if (!ctx.is_valid() || !dst.valid() || mip_pixels.empty() ||
      mip_pixels.size() != mip_byte_sizes.size() || mip_pixels.size() > dst.mip_levels) {
    return false;
  }

  VkDeviceSize total_bytes = 0;
  for (VkDeviceSize s : mip_byte_sizes) {
    if (s == 0) return false;
    // Align each sub-copy offset to 16 bytes.
    total_bytes = (total_bytes + 15u) & ~VkDeviceSize(15u);
    total_bytes += s;
  }

  Buffer staging = create_staging_buffer(ctx, total_bytes);
  if (!staging.valid() || !staging.mapped) {
    destroy_buffer(ctx, staging);
    return false;
  }

  std::vector<VkBufferImageCopy> regions;
  regions.reserve(mip_pixels.size());
  VkDeviceSize offset = 0;
  for (size_t i = 0; i < mip_pixels.size(); ++i) {
    if (!mip_pixels[i]) {
      destroy_buffer(ctx, staging);
      return false;
    }
    offset = (offset + 15u) & ~VkDeviceSize(15u);
    std::memcpy(static_cast<uint8_t*>(staging.mapped) + offset, mip_pixels[i],
                static_cast<size_t>(mip_byte_sizes[i]));

    VkBufferImageCopy region{};
    region.bufferOffset = offset;
    region.imageSubresource.aspectMask = dst.aspect;
    region.imageSubresource.mipLevel = static_cast<uint32_t>(i);
    region.imageSubresource.baseArrayLayer = 0;
    region.imageSubresource.layerCount = 1;
    region.imageOffset = {0, 0, 0};
    region.imageExtent = {std::max(1u, dst.width >> i), std::max(1u, dst.height >> i), 1};
    regions.push_back(region);

    offset += mip_byte_sizes[i];
  }

  const bool ok = ctx.immediate_submit([&](VkCommandBuffer cmd) {
    cmd_transition_image(cmd, dst.handle, dst.aspect, dst.layout,
                         VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 0, dst.mip_levels);
    vkCmdCopyBufferToImage(cmd, staging.handle, dst.handle,
                           VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                           static_cast<uint32_t>(regions.size()), regions.data());
    cmd_transition_image(cmd, dst.handle, dst.aspect,
                         VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, final_layout,
                         0, dst.mip_levels);
  });

  if (ok) {
    dst.layout = final_layout;
  }
  destroy_buffer(ctx, staging);
  return ok;
}

VkSampler create_sampler(const Context& ctx,
                         VkFilter filter,
                         VkSamplerAddressMode address_mode,
                         float anisotropy,
                         float mip_lod_bias,
                         float max_lod) {
  if (!ctx.is_valid()) return VK_NULL_HANDLE;

  const bool use_aniso = ctx.caps().has_sampler_anisotropy && anisotropy > 1.0f;
  const float clamped_aniso =
      use_aniso ? std::min(anisotropy, ctx.caps().max_sampler_anisotropy) : 1.0f;

  VkSamplerCreateInfo sci{};
  sci.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
  sci.magFilter = filter;
  sci.minFilter = filter;
  sci.mipmapMode = (filter == VK_FILTER_NEAREST) ? VK_SAMPLER_MIPMAP_MODE_NEAREST
                                               : VK_SAMPLER_MIPMAP_MODE_LINEAR;
  sci.addressModeU = address_mode;
  sci.addressModeV = address_mode;
  sci.addressModeW = address_mode;
  sci.mipLodBias = mip_lod_bias;
  sci.anisotropyEnable = use_aniso ? VK_TRUE : VK_FALSE;
  sci.maxAnisotropy = clamped_aniso;
  sci.minLod = 0.0f;
  sci.maxLod = max_lod;
  sci.borderColor = VK_BORDER_COLOR_INT_OPAQUE_BLACK;

  VkSampler sampler = VK_NULL_HANDLE;
  if (vkCreateSampler(ctx.device(), &sci, nullptr, &sampler) != VK_SUCCESS) {
    return VK_NULL_HANDLE;
  }
  return sampler;
}

void cmd_transition_image(VkCommandBuffer cmd,
                          VkImage image,
                          VkImageAspectFlags aspect,
                          VkImageLayout old_layout,
                          VkImageLayout new_layout,
                          uint32_t base_mip,
                          uint32_t mip_count) {
  if (image == VK_NULL_HANDLE || old_layout == new_layout) return;

  const StageAccess src = stage_access_for_layout(old_layout, true);
  const StageAccess dst = stage_access_for_layout(new_layout, false);

  VkImageMemoryBarrier barrier{};
  barrier.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
  barrier.srcAccessMask = src.access;
  barrier.dstAccessMask = dst.access;
  barrier.oldLayout = old_layout;
  barrier.newLayout = new_layout;
  barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
  barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
  barrier.image = image;
  barrier.subresourceRange.aspectMask = aspect;
  barrier.subresourceRange.baseMipLevel = base_mip;
  barrier.subresourceRange.levelCount = mip_count;
  barrier.subresourceRange.baseArrayLayer = 0;
  barrier.subresourceRange.layerCount = 1;

  vkCmdPipelineBarrier(cmd, src.stage, dst.stage, 0, 0, nullptr, 0, nullptr, 1, &barrier);
}

void cmd_transition_image(VkCommandBuffer cmd, Image& image, VkImageLayout new_layout) {
  if (!image.valid() || image.layout == new_layout) return;
  cmd_transition_image(cmd, image.handle, image.aspect, image.layout, new_layout, 0, image.mip_levels);
  image.layout = new_layout;
}

void cmd_memory_barrier(VkCommandBuffer cmd,
                        VkPipelineStageFlags src_stage,
                        VkPipelineStageFlags dst_stage,
                        VkAccessFlags src_access,
                        VkAccessFlags dst_access) {
  VkMemoryBarrier barrier{};
  barrier.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
  barrier.srcAccessMask = src_access;
  barrier.dstAccessMask = dst_access;
  vkCmdPipelineBarrier(cmd, src_stage, dst_stage, 0, 1, &barrier, 0, nullptr, 0, nullptr);
}

void cmd_buffer_barrier(VkCommandBuffer cmd,
                        VkBuffer buffer,
                        VkDeviceSize offset,
                        VkDeviceSize size,
                        VkPipelineStageFlags src_stage,
                        VkPipelineStageFlags dst_stage,
                        VkAccessFlags src_access,
                        VkAccessFlags dst_access) {
  VkBufferMemoryBarrier barrier{};
  barrier.sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
  barrier.srcAccessMask = src_access;
  barrier.dstAccessMask = dst_access;
  barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
  barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
  barrier.buffer = buffer;
  barrier.offset = offset;
  barrier.size = size;
  vkCmdPipelineBarrier(cmd, src_stage, dst_stage, 0, 0, nullptr, 1, &barrier, 0, nullptr);
}

}  // namespace vkpt
