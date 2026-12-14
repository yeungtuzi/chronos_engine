#include "ui/hud_vk.hpp"

#include "render/accel_struct.hpp"  // resolve_shader_path()
#include "vk/swapchain.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdio>
#include <cstring>

namespace vkpt::ui {
namespace {

struct HudVertexGpu {
  float pos[2];
  float uv[2];
  float color[4];
};
static_assert(sizeof(HudVertexGpu) == sizeof(float) * 8, "HUD vertex packing");

struct HudPush {
  float viewport[2];
  float scale;
  float color_mode;
  float paper_white;
  float pad0;
};

}  // namespace

HudVk::~HudVk() { destroy(); }

bool HudVk::init(const Context& ctx, VkFormat color_format, VkExtent2D viewport,
                 OutputColorSpace output_cs, float hdr_paper_white_nits) {
  destroy();
  ctx_ = &ctx;
  format_ = color_format;
  output_cs_ = output_cs;
  paper_white_nits_ = hdr_paper_white_nits;
  viewport_ = viewport;
  if (!ctx.is_valid()) return false;  // null-device：不建任何对象，record() 是空操作

  VkDevice dev = ctx.device();
  vert_ = ctx.load_shader_module_file(vkpt::render::resolve_shader_path("hud.vert.spv"));
  frag_ = ctx.load_shader_module_file(vkpt::render::resolve_shader_path("hud.frag.spv"));
  if (vert_ == VK_NULL_HANDLE || frag_ == VK_NULL_HANDLE) {
    std::fprintf(stderr, "[hud] shader load failed (hud.vert.spv / hud.frag.spv)\n");
    destroy();
    return false;
  }

  // ---- 字体图集（R8，16x16 个字形）
  const uint32_t aw = HudPass::atlas_width(), ah = HudPass::atlas_height();
  std::vector<uint8_t> atlas(static_cast<size_t>(aw) * ah);
  HudPass::build_font_atlas(atlas.data());
  VkImageCreateInfo ici{};
  ici.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
  ici.imageType = VK_IMAGE_TYPE_2D;
  ici.format = VK_FORMAT_R8_UNORM;
  ici.extent = {aw, ah, 1};
  ici.mipLevels = 1;
  ici.arrayLayers = 1;
  ici.samples = VK_SAMPLE_COUNT_1_BIT;
  ici.tiling = VK_IMAGE_TILING_OPTIMAL;
  ici.usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
  ici.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
  if (vkCreateImage(dev, &ici, nullptr, &atlas_image_) != VK_SUCCESS) {
    destroy();
    return false;
  }
  VkMemoryRequirements req{};
  vkGetImageMemoryRequirements(dev, atlas_image_, &req);
  const auto mt = ctx.find_memory_type(req.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
  if (!mt) {
    destroy();
    return false;
  }
  VkMemoryAllocateInfo mai{};
  mai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
  mai.allocationSize = req.size;
  mai.memoryTypeIndex = *mt;
  if (vkAllocateMemory(dev, &mai, nullptr, &atlas_memory_) != VK_SUCCESS ||
      vkBindImageMemory(dev, atlas_image_, atlas_memory_, 0) != VK_SUCCESS) {
    destroy();
    return false;
  }
  {
    Buffer staging = create_buffer(
        ctx, atlas.size(), VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, true);
    if (!staging.valid() || !staging.mapped) {
      destroy_buffer(ctx, staging);
      destroy();
      return false;
    }
    std::memcpy(staging.mapped, atlas.data(), atlas.size());
    const bool ok = ctx.immediate_submit([&](VkCommandBuffer cmd) {
      VkImageMemoryBarrier b{};
      b.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
      b.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
      b.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
      b.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
      b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
      b.image = atlas_image_;
      b.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
      b.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
      vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                           VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0, nullptr, 1, &b);
      VkBufferImageCopy region{};
      region.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
      region.imageExtent = {aw, ah, 1};
      vkCmdCopyBufferToImage(cmd, staging.handle, atlas_image_,
                             VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &region);
      b.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
      b.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
      b.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
      b.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
      vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT,
                           VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, 0, 0, nullptr, 0, nullptr, 1,
                           &b);
    });
    destroy_buffer(ctx, staging);
    if (!ok) {
      destroy();
      return false;
    }
  }
  VkImageViewCreateInfo vci{};
  vci.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
  vci.image = atlas_image_;
  vci.viewType = VK_IMAGE_VIEW_TYPE_2D;
  vci.format = VK_FORMAT_R8_UNORM;
  vci.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
  if (vkCreateImageView(dev, &vci, nullptr, &atlas_view_) != VK_SUCCESS) {
    destroy();
    return false;
  }
  VkSamplerCreateInfo sci{};
  sci.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
  sci.magFilter = VK_FILTER_NEAREST;
  sci.minFilter = VK_FILTER_NEAREST;
  sci.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
  sci.addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
  sci.addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
  sci.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
  if (vkCreateSampler(dev, &sci, nullptr, &sampler_) != VK_SUCCESS) {
    destroy();
    return false;
  }

  // ---- 描述符
  VkDescriptorSetLayoutBinding b0{};
  b0.binding = 0;
  b0.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
  b0.descriptorCount = 1;
  b0.stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT;
  VkDescriptorSetLayoutCreateInfo slci{};
  slci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
  slci.bindingCount = 1;
  slci.pBindings = &b0;
  if (vkCreateDescriptorSetLayout(dev, &slci, nullptr, &set_layout_) != VK_SUCCESS) {
    destroy();
    return false;
  }
  VkDescriptorPoolSize ps{VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1};
  VkDescriptorPoolCreateInfo pci{};
  pci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
  pci.maxSets = 1;
  pci.poolSizeCount = 1;
  pci.pPoolSizes = &ps;
  if (vkCreateDescriptorPool(dev, &pci, nullptr, &pool_) != VK_SUCCESS) {
    destroy();
    return false;
  }
  VkDescriptorSetAllocateInfo dsai{};
  dsai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
  dsai.descriptorPool = pool_;
  dsai.descriptorSetCount = 1;
  dsai.pSetLayouts = &set_layout_;
  if (vkAllocateDescriptorSets(dev, &dsai, &set_) != VK_SUCCESS) {
    destroy();
    return false;
  }
  VkDescriptorImageInfo dii{sampler_, atlas_view_, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
  VkWriteDescriptorSet w{};
  w.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
  w.dstSet = set_;
  w.dstBinding = 0;
  w.descriptorCount = 1;
  w.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
  w.pImageInfo = &dii;
  vkUpdateDescriptorSets(dev, 1, &w, 0, nullptr);

  // ---- 管线
  VkVertexInputBindingDescription vb{};
  vb.binding = 0;
  vb.stride = sizeof(HudVertexGpu);
  vb.inputRate = VK_VERTEX_INPUT_RATE_VERTEX;
  VkVertexInputAttributeDescription attrs[3]{};
  attrs[0] = {0, 0, VK_FORMAT_R32G32_SFLOAT, offsetof(HudVertexGpu, pos)};
  attrs[1] = {1, 0, VK_FORMAT_R32G32_SFLOAT, offsetof(HudVertexGpu, uv)};
  attrs[2] = {2, 0, VK_FORMAT_R32G32B32A32_SFLOAT, offsetof(HudVertexGpu, color)};
  VkPipelineVertexInputStateCreateInfo vis{};
  vis.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO;
  vis.vertexBindingDescriptionCount = 1;
  vis.pVertexBindingDescriptions = &vb;
  vis.vertexAttributeDescriptionCount = 3;
  vis.pVertexAttributeDescriptions = attrs;
  VkPipelineInputAssemblyStateCreateInfo ias{};
  ias.sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO;
  ias.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
  VkPipelineViewportStateCreateInfo vps{};
  vps.sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO;
  vps.viewportCount = 1;
  vps.scissorCount = 1;
  VkPipelineRasterizationStateCreateInfo rs{};
  rs.sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO;
  rs.polygonMode = VK_POLYGON_MODE_FILL;
  rs.cullMode = VK_CULL_MODE_NONE;
  rs.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE;
  rs.lineWidth = 1.0f;
  VkPipelineMultisampleStateCreateInfo ms{};
  ms.sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO;
  ms.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;
  VkPipelineColorBlendAttachmentState cba{};
  cba.blendEnable = VK_TRUE;
  cba.srcColorBlendFactor = VK_BLEND_FACTOR_SRC_ALPHA;
  cba.dstColorBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
  cba.colorBlendOp = VK_BLEND_OP_ADD;
  cba.srcAlphaBlendFactor = VK_BLEND_FACTOR_ONE;
  cba.dstAlphaBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
  cba.alphaBlendOp = VK_BLEND_OP_ADD;
  cba.colorWriteMask = 0xF;
  VkPipelineColorBlendStateCreateInfo cbs{};
  cbs.sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO;
  cbs.attachmentCount = 1;
  cbs.pAttachments = &cba;
  VkDynamicState dyn[2] = {VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR};
  VkPipelineDynamicStateCreateInfo ds{};
  ds.sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO;
  ds.dynamicStateCount = 2;
  ds.pDynamicStates = dyn;

  VkPipelineShaderStageCreateInfo stages[2]{};
  stages[0].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
  stages[0].stage = VK_SHADER_STAGE_VERTEX_BIT;
  stages[0].module = vert_;
  stages[0].pName = "main";
  stages[1] = stages[0];
  stages[1].stage = VK_SHADER_STAGE_FRAGMENT_BIT;
  stages[1].module = frag_;

  VkPushConstantRange pcr{};
  pcr.stageFlags = VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT;
  pcr.size = sizeof(HudPush);
  VkPipelineLayoutCreateInfo plci{};
  plci.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
  plci.setLayoutCount = 1;
  plci.pSetLayouts = &set_layout_;
  plci.pushConstantRangeCount = 1;
  plci.pPushConstantRanges = &pcr;
  if (vkCreatePipelineLayout(dev, &plci, nullptr, &layout_) != VK_SUCCESS) {
    destroy();
    return false;
  }

  VkGraphicsPipelineCreateInfo gp{};
  gp.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO;
  gp.stageCount = 2;
  gp.pStages = stages;
  gp.pVertexInputState = &vis;
  gp.pInputAssemblyState = &ias;
  gp.pViewportState = &vps;
  gp.pRasterizationState = &rs;
  gp.pMultisampleState = &ms;
  gp.pColorBlendState = &cbs;
  gp.pDynamicState = &ds;
  gp.layout = layout_;
  VkPipelineRenderingCreateInfoKHR dyn_ci{};
  dyn_ci.sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO_KHR;
  dyn_ci.colorAttachmentCount = 1;
  dyn_ci.pColorAttachmentFormats = &format_;
  gp.pNext = &dyn_ci;
  if (vkCreateGraphicsPipelines(dev, ctx.pipeline_cache(), 1, &gp, nullptr, &pipeline_) !=
      VK_SUCCESS) {
    std::fprintf(stderr, "[hud] pipeline creation failed\n");
    destroy();
    return false;
  }

  // ---- 每帧槽的满屏顶点缓冲
  const VkDeviceSize bytes = static_cast<VkDeviceSize>(kMaxHudVertices) * sizeof(HudVertexGpu);
  vbuffers_.assign(kMaxFramesInFlight, VK_NULL_HANDLE);
  vcounts_.assign(kMaxFramesInFlight, 0);
  owned_buffers_.reserve(kMaxFramesInFlight);
  for (uint32_t i = 0; i < kMaxFramesInFlight; ++i) {
    owned_buffers_.push_back(create_buffer(
        ctx, bytes, VK_BUFFER_USAGE_VERTEX_BUFFER_BIT,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, true));
    const Buffer& b = owned_buffers_.back();
    if (!b.valid() || !b.mapped) {
      destroy();
      return false;
    }
    vbuffers_[i] = b.handle;
  }
  initialized_ = true;
  ready_ = true;
  return true;
}

void HudVk::destroy() {
  ready_ = false;
  // init() 可能在任何一步失败；只有在已拿到有效设备时才允许销毁半成品。
  if (!initialized_ || !ctx_ || !ctx_->is_valid() || ctx_->device() == VK_NULL_HANDLE) return;
  initialized_ = false;
  VkDevice dev = ctx_->device();
  for (auto& b : owned_buffers_) destroy_buffer(*ctx_, b);
  owned_buffers_.clear();
  vbuffers_.clear();
  vcounts_.clear();
  if (pipeline_) vkDestroyPipeline(dev, pipeline_, nullptr);
  if (layout_) vkDestroyPipelineLayout(dev, layout_, nullptr);
  if (pool_) vkDestroyDescriptorPool(dev, pool_, nullptr);
  if (set_layout_) vkDestroyDescriptorSetLayout(dev, set_layout_, nullptr);
  if (sampler_) vkDestroySampler(dev, sampler_, nullptr);
  if (atlas_view_) vkDestroyImageView(dev, atlas_view_, nullptr);
  if (atlas_image_) vkDestroyImage(dev, atlas_image_, nullptr);
  if (atlas_memory_) vkFreeMemory(dev, atlas_memory_, nullptr);
  if (frag_) vkDestroyShaderModule(dev, frag_, nullptr);
  if (vert_) vkDestroyShaderModule(dev, vert_, nullptr);
  pipeline_ = VK_NULL_HANDLE;
  layout_ = VK_NULL_HANDLE;
  pool_ = VK_NULL_HANDLE;
  set_ = VK_NULL_HANDLE;
  set_layout_ = VK_NULL_HANDLE;
  sampler_ = VK_NULL_HANDLE;
  atlas_view_ = VK_NULL_HANDLE;
  atlas_image_ = VK_NULL_HANDLE;
  atlas_memory_ = VK_NULL_HANDLE;
  vert_ = VK_NULL_HANDLE;
  frag_ = VK_NULL_HANDLE;
  ready_ = false;
}

void HudVk::resize(uint32_t width, uint32_t height) {
  viewport_ = {width, height};
}

bool HudVk::upload(const HudVertexList& list) {
  if (!ready_ || vbuffers_.empty()) return false;

  // 每个帧槽一份缓冲：调用方按 frame_slot 轮转，record() 只写当前槽。
  cmds_ = HudPass::build_draw_list(list);
  pending_ = list;
  return true;
}

void HudVk::record(VkCommandBuffer cmd, uint32_t frame_slot) const {
  if (!ready_ || cmd == VK_NULL_HANDLE) return;
  if (pending_.vertices.empty() || frame_slot >= vbuffers_.size()) return;
  const size_t n = std::min<size_t>(pending_.vertices.size(), kMaxHudVertices);
  HudVertexGpu* dst = static_cast<HudVertexGpu*>(owned_buffers_[frame_slot].mapped);
  for (size_t i = 0; i < n; ++i) {
    const HudVertex& v = pending_.vertices[i];
    dst[i].pos[0] = v.x;
    dst[i].pos[1] = v.y;
    dst[i].uv[0] = v.u;
    dst[i].uv[1] = v.v;
    dst[i].color[0] = v.r;
    dst[i].color[1] = v.g;
    dst[i].color[2] = v.b;
    dst[i].color[3] = v.a;
  }
  float color_mode = 0.0f;
  switch (output_cs_) {
    case OutputColorSpace::SdrSrgb: color_mode = 1.0f; break;
    case OutputColorSpace::Hdr10Pq: color_mode = 2.0f; break;
    case OutputColorSpace::HdrScRgbLinear: color_mode = 3.0f; break;
    case OutputColorSpace::SdrUnorm:
    default: color_mode = 0.0f; break;
  }
  VkViewport vp{0.0f, 0.0f, static_cast<float>(viewport_.width),
                static_cast<float>(viewport_.height), 0.0f, 1.0f};
  VkRect2D sc{{0, 0}, viewport_};
  vkCmdSetViewport(cmd, 0, 1, &vp);
  vkCmdSetScissor(cmd, 0, 1, &sc);
  vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline_);
  VkDeviceSize off = 0;
  VkBuffer vb = owned_buffers_[frame_slot].handle;
  vkCmdBindVertexBuffers(cmd, 0, 1, &vb, &off);
  vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, layout_, 0, 1, &set_, 0, nullptr);
  for (const auto& c : cmds_) {
    if (c.vertex_count == 0) continue;
    HudPush pc{};
    pc.viewport[0] = static_cast<float>(viewport_.width);
    pc.viewport[1] = static_cast<float>(viewport_.height);
    pc.scale = static_cast<float>(scale_);
    pc.color_mode = color_mode;
    pc.paper_white = paper_white_nits_;
    vkCmdPushConstants(cmd, layout_, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT,
                       0, sizeof(HudPush), &pc);
    vkCmdDraw(cmd, c.vertex_count, 1, c.first_vertex, 0);
  }
}

}  // namespace vkpt::ui
