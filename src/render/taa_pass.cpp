// taa_pass.cpp — SVGF temporal accumulation + multi-pass À-Trous denoiser.
#include "render/taa_pass.hpp"

#include "render/accel_struct.hpp"  // resolve_shader_path()
#include "vk/buffer_image.hpp"
#include "vk/context.hpp"

#include <algorithm>
#include <cstdio>
#include <cstring>

namespace vkpt::render {
namespace {

constexpr VkFormat kFmt = VK_FORMAT_R16G16B16A16_SFLOAT;

struct TaaPush {
  float max_len;
  uint32_t reset;
};

struct AtrousPush {
  uint32_t width;
  uint32_t height;
  int32_t step_size;
  uint32_t pass_idx;
};

bool make_target(const Context& ctx, uint32_t w, uint32_t h, VkFormat fmt, VkImage& img,
                 VkDeviceMemory& mem, VkImageView& view) {
  const VkDevice dev = ctx.device();
  VkImageCreateInfo ici{};
  ici.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
  ici.imageType = VK_IMAGE_TYPE_2D;
  ici.format = fmt;
  ici.extent = {w, h, 1};
  ici.mipLevels = 1;
  ici.arrayLayers = 1;
  ici.samples = VK_SAMPLE_COUNT_1_BIT;
  ici.tiling = VK_IMAGE_TILING_OPTIMAL;
  ici.usage = VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
              VK_IMAGE_USAGE_SAMPLED_BIT;
  if (vkCreateImage(dev, &ici, nullptr, &img) != VK_SUCCESS) return false;
  VkMemoryRequirements req{};
  vkGetImageMemoryRequirements(dev, img, &req);
  VkMemoryAllocateInfo ai{};
  ai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
  ai.allocationSize = req.size;
  const auto mt = ctx.find_memory_type(req.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
  if (!mt) {
    vkDestroyImage(dev, img, nullptr);
    img = VK_NULL_HANDLE;
    return false;
  }
  ai.memoryTypeIndex = *mt;
  if (vkAllocateMemory(dev, &ai, nullptr, &mem) != VK_SUCCESS) {
    vkDestroyImage(dev, img, nullptr);
    img = VK_NULL_HANDLE;
    return false;
  }
  vkBindImageMemory(dev, img, mem, 0);
  VkImageViewCreateInfo vci{};
  vci.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
  vci.image = img;
  vci.viewType = VK_IMAGE_VIEW_TYPE_2D;
  vci.format = fmt;
  vci.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
  if (vkCreateImageView(dev, &vci, nullptr, &view) != VK_SUCCESS) return false;
  return true;
}

}  // namespace

TaaPass::~TaaPass() { destroy(); }

bool TaaPass::init(const Context& ctx, uint32_t w, uint32_t h) {
  destroy();
  ctx_ = &ctx;
  if (!ctx.is_valid()) return false;
  for (int s = 0; s < 2; ++s) {
    for (int a = 0; a < 4; ++a) {
      const VkFormat fmt = (a == 2) ? VK_FORMAT_R32G32B32A32_SFLOAT : kFmt;
      if (!make_target(ctx, w, h, fmt, hist_[s].images[a], hist_[s].mem[a], hist_[s].views[a])) {
        destroy();
        return false;
      }
    }
  }
  if (!make_target(ctx, 1, 1, kFmt, zero_img_, zero_mem_, zero_view_)) {
    destroy();
    return false;
  }

  ImageCreateDesc adesc{};
  adesc.width = std::max(1u, w);
  adesc.height = std::max(1u, h);
  adesc.mip_levels = 1;
  adesc.format = kFmt;
  adesc.usage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT |
                VK_IMAGE_USAGE_TRANSFER_DST_BIT;
  for (int i = 0; i < 2; ++i) {
    atrous_diff_[i] = create_image_2d(ctx, adesc);
    atrous_spec_[i] = create_image_2d(ctx, adesc);
    if (!atrous_diff_[i].valid() || !atrous_spec_[i].valid()) {
      destroy();
      return false;
    }
  }

  // Transition UNDEFINED -> GENERAL before clearing targets.
  const VkClearColorValue black{};
  const VkImageSubresourceRange r{VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
  const bool ok = ctx.immediate_submit([&](VkCommandBuffer cmd) {
    for (int s = 0; s < 2; ++s) {
      for (int a = 0; a < 4; ++a) {
        cmd_transition_image(cmd, hist_[s].images[a], VK_IMAGE_ASPECT_COLOR_BIT,
                             VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL, 0, 1);
        vkCmdClearColorImage(cmd, hist_[s].images[a], VK_IMAGE_LAYOUT_GENERAL, &black, 1, &r);
      }
      cmd_transition_image(cmd, atrous_diff_[s].handle, VK_IMAGE_ASPECT_COLOR_BIT,
                           VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL, 0, 1);
      vkCmdClearColorImage(cmd, atrous_diff_[s].handle, VK_IMAGE_LAYOUT_GENERAL, &black, 1, &r);
      atrous_diff_[s].layout = VK_IMAGE_LAYOUT_GENERAL;
      cmd_transition_image(cmd, atrous_spec_[s].handle, VK_IMAGE_ASPECT_COLOR_BIT,
                           VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL, 0, 1);
      vkCmdClearColorImage(cmd, atrous_spec_[s].handle, VK_IMAGE_LAYOUT_GENERAL, &black, 1, &r);
      atrous_spec_[s].layout = VK_IMAGE_LAYOUT_GENERAL;
    }
    cmd_transition_image(cmd, zero_img_, VK_IMAGE_ASPECT_COLOR_BIT,
                         VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL, 0, 1);
    vkCmdClearColorImage(cmd, zero_img_, VK_IMAGE_LAYOUT_GENERAL, &black, 1, &r);
  });
  if (!ok) {
    destroy();
    return false;
  }

  VkSamplerCreateInfo sci{};
  sci.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
  sci.magFilter = VK_FILTER_NEAREST;
  sci.minFilter = VK_FILTER_NEAREST;
  sci.addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
  sci.addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
  sci.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
  if (vkCreateSampler(ctx.device(), &sci, nullptr, &sampler_) != VK_SUCCESS) {
    destroy();
    return false;
  }
  if (!build_pipeline(ctx)) {
    destroy();
    return false;
  }
  atrous_ready_ = build_atrous_pipeline(ctx);
  ready_ = true;
  return true;
}

void TaaPass::destroy() {
  if (!ctx_) return;
  if (ctx_->is_valid()) {
    const VkDevice dev = ctx_->device();
    if (atrous_pipeline_ != VK_NULL_HANDLE) vkDestroyPipeline(dev, atrous_pipeline_, nullptr);
    if (atrous_layout_ != VK_NULL_HANDLE) vkDestroyPipelineLayout(dev, atrous_layout_, nullptr);
    if (atrous_pool_ != VK_NULL_HANDLE) vkDestroyDescriptorPool(dev, atrous_pool_, nullptr);
    if (atrous_set_layout_ != VK_NULL_HANDLE) vkDestroyDescriptorSetLayout(dev, atrous_set_layout_, nullptr);
    if (atrous_comp_ != VK_NULL_HANDLE) vkDestroyShaderModule(dev, atrous_comp_, nullptr);
    if (pipeline_ != VK_NULL_HANDLE) vkDestroyPipeline(dev, pipeline_, nullptr);
    if (layout_ != VK_NULL_HANDLE) vkDestroyPipelineLayout(dev, layout_, nullptr);
    if (pool_ != VK_NULL_HANDLE) vkDestroyDescriptorPool(dev, pool_, nullptr);
    if (set_layout_ != VK_NULL_HANDLE) vkDestroyDescriptorSetLayout(dev, set_layout_, nullptr);
    if (vert_ != VK_NULL_HANDLE) vkDestroyShaderModule(dev, vert_, nullptr);
    if (frag_ != VK_NULL_HANDLE) vkDestroyShaderModule(dev, frag_, nullptr);
    for (int s = 0; s < 2; ++s) {
      destroy_image(*ctx_, atrous_diff_[s]);
      destroy_image(*ctx_, atrous_spec_[s]);
      atrous_diff_[s] = Image{};
      atrous_spec_[s] = Image{};
      for (int a = 0; a < 4; ++a) {
        if (hist_[s].views[a]) vkDestroyImageView(dev, hist_[s].views[a], nullptr);
        if (hist_[s].images[a]) vkDestroyImage(dev, hist_[s].images[a], nullptr);
        if (hist_[s].mem[a]) vkFreeMemory(dev, hist_[s].mem[a], nullptr);
        hist_[s].views[a] = VK_NULL_HANDLE;
        hist_[s].images[a] = VK_NULL_HANDLE;
        hist_[s].mem[a] = VK_NULL_HANDLE;
      }
      for (int d = 0; d < 2; ++d) {
        sets_atrous_init_[s][d] = VK_NULL_HANDLE;
        sets_atrous_ping_[s][d] = VK_NULL_HANDLE;
      }
    }
    if (zero_view_) vkDestroyImageView(dev, zero_view_, nullptr);
    if (zero_img_) vkDestroyImage(dev, zero_img_, nullptr);
    if (zero_mem_) vkFreeMemory(dev, zero_mem_, nullptr);
    if (sampler_) vkDestroySampler(dev, sampler_, nullptr);
  }
  atrous_pipeline_ = VK_NULL_HANDLE;
  atrous_layout_ = VK_NULL_HANDLE;
  atrous_pool_ = VK_NULL_HANDLE;
  atrous_set_layout_ = VK_NULL_HANDLE;
  atrous_comp_ = VK_NULL_HANDLE;
  atrous_ready_ = false;
  pipeline_ = VK_NULL_HANDLE;
  layout_ = VK_NULL_HANDLE;
  pool_ = VK_NULL_HANDLE;
  set_layout_ = VK_NULL_HANDLE;
  sets_[0] = VK_NULL_HANDLE;
  sets_[1] = VK_NULL_HANDLE;
  vert_ = VK_NULL_HANDLE;
  frag_ = VK_NULL_HANDLE;
  zero_view_ = VK_NULL_HANDLE;
  zero_img_ = VK_NULL_HANDLE;
  zero_mem_ = VK_NULL_HANDLE;
  sampler_ = VK_NULL_HANDLE;
  ctx_ = nullptr;
  ready_ = false;
}

VkImageView TaaPass::hist_view(uint32_t set, uint32_t att) const {
  return (set < 2 && att < 4) ? hist_[set].views[att] : VK_NULL_HANDLE;
}

VkImageView TaaPass::zero_view() const { return zero_view_; }

bool TaaPass::build_pipeline(const Context& ctx) {
  const VkDevice dev = ctx.device();
  vert_ = ctx.load_shader_module_file(resolve_shader_path("composite.vert.spv"));
  frag_ = ctx.load_shader_module_file(resolve_shader_path("taa.frag.spv"));
  if (!vert_ || !frag_) return false;

  VkDescriptorSetLayoutBinding dl[10]{};
  for (int i = 0; i < 10; ++i) {
    dl[i].binding = static_cast<uint32_t>(i);
    dl[i].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    dl[i].descriptorCount = 1;
    dl[i].stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT;
  }
  VkDescriptorSetLayoutCreateInfo slci{};
  slci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
  slci.bindingCount = 10;
  slci.pBindings = dl;
  if (vkCreateDescriptorSetLayout(dev, &slci, nullptr, &set_layout_) != VK_SUCCESS) return false;

  VkPushConstantRange pcr{};
  pcr.stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT;
  pcr.offset = 0;
  pcr.size = sizeof(TaaPush);
  VkPipelineLayoutCreateInfo plci{};
  plci.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
  plci.setLayoutCount = 1;
  plci.pSetLayouts = &set_layout_;
  plci.pushConstantRangeCount = 1;
  plci.pPushConstantRanges = &pcr;
  if (vkCreatePipelineLayout(dev, &plci, nullptr, &layout_) != VK_SUCCESS) return false;

  VkDescriptorPoolSize dps{};
  dps.type = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
  dps.descriptorCount = 20;
  VkDescriptorPoolCreateInfo dpci{};
  dpci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
  dpci.maxSets = 2;
  dpci.poolSizeCount = 1;
  dpci.pPoolSizes = &dps;
  if (vkCreateDescriptorPool(dev, &dpci, nullptr, &pool_) != VK_SUCCESS) return false;

  VkDescriptorSetLayout layouts[2] = {set_layout_, set_layout_};
  VkDescriptorSetAllocateInfo dsai{};
  dsai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
  dsai.descriptorPool = pool_;
  dsai.descriptorSetCount = 2;
  dsai.pSetLayouts = layouts;
  if (vkAllocateDescriptorSets(dev, &dsai, sets_) != VK_SUCCESS) return false;

  VkPipelineShaderStageCreateInfo st[2]{};
  st[0].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
  st[0].stage = VK_SHADER_STAGE_VERTEX_BIT;
  st[0].module = vert_;
  st[0].pName = "main";
  st[1].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
  st[1].stage = VK_SHADER_STAGE_FRAGMENT_BIT;
  st[1].module = frag_;
  st[1].pName = "main";
  VkPipelineVertexInputStateCreateInfo vis{};
  vis.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO;
  VkPipelineInputAssemblyStateCreateInfo ias{};
  ias.sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO;
  ias.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
  VkDynamicState dsv[2] = {VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR};
  VkPipelineDynamicStateCreateInfo dsci{};
  dsci.sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO;
  dsci.dynamicStateCount = 2;
  dsci.pDynamicStates = dsv;
  VkPipelineViewportStateCreateInfo vps{};
  vps.sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO;
  vps.viewportCount = 1;
  vps.scissorCount = 1;
  VkPipelineRasterizationStateCreateInfo rps{};
  rps.sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO;
  rps.polygonMode = VK_POLYGON_MODE_FILL;
  rps.cullMode = VK_CULL_MODE_NONE;
  rps.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE;
  rps.lineWidth = 1.0f;
  VkPipelineMultisampleStateCreateInfo msp{};
  msp.sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO;
  msp.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;
  VkPipelineColorBlendAttachmentState cba[4]{};
  for (int i = 0; i < 4; ++i) {
    cba[i].colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT |
                            VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT;
  }
  VkPipelineColorBlendStateCreateInfo cbci{};
  cbci.sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO;
  cbci.logicOpEnable = VK_FALSE;
  cbci.attachmentCount = 4;
  cbci.pAttachments = cba;
  VkGraphicsPipelineCreateInfo gpci{};
  gpci.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO;
  gpci.stageCount = 2;
  gpci.pStages = st;
  gpci.pVertexInputState = &vis;
  gpci.pInputAssemblyState = &ias;
  gpci.pViewportState = &vps;
  gpci.pRasterizationState = &rps;
  gpci.pMultisampleState = &msp;
  gpci.pColorBlendState = &cbci;
  gpci.pDynamicState = &dsci;
  gpci.layout = layout_;
  VkFormat fmts[4] = {kFmt, kFmt, VK_FORMAT_R32G32B32A32_SFLOAT, kFmt};
  VkPipelineRenderingCreateInfoKHR prci{};
  prci.sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO_KHR;
  prci.colorAttachmentCount = 4;
  prci.pColorAttachmentFormats = fmts;
  gpci.pNext = &prci;
  if (vkCreateGraphicsPipelines(dev, ctx.pipeline_cache(), 1, &gpci, nullptr, &pipeline_) !=
      VK_SUCCESS) {
    return false;
  }
  return true;
}

bool TaaPass::build_atrous_pipeline(const Context& ctx) {
  const VkDevice dev = ctx.device();
  atrous_comp_ = ctx.load_shader_module_file(resolve_shader_path("svgf_atrous.comp.spv"));
  if (atrous_comp_ == VK_NULL_HANDLE) {
    std::fprintf(stderr, "[taa] svgf_atrous.comp.spv missing; SVGF À-Trous disabled\n");
    return false;
  }

  VkDescriptorSetLayoutBinding ab[8]{};
  for (uint32_t i = 0; i < 6; ++i) {
    ab[i] = {i, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
  }
  ab[6] = {6, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
  ab[7] = {7, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
  VkDescriptorSetLayoutCreateInfo dlci{};
  dlci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
  dlci.bindingCount = 8;
  dlci.pBindings = ab;
  if (vkCreateDescriptorSetLayout(dev, &dlci, nullptr, &atrous_set_layout_) != VK_SUCCESS) {
    return false;
  }

  VkPushConstantRange pcr{VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(AtrousPush)};
  VkPipelineLayoutCreateInfo plci{};
  plci.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
  plci.setLayoutCount = 1;
  plci.pSetLayouts = &atrous_set_layout_;
  plci.pushConstantRangeCount = 1;
  plci.pPushConstantRanges = &pcr;
  if (vkCreatePipelineLayout(dev, &plci, nullptr, &atrous_layout_) != VK_SUCCESS) return false;

  VkDescriptorPoolSize ps[2]{
      {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 48},
      {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 16},
  };
  VkDescriptorPoolCreateInfo dpci{};
  dpci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
  dpci.maxSets = 8;
  dpci.poolSizeCount = 2;
  dpci.pPoolSizes = ps;
  if (vkCreateDescriptorPool(dev, &dpci, nullptr, &atrous_pool_) != VK_SUCCESS) return false;

  VkDescriptorSetLayout layouts[8] = {
      atrous_set_layout_, atrous_set_layout_, atrous_set_layout_, atrous_set_layout_,
      atrous_set_layout_, atrous_set_layout_, atrous_set_layout_, atrous_set_layout_,
  };
  VkDescriptorSet alloc[8]{};
  VkDescriptorSetAllocateInfo dsai{};
  dsai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
  dsai.descriptorPool = atrous_pool_;
  dsai.descriptorSetCount = 8;
  dsai.pSetLayouts = layouts;
  if (vkAllocateDescriptorSets(dev, &dsai, alloc) != VK_SUCCESS) return false;
  for (int i = 0; i < 4; ++i) {
    sets_atrous_init_[i / 2][i % 2] = alloc[i];
    sets_atrous_ping_[i / 2][i % 2] = alloc[4 + i];
  }

  VkComputePipelineCreateInfo cpci{};
  cpci.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
  cpci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
  cpci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
  cpci.stage.module = atrous_comp_;
  cpci.stage.pName = "main";
  cpci.layout = atrous_layout_;
  return vkCreateComputePipelines(dev, ctx.pipeline_cache(), 1, &cpci, nullptr,
                                  &atrous_pipeline_) == VK_SUCCESS;
}

void TaaPass::update_descriptors(const TaaInputs& in) {
  if (!ready_ || !ctx_ || !ctx_->is_valid()) return;
  for (uint32_t src = 0; src < 2u; ++src) {
    VkDescriptorImageInfo di[10];
    for (int i = 0; i < 6; ++i) {
      di[i] = VkDescriptorImageInfo{sampler_, in.cur[i], VK_IMAGE_LAYOUT_GENERAL};
    }
    for (int a = 0; a < 4; ++a) {
      di[6 + a] = VkDescriptorImageInfo{sampler_, hist_[src].views[a], VK_IMAGE_LAYOUT_GENERAL};
    }
    VkWriteDescriptorSet ws{};
    ws.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    ws.dstSet = sets_[src];
    ws.dstBinding = 0;
    ws.dstArrayElement = 0;
    ws.descriptorCount = 10;
    ws.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    ws.pImageInfo = di;
    vkUpdateDescriptorSets(ctx_->device(), 1, &ws, 0, nullptr);
  }

  if (atrous_ready_) {
    const VkImageView alb_v = in.albedo ? in.albedo : zero_view_;
    for (uint32_t taa_dst = 0; taa_dst < 2u; ++taa_dst) {
      for (uint32_t out_slot = 0; out_slot < 2u; ++out_slot) {
        auto write_atrous_set = [&](VkDescriptorSet set, VkImageView in_diff, VkImageView in_spec) {
          VkDescriptorImageInfo ii[8]{
              {sampler_, in_diff, VK_IMAGE_LAYOUT_GENERAL},
              {sampler_, in_spec, VK_IMAGE_LAYOUT_GENERAL},
              {sampler_, hist_[taa_dst].views[1], VK_IMAGE_LAYOUT_GENERAL},
              {sampler_, hist_[taa_dst].views[2], VK_IMAGE_LAYOUT_GENERAL},
              {sampler_, alb_v, VK_IMAGE_LAYOUT_GENERAL},
              {sampler_, hist_[taa_dst].views[3], VK_IMAGE_LAYOUT_GENERAL},
              {VK_NULL_HANDLE, atrous_diff_[out_slot].view, VK_IMAGE_LAYOUT_GENERAL},
              {VK_NULL_HANDLE, atrous_spec_[out_slot].view, VK_IMAGE_LAYOUT_GENERAL},
          };
          VkWriteDescriptorSet ws[2]{};
          ws[0] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, set, 0, 0, 6,
                   VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &ii[0], nullptr, nullptr};
          ws[1] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, set, 6, 0, 2,
                   VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &ii[6], nullptr, nullptr};
          vkUpdateDescriptorSets(ctx_->device(), 2, ws, 0, nullptr);
        };
        const uint32_t in_slot = 1u - out_slot;
        write_atrous_set(sets_atrous_init_[taa_dst][out_slot], hist_[taa_dst].views[0],
                         hist_[taa_dst].views[1]);
        write_atrous_set(sets_atrous_ping_[taa_dst][out_slot], atrous_diff_[in_slot].view,
                         atrous_spec_[in_slot].view);
      }
    }
  }
}

void TaaPass::record(VkCommandBuffer cmd, uint32_t src_set, uint32_t dst_set,
                     uint32_t w, uint32_t h, float max_len, bool reset) {
  if (!ready_ || cmd == VK_NULL_HANDLE) return;
  const uint32_t s_idx = src_set & 1u;
  const uint32_t d_idx = dst_set & 1u;

  const TaaPush push{max_len, reset ? 1u : 0u};
  vkCmdPushConstants(cmd, layout_, VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(push), &push);

  VkRenderingAttachmentInfo ra[4]{};
  for (int a = 0; a < 4; ++a) {
    ra[a].sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
    ra[a].imageView = hist_[d_idx].views[a];
    ra[a].imageLayout = VK_IMAGE_LAYOUT_GENERAL;
    ra[a].loadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
    ra[a].storeOp = VK_ATTACHMENT_STORE_OP_STORE;
  }
  VkRenderingInfo ri{};
  ri.sType = VK_STRUCTURE_TYPE_RENDERING_INFO;
  ri.renderArea = {{0, 0}, {static_cast<uint32_t>(w), static_cast<uint32_t>(h)}};
  ri.layerCount = 1;
  ri.colorAttachmentCount = 4;
  ri.pColorAttachments = ra;
  vkCmdBeginRendering(cmd, &ri);
  const VkViewport vp{0.0f, 0.0f, static_cast<float>(w), static_cast<float>(h), 0.0f, 1.0f};
  const VkRect2D sc{{0, 0}, {w, h}};
  vkCmdSetViewport(cmd, 0, 1, &vp);
  vkCmdSetScissor(cmd, 0, 1, &sc);
  vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline_);
  vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, layout_, 0, 1, &sets_[s_idx], 0,
                          nullptr);
  vkCmdDraw(cmd, 3, 1, 0, 0);
  vkCmdEndRendering(cmd);
}

void TaaPass::record_atrous(VkCommandBuffer cmd, uint32_t dst_set,
                            uint32_t w, uint32_t h, uint32_t iterations) {
  if (!atrous_ready_ || cmd == VK_NULL_HANDLE || iterations == 0u) return;
  const uint32_t d_idx = dst_set & 1u;
  const uint32_t n_passes = std::clamp(iterations, 1u, 5u);
  const uint32_t gx = (w + 7u) / 8u;
  const uint32_t gy = (h + 7u) / 8u;

  cmd_memory_barrier(cmd, VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
                     VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                     VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT);

  vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, atrous_pipeline_);
  for (uint32_t i = 0u; i < n_passes; ++i) {
    const uint32_t dst_slot = (n_passes - 1u - i) & 1u;
    VkDescriptorSet ds = (i == 0u) ? sets_atrous_init_[d_idx][dst_slot]
                                   : sets_atrous_ping_[d_idx][dst_slot];
    const AtrousPush push{w, h, 1 << i, i};
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, atrous_layout_, 0, 1, &ds, 0,
                            nullptr);
    vkCmdPushConstants(cmd, atrous_layout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(push), &push);
    vkCmdDispatch(cmd, gx, gy, 1u);
    if (i + 1u < n_passes) {
      cmd_memory_barrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                         VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                         VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT);
    }
  }
}

}  // namespace vkpt::render
