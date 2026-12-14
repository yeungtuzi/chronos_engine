#include "render/primary_pass.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>

namespace vkpt::render {
namespace {

VkAttachmentDescription color_attachment(VkFormat fmt, VkImageLayout final_layout) {
  VkAttachmentDescription att{};
  att.format = fmt;
  att.samples = VK_SAMPLE_COUNT_1_BIT;
  att.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
  att.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
  att.stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
  att.stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
  att.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
  att.finalLayout = final_layout;
  return att;
}

VkAttachmentDescription depth_attachment(VkFormat fmt) {
  VkAttachmentDescription att{};
  att.format = fmt;
  att.samples = VK_SAMPLE_COUNT_1_BIT;
  att.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
  att.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
  att.stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
  att.stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
  att.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
  att.finalLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
  return att;
}

VkPipeline create_graphics_pipeline(const Context& ctx,
                                    VkRenderPass rp,
                                    VkPipelineLayout layout,
                                    VkShaderModule vert,
                                    VkShaderModule frag,
                                    uint32_t color_count,
                                    VkCullModeFlags cull_mode) {
  std::array<VkPipelineShaderStageCreateInfo, 2> stages{};
  stages[0].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
  stages[0].stage = VK_SHADER_STAGE_VERTEX_BIT;
  stages[0].module = vert;
  stages[0].pName = "main";
  stages[1].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
  stages[1].stage = VK_SHADER_STAGE_FRAGMENT_BIT;
  stages[1].module = frag;
  stages[1].pName = "main";

  VkVertexInputBindingDescription binding{};
  binding.binding = 0;
  binding.stride = sizeof(shared::Vertex);
  binding.inputRate = VK_VERTEX_INPUT_RATE_VERTEX;

  std::array<VkVertexInputAttributeDescription, 3> attrs{};
  attrs[0] = {0, 0, VK_FORMAT_R32G32B32A32_SFLOAT, 0};
  attrs[1] = {1, 0, VK_FORMAT_R32G32B32A32_SFLOAT, 16};
  attrs[2] = {2, 0, VK_FORMAT_R32G32B32A32_SFLOAT, 32};

  VkPipelineVertexInputStateCreateInfo vi{};
  vi.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO;
  vi.vertexBindingDescriptionCount = 1;
  vi.pVertexBindingDescriptions = &binding;
  vi.vertexAttributeDescriptionCount = static_cast<uint32_t>(attrs.size());
  vi.pVertexAttributeDescriptions = attrs.data();

  VkPipelineInputAssemblyStateCreateInfo ia{};
  ia.sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO;
  ia.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;

  VkPipelineViewportStateCreateInfo vp{};
  vp.sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO;
  vp.viewportCount = 1;
  vp.scissorCount = 1;

  VkPipelineRasterizationStateCreateInfo rs{};
  rs.sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO;
  rs.polygonMode = VK_POLYGON_MODE_FILL;
  rs.cullMode = cull_mode;
  rs.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE;
  rs.lineWidth = 1.0f;

  VkPipelineMultisampleStateCreateInfo ms{};
  ms.sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO;
  ms.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;

  VkPipelineDepthStencilStateCreateInfo ds{};
  ds.sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO;
  ds.depthTestEnable = VK_TRUE;
  ds.depthWriteEnable = VK_TRUE;
  ds.depthCompareOp = VK_COMPARE_OP_LESS;

  std::vector<VkPipelineColorBlendAttachmentState> blends(color_count);
  for (auto& b : blends) {
    b.colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT |
                       VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT;
  }

  VkPipelineColorBlendStateCreateInfo cb{};
  cb.sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO;
  cb.attachmentCount = color_count;
  cb.pAttachments = blends.data();

  std::array<VkDynamicState, 2> dyn_states{VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR};
  VkPipelineDynamicStateCreateInfo dyn{};
  dyn.sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO;
  dyn.dynamicStateCount = static_cast<uint32_t>(dyn_states.size());
  dyn.pDynamicStates = dyn_states.data();

  VkGraphicsPipelineCreateInfo pci{};
  pci.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO;
  pci.stageCount = static_cast<uint32_t>(stages.size());
  pci.pStages = stages.data();
  pci.pVertexInputState = &vi;
  pci.pInputAssemblyState = &ia;
  pci.pViewportState = &vp;
  pci.pRasterizationState = &rs;
  pci.pMultisampleState = &ms;
  pci.pDepthStencilState = &ds;
  pci.pColorBlendState = &cb;
  pci.pDynamicState = &dyn;
  pci.layout = layout;
  pci.renderPass = rp;
  pci.subpass = 0;

  VkPipeline pipe = VK_NULL_HANDLE;
  if (vkCreateGraphicsPipelines(ctx.device(), ctx.pipeline_cache(), 1, &pci, nullptr, &pipe) !=
      VK_SUCCESS) {
    return VK_NULL_HANDLE;
  }
  return pipe;
}

}  // namespace

PrimaryPass::~PrimaryPass() { destroy(); }

bool PrimaryPass::init(const Context& ctx,
                       uint32_t internal_w,
                       uint32_t internal_h,
                       const AccelStruct& accel,
                       const Buffer& frame_ubo) {
  destroy();
  ctx_ = &ctx;
  width_ = std::max(1u, internal_w);
  height_ = std::max(1u, internal_h);

  const std::array<const char*, 4> required_shaders{
      "gbuffer.vert.spv",
      "gbuffer.frag.spv",
      "forward_primary.vert.spv",
      "forward_primary.frag.spv",
  };
  for (const char* name : required_shaders) {
    const std::string p = resolve_shader_path(name);
    size_t bytes = 0;
    if (!verify_spirv_file(p, &bytes)) {
      std::fprintf(stderr, "[primary] missing or invalid SPIR-V: %s\n", p.c_str());
      return false;
    }
  }

  if (!ctx.is_valid()) {
    initialized_ = true;
    std::printf("[primary] null-device ready (%ux%u, Deferred+Forward SPIR-V verified)\n",
                width_, height_);
    return true;
  }

  point_sampler_ = create_sampler(ctx, VK_FILTER_NEAREST, VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
                                  1.0f, 0.0f, 0.0f);
  if (point_sampler_ == VK_NULL_HANDLE || !create_targets(width_, height_) ||
      !create_render_passes() || !create_framebuffers() ||
      !create_descriptor_layout_and_pool() || !create_pipelines() ||
      !update_descriptors(accel, frame_ubo)) {
    destroy();
    return false;
  }

  initialized_ = true;
  std::printf("[primary] GPU render passes initialized (%ux%u)\n", width_, height_);
  return true;
}

bool PrimaryPass::create_targets(uint32_t w, uint32_t h) {
  const VkImageUsageFlags color_usage =
      VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;

  auto make_color = [&](VkFormat fmt) {
    ImageCreateDesc d{};
    d.width = w;
    d.height = h;
    d.mip_levels = 1;
    d.format = fmt;
    d.usage = color_usage;
    d.aspect = VK_IMAGE_ASPECT_COLOR_BIT;
    return create_image_2d(*ctx_, d);
  };

  targets_.world_pos_depth = make_color(VK_FORMAT_R32G32B32A32_SFLOAT);
  targets_.oct_normal = make_color(VK_FORMAT_R16G16_SFLOAT);
  targets_.albedo_metallic = make_color(VK_FORMAT_R16G16B16A16_SFLOAT);
  targets_.rough_emissive = make_color(VK_FORMAT_R16G16B16A16_SFLOAT);
  targets_.motion_vector = make_color(VK_FORMAT_R16G16_SFLOAT);
  targets_.forward_radiance = make_color(VK_FORMAT_R16G16B16A16_SFLOAT);

  ImageCreateDesc depth_desc{};
  depth_desc.width = w;
  depth_desc.height = h;
  depth_desc.mip_levels = 1;
  depth_desc.format = VK_FORMAT_D32_SFLOAT;
  depth_desc.usage = VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT;
  depth_desc.aspect = VK_IMAGE_ASPECT_DEPTH_BIT;
  targets_.depth = create_image_2d(*ctx_, depth_desc);

  if (!targets_.world_pos_depth.valid() || !targets_.oct_normal.valid() ||
      !targets_.albedo_metallic.valid() || !targets_.rough_emissive.valid() ||
      !targets_.motion_vector.valid() || !targets_.forward_radiance.valid() ||
      !targets_.depth.valid()) {
    return false;
  }

  // Transition unused targets initially so set 1 descriptors are always valid in either mode.
  return ctx_->immediate_submit([&](VkCommandBuffer cmd) {
    cmd_transition_image(cmd, targets_.world_pos_depth, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
    cmd_transition_image(cmd, targets_.oct_normal, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
    cmd_transition_image(cmd, targets_.albedo_metallic, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
    cmd_transition_image(cmd, targets_.rough_emissive, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
    cmd_transition_image(cmd, targets_.motion_vector, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
    cmd_transition_image(cmd, targets_.forward_radiance, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
  });
}

void PrimaryPass::destroy_targets() {
  if (ctx_ && ctx_->is_valid()) {
    destroy_image(*ctx_, targets_.world_pos_depth);
    destroy_image(*ctx_, targets_.oct_normal);
    destroy_image(*ctx_, targets_.albedo_metallic);
    destroy_image(*ctx_, targets_.rough_emissive);
    destroy_image(*ctx_, targets_.motion_vector);
    destroy_image(*ctx_, targets_.forward_radiance);
    destroy_image(*ctx_, targets_.depth);
  }
  targets_ = GBufferTargets{};
}

bool PrimaryPass::create_render_passes() {
  // Deferred: 5 MRT color + 1 depth
  {
    std::array<VkAttachmentDescription, 6> atts{
        color_attachment(VK_FORMAT_R32G32B32A32_SFLOAT, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL),
        color_attachment(VK_FORMAT_R16G16_SFLOAT, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL),
        color_attachment(VK_FORMAT_R16G16B16A16_SFLOAT, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL),
        color_attachment(VK_FORMAT_R16G16B16A16_SFLOAT, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL),
        color_attachment(VK_FORMAT_R16G16_SFLOAT, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL),
        depth_attachment(VK_FORMAT_D32_SFLOAT),
    };
    std::array<VkAttachmentReference, 5> color_refs{};
    for (uint32_t i = 0; i < 5; ++i) {
      color_refs[i] = {i, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL};
    }
    VkAttachmentReference depth_ref{5, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL};

    VkSubpassDescription subpass{};
    subpass.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
    subpass.colorAttachmentCount = 5;
    subpass.pColorAttachments = color_refs.data();
    subpass.pDepthStencilAttachment = &depth_ref;

    VkSubpassDependency dep{};
    dep.srcSubpass = 0;
    dep.dstSubpass = VK_SUBPASS_EXTERNAL;
    dep.srcStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
    dep.dstStageMask = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
    dep.srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
    dep.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;

    VkRenderPassCreateInfo rpci{};
    rpci.sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO;
    rpci.attachmentCount = static_cast<uint32_t>(atts.size());
    rpci.pAttachments = atts.data();
    rpci.subpassCount = 1;
    rpci.pSubpasses = &subpass;
    rpci.dependencyCount = 1;
    rpci.pDependencies = &dep;
    if (vkCreateRenderPass(ctx_->device(), &rpci, nullptr, &deferred_rp_) != VK_SUCCESS) {
      return false;
    }
  }

  // Forward: 2 MRT color + 1 depth
  {
    std::array<VkAttachmentDescription, 3> atts{
        color_attachment(VK_FORMAT_R16G16B16A16_SFLOAT, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL),
        color_attachment(VK_FORMAT_R16G16_SFLOAT, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL),
        depth_attachment(VK_FORMAT_D32_SFLOAT),
    };
    std::array<VkAttachmentReference, 2> color_refs{
        VkAttachmentReference{0, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL},
        VkAttachmentReference{1, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL},
    };
    VkAttachmentReference depth_ref{2, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL};

    VkSubpassDescription subpass{};
    subpass.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
    subpass.colorAttachmentCount = 2;
    subpass.pColorAttachments = color_refs.data();
    subpass.pDepthStencilAttachment = &depth_ref;

    VkSubpassDependency dep{};
    dep.srcSubpass = 0;
    dep.dstSubpass = VK_SUBPASS_EXTERNAL;
    dep.srcStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
    dep.dstStageMask = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
    dep.srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
    dep.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;

    VkRenderPassCreateInfo rpci{};
    rpci.sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO;
    rpci.attachmentCount = static_cast<uint32_t>(atts.size());
    rpci.pAttachments = atts.data();
    rpci.subpassCount = 1;
    rpci.pSubpasses = &subpass;
    rpci.dependencyCount = 1;
    rpci.pDependencies = &dep;
    if (vkCreateRenderPass(ctx_->device(), &rpci, nullptr, &forward_rp_) != VK_SUCCESS) {
      return false;
    }
  }
  return true;
}

bool PrimaryPass::create_framebuffers() {
  {
    std::array<VkImageView, 6> views{
        targets_.world_pos_depth.view,
        targets_.oct_normal.view,
        targets_.albedo_metallic.view,
        targets_.rough_emissive.view,
        targets_.motion_vector.view,
        targets_.depth.view,
    };
    VkFramebufferCreateInfo fci{};
    fci.sType = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO;
    fci.renderPass = deferred_rp_;
    fci.attachmentCount = static_cast<uint32_t>(views.size());
    fci.pAttachments = views.data();
    fci.width = width_;
    fci.height = height_;
    fci.layers = 1;
    if (vkCreateFramebuffer(ctx_->device(), &fci, nullptr, &deferred_fb_) != VK_SUCCESS) {
      return false;
    }
  }
  {
    std::array<VkImageView, 3> views{
        targets_.forward_radiance.view,
        targets_.motion_vector.view,
        targets_.depth.view,
    };
    VkFramebufferCreateInfo fci{};
    fci.sType = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO;
    fci.renderPass = forward_rp_;
    fci.attachmentCount = static_cast<uint32_t>(views.size());
    fci.pAttachments = views.data();
    fci.width = width_;
    fci.height = height_;
    fci.layers = 1;
    if (vkCreateFramebuffer(ctx_->device(), &fci, nullptr, &forward_fb_) != VK_SUCCESS) {
      return false;
    }
  }
  return true;
}

void PrimaryPass::destroy_framebuffers() {
  if (ctx_ && ctx_->is_valid()) {
    if (deferred_fb_ != VK_NULL_HANDLE) vkDestroyFramebuffer(ctx_->device(), deferred_fb_, nullptr);
    if (forward_fb_ != VK_NULL_HANDLE) vkDestroyFramebuffer(ctx_->device(), forward_fb_, nullptr);
  }
  deferred_fb_ = VK_NULL_HANDLE;
  forward_fb_ = VK_NULL_HANDLE;
}

bool PrimaryPass::create_descriptor_layout_and_pool() {
  std::array<VkDescriptorSetLayoutBinding, 4> bindings{};
  bindings[0] = {0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1,
                 VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, nullptr};
  bindings[1] = {1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_VERTEX_BIT, nullptr};
  bindings[2] = {2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr};
  bindings[3] = {3, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 32, VK_SHADER_STAGE_FRAGMENT_BIT,
                 nullptr};

  VkDescriptorSetLayoutCreateInfo dsl_ci{};
  dsl_ci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
  dsl_ci.bindingCount = static_cast<uint32_t>(bindings.size());
  dsl_ci.pBindings = bindings.data();
  if (vkCreateDescriptorSetLayout(ctx_->device(), &dsl_ci, nullptr, &desc_layout_) != VK_SUCCESS) {
    return false;
  }

  VkPushConstantRange push{};
  push.stageFlags = VK_SHADER_STAGE_VERTEX_BIT;
  push.offset = 0;
  push.size = sizeof(PrimaryPushConstants);

  VkPipelineLayoutCreateInfo pl_ci{};
  pl_ci.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
  pl_ci.setLayoutCount = 1;
  pl_ci.pSetLayouts = &desc_layout_;
  pl_ci.pushConstantRangeCount = 1;
  pl_ci.pPushConstantRanges = &push;
  if (vkCreatePipelineLayout(ctx_->device(), &pl_ci, nullptr, &pipeline_layout_) != VK_SUCCESS) {
    return false;
  }

  std::array<VkDescriptorPoolSize, 3> pool_sizes{
      VkDescriptorPoolSize{VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1},
      VkDescriptorPoolSize{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 2},
      VkDescriptorPoolSize{VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 32},
  };
  VkDescriptorPoolCreateInfo dp_ci{};
  dp_ci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
  dp_ci.maxSets = 1;
  dp_ci.poolSizeCount = static_cast<uint32_t>(pool_sizes.size());
  dp_ci.pPoolSizes = pool_sizes.data();
  if (vkCreateDescriptorPool(ctx_->device(), &dp_ci, nullptr, &desc_pool_) != VK_SUCCESS) {
    return false;
  }

  VkDescriptorSetAllocateInfo ds_ai{};
  ds_ai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
  ds_ai.descriptorPool = desc_pool_;
  ds_ai.descriptorSetCount = 1;
  ds_ai.pSetLayouts = &desc_layout_;
  return vkAllocateDescriptorSets(ctx_->device(), &ds_ai, &desc_set_) == VK_SUCCESS;
}

bool PrimaryPass::create_pipelines() {
  VkShaderModule gb_vert = ctx_->load_shader_module_file(resolve_shader_path("gbuffer.vert.spv"));
  VkShaderModule gb_frag = ctx_->load_shader_module_file(resolve_shader_path("gbuffer.frag.spv"));
  VkShaderModule fw_vert =
      ctx_->load_shader_module_file(resolve_shader_path("forward_primary.vert.spv"));
  VkShaderModule fw_frag =
      ctx_->load_shader_module_file(resolve_shader_path("forward_primary.frag.spv"));

  const bool loaded = (gb_vert != VK_NULL_HANDLE && gb_frag != VK_NULL_HANDLE &&
                       fw_vert != VK_NULL_HANDLE && fw_frag != VK_NULL_HANDLE);
  if (loaded) {
    deferred_pipeline_nocull_ = create_graphics_pipeline(
        *ctx_, deferred_rp_, pipeline_layout_, gb_vert, gb_frag, 5u, VK_CULL_MODE_NONE);
    deferred_pipeline_cull_ = create_graphics_pipeline(
        *ctx_, deferred_rp_, pipeline_layout_, gb_vert, gb_frag, 5u, VK_CULL_MODE_BACK_BIT);
    forward_pipeline_nocull_ = create_graphics_pipeline(
        *ctx_, forward_rp_, pipeline_layout_, fw_vert, fw_frag, 2u, VK_CULL_MODE_NONE);
    forward_pipeline_cull_ = create_graphics_pipeline(
        *ctx_, forward_rp_, pipeline_layout_, fw_vert, fw_frag, 2u, VK_CULL_MODE_BACK_BIT);
  }

  if (gb_vert != VK_NULL_HANDLE) vkDestroyShaderModule(ctx_->device(), gb_vert, nullptr);
  if (gb_frag != VK_NULL_HANDLE) vkDestroyShaderModule(ctx_->device(), gb_frag, nullptr);
  if (fw_vert != VK_NULL_HANDLE) vkDestroyShaderModule(ctx_->device(), fw_vert, nullptr);
  if (fw_frag != VK_NULL_HANDLE) vkDestroyShaderModule(ctx_->device(), fw_frag, nullptr);

  return deferred_pipeline_nocull_ != VK_NULL_HANDLE &&
         deferred_pipeline_cull_ != VK_NULL_HANDLE &&
         forward_pipeline_nocull_ != VK_NULL_HANDLE &&
         forward_pipeline_cull_ != VK_NULL_HANDLE;
}

bool PrimaryPass::update_descriptors(const AccelStruct& accel, const Buffer& frame_ubo) {
  if (!ctx_ || !ctx_->is_valid()) return true;
  if (desc_set_ == VK_NULL_HANDLE) return false;

  VkDescriptorBufferInfo ubo_info{frame_ubo.handle, 0, frame_ubo.size};
  VkDescriptorBufferInfo inst_info{accel.instance_buffer().handle, 0, accel.instance_buffer().size};
  VkDescriptorBufferInfo mat_info{accel.material_buffer().handle, 0, accel.material_buffer().size};

  std::array<VkWriteDescriptorSet, 4> writes{};
  writes[0] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, desc_set_, 0, 0, 1,
               VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, nullptr, &ubo_info, nullptr};
  writes[1] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, desc_set_, 1, 0, 1,
               VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &inst_info, nullptr};
  writes[2] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, desc_set_, 2, 0, 1,
               VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &mat_info, nullptr};
  writes[3] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
               nullptr,
               desc_set_,
               3,
               0,
               static_cast<uint32_t>(accel.texture_infos().size()),
               VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
               accel.texture_infos().data(),
               nullptr,
               nullptr};

  vkUpdateDescriptorSets(ctx_->device(), static_cast<uint32_t>(writes.size()), writes.data(), 0,
                         nullptr);
  return true;
}

bool PrimaryPass::resize(uint32_t internal_w, uint32_t internal_h) {
  const uint32_t nw = std::max(1u, internal_w);
  const uint32_t nh = std::max(1u, internal_h);
  if (nw == width_ && nh == height_) return true;
  width_ = nw;
  height_ = nh;
  if (!ctx_ || !ctx_->is_valid()) return true;

  ctx_->wait_idle();
  destroy_framebuffers();
  destroy_targets();
  return create_targets(width_, height_) && create_framebuffers();
}

void PrimaryPass::record(VkCommandBuffer cmd,
                         core::PipelineKind pipeline_kind,
                         const AccelStruct& accel,
                         const float* frustum_vp,
                         const float* cam_test_pt,
                         const float* cam_pos,
                         float tan_half_fov_y) {
  if (!initialized_ || !ctx_ || !ctx_->is_valid() || cmd == VK_NULL_HANDLE) return;

  struct FrustumPlane {
    float a = 0.0f, b = 0.0f, c = 0.0f, d = 0.0f;
  };
  std::array<FrustumPlane, 6> planes{};
  bool do_cull = (frustum_vp != nullptr);
  if (do_cull) {
    // Column-major matrix M: row r = (M[r], M[4+r], M[8+r], M[12+r]).
    auto make_plane = [&](int r3, float sign, int r_axis) -> FrustumPlane {
      return {
          frustum_vp[r3] + sign * frustum_vp[r_axis],
          frustum_vp[4 + r3] + sign * frustum_vp[4 + r_axis],
          frustum_vp[8 + r3] + sign * frustum_vp[8 + r_axis],
          frustum_vp[12 + r3] + sign * frustum_vp[12 + r_axis],
      };
    };
    planes[0] = make_plane(3, 1.0f, 0);   // Left:   row3 + row0
    planes[1] = make_plane(3, -1.0f, 0);  // Right:  row3 - row0
    planes[2] = make_plane(3, 1.0f, 1);   // Bottom: row3 + row1
    planes[3] = make_plane(3, -1.0f, 1);  // Top:    row3 - row1
    planes[4] = {frustum_vp[2], frustum_vp[6], frustum_vp[10], frustum_vp[14]};  // Near: row2
    planes[5] = make_plane(3, -1.0f, 2);  // Far:    row3 - row2
    for (auto& p : planes) {
      const float len = std::sqrt(p.a * p.a + p.b * p.b + p.c * p.c);
      if (!(len > 1e-8f)) {
        do_cull = false;
        break;
      }
      const float inv = 1.0f / len;
      p.a *= inv;
      p.b *= inv;
      p.c *= inv;
      p.d *= inv;
      if (cam_test_pt != nullptr) {
        const float v = p.a * cam_test_pt[0] + p.b * cam_test_pt[1] + p.c * cam_test_pt[2] + p.d;
        if (v < 0.0f) {
          p.a = -p.a;
          p.b = -p.b;
          p.c = -p.c;
          p.d = -p.d;
        }
      }
    }
  }

  const bool is_deferred = (pipeline_kind == core::PipelineKind::Deferred);
  VkRenderPass rp = is_deferred ? deferred_rp_ : forward_rp_;
  VkFramebuffer fb = is_deferred ? deferred_fb_ : forward_fb_;
  VkPipeline pipe_nocull = is_deferred ? deferred_pipeline_nocull_ : forward_pipeline_nocull_;
  VkPipeline pipe_cull = is_deferred ? deferred_pipeline_cull_ : forward_pipeline_cull_;

  std::array<VkClearValue, 6> clear_vals{};
  clear_vals[0].color = {{0.0f, 0.0f, 0.0f, 1e4f}};
  clear_vals[1].color = {{0.0f, 0.0f, 0.0f, 0.0f}};
  clear_vals[2].color = {{1.0f, 1.0f, 1.0f, 0.0f}};
  clear_vals[3].color = {{0.5f, -1.0f, 0.0f, 0.0f}};  // a = 0.0 -> sky / no hit
  clear_vals[4].color = {{0.0f, 0.0f, 0.0f, 0.0f}};
  clear_vals[5].depthStencil = {1.0f, 0};

  std::array<VkClearValue, 3> fw_clears{};
  fw_clears[0].color = {{0.0f, 0.0f, 0.0f, 1e4f}};
  fw_clears[1].color = {{0.0f, 0.0f, 0.0f, 0.0f}};
  fw_clears[2].depthStencil = {1.0f, 0};

  VkRenderPassBeginInfo rpbi{};
  rpbi.sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO;
  rpbi.renderPass = rp;
  rpbi.framebuffer = fb;
  rpbi.renderArea = {{0, 0}, {width_, height_}};
  rpbi.clearValueCount = is_deferred ? 6u : 3u;
  rpbi.pClearValues = is_deferred ? clear_vals.data() : fw_clears.data();

  vkCmdBeginRenderPass(cmd, &rpbi, VK_SUBPASS_CONTENTS_INLINE);
  VkPipeline cur_pipe = pipe_cull;
  vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, cur_pipe);

  VkViewport viewport{0.0f, 0.0f, static_cast<float>(width_), static_cast<float>(height_),
                      0.0f, 1.0f};
  VkRect2D scissor{{0, 0}, {width_, height_}};
  vkCmdSetViewport(cmd, 0, 1, &viewport);
  vkCmdSetScissor(cmd, 0, 1, &scissor);

  vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline_layout_, 0, 1,
                          &desc_set_, 0, nullptr);

  const VkBuffer vb = accel.raster_vertex_buffer().handle;
  const VkDeviceSize vb_offset = 0;
  vkCmdBindVertexBuffers(cmd, 0, 1, &vb, &vb_offset);
  vkCmdBindIndexBuffer(cmd, accel.index_buffer().handle, 0, VK_INDEX_TYPE_UINT32);

  for (const DrawRange& dr : accel.draw_ranges()) {
    if (accel.is_instance_hidden(dr.instance_id)) continue;
    if (dr.no_shadow) continue;
    if (do_cull && dr.has_bounds) {
      float bmin[3], bmax[3];
      if (dr.world_bounds_valid) {
        bmin[0] = dr.world_min[0];
        bmin[1] = dr.world_min[1];
        bmin[2] = dr.world_min[2];
        bmax[0] = dr.world_max[0];
        bmax[1] = dr.world_max[1];
        bmax[2] = dr.world_max[2];
      } else {
        const float* m = accel.gpu_instance(dr.instance_id).model;
        for (int r = 0; r < 3; ++r) {
          float mn = m[12 + r];
          float mx = m[12 + r];
          for (int c = 0; c < 3; ++c) {
            const float e = m[c * 4 + r] * dr.bounds_min[c];
            const float f = m[c * 4 + r] * dr.bounds_max[c];
            mn += std::min(e, f);
            mx += std::max(e, f);
          }
          bmin[r] = mn;
          bmax[r] = mx;
        }
      }
      constexpr float kPad = 0.05f;
      bmin[0] -= kPad; bmin[1] -= kPad; bmin[2] -= kPad;
      bmax[0] += kPad; bmax[1] += kPad; bmax[2] += kPad;
      bool visible = true;
      for (const auto& p : planes) {
        const float px = (p.a >= 0.0f) ? bmax[0] : bmin[0];
        const float py = (p.b >= 0.0f) ? bmax[1] : bmin[1];
        const float pz = (p.c >= 0.0f) ? bmax[2] : bmin[2];
        if (p.a * px + p.b * py + p.c * pz + p.d < 0.0f) {
          visible = false;
          break;
        }
      }
      if (!visible) continue;
      if (cam_pos != nullptr && tan_half_fov_y > 1e-4f && dr.is_dynamic) {
        const float cx = 0.5f * (bmin[0] + bmax[0]);
        const float cy = 0.5f * (bmin[1] + bmax[1]);
        const float cz = 0.5f * (bmin[2] + bmax[2]);
        const float sx = bmax[0] - bmin[0];
        const float sy = bmax[1] - bmin[1];
        const float sz = bmax[2] - bmin[2];
        const float rad = 0.5f * std::sqrt(sx * sx + sy * sy + sz * sz);
        const float dx = cx - cam_pos[0];
        const float dy = cy - cam_pos[1];
        const float dz = cz - cam_pos[2];
        const float dist = std::max(0.05f, std::sqrt(dx * dx + dy * dy + dz * dz));
        const float px_diam = (rad / dist) * (static_cast<float>(height_) / tan_half_fov_y);
        if (px_diam < 1.25f) continue;
      }
    }
    VkPipeline want_pipe = dr.double_sided ? pipe_nocull : pipe_cull;
    if (want_pipe != cur_pipe) {
      cur_pipe = want_pipe;
      vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, cur_pipe);
    }
    PrimaryPushConstants pc{};
    pc.instance_id = dr.instance_id;
    pc.mat_override = dr.mat_override;
    vkCmdPushConstants(cmd, pipeline_layout_, VK_SHADER_STAGE_VERTEX_BIT, 0, sizeof(pc), &pc);
    vkCmdDrawIndexed(cmd, dr.index_count, 1, dr.first_index, 0, 0);
  }

  vkCmdEndRenderPass(cmd);

  if (is_deferred) {
    targets_.world_pos_depth.layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    targets_.oct_normal.layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    targets_.albedo_metallic.layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    targets_.rough_emissive.layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    targets_.motion_vector.layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
  } else {
    targets_.forward_radiance.layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    targets_.motion_vector.layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
  }
}

void PrimaryPass::destroy() {
  destroy_framebuffers();
  destroy_targets();
  if (ctx_ && ctx_->is_valid()) {
    if (deferred_pipeline_nocull_ != VK_NULL_HANDLE) {
      vkDestroyPipeline(ctx_->device(), deferred_pipeline_nocull_, nullptr);
    }
    if (deferred_pipeline_cull_ != VK_NULL_HANDLE) {
      vkDestroyPipeline(ctx_->device(), deferred_pipeline_cull_, nullptr);
    }
    if (forward_pipeline_nocull_ != VK_NULL_HANDLE) {
      vkDestroyPipeline(ctx_->device(), forward_pipeline_nocull_, nullptr);
    }
    if (forward_pipeline_cull_ != VK_NULL_HANDLE) {
      vkDestroyPipeline(ctx_->device(), forward_pipeline_cull_, nullptr);
    }
    if (deferred_rp_ != VK_NULL_HANDLE) {
      vkDestroyRenderPass(ctx_->device(), deferred_rp_, nullptr);
    }
    if (forward_rp_ != VK_NULL_HANDLE) {
      vkDestroyRenderPass(ctx_->device(), forward_rp_, nullptr);
    }
    if (pipeline_layout_ != VK_NULL_HANDLE) {
      vkDestroyPipelineLayout(ctx_->device(), pipeline_layout_, nullptr);
    }
    if (desc_pool_ != VK_NULL_HANDLE) {
      vkDestroyDescriptorPool(ctx_->device(), desc_pool_, nullptr);
    }
    if (desc_layout_ != VK_NULL_HANDLE) {
      vkDestroyDescriptorSetLayout(ctx_->device(), desc_layout_, nullptr);
    }
    if (point_sampler_ != VK_NULL_HANDLE) {
      vkDestroySampler(ctx_->device(), point_sampler_, nullptr);
    }
  }
  deferred_pipeline_nocull_ = VK_NULL_HANDLE;
  deferred_pipeline_cull_ = VK_NULL_HANDLE;
  forward_pipeline_nocull_ = VK_NULL_HANDLE;
  forward_pipeline_cull_ = VK_NULL_HANDLE;
  deferred_rp_ = VK_NULL_HANDLE;
  forward_rp_ = VK_NULL_HANDLE;
  pipeline_layout_ = VK_NULL_HANDLE;
  desc_pool_ = VK_NULL_HANDLE;
  desc_layout_ = VK_NULL_HANDLE;
  point_sampler_ = VK_NULL_HANDLE;
  desc_set_ = VK_NULL_HANDLE;
  ctx_ = nullptr;
  initialized_ = false;
}

}  // namespace vkpt::render
