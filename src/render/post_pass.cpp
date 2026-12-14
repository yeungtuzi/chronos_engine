#include "render/post_pass.hpp"

#include "render/accel_struct.hpp"  // resolve_shader_path()

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>

namespace vkpt::render {
namespace {

uint32_t final_mode_for_cs(OutputColorSpace cs) {
  switch (cs) {
    case OutputColorSpace::SdrSrgb: return 1u;
    case OutputColorSpace::Hdr10Pq: return 2u;
    case OutputColorSpace::HdrScRgbLinear: return 3u;
    case OutputColorSpace::SdrUnorm:
    default: return 0u;
  }
}

bool is_hdr_cs(OutputColorSpace cs) {
  return cs == OutputColorSpace::Hdr10Pq || cs == OutputColorSpace::HdrScRgbLinear;
}

}  // namespace

PostPass::~PostPass() { destroy(); }

bool PostPass::init(const Context& ctx, VkFormat color_format, OutputColorSpace output_cs,
                    VkExtent2D output_extent, const PtOutputs& pt, const shared::Look& look,
                    float linear_gain) {
  destroy();
  ctx_ = &ctx;
  format_ = color_format;
  output_cs_ = output_cs;
  if (!ctx.is_valid()) return false;
  const VkDevice dev = ctx.device();

  vert_ = ctx.load_shader_module_file(resolve_shader_path("composite.vert.spv"));
  frag_ = ctx.load_shader_module_file(resolve_shader_path("composite.frag.spv"));
  if (vert_ == VK_NULL_HANDLE || frag_ == VK_NULL_HANDLE) {
    std::fprintf(stderr, "[post] shader load failed (composite.vert.spv / composite.frag.spv)\n");
    destroy();
    return false;
  }

  VkDescriptorSetLayoutBinding bindings[8]{};
  for (uint32_t i = 0; i < 4; ++i) {
    bindings[i] = {i, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1,
                   VK_SHADER_STAGE_FRAGMENT_BIT, nullptr};
  }
  bindings[4] = {4, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr};
  bindings[5] = {5, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr};
  bindings[6] = {6, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT,
                 nullptr};
  bindings[7] = {7, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT,
                 nullptr};

  VkDescriptorSetLayoutCreateInfo dlci{};
  dlci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
  dlci.bindingCount = 8;
  dlci.pBindings = bindings;
  if (vkCreateDescriptorSetLayout(dev, &dlci, nullptr, &set_layout_) != VK_SUCCESS) {
    destroy();
    return false;
  }

  VkDescriptorPoolSize pool_sizes[3]{
      {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 30},
      {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 5},
      {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 5},
  };
  VkDescriptorPoolCreateInfo dpci{};
  dpci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
  dpci.maxSets = 5;
  dpci.poolSizeCount = 3;
  dpci.pPoolSizes = pool_sizes;
  if (vkCreateDescriptorPool(dev, &dpci, nullptr, &pool_) != VK_SUCCESS) {
    destroy();
    return false;
  }

  VkDescriptorSetLayout layouts[5] = {set_layout_, set_layout_, set_layout_, set_layout_, set_layout_};
  VkDescriptorSetAllocateInfo dsai{};
  dsai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
  dsai.descriptorPool = pool_;
  dsai.descriptorSetCount = 5;
  dsai.pSetLayouts = layouts;
  if (vkAllocateDescriptorSets(dev, &dsai, sets_) != VK_SUCCESS) {
    destroy();
    return false;
  }

  pt_sampler_ = create_sampler(ctx, VK_FILTER_LINEAR, VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE);
  nearest_sampler_ = create_sampler(ctx, VK_FILTER_NEAREST, VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE);
  if (pt_sampler_ == VK_NULL_HANDLE || nearest_sampler_ == VK_NULL_HANDLE) {
    destroy();
    return false;
  }

  const std::vector<float>& lut = look.baked_data();
  const uint32_t grid =
      look.gpu().baked_grid > 0 ? static_cast<uint32_t>(look.gpu().baked_grid) : 0u;
  const bool has_lut = (grid >= 2u && !lut.empty());
  const VkDeviceSize lut_bytes = has_lut ? lut.size() * sizeof(float) : sizeof(float);
  lut_buffer_ = create_device_local_buffer(ctx, lut_bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
  if (!lut_buffer_.valid() ||
      (has_lut && !upload_buffer_staged(ctx, lut_buffer_, lut.data(), lut_bytes))) {
    destroy();
    return false;
  }

  LookUBOGpu v{};
  v.linear_gain = linear_gain;
  if (has_lut) {
    const float vmax = look.gpu().baked_vmax > 0.0f ? look.gpu().baked_vmax : 1.0f;
    v.lut_warp = static_cast<float>(grid - 1u) / std::sqrt(vmax);
    v.lut_grid_m1 = static_cast<float>(grid - 1u);
  }
  v.encode_gain[0] = look.gpu().encode_gain[0];
  v.encode_gain[1] = look.gpu().encode_gain[1];
  v.encode_gain[2] = look.gpu().encode_gain[2];
  v.encode_gain[3] = 0.0f;
  v.post_params[0] = 1.0f;
  v.post_params[1] = 0.0f;
  v.post_params[2] = bloom_threshold_;
  v.post_params[3] = 0.0f;
  v.dof_params[0] = 0.0f;
  v.dof_params[1] = 2.5f;
  v.dof_params[2] = 0.0f;
  v.dof_params[3] = 0.0f;
  v.hdr_params[0] = peak_nits_;
  v.hdr_params[1] = paper_white_nits_;
  v.hdr_params[2] = is_hdr_cs(output_cs_) ? 1.0f : 0.0f;
  v.hdr_params[3] = static_cast<float>(final_mode_for_cs(output_cs_));
  look_ubo_val_ = v;
  look_ubo_ = create_buffer(ctx, sizeof(LookUBOGpu), VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT,
                            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                            true);
  if (!look_ubo_.valid() || !look_ubo_.mapped) {
    destroy();
    return false;
  }

  VkPipelineLayoutCreateInfo plci{};
  plci.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
  plci.setLayoutCount = 1;
  plci.pSetLayouts = &set_layout_;
  if (vkCreatePipelineLayout(dev, &plci, nullptr, &layout_) != VK_SUCCESS) {
    destroy();
    return false;
  }

  auto make_composite_pipe = [&](VkFormat target_fmt, VkPipeline* out_pipe) {
    VkPipelineShaderStageCreateInfo stages[2]{};
    stages[0].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    stages[0].stage = VK_SHADER_STAGE_VERTEX_BIT;
    stages[0].module = vert_;
    stages[0].pName = "main";
    stages[1].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    stages[1].stage = VK_SHADER_STAGE_FRAGMENT_BIT;
    stages[1].module = frag_;
    stages[1].pName = "main";

    VkPipelineVertexInputStateCreateInfo vis{};
    vis.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO;
    VkPipelineInputAssemblyStateCreateInfo ias{};
    ias.sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO;
    ias.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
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
    VkPipelineColorBlendAttachmentState cba{};
    cba.colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT |
                         VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT;
    cba.blendEnable = VK_FALSE;
    VkPipelineColorBlendStateCreateInfo cbci{};
    cbci.sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO;
    cbci.attachmentCount = 1;
    cbci.pAttachments = &cba;
    VkDynamicState dyn[2] = {VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR};
    VkPipelineDynamicStateCreateInfo dsc{};
    dsc.sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO;
    dsc.dynamicStateCount = 2;
    dsc.pDynamicStates = dyn;

    VkGraphicsPipelineCreateInfo gpci{};
    gpci.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO;
    gpci.stageCount = 2;
    gpci.pStages = stages;
    gpci.pVertexInputState = &vis;
    gpci.pInputAssemblyState = &ias;
    gpci.pViewportState = &vps;
    gpci.pRasterizationState = &rps;
    gpci.pMultisampleState = &msp;
    gpci.pColorBlendState = &cbci;
    gpci.pDynamicState = &dsc;
    gpci.layout = layout_;

    VkPipelineRenderingCreateInfoKHR prci{};
    prci.sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO_KHR;
    prci.colorAttachmentCount = 1;
    prci.pColorAttachmentFormats = &target_fmt;
    gpci.pNext = &prci;

    return vkCreateGraphicsPipelines(dev, ctx.pipeline_cache(), 1, &gpci, nullptr, out_pipe) ==
           VK_SUCCESS;
  };

  if (!make_composite_pipe(format_, &pipeline_) ||
      !make_composite_pipe(VK_FORMAT_R16G16B16A16_SFLOAT, &pipeline_internal_)) {
    destroy();
    return false;
  }

  VkDescriptorBufferInfo ubo_info{look_ubo_.handle, 0, sizeof(LookUBOGpu)};
  VkDescriptorBufferInfo lut_info{lut_buffer_.handle, 0, VK_WHOLE_SIZE};
  for (uint32_t s = 0; s < 5u; ++s) {
    VkWriteDescriptorSet writes[2]{};
    writes[0].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    writes[0].dstSet = sets_[s];
    writes[0].dstBinding = 4;
    writes[0].descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
    writes[0].descriptorCount = 1;
    writes[0].pBufferInfo = &ubo_info;
    writes[1].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    writes[1].dstSet = sets_[s];
    writes[1].dstBinding = 5;
    writes[1].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    writes[1].descriptorCount = 1;
    writes[1].pBufferInfo = &lut_info;
    vkUpdateDescriptorSets(dev, 2, writes, 0, nullptr);
  }

  bloom_ready_ = create_bloom_pipelines() &&
                 ensure_bloom_targets(pt.demod_diffuse.width, pt.demod_diffuse.height);

  pt_motion_view_ = pt.motion_vector.view;
  pt_depth_view_ = pt.linear_depth.view;
  display_w_ = std::max(1u, output_extent.width);
  display_h_ = std::max(1u, output_extent.height);
  upscale_ready_ =
      create_upscale_pipelines() &&
      ensure_upscale_targets(pt.demod_diffuse.width, pt.demod_diffuse.height,
                             display_w_, display_h_);

  initialized_ = true;
  ready_ = true;
  sync_look_ubo();
  update_descriptors(pt);
  return true;
}

bool PostPass::is_post_chain_active() const {
  const bool stretched =
      (display_w_ > 0u && display_h_ > 0u && (display_w_ != out_w_ || display_h_ != out_h_));
  return upscale_ready_ && sdr_internal_.valid() &&
         ((upscaler_mode_ != core::UpscalerMode::Off) || (sharpness_ > 1e-4f) ||
          aa_enabled_ || (frame_gen_enabled_ && fg_ready_) || stretched);
}

void PostPass::set_display_extent(VkExtent2D extent) {
  const uint32_t nw = std::max(1u, extent.width);
  const uint32_t nh = std::max(1u, extent.height);
  if (display_w_ == nw && display_h_ == nh) return;
  const bool was_active = is_post_chain_active();
  display_w_ = nw;
  display_h_ = nh;
  if (is_post_chain_active() != was_active) {
    sync_look_ubo();
  }
}

void PostPass::sync_look_ubo() {
  const bool chain_active = is_post_chain_active();
  const bool hdr_on = is_hdr_cs(output_cs_);
  const uint32_t final_mode = final_mode_for_cs(output_cs_);
  const uint32_t comp_mode = chain_active ? (hdr_on ? 4u : 0u) : final_mode;

  const bool defer_bloom_for_fg =
      frame_gen_enabled_ && fg_ready_ && bloom_ready_ && (fg_bloom_pipeline_ != VK_NULL_HANDLE);
  look_ubo_val_.output_mode = static_cast<float>(comp_mode);
  look_ubo_val_.post_params[1] =
      (bloom_enabled_ && bloom_ready_ && !defer_bloom_for_fg) ? bloom_strength_ : 0.0f;
  look_ubo_val_.post_params[2] = bloom_threshold_;
  look_ubo_val_.post_params[3] = ca_enabled_ ? ca_strength_ : 0.0f;
  look_ubo_val_.dof_params[2] = sharpness_;
  look_ubo_val_.dof_params[3] = chain_active ? 1.0f : 0.0f;
  look_ubo_val_.hdr_params[0] = peak_nits_;
  look_ubo_val_.hdr_params[1] = paper_white_nits_;
  look_ubo_val_.hdr_params[2] = hdr_on ? 1.0f : 0.0f;
  look_ubo_val_.hdr_params[3] = static_cast<float>(final_mode);

  if (look_ubo_.mapped) {
    std::memcpy(look_ubo_.mapped, &look_ubo_val_, sizeof(look_ubo_val_));
  }
}

void PostPass::set_denoise_enabled(bool enabled) {
  look_ubo_val_.post_params[0] = enabled ? 1.0f : 0.0f;
  sync_look_ubo();
}

void PostPass::set_bloom_enabled(bool enabled, float strength, float threshold) {
  bloom_enabled_ = enabled;
  bloom_strength_ = strength;
  bloom_threshold_ = threshold;
  sync_look_ubo();
}

void PostPass::set_ca_enabled(bool enabled, float strength) {
  ca_enabled_ = enabled;
  ca_strength_ = std::max(0.0f, strength);
  sync_look_ubo();
}

void PostPass::set_deferred_dof(bool enabled, float fstop, float focus_dist_m) {
  if (!enabled) {
    look_ubo_val_.dof_params[0] = 0.0f;
  } else {
    const float fs = (fstop > 0.2f) ? fstop : 4.0f;
    // Maps inverse f-stop smoothly to ~1.5..6.5 px max bokeh CoC in deferred mode.
    look_ubo_val_.dof_params[0] = std::clamp(14.0f / fs, 0.5f, 8.0f);
    look_ubo_val_.dof_params[1] = std::max(0.2f, focus_dist_m);
  }
  sync_look_ubo();
}

void PostPass::set_upscaler(core::UpscalerMode mode, float sharpness) {
  upscaler_mode_ = mode;
  sharpness_ = std::clamp(sharpness, 0.0f, 1.0f);
  sync_look_ubo();
}

void PostPass::set_aa_enabled(bool enabled) {
  aa_enabled_ = enabled;
  sync_look_ubo();
}

void PostPass::set_frame_gen(bool enabled) {
  if (frame_gen_enabled_ == enabled) return;
  frame_gen_enabled_ = enabled;
  reset_fg_history();
  sync_look_ubo();
  if (enabled && fg_ready_ && upscale_ready_ && in_w_ > 0u && out_w_ > 0u) {
    ensure_fg_targets(in_w_, in_h_, out_w_, out_h_);
  }
}

void PostPass::reset_fg_history() {
  fg_cur_slot_ = 0u;
  fg_has_prev_ = false;
  fg_has_pending_real_ = false;
}

void PostPass::set_hdr_config(OutputColorSpace cs, float peak_nits, float paper_white_nits) {
  output_cs_ = cs;
  peak_nits_ = std::clamp(peak_nits, 200.0f, 4000.0f);
  paper_white_nits_ = std::clamp(paper_white_nits, 80.0f, 500.0f);
  sync_look_ubo();
}

bool PostPass::create_bloom_pipelines() {
  if (!ctx_ || !ctx_->is_valid()) return false;
  const VkDevice dev = ctx_->device();

  extract_comp_ = ctx_->load_shader_module_file(resolve_shader_path("bloom_extract.comp.spv"));
  blur_comp_ = ctx_->load_shader_module_file(resolve_shader_path("bloom_blur.comp.spv"));
  if (extract_comp_ == VK_NULL_HANDLE || blur_comp_ == VK_NULL_HANDLE) {
    std::fprintf(stderr, "[post] bloom compute shader load failed; bloom disabled\n");
    return false;
  }

  VkDescriptorSetLayoutBinding eb[5]{};
  for (uint32_t i = 0; i < 4; ++i) {
    eb[i] = {i, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
  }
  eb[4] = {4, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
  VkDescriptorSetLayoutCreateInfo edlci{};
  edlci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
  edlci.bindingCount = 5;
  edlci.pBindings = eb;
  if (vkCreateDescriptorSetLayout(dev, &edlci, nullptr, &extract_set_layout_) != VK_SUCCESS) {
    return false;
  }

  VkDescriptorSetLayoutBinding bb[2]{
      {0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
      {1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
  };
  VkDescriptorSetLayoutCreateInfo bdlci{};
  bdlci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
  bdlci.bindingCount = 2;
  bdlci.pBindings = bb;
  if (vkCreateDescriptorSetLayout(dev, &bdlci, nullptr, &blur_set_layout_) != VK_SUCCESS) {
    return false;
  }

  VkDescriptorPoolSize ps[2]{
      {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 22},
      {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 7},
  };
  VkDescriptorPoolCreateInfo dpci{};
  dpci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
  dpci.maxSets = 7;
  dpci.poolSizeCount = 2;
  dpci.pPoolSizes = ps;
  if (vkCreateDescriptorPool(dev, &dpci, nullptr, &bloom_pool_) != VK_SUCCESS) {
    return false;
  }

  VkDescriptorSetLayout layouts[7] = {
      extract_set_layout_, extract_set_layout_, extract_set_layout_,
      extract_set_layout_, extract_set_layout_, blur_set_layout_, blur_set_layout_,
  };
  VkDescriptorSet allocated[7]{};
  VkDescriptorSetAllocateInfo dsai{};
  dsai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
  dsai.descriptorPool = bloom_pool_;
  dsai.descriptorSetCount = 7;
  dsai.pSetLayouts = layouts;
  if (vkAllocateDescriptorSets(dev, &dsai, allocated) != VK_SUCCESS) {
    return false;
  }
  for (int i = 0; i < 5; ++i) sets_extract_[i] = allocated[i];
  sets_blur_[0] = allocated[5];
  sets_blur_[1] = allocated[6];

  VkPushConstantRange pc_range{VK_SHADER_STAGE_COMPUTE_BIT, 0, 16};
  VkPipelineLayoutCreateInfo elci{};
  elci.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
  elci.setLayoutCount = 1;
  elci.pSetLayouts = &extract_set_layout_;
  elci.pushConstantRangeCount = 1;
  elci.pPushConstantRanges = &pc_range;
  if (vkCreatePipelineLayout(dev, &elci, nullptr, &extract_layout_) != VK_SUCCESS) {
    return false;
  }

  VkPipelineLayoutCreateInfo blci{};
  blci.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
  blci.setLayoutCount = 1;
  blci.pSetLayouts = &blur_set_layout_;
  blci.pushConstantRangeCount = 1;
  blci.pPushConstantRanges = &pc_range;
  if (vkCreatePipelineLayout(dev, &blci, nullptr, &blur_layout_) != VK_SUCCESS) {
    return false;
  }

  VkComputePipelineCreateInfo cpci{};
  cpci.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
  cpci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
  cpci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
  cpci.stage.module = extract_comp_;
  cpci.stage.pName = "main";
  cpci.layout = extract_layout_;
  if (vkCreateComputePipelines(dev, ctx_->pipeline_cache(), 1, &cpci, nullptr,
                               &extract_pipeline_) != VK_SUCCESS) {
    return false;
  }

  cpci.stage.module = blur_comp_;
  cpci.layout = blur_layout_;
  if (vkCreateComputePipelines(dev, ctx_->pipeline_cache(), 1, &cpci, nullptr, &blur_pipeline_) !=
      VK_SUCCESS) {
    return false;
  }
  return true;
}

bool PostPass::create_upscale_pipelines() {
  if (!ctx_ || !ctx_->is_valid()) return false;
  const VkDevice dev = ctx_->device();

  easu_comp_ = ctx_->load_shader_module_file(resolve_shader_path("fsr_easu.comp.spv"));
  taau_comp_ = ctx_->load_shader_module_file(resolve_shader_path("taau_resolve.comp.spv"));
  rcas_frag_ = ctx_->load_shader_module_file(resolve_shader_path("fsr_rcas.frag.spv"));
  if (easu_comp_ == VK_NULL_HANDLE || taau_comp_ == VK_NULL_HANDLE ||
      rcas_frag_ == VK_NULL_HANDLE) {
    std::fprintf(stderr, "[post] upscaler shaders missing; FSR/TAAU disabled\n");
    return false;
  }

  // EASU set: 0=sampler2D uSrc, 1=storageImage uDst
  VkDescriptorSetLayoutBinding eb[2]{
      {0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
      {1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
  };
  VkDescriptorSetLayoutCreateInfo edl{};
  edl.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
  edl.bindingCount = 2;
  edl.pBindings = eb;
  if (vkCreateDescriptorSetLayout(dev, &edl, nullptr, &easu_set_layout_) != VK_SUCCESS) {
    return false;
  }

  // TAAU set: 0=uCurColor, 1=uMotion, 2=uDepth, 3=uHistPrev, 4=uHistDst
  VkDescriptorSetLayoutBinding tb[5]{
      {0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
      {1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
      {2, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
      {3, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
      {4, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
  };
  VkDescriptorSetLayoutCreateInfo tdl{};
  tdl.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
  tdl.bindingCount = 5;
  tdl.pBindings = tb;
  if (vkCreateDescriptorSetLayout(dev, &tdl, nullptr, &taau_set_layout_) != VK_SUCCESS) {
    return false;
  }

  // RCAS set: 0=uUpscaled, 1=uBloom
  VkDescriptorSetLayoutBinding rb[2]{
      {0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr},
      {1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr},
  };
  VkDescriptorSetLayoutCreateInfo rdl{};
  rdl.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
  rdl.bindingCount = 2;
  rdl.pBindings = rb;
  if (vkCreateDescriptorSetLayout(dev, &rdl, nullptr, &rcas_set_layout_) != VK_SUCCESS) {
    return false;
  }

  // FG Interp set: 0=uPrevColor, 1=uCurColor, 2=uMotion, 3=uCurDepth, 4=uPrevDepth,
  // 5=uOutInterp, 6=uMidId
  VkDescriptorSetLayoutBinding fgb[7]{
      {0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
      {1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
      {2, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
      {3, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
      {4, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
      {5, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
      {6, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
  };
  VkDescriptorSetLayoutCreateInfo fgdl{};
  fgdl.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
  fgdl.bindingCount = 7;
  fgdl.pBindings = fgb;
  if (vkCreateDescriptorSetLayout(dev, &fgdl, nullptr, &fg_set_layout_) != VK_SUCCESS) {
    return false;
  }

  // FG Scatter set: 0=uMotion, 1=uCurDepth, 2=uMidId
  VkDescriptorSetLayoutBinding fgsb[3]{
      {0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
      {1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
      {2, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
  };
  VkDescriptorSetLayoutCreateInfo fgsdl{};
  fgsdl.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
  fgsdl.bindingCount = 3;
  fgsdl.pBindings = fgsb;
  if (vkCreateDescriptorSetLayout(dev, &fgsdl, nullptr, &fg_scatter_set_layout_) != VK_SUCCESS) {
    return false;
  }

  // FG Display Bloom Extract set: 0=uSrc, 1=uOutBloom
  VkDescriptorSetLayoutBinding fgbb[2]{
      {0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
      {1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
  };
  VkDescriptorSetLayoutCreateInfo fgbdl{};
  fgbdl.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
  fgbdl.bindingCount = 2;
  fgbdl.pBindings = fgbb;
  if (vkCreateDescriptorSetLayout(dev, &fgbdl, nullptr, &fg_bloom_set_layout_) != VK_SUCCESS) {
    return false;
  }

  VkDescriptorPoolSize ups[2]{
      {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 38},
      {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 11},
  };
  VkDescriptorPoolCreateInfo udp{};
  udp.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
  udp.maxSets = 16;
  udp.poolSizeCount = 2;
  udp.pPoolSizes = ups;
  if (vkCreateDescriptorPool(dev, &udp, nullptr, &upscale_pool_) != VK_SUCCESS) {
    return false;
  }

  VkDescriptorSetLayout ulayouts[16] = {
      easu_set_layout_,      taau_set_layout_,      taau_set_layout_,      rcas_set_layout_,
      rcas_set_layout_,      rcas_set_layout_,      rcas_set_layout_,      rcas_set_layout_,
      rcas_set_layout_,      rcas_set_layout_,      fg_set_layout_,        fg_set_layout_,
      fg_scatter_set_layout_, fg_bloom_set_layout_, fg_bloom_set_layout_,  fg_bloom_set_layout_,
  };
  VkDescriptorSet ualloc[16]{};
  VkDescriptorSetAllocateInfo udsai{};
  udsai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
  udsai.descriptorPool = upscale_pool_;
  udsai.descriptorSetCount = 16;
  udsai.pSetLayouts = ulayouts;
  if (vkAllocateDescriptorSets(dev, &udsai, ualloc) != VK_SUCCESS) {
    return false;
  }
  set_easu_ = ualloc[0];
  sets_taau_[0] = ualloc[1];
  sets_taau_[1] = ualloc[2];
  for (int i = 0; i < 7; ++i) sets_rcas_[i] = ualloc[3 + i];
  sets_fg_[0] = ualloc[10];
  sets_fg_[1] = ualloc[11];
  set_fg_scatter_ = ualloc[12];
  sets_fg_bloom_[0] = ualloc[13];
  sets_fg_bloom_[1] = ualloc[14];
  sets_fg_bloom_[2] = ualloc[15];

  VkPushConstantRange fg_pcr{VK_SHADER_STAGE_COMPUTE_BIT, 0, 16};
  VkPipelineLayoutCreateInfo fglci{};
  fglci.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
  fglci.setLayoutCount = 1;
  fglci.pSetLayouts = &fg_set_layout_;
  fglci.pushConstantRangeCount = 1;
  fglci.pPushConstantRanges = &fg_pcr;
  if (vkCreatePipelineLayout(dev, &fglci, nullptr, &fg_layout_) != VK_SUCCESS) {
    return false;
  }
  VkPipelineLayoutCreateInfo fgslci{};
  fgslci.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
  fgslci.setLayoutCount = 1;
  fgslci.pSetLayouts = &fg_scatter_set_layout_;
  fgslci.pushConstantRangeCount = 1;
  fgslci.pPushConstantRanges = &fg_pcr;
  if (vkCreatePipelineLayout(dev, &fgslci, nullptr, &fg_scatter_layout_) != VK_SUCCESS) {
    return false;
  }
  VkPipelineLayoutCreateInfo fgblci{};
  fgblci.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
  fgblci.setLayoutCount = 1;
  fgblci.pSetLayouts = &fg_bloom_set_layout_;
  fgblci.pushConstantRangeCount = 1;
  fgblci.pPushConstantRanges = &fg_pcr;
  if (vkCreatePipelineLayout(dev, &fgblci, nullptr, &fg_bloom_layout_) != VK_SUCCESS) {
    return false;
  }
  fg_comp_ = ctx_->load_shader_module_file(resolve_shader_path("frame_interp.comp.spv"));
  fg_scatter_comp_ = ctx_->load_shader_module_file(resolve_shader_path("fg_scatter.comp.spv"));
  fg_bloom_comp_ =
      ctx_->load_shader_module_file(resolve_shader_path("bloom_display_extract.comp.spv"));
  bool fg_interp_ok = false;
  if (fg_comp_ != VK_NULL_HANDLE) {
    VkComputePipelineCreateInfo fgcpci{};
    fgcpci.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
    fgcpci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    fgcpci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    fgcpci.stage.module = fg_comp_;
    fgcpci.stage.pName = "main";
    fgcpci.layout = fg_layout_;
    fg_interp_ok = (vkCreateComputePipelines(dev, ctx_->pipeline_cache(), 1, &fgcpci, nullptr,
                                             &fg_pipeline_) == VK_SUCCESS);
  }
  bool fg_scatter_ok = false;
  if (fg_scatter_comp_ != VK_NULL_HANDLE) {
    VkComputePipelineCreateInfo fgscpci{};
    fgscpci.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
    fgscpci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    fgscpci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    fgscpci.stage.module = fg_scatter_comp_;
    fgscpci.stage.pName = "main";
    fgscpci.layout = fg_scatter_layout_;
    fg_scatter_ok = (vkCreateComputePipelines(dev, ctx_->pipeline_cache(), 1, &fgscpci, nullptr,
                                              &fg_scatter_pipeline_) == VK_SUCCESS);
  }
  if (fg_bloom_comp_ != VK_NULL_HANDLE) {
    VkComputePipelineCreateInfo fgbcpci{};
    fgbcpci.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
    fgbcpci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    fgbcpci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    fgbcpci.stage.module = fg_bloom_comp_;
    fgbcpci.stage.pName = "main";
    fgbcpci.layout = fg_bloom_layout_;
    if (vkCreateComputePipelines(dev, ctx_->pipeline_cache(), 1, &fgbcpci, nullptr,
                                 &fg_bloom_pipeline_) != VK_SUCCESS) {
      fg_bloom_pipeline_ = VK_NULL_HANDLE;
    }
  }
  fg_ready_ = fg_interp_ok && fg_scatter_ok;

  VkPushConstantRange easu_pcr{VK_SHADER_STAGE_COMPUTE_BIT, 0, 16};
  VkPipelineLayoutCreateInfo elci{};
  elci.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
  elci.setLayoutCount = 1;
  elci.pSetLayouts = &easu_set_layout_;
  elci.pushConstantRangeCount = 1;
  elci.pPushConstantRanges = &easu_pcr;
  if (vkCreatePipelineLayout(dev, &elci, nullptr, &easu_layout_) != VK_SUCCESS) {
    return false;
  }

  VkPushConstantRange taau_pcr{VK_SHADER_STAGE_COMPUTE_BIT, 0, 32};
  VkPipelineLayoutCreateInfo tlci{};
  tlci.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
  tlci.setLayoutCount = 1;
  tlci.pSetLayouts = &taau_set_layout_;
  tlci.pushConstantRangeCount = 1;
  tlci.pPushConstantRanges = &taau_pcr;
  if (vkCreatePipelineLayout(dev, &tlci, nullptr, &taau_layout_) != VK_SUCCESS) {
    return false;
  }

  VkPushConstantRange rcas_pcr{VK_SHADER_STAGE_FRAGMENT_BIT, 0, 32};
  VkPipelineLayoutCreateInfo rlci{};
  rlci.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
  rlci.setLayoutCount = 1;
  rlci.pSetLayouts = &rcas_set_layout_;
  rlci.pushConstantRangeCount = 1;
  rlci.pPushConstantRanges = &rcas_pcr;
  if (vkCreatePipelineLayout(dev, &rlci, nullptr, &rcas_layout_) != VK_SUCCESS) {
    return false;
  }

  VkComputePipelineCreateInfo cpci{};
  cpci.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
  cpci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
  cpci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
  cpci.stage.pName = "main";

  cpci.stage.module = easu_comp_;
  cpci.layout = easu_layout_;
  if (vkCreateComputePipelines(dev, ctx_->pipeline_cache(), 1, &cpci, nullptr, &easu_pipeline_) !=
      VK_SUCCESS) {
    return false;
  }

  cpci.stage.module = taau_comp_;
  cpci.layout = taau_layout_;
  if (vkCreateComputePipelines(dev, ctx_->pipeline_cache(), 1, &cpci, nullptr, &taau_pipeline_) !=
      VK_SUCCESS) {
    return false;
  }

  VkPipelineShaderStageCreateInfo rst[2]{};
  rst[0].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
  rst[0].stage = VK_SHADER_STAGE_VERTEX_BIT;
  rst[0].module = vert_;
  rst[0].pName = "main";
  rst[1].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
  rst[1].stage = VK_SHADER_STAGE_FRAGMENT_BIT;
  rst[1].module = rcas_frag_;
  rst[1].pName = "main";

  VkPipelineVertexInputStateCreateInfo vis{};
  vis.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO;
  VkPipelineInputAssemblyStateCreateInfo ias{};
  ias.sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO;
  ias.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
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
  VkPipelineColorBlendAttachmentState cba{};
  cba.colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT |
                       VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT;
  cba.blendEnable = VK_FALSE;
  VkPipelineColorBlendStateCreateInfo cbci{};
  cbci.sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO;
  cbci.attachmentCount = 1;
  cbci.pAttachments = &cba;
  VkDynamicState dyn[2] = {VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR};
  VkPipelineDynamicStateCreateInfo dsc{};
  dsc.sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO;
  dsc.dynamicStateCount = 2;
  dsc.pDynamicStates = dyn;

  VkGraphicsPipelineCreateInfo gpci{};
  gpci.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO;
  gpci.stageCount = 2;
  gpci.pStages = rst;
  gpci.pVertexInputState = &vis;
  gpci.pInputAssemblyState = &ias;
  gpci.pViewportState = &vps;
  gpci.pRasterizationState = &rps;
  gpci.pMultisampleState = &msp;
  gpci.pColorBlendState = &cbci;
  gpci.pDynamicState = &dsc;
  gpci.layout = rcas_layout_;

  VkPipelineRenderingCreateInfoKHR prci{};
  prci.sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO_KHR;
  prci.colorAttachmentCount = 1;
  prci.pColorAttachmentFormats = &format_;
  gpci.pNext = &prci;

  return vkCreateGraphicsPipelines(dev, ctx_->pipeline_cache(), 1, &gpci, nullptr,
                                   &rcas_pipeline_) == VK_SUCCESS;
}

bool PostPass::ensure_bloom_targets(uint32_t src_w, uint32_t src_h) {
  if (!ctx_ || !ctx_->is_valid()) return false;
  const uint32_t bw = std::max(16u, src_w / 4u);
  const uint32_t bh = std::max(16u, src_h / 4u);
  if (bloom_a_.valid() && bloom_b_.valid() && bloom_w_ == bw && bloom_h_ == bh) {
    return true;
  }
  ctx_->wait_idle();
  destroy_bloom_targets();

  ImageCreateDesc desc{};
  desc.width = bw;
  desc.height = bh;
  desc.mip_levels = 1;
  desc.format = VK_FORMAT_R16G16B16A16_SFLOAT;
  desc.usage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
  bloom_a_ = create_image_2d(*ctx_, desc);
  bloom_b_ = create_image_2d(*ctx_, desc);
  if (!bloom_a_.valid() || !bloom_b_.valid()) {
    destroy_bloom_targets();
    return false;
  }
  if (!ctx_->immediate_submit([&](VkCommandBuffer cmd) {
        cmd_transition_image(cmd, bloom_a_, VK_IMAGE_LAYOUT_GENERAL);
        cmd_transition_image(cmd, bloom_b_, VK_IMAGE_LAYOUT_GENERAL);
      })) {
    destroy_bloom_targets();
    return false;
  }
  bloom_w_ = bw;
  bloom_h_ = bh;
  update_bloom_blur_sets();
  update_upscale_sets();
  update_fg_sets();
  return true;
}

bool PostPass::ensure_upscale_targets(uint32_t in_w, uint32_t in_h, uint32_t out_w, uint32_t out_h) {
  if (!ctx_ || !ctx_->is_valid()) return false;
  in_w = std::max(1u, in_w);
  in_h = std::max(1u, in_h);
  out_w = std::max(1u, out_w);
  out_h = std::max(1u, out_h);
  if (sdr_internal_.valid() && upscaled_.valid() && taau_hist_[0].valid() &&
      taau_hist_[1].valid() && in_w_ == in_w && in_h_ == in_h && out_w_ == out_w &&
      out_h_ == out_h) {
    return true;
  }
  ctx_->wait_idle();
  destroy_upscale_targets();

  ImageCreateDesc in_desc{};
  in_desc.width = in_w;
  in_desc.height = in_h;
  in_desc.mip_levels = 1;
  in_desc.format = VK_FORMAT_R16G16B16A16_SFLOAT;
  in_desc.usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT |
                  VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
  sdr_internal_ = create_image_2d(*ctx_, in_desc);

  ImageCreateDesc out_desc{};
  out_desc.width = out_w;
  out_desc.height = out_h;
  out_desc.mip_levels = 1;
  out_desc.format = VK_FORMAT_R16G16B16A16_SFLOAT;
  out_desc.usage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT |
                   VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
  upscaled_ = create_image_2d(*ctx_, out_desc);
  taau_hist_[0] = create_image_2d(*ctx_, out_desc);
  taau_hist_[1] = create_image_2d(*ctx_, out_desc);

  if (!sdr_internal_.valid() || !upscaled_.valid() || !taau_hist_[0].valid() ||
      !taau_hist_[1].valid()) {
    destroy_upscale_targets();
    return false;
  }

  const VkClearColorValue black{};
  const VkImageSubresourceRange r{VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
  const bool ok = ctx_->immediate_submit([&](VkCommandBuffer cmd) {
    cmd_transition_image(cmd, sdr_internal_, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
    for (Image* img : {&upscaled_, &taau_hist_[0], &taau_hist_[1]}) {
      cmd_transition_image(cmd, img->handle, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_UNDEFINED,
                           VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 0, 1);
      vkCmdClearColorImage(cmd, img->handle, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &black, 1, &r);
      cmd_transition_image(cmd, img->handle, VK_IMAGE_ASPECT_COLOR_BIT,
                           VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                           VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, 0, 1);
      img->layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    }
  });
  if (!ok) {
    destroy_upscale_targets();
    return false;
  }
  in_w_ = in_w;
  in_h_ = in_h;
  out_w_ = out_w;
  out_h_ = out_h;
  taau_dst_ = 0;
  update_upscale_sets();
  if (frame_gen_enabled_ && fg_ready_) {
    ensure_fg_targets(in_w, in_h, out_w, out_h);
  }
  return true;
}

bool PostPass::ensure_fg_targets(uint32_t in_w, uint32_t in_h, uint32_t out_w, uint32_t out_h) {
  if (!ctx_ || !ctx_->is_valid() || !fg_ready_) return false;
  in_w = std::max(1u, in_w);
  in_h = std::max(1u, in_h);
  out_w = std::max(1u, out_w);
  out_h = std::max(1u, out_h);
  if (fg_colors_[0].valid() && fg_colors_[1].valid() && fg_interp_.valid() &&
      fg_prev_depth_.valid() && fg_mid_id_.valid() && fg_colors_[0].width == out_w &&
      fg_colors_[0].height == out_h && fg_prev_depth_.width == in_w &&
      fg_prev_depth_.height == in_h && fg_mid_id_.width == in_w && fg_mid_id_.height == in_h) {
    update_fg_sets();
    return true;
  }
  ctx_->wait_idle();
  destroy_fg_targets();

  ImageCreateDesc cdesc{};
  cdesc.width = out_w;
  cdesc.height = out_h;
  cdesc.mip_levels = 1;
  cdesc.format = VK_FORMAT_R16G16B16A16_SFLOAT;
  cdesc.usage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT |
                VK_IMAGE_USAGE_TRANSFER_DST_BIT;
  fg_colors_[0] = create_image_2d(*ctx_, cdesc);
  fg_colors_[1] = create_image_2d(*ctx_, cdesc);
  fg_interp_ = create_image_2d(*ctx_, cdesc);

  ImageCreateDesc ddesc{};
  ddesc.width = in_w;
  ddesc.height = in_h;
  ddesc.mip_levels = 1;
  ddesc.format = VK_FORMAT_R32_SFLOAT;
  ddesc.usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
  fg_prev_depth_ = create_image_2d(*ctx_, ddesc);

  ImageCreateDesc mdesc{};
  mdesc.width = in_w;
  mdesc.height = in_h;
  mdesc.mip_levels = 1;
  mdesc.format = VK_FORMAT_R32_UINT;
  mdesc.usage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
  fg_mid_id_ = create_image_2d(*ctx_, mdesc);

  if (!fg_colors_[0].valid() || !fg_colors_[1].valid() || !fg_interp_.valid() ||
      !fg_prev_depth_.valid() || !fg_mid_id_.valid()) {
    destroy_fg_targets();
    return false;
  }
  const VkClearColorValue black{};
  const VkClearColorValue far_d{{1e4f, 1e4f, 1e4f, 1e4f}};
  VkClearColorValue empty_id{};
  empty_id.uint32[0] = empty_id.uint32[1] = empty_id.uint32[2] = empty_id.uint32[3] = 0xFFFFFFFFu;
  const VkImageSubresourceRange r{VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
  const bool ok = ctx_->immediate_submit([&](VkCommandBuffer cmd) {
    for (Image* img : {&fg_colors_[0], &fg_colors_[1], &fg_interp_}) {
      cmd_transition_image(cmd, img->handle, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_UNDEFINED,
                           VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 0, 1);
      vkCmdClearColorImage(cmd, img->handle, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &black, 1, &r);
      cmd_transition_image(cmd, img->handle, VK_IMAGE_ASPECT_COLOR_BIT,
                           VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                           VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, 0, 1);
      img->layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    }
    cmd_transition_image(cmd, fg_prev_depth_.handle, VK_IMAGE_ASPECT_COLOR_BIT,
                         VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 0, 1);
    vkCmdClearColorImage(cmd, fg_prev_depth_.handle, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &far_d, 1, &r);
    cmd_transition_image(cmd, fg_prev_depth_.handle, VK_IMAGE_ASPECT_COLOR_BIT,
                         VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                         VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, 0, 1);
    fg_prev_depth_.layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;

    cmd_transition_image(cmd, fg_mid_id_.handle, VK_IMAGE_ASPECT_COLOR_BIT,
                         VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 0, 1);
    vkCmdClearColorImage(cmd, fg_mid_id_.handle, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &empty_id, 1, &r);
    cmd_transition_image(cmd, fg_mid_id_.handle, VK_IMAGE_ASPECT_COLOR_BIT,
                         VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_GENERAL, 0, 1);
    fg_mid_id_.layout = VK_IMAGE_LAYOUT_GENERAL;
  });
  if (!ok) {
    destroy_fg_targets();
    return false;
  }
  reset_fg_history();
  update_fg_sets();
  return true;
}

void PostPass::destroy_fg_targets() {
  if (ctx_ && ctx_->is_valid()) {
    destroy_image(*ctx_, fg_colors_[0]);
    destroy_image(*ctx_, fg_colors_[1]);
    destroy_image(*ctx_, fg_interp_);
    destroy_image(*ctx_, fg_prev_depth_);
    destroy_image(*ctx_, fg_mid_id_);
  }
  fg_colors_[0] = Image{};
  fg_colors_[1] = Image{};
  fg_interp_ = Image{};
  fg_prev_depth_ = Image{};
  fg_mid_id_ = Image{};
  reset_fg_history();
}

void PostPass::destroy_bloom_targets() {
  if (ctx_ && ctx_->is_valid()) {
    destroy_image(*ctx_, bloom_a_);
    destroy_image(*ctx_, bloom_b_);
  }
  bloom_a_ = Image{};
  bloom_b_ = Image{};
  bloom_w_ = 0;
  bloom_h_ = 0;
}

void PostPass::destroy_upscale_targets() {
  if (ctx_ && ctx_->is_valid()) {
    destroy_image(*ctx_, sdr_internal_);
    destroy_image(*ctx_, upscaled_);
    destroy_image(*ctx_, taau_hist_[0]);
    destroy_image(*ctx_, taau_hist_[1]);
  }
  sdr_internal_ = Image{};
  upscaled_ = Image{};
  taau_hist_[0] = Image{};
  taau_hist_[1] = Image{};
  in_w_ = in_h_ = out_w_ = out_h_ = 0;
  taau_dst_ = 0;
}

void PostPass::update_bloom_blur_sets() {
  if (!ctx_ || !ctx_->is_valid() || !bloom_a_.valid() || !bloom_b_.valid()) {
    return;
  }
  const VkImageView srcs[2] = {bloom_a_.view, bloom_b_.view};
  const VkImageView dsts[2] = {bloom_b_.view, bloom_a_.view};
  for (int i = 0; i < 2; ++i) {
    if (sets_blur_[i] == VK_NULL_HANDLE) continue;
    VkDescriptorImageInfo ii[2]{};
    ii[0] = {pt_sampler_, srcs[i], VK_IMAGE_LAYOUT_GENERAL};
    ii[1] = {VK_NULL_HANDLE, dsts[i], VK_IMAGE_LAYOUT_GENERAL};
    VkWriteDescriptorSet ws[2]{};
    ws[0].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    ws[0].dstSet = sets_blur_[i];
    ws[0].dstBinding = 0;
    ws[0].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    ws[0].descriptorCount = 1;
    ws[0].pImageInfo = &ii[0];
    ws[1].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    ws[1].dstSet = sets_blur_[i];
    ws[1].dstBinding = 1;
    ws[1].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
    ws[1].descriptorCount = 1;
    ws[1].pImageInfo = &ii[1];
    vkUpdateDescriptorSets(ctx_->device(), 2, ws, 0, nullptr);
  }
}

void PostPass::update_upscale_sets() {
  if (!ctx_ || !ctx_->is_valid() || !sdr_internal_.valid() || !upscaled_.valid() ||
      !taau_hist_[0].valid() || !taau_hist_[1].valid()) {
    return;
  }
  const VkDevice dev = ctx_->device();
  if (set_easu_ != VK_NULL_HANDLE) {
    VkDescriptorImageInfo ei[2]{
        {pt_sampler_, sdr_internal_.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL},
        {VK_NULL_HANDLE, upscaled_.view, VK_IMAGE_LAYOUT_GENERAL},
    };
    VkWriteDescriptorSet ew[2]{};
    ew[0] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, set_easu_, 0, 0, 1,
             VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &ei[0], nullptr, nullptr};
    ew[1] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, set_easu_, 1, 0, 1,
             VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &ei[1], nullptr, nullptr};
    vkUpdateDescriptorSets(dev, 2, ew, 0, nullptr);
  }

  const VkImageView mv = pt_motion_view_ ? pt_motion_view_ : sdr_internal_.view;
  const VkImageView dv = pt_depth_view_ ? pt_depth_view_ : sdr_internal_.view;
  const VkImageLayout mv_lay = pt_motion_view_ ? VK_IMAGE_LAYOUT_GENERAL : VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
  const VkImageLayout dv_lay = pt_depth_view_ ? VK_IMAGE_LAYOUT_GENERAL : VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
  for (uint32_t dst = 0; dst < 2u; ++dst) {
    if (sets_taau_[dst] == VK_NULL_HANDLE) continue;
    const uint32_t src = 1u - dst;
    VkDescriptorImageInfo ti[5]{
        {pt_sampler_, sdr_internal_.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL},
        {nearest_sampler_, mv, mv_lay},
        {nearest_sampler_, dv, dv_lay},
        {pt_sampler_, taau_hist_[src].view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL},
        {VK_NULL_HANDLE, taau_hist_[dst].view, VK_IMAGE_LAYOUT_GENERAL},
    };
    VkWriteDescriptorSet tw[5]{};
    for (int b = 0; b < 4; ++b) {
      tw[b] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, sets_taau_[dst],
               static_cast<uint32_t>(b), 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &ti[b],
               nullptr, nullptr};
    }
    tw[4] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, sets_taau_[dst], 4, 0, 1,
             VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &ti[4], nullptr, nullptr};
    vkUpdateDescriptorSets(dev, 5, tw, 0, nullptr);
  }

  const VkImageView rcas_views[4] = {taau_hist_[0].view, taau_hist_[1].view, upscaled_.view,
                                     sdr_internal_.view};
  const VkImageView bloom_v = bloom_a_.valid() ? bloom_a_.view : sdr_internal_.view;
  const VkImageLayout bloom_lay =
      bloom_a_.valid() ? VK_IMAGE_LAYOUT_GENERAL : VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
  for (int i = 0; i < 4; ++i) {
    if (sets_rcas_[i] == VK_NULL_HANDLE) continue;
    VkDescriptorImageInfo ri[2]{
        {pt_sampler_, rcas_views[i], VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL},
        {pt_sampler_, bloom_v, bloom_lay},
    };
    VkWriteDescriptorSet rw[2]{
        {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, sets_rcas_[i], 0, 0, 1,
         VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &ri[0], nullptr, nullptr},
        {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, sets_rcas_[i], 1, 0, 1,
         VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &ri[1], nullptr, nullptr},
    };
    vkUpdateDescriptorSets(dev, 2, rw, 0, nullptr);
  }
}

void PostPass::update_fg_sets() {
  if (!ctx_ || !ctx_->is_valid() || !fg_colors_[0].valid() || !fg_colors_[1].valid() ||
      !fg_interp_.valid() || !fg_prev_depth_.valid() || !fg_mid_id_.valid()) {
    return;
  }
  const VkDevice dev = ctx_->device();
  const VkImageView mv = pt_motion_view_ ? pt_motion_view_ : sdr_internal_.view;
  const VkImageView dv = pt_depth_view_ ? pt_depth_view_ : fg_prev_depth_.view;
  const VkImageLayout mv_lay = pt_motion_view_ ? VK_IMAGE_LAYOUT_GENERAL : VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
  const VkImageLayout dv_lay = pt_depth_view_ ? VK_IMAGE_LAYOUT_GENERAL : VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
  for (uint32_t cur = 0; cur < 2u; ++cur) {
    if (sets_fg_[cur] == VK_NULL_HANDLE) continue;
    const uint32_t prev = 1u - cur;
    VkDescriptorImageInfo fi[7]{
        {pt_sampler_, fg_colors_[prev].view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL},
        {pt_sampler_, fg_colors_[cur].view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL},
        {nearest_sampler_, mv, mv_lay},
        {nearest_sampler_, dv, dv_lay},
        {nearest_sampler_, fg_prev_depth_.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL},
        {VK_NULL_HANDLE, fg_interp_.view, VK_IMAGE_LAYOUT_GENERAL},
        {VK_NULL_HANDLE, fg_mid_id_.view, VK_IMAGE_LAYOUT_GENERAL},
    };
    VkWriteDescriptorSet fw[7]{};
    for (int b = 0; b < 5; ++b) {
      fw[b] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, sets_fg_[cur],
               static_cast<uint32_t>(b), 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &fi[b],
               nullptr, nullptr};
    }
    fw[5] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, sets_fg_[cur], 5, 0, 1,
             VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &fi[5], nullptr, nullptr};
    fw[6] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, sets_fg_[cur], 6, 0, 1,
             VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &fi[6], nullptr, nullptr};
    vkUpdateDescriptorSets(dev, 7, fw, 0, nullptr);
  }
  if (set_fg_scatter_ != VK_NULL_HANDLE) {
    VkDescriptorImageInfo si[3]{
        {nearest_sampler_, mv, mv_lay},
        {nearest_sampler_, dv, dv_lay},
        {VK_NULL_HANDLE, fg_mid_id_.view, VK_IMAGE_LAYOUT_GENERAL},
    };
    VkWriteDescriptorSet sw[3]{
        {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, set_fg_scatter_, 0, 0, 1,
         VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &si[0], nullptr, nullptr},
        {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, set_fg_scatter_, 1, 0, 1,
         VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &si[1], nullptr, nullptr},
        {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, set_fg_scatter_, 2, 0, 1,
         VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &si[2], nullptr, nullptr},
    };
    vkUpdateDescriptorSets(dev, 3, sw, 0, nullptr);
  }
  const VkImageView fg_rcas[3] = {fg_colors_[0].view, fg_colors_[1].view, fg_interp_.view};
  const VkImageView bloom_v =
      bloom_a_.valid() ? bloom_a_.view
                       : (sdr_internal_.valid() ? sdr_internal_.view : fg_colors_[0].view);
  const VkImageLayout bloom_lay =
      bloom_a_.valid() ? VK_IMAGE_LAYOUT_GENERAL : VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
  for (int i = 0; i < 3; ++i) {
    if (sets_rcas_[4 + i] != VK_NULL_HANDLE) {
      VkDescriptorImageInfo ri[2]{
          {pt_sampler_, fg_rcas[i], VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL},
          {pt_sampler_, bloom_v, bloom_lay},
      };
      VkWriteDescriptorSet rw[2]{
          {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, sets_rcas_[4 + i], 0, 0, 1,
           VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &ri[0], nullptr, nullptr},
          {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, sets_rcas_[4 + i], 1, 0, 1,
           VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &ri[1], nullptr, nullptr},
      };
      vkUpdateDescriptorSets(dev, 2, rw, 0, nullptr);
    }
    if (bloom_a_.valid() && sets_fg_bloom_[i] != VK_NULL_HANDLE) {
      VkDescriptorImageInfo bi[2]{
          {pt_sampler_, fg_rcas[i], VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL},
          {VK_NULL_HANDLE, bloom_a_.view, VK_IMAGE_LAYOUT_GENERAL},
      };
      VkWriteDescriptorSet bw[2]{
          {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, sets_fg_bloom_[i], 0, 0, 1,
           VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &bi[0], nullptr, nullptr},
          {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, sets_fg_bloom_[i], 1, 0, 1,
           VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &bi[1], nullptr, nullptr},
      };
      vkUpdateDescriptorSets(dev, 2, bw, 0, nullptr);
    }
  }
}

void PostPass::write_extract_set_images(uint32_t set_idx, VkImageView demod, VkImageView albedo,
                                        VkImageView spec, VkImageView emis) {
  if (!ctx_ || !ctx_->is_valid() || !bloom_a_.valid() || set_idx >= 5u ||
      sets_extract_[set_idx] == VK_NULL_HANDLE) {
    return;
  }
  const VkImageView views[4] = {demod, albedo, spec, emis};
  VkDescriptorImageInfo infos[5]{};
  VkWriteDescriptorSet writes[5]{};
  for (int i = 0; i < 4; ++i) {
    infos[i] = {pt_sampler_, views[i], VK_IMAGE_LAYOUT_GENERAL};
    writes[i] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, sets_extract_[set_idx],
                 static_cast<uint32_t>(i), 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                 &infos[i], nullptr, nullptr};
  }
  infos[4] = {VK_NULL_HANDLE, bloom_a_.view, VK_IMAGE_LAYOUT_GENERAL};
  writes[4] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, sets_extract_[set_idx], 4, 0, 1,
               VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &infos[4], nullptr, nullptr};
  vkUpdateDescriptorSets(ctx_->device(), 5, writes, 0, nullptr);
}

void PostPass::write_set_images(uint32_t set_idx, VkImageView demod, VkImageView albedo,
                                VkImageView spec, VkImageView emis, VkImageView norm_depth) {
  if (!ctx_ || !ctx_->is_valid() || set_idx >= 5u || sets_[set_idx] == VK_NULL_HANDLE) return;
  const uint32_t bindings[6] = {0, 1, 2, 3, 6, 7};
  const VkImageView bloom_v = bloom_a_.valid() ? bloom_a_.view : emis;
  const VkImageView views[6] = {demod, albedo, spec, emis, norm_depth, bloom_v};
  VkDescriptorImageInfo infos[6]{};
  VkWriteDescriptorSet writes[6]{};
  for (int i = 0; i < 6; ++i) {
    infos[i] = {pt_sampler_, views[i], VK_IMAGE_LAYOUT_GENERAL};
    writes[i] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, sets_[set_idx], bindings[i], 0, 1,
                 VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &infos[i], nullptr, nullptr};
  }
  vkUpdateDescriptorSets(ctx_->device(), 6, writes, 0, nullptr);
}

void PostPass::update_descriptors(const PtOutputs& pt) {
  if (!initialized_) return;
  pt_motion_view_ = pt.motion_vector.view;
  pt_depth_view_ = pt.linear_depth.view;
  if (bloom_ready_) {
    ensure_bloom_targets(pt.demod_diffuse.width, pt.demod_diffuse.height);
  }
  if (upscale_ready_) {
    ensure_upscale_targets(pt.demod_diffuse.width, pt.demod_diffuse.height,
                           out_w_ ? out_w_ : pt.demod_diffuse.width,
                           out_h_ ? out_h_ : pt.demod_diffuse.height);
    update_upscale_sets();
    if (frame_gen_enabled_ && fg_ready_) {
      ensure_fg_targets(pt.demod_diffuse.width, pt.demod_diffuse.height,
                        out_w_ ? out_w_ : pt.demod_diffuse.width,
                        out_h_ ? out_h_ : pt.demod_diffuse.height);
    }
  }
  for (uint32_t s = 0; s < 5u; ++s) {
    write_set_images(s, pt.demod_diffuse.view, pt.albedo.view, pt.specular.view, pt.emissive.view,
                     pt.albedo.view);
    write_extract_set_images(s, pt.demod_diffuse.view, pt.albedo.view, pt.specular.view,
                             pt.emissive.view);
  }
}

void PostPass::bind_taa_sets(const PtOutputs& pt, const TaaPass& taa) {
  if (!initialized_) return;
  pt_motion_view_ = pt.motion_vector.view;
  pt_depth_view_ = pt.linear_depth.view;
  if (bloom_ready_) {
    ensure_bloom_targets(pt.demod_diffuse.width, pt.demod_diffuse.height);
  }
  if (upscale_ready_) {
    ensure_upscale_targets(pt.demod_diffuse.width, pt.demod_diffuse.height,
                           out_w_ ? out_w_ : pt.demod_diffuse.width,
                           out_h_ ? out_h_ : pt.demod_diffuse.height);
    update_upscale_sets();
    if (frame_gen_enabled_ && fg_ready_) {
      ensure_fg_targets(pt.demod_diffuse.width, pt.demod_diffuse.height,
                        out_w_ ? out_w_ : pt.demod_diffuse.width,
                        out_h_ ? out_h_ : pt.demod_diffuse.height);
    }
  }
  if (taa.ready()) {
    write_set_images(0u, taa.hist_view(0u, 0u), pt.albedo.view, taa.hist_view(0u, 1u),
                     taa.zero_view(), taa.hist_view(0u, 2u));
    write_set_images(1u, taa.hist_view(1u, 0u), pt.albedo.view, taa.hist_view(1u, 1u),
                     taa.zero_view(), taa.hist_view(1u, 2u));
    write_set_images(2u, pt.demod_diffuse.view, pt.albedo.view, pt.specular.view, pt.emissive.view,
                     taa.zero_view());

    write_extract_set_images(0u, taa.hist_view(0u, 0u), pt.albedo.view, taa.hist_view(0u, 1u),
                             taa.zero_view());
    write_extract_set_images(1u, taa.hist_view(1u, 0u), pt.albedo.view, taa.hist_view(1u, 1u),
                             taa.zero_view());
    write_extract_set_images(2u, pt.demod_diffuse.view, pt.albedo.view, pt.specular.view,
                             pt.emissive.view);

    const VkImageView adiff = taa.atrous_ready() ? taa.atrous_diff_view() : taa.hist_view(0u, 0u);
    const VkImageView aspec = taa.atrous_ready() ? taa.atrous_spec_view() : taa.hist_view(0u, 1u);
    write_set_images(3u, adiff, pt.albedo.view, aspec, taa.zero_view(), taa.hist_view(0u, 2u));
    write_set_images(4u, taa.atrous_ready() ? adiff : taa.hist_view(1u, 0u), pt.albedo.view,
                     taa.atrous_ready() ? aspec : taa.hist_view(1u, 1u),
                     taa.zero_view(), taa.hist_view(1u, 2u));
    write_extract_set_images(3u, adiff, pt.albedo.view, aspec, taa.zero_view());
    write_extract_set_images(4u, taa.atrous_ready() ? adiff : taa.hist_view(1u, 0u), pt.albedo.view,
                             taa.atrous_ready() ? aspec : taa.hist_view(1u, 1u), taa.zero_view());
  } else {
    update_descriptors(pt);
  }
}

bool PostPass::resize(const PtOutputs& pt, VkExtent2D output_extent) {
  if (!initialized_) return true;
  pt_motion_view_ = pt.motion_vector.view;
  pt_depth_view_ = pt.linear_depth.view;
  if (bloom_ready_) {
    ensure_bloom_targets(pt.demod_diffuse.width, pt.demod_diffuse.height);
  }
  if (upscale_ready_) {
    const bool ok = ensure_upscale_targets(pt.demod_diffuse.width, pt.demod_diffuse.height,
                                           std::max(1u, output_extent.width),
                                           std::max(1u, output_extent.height));
    sync_look_ubo();
    return ok;
  }
  return true;
}

void PostPass::run_bloom_pass(VkCommandBuffer cmd, uint32_t s_idx) {
  if (bloom_enabled_ && bloom_ready_ && bloom_a_.valid() && bloom_b_.valid() && bloom_w_ > 0u &&
      bloom_h_ > 0u) {
    const uint32_t gx = (bloom_w_ + 7u) / 8u;
    const uint32_t gy = (bloom_h_ + 7u) / 8u;
    struct BloomExtractPush {
      uint32_t dst_w, dst_h;
      float threshold, max_clamp;
    } ep{bloom_w_, bloom_h_, bloom_threshold_, 20.0f};
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, extract_pipeline_);
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, extract_layout_, 0, 1,
                            &sets_extract_[s_idx], 0, nullptr);
    vkCmdPushConstants(cmd, extract_layout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(ep), &ep);
    vkCmdDispatch(cmd, gx, gy, 1u);

    cmd_memory_barrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                       VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT,
                       VK_ACCESS_SHADER_READ_BIT);

    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, blur_pipeline_);
    const float scales[3] = {1.0f, 2.0f, 4.0f};
    for (float sc : scales) {
      struct BloomBlurPush {
        uint32_t dst_w, dst_h;
        float step_u, step_v;
      } bp_h{bloom_w_, bloom_h_, sc / static_cast<float>(bloom_w_), 0.0f};
      vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, blur_layout_, 0, 1,
                              &sets_blur_[0], 0, nullptr);
      vkCmdPushConstants(cmd, blur_layout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(bp_h), &bp_h);
      vkCmdDispatch(cmd, gx, gy, 1u);

      cmd_memory_barrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                         VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT,
                         VK_ACCESS_SHADER_READ_BIT);

      BloomBlurPush bp_v{bloom_w_, bloom_h_, 0.0f, sc / static_cast<float>(bloom_h_)};
      vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, blur_layout_, 0, 1,
                              &sets_blur_[1], 0, nullptr);
      vkCmdPushConstants(cmd, blur_layout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(bp_v), &bp_v);
      vkCmdDispatch(cmd, gx, gy, 1u);

      cmd_memory_barrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                         VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT,
                         VK_ACCESS_SHADER_READ_BIT);
    }

    cmd_memory_barrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                       VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT,
                       VK_ACCESS_SHADER_READ_BIT);
  }
}

const Image* PostPass::run_composite_and_upscale(VkCommandBuffer cmd, uint32_t s_idx,
                                                 float jitter_px_x, float jitter_px_y,
                                                 bool taau_reset, bool use_unjitter,
                                                 uint32_t* out_rcas_set) {
  // 1) Composite -> internal RGBA16F (SDR perceptual or Rec.709 PQ)
  const VkExtent2D in_ext{in_w_, in_h_};
  cmd_transition_image(cmd, sdr_internal_.handle, VK_IMAGE_ASPECT_COLOR_BIT,
                       VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                       VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, 0, 1);
  {
    VkViewport vp{0.0f, 0.0f, static_cast<float>(in_w_), static_cast<float>(in_h_), 0.0f, 1.0f};
    VkRect2D sc{{0, 0}, in_ext};
    vkCmdSetViewport(cmd, 0, 1, &vp);
    vkCmdSetScissor(cmd, 0, 1, &sc);

    VkRenderingAttachmentInfo att{};
    att.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
    att.imageView = sdr_internal_.view;
    att.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
    att.loadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
    att.storeOp = VK_ATTACHMENT_STORE_OP_STORE;

    VkRenderingInfo ri{};
    ri.sType = VK_STRUCTURE_TYPE_RENDERING_INFO;
    ri.renderArea = {{0, 0}, in_ext};
    ri.layerCount = 1;
    ri.colorAttachmentCount = 1;
    ri.pColorAttachments = &att;

    vkCmdBeginRendering(cmd, &ri);
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline_internal_);
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, layout_, 0, 1, &sets_[s_idx], 0,
                            nullptr);
    vkCmdDraw(cmd, 3, 1, 0, 0);
    vkCmdEndRendering(cmd);
  }
  cmd_transition_image(cmd, sdr_internal_.handle, VK_IMAGE_ASPECT_COLOR_BIT,
                       VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                       VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, 0, 1);

  // 2) Spatial FSR EASU or Temporal Output-Res Catmull-Rom TAA / TAAU
  uint32_t rcas_src_set = 3u;
  const Image* out_img = &sdr_internal_;
  const uint32_t gx = (out_w_ + 7u) / 8u;
  const uint32_t gy = (out_h_ + 7u) / 8u;
  const bool run_taau = (upscaler_mode_ == core::UpscalerMode::Taau) ||
                        (upscaler_mode_ == core::UpscalerMode::Off && aa_enabled_);
  if (upscaler_mode_ == core::UpscalerMode::Fsr) {
    cmd_transition_image(cmd, upscaled_.handle, VK_IMAGE_ASPECT_COLOR_BIT,
                         VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_IMAGE_LAYOUT_GENERAL, 0, 1);
    struct EasuPush {
      uint32_t in_w, in_h, out_w, out_h;
    } ep{in_w_, in_h_, out_w_, out_h_};
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, easu_pipeline_);
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, easu_layout_, 0, 1, &set_easu_, 0,
                            nullptr);
    vkCmdPushConstants(cmd, easu_layout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(ep), &ep);
    vkCmdDispatch(cmd, gx, gy, 1u);
    cmd_transition_image(cmd, upscaled_.handle, VK_IMAGE_ASPECT_COLOR_BIT,
                         VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, 0, 1);
    rcas_src_set = 2u;
    out_img = &upscaled_;
  } else if (run_taau) {
    const uint32_t dst = taau_dst_ & 1u;
    cmd_transition_image(cmd, taau_hist_[dst].handle, VK_IMAGE_ASPECT_COLOR_BIT,
                         VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_IMAGE_LAYOUT_GENERAL, 0, 1);
    const bool eff_unjitter = use_unjitter || (in_w_ != out_w_ || in_h_ != out_h_);
    struct TaauPush {
      uint32_t out_w, out_h, in_w, in_h;
      float jitter_px_x, jitter_px_y;
      uint32_t reset, use_unjitter;
    } tp{out_w_, out_h_, in_w_, in_h_, jitter_px_x, jitter_px_y, taau_reset ? 1u : 0u,
         eff_unjitter ? 1u : 0u};
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, taau_pipeline_);
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, taau_layout_, 0, 1,
                            &sets_taau_[dst], 0, nullptr);
    vkCmdPushConstants(cmd, taau_layout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(tp), &tp);
    vkCmdDispatch(cmd, gx, gy, 1u);
    cmd_transition_image(cmd, taau_hist_[dst].handle, VK_IMAGE_ASPECT_COLOR_BIT,
                         VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, 0, 1);
    rcas_src_set = dst;
    out_img = &taau_hist_[dst];
    taau_dst_ ^= 1u;
  }
  if (out_rcas_set) *out_rcas_set = rcas_src_set;
  return out_img;
}

void PostPass::run_fg_bloom_pass(VkCommandBuffer cmd, uint32_t fg_src_idx) {
  if (!bloom_enabled_ || !bloom_ready_ || !bloom_a_.valid() || !bloom_b_.valid() ||
      bloom_w_ == 0u || bloom_h_ == 0u || fg_bloom_pipeline_ == VK_NULL_HANDLE ||
      fg_src_idx >= 3u) {
    return;
  }
  cmd_memory_barrier(cmd, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                     VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_READ_BIT,
                     VK_ACCESS_SHADER_WRITE_BIT);

  const uint32_t gx = (bloom_w_ + 7u) / 8u;
  const uint32_t gy = (bloom_h_ + 7u) / 8u;
  struct FgBloomPush {
    uint32_t dst_w, dst_h, is_pq;
    float threshold;
  } fbp{bloom_w_, bloom_h_, is_hdr_cs(output_cs_) ? 1u : 0u, bloom_threshold_};
  vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, fg_bloom_pipeline_);
  vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, fg_bloom_layout_, 0, 1,
                          &sets_fg_bloom_[fg_src_idx], 0, nullptr);
  vkCmdPushConstants(cmd, fg_bloom_layout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(fbp), &fbp);
  vkCmdDispatch(cmd, gx, gy, 1u);

  cmd_memory_barrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                     VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT,
                     VK_ACCESS_SHADER_READ_BIT);

  vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, blur_pipeline_);
  const float scales[3] = {1.0f, 2.0f, 4.0f};
  for (float sc : scales) {
    struct BloomBlurPush {
      uint32_t dst_w, dst_h;
      float step_u, step_v;
    } bp_h{bloom_w_, bloom_h_, sc / static_cast<float>(bloom_w_), 0.0f};
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, blur_layout_, 0, 1,
                            &sets_blur_[0], 0, nullptr);
    vkCmdPushConstants(cmd, blur_layout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(bp_h), &bp_h);
    vkCmdDispatch(cmd, gx, gy, 1u);

    cmd_memory_barrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                       VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT,
                       VK_ACCESS_SHADER_READ_BIT);

    BloomBlurPush bp_v{bloom_w_, bloom_h_, 0.0f, sc / static_cast<float>(bloom_h_)};
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, blur_layout_, 0, 1,
                            &sets_blur_[1], 0, nullptr);
    vkCmdPushConstants(cmd, blur_layout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(bp_v), &bp_v);
    vkCmdDispatch(cmd, gx, gy, 1u);

    cmd_memory_barrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                       VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT,
                       VK_ACCESS_SHADER_READ_BIT);
  }

  cmd_memory_barrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                     VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT,
                     VK_ACCESS_SHADER_READ_BIT);
}

void PostPass::run_rcas_pass(VkCommandBuffer cmd, VkImageView target_view, VkExtent2D extent,
                             uint32_t rcas_src_set, float post_bloom_strength) {
  const VkExtent2D out_ext{extent.width, extent.height};
  VkViewport vp{0.0f, 0.0f, static_cast<float>(out_ext.width),
                static_cast<float>(out_ext.height), 0.0f, 1.0f};
  VkRect2D sc{{0, 0}, out_ext};
  vkCmdSetViewport(cmd, 0, 1, &vp);
  vkCmdSetScissor(cmd, 0, 1, &sc);

  const float eff_sharp = (upscaler_mode_ == core::UpscalerMode::Off && sharpness_ <= 1e-4f && aa_enabled_)
                              ? 0.22f
                              : sharpness_;
  struct RcasPush {
    uint32_t out_w, out_h, out_mode, is_pq_input;
    float sharpness, ca_strength, pad0, pad1;
  } rp{out_w_, out_h_, final_mode_for_cs(output_cs_), is_hdr_cs(output_cs_) ? 1u : 0u,
       eff_sharp, ca_enabled_ ? ca_strength_ : 0.0f, aa_enabled_ ? 1.0f : 0.0f,
       post_bloom_strength};

  VkRenderingAttachmentInfo att{};
  att.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
  att.imageView = target_view;
  att.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
  att.loadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
  att.storeOp = VK_ATTACHMENT_STORE_OP_STORE;

  VkRenderingInfo ri{};
  ri.sType = VK_STRUCTURE_TYPE_RENDERING_INFO;
  ri.renderArea = {{0, 0}, out_ext};
  ri.layerCount = 1;
  ri.colorAttachmentCount = 1;
  ri.pColorAttachments = &att;

  vkCmdBeginRendering(cmd, &ri);
  vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, rcas_pipeline_);
  vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, rcas_layout_, 0, 1,
                          &sets_rcas_[rcas_src_set], 0, nullptr);
  vkCmdPushConstants(cmd, rcas_layout_, VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(rp), &rp);
  vkCmdDraw(cmd, 3, 1, 0, 0);
  vkCmdEndRendering(cmd);
}

void PostPass::snapshot_fg_depth(VkCommandBuffer cmd, VkImage pt_depth_img) {
  if (pt_depth_img == VK_NULL_HANDLE || !fg_prev_depth_.valid()) return;
  cmd_transition_image(cmd, pt_depth_img, VK_IMAGE_ASPECT_COLOR_BIT,
                       VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, 0, 1);
  cmd_transition_image(cmd, fg_prev_depth_.handle, VK_IMAGE_ASPECT_COLOR_BIT,
                       VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                       VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 0, 1);
  VkImageCopy dc{};
  dc.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
  dc.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
  dc.extent = {in_w_, in_h_, 1};
  vkCmdCopyImage(cmd, pt_depth_img, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                 fg_prev_depth_.handle, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &dc);
  cmd_transition_image(cmd, pt_depth_img, VK_IMAGE_ASPECT_COLOR_BIT,
                       VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_IMAGE_LAYOUT_GENERAL, 0, 1);
  cmd_transition_image(cmd, fg_prev_depth_.handle, VK_IMAGE_ASPECT_COLOR_BIT,
                       VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                       VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, 0, 1);
}

void PostPass::record(VkCommandBuffer cmd, VkImageView target_view, VkExtent2D extent,
                      uint32_t set_index, float jitter_px_x, float jitter_px_y,
                      bool taau_reset, bool use_unjitter) {
  if (!ready_ || cmd == VK_NULL_HANDLE) return;
  const uint32_t s_idx = (set_index < 5u) ? set_index : 2u;

  run_bloom_pass(cmd, s_idx);

  if (!is_post_chain_active()) {
    VkViewport vp{0.0f, 0.0f, static_cast<float>(extent.width), static_cast<float>(extent.height),
                  0.0f, 1.0f};
    VkRect2D sc{{0, 0}, extent};
    vkCmdSetViewport(cmd, 0, 1, &vp);
    vkCmdSetScissor(cmd, 0, 1, &sc);

    VkRenderingAttachmentInfo att{};
    att.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
    att.imageView = target_view;
    att.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
    att.loadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
    att.storeOp = VK_ATTACHMENT_STORE_OP_STORE;

    VkRenderingInfo ri{};
    ri.sType = VK_STRUCTURE_TYPE_RENDERING_INFO;
    ri.renderArea = {{0, 0}, extent};
    ri.layerCount = 1;
    ri.colorAttachmentCount = 1;
    ri.pColorAttachments = &att;

    vkCmdBeginRendering(cmd, &ri);
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline_);
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, layout_, 0, 1, &sets_[s_idx], 0,
                            nullptr);
    vkCmdDraw(cmd, 3, 1, 0, 0);
    vkCmdEndRendering(cmd);
    return;
  }

  uint32_t rcas_src_set = 3u;
  run_composite_and_upscale(cmd, s_idx, jitter_px_x, jitter_px_y, taau_reset, use_unjitter,
                            &rcas_src_set);
  run_rcas_pass(cmd, target_view, extent, rcas_src_set);
}

bool PostPass::record_real_for_fg(VkCommandBuffer cmd, VkImageView target_view, VkExtent2D extent,
                                  VkImage pt_depth_img, uint32_t set_index, float jitter_px_x,
                                  float jitter_px_y, bool cut_or_reset) {
  if (!ready_ || cmd == VK_NULL_HANDLE) return false;
  if (!fg_ready_ || !is_post_chain_active() || !fg_colors_[0].valid()) {
    record(cmd, target_view, extent, set_index, jitter_px_x, jitter_px_y, cut_or_reset, true);
    fg_has_pending_real_ = false;
    return false;
  }

  const uint32_t s_idx = (set_index < 5u) ? set_index : 2u;
  const bool defer_bloom =
      bloom_enabled_ && bloom_ready_ && bloom_a_.valid() && (fg_bloom_pipeline_ != VK_NULL_HANDLE);
  if (!defer_bloom) {
    run_bloom_pass(cmd, s_idx);
  }

  uint32_t rcas_src_set = 3u;
  const Image* src_img = run_composite_and_upscale(cmd, s_idx, jitter_px_x, jitter_px_y,
                                                   cut_or_reset, false, &rcas_src_set);

  // Snapshot output-resolution perceptual color into fg_colors_[fg_cur_slot_]
  const uint32_t cur_slot = fg_cur_slot_ & 1u;
  cmd_transition_image(cmd, src_img->handle, VK_IMAGE_ASPECT_COLOR_BIT,
                       VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                       VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, 0, 1);
  cmd_transition_image(cmd, fg_colors_[cur_slot].handle, VK_IMAGE_ASPECT_COLOR_BIT,
                       VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                       VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 0, 1);
  if (src_img->width == out_w_ && src_img->height == out_h_) {
    VkImageCopy cpy{};
    cpy.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    cpy.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    cpy.extent = {out_w_, out_h_, 1};
    vkCmdCopyImage(cmd, src_img->handle, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                   fg_colors_[cur_slot].handle, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &cpy);
  } else {
    VkImageBlit blit{};
    blit.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    blit.srcOffsets[1] = {static_cast<int32_t>(src_img->width), static_cast<int32_t>(src_img->height), 1};
    blit.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    blit.dstOffsets[1] = {static_cast<int32_t>(out_w_), static_cast<int32_t>(out_h_), 1};
    vkCmdBlitImage(cmd, src_img->handle, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                   fg_colors_[cur_slot].handle, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &blit,
                   VK_FILTER_LINEAR);
  }
  cmd_transition_image(cmd, src_img->handle, VK_IMAGE_ASPECT_COLOR_BIT,
                       VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                       VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, 0, 1);
  cmd_transition_image(cmd, fg_colors_[cur_slot].handle, VK_IMAGE_ASPECT_COLOR_BIT,
                       VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                       VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, 0, 1);

  if (!cut_or_reset && fg_has_prev_) {
    // 1) Clear midpoint surface ID buffer to 0xFFFFFFFF and scatter relocated frame-N pixels
    cmd_memory_barrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                       VK_ACCESS_SHADER_READ_BIT, VK_ACCESS_TRANSFER_WRITE_BIT);
    VkClearColorValue empty_id{};
    empty_id.uint32[0] = empty_id.uint32[1] = empty_id.uint32[2] = empty_id.uint32[3] = 0xFFFFFFFFu;
    const VkImageSubresourceRange mid_r{VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    vkCmdClearColorImage(cmd, fg_mid_id_.handle, VK_IMAGE_LAYOUT_GENERAL, &empty_id, 1, &mid_r);
    cmd_memory_barrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                       VK_ACCESS_TRANSFER_WRITE_BIT,
                       VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);

    struct FgPush {
      uint32_t out_w, out_h, in_w, in_h;
    } fgp{out_w_, out_h_, in_w_, in_h_};
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, fg_scatter_pipeline_);
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, fg_scatter_layout_, 0, 1,
                            &set_fg_scatter_, 0, nullptr);
    vkCmdPushConstants(cmd, fg_scatter_layout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(fgp), &fgp);
    vkCmdDispatch(cmd, (in_w_ + 7u) / 8u, (in_h_ + 7u) / 8u, 1u);
    cmd_memory_barrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                       VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT,
                       VK_ACCESS_SHADER_READ_BIT);

    // 2) Synthesize midpoint frame (N - 0.5) via Vulkan compute shader and present it first!
    cmd_transition_image(cmd, fg_interp_.handle, VK_IMAGE_ASPECT_COLOR_BIT,
                         VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_IMAGE_LAYOUT_GENERAL, 0, 1);
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, fg_pipeline_);
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, fg_layout_, 0, 1,
                            &sets_fg_[cur_slot], 0, nullptr);
    vkCmdPushConstants(cmd, fg_layout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(fgp), &fgp);
    vkCmdDispatch(cmd, (out_w_ + 7u) / 8u, (out_h_ + 7u) / 8u, 1u);
    cmd_transition_image(cmd, fg_interp_.handle, VK_IMAGE_ASPECT_COLOR_BIT,
                         VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, 0, 1);
    if (defer_bloom) run_fg_bloom_pass(cmd, 2u);
    run_rcas_pass(cmd, target_view, extent, 6u, defer_bloom ? bloom_strength_ : 0.0f);
    fg_has_pending_real_ = true;
    return true;
  }

  // On cut or first frame: present real frame directly and latch as prev history
  if (defer_bloom) run_fg_bloom_pass(cmd, cur_slot);
  run_rcas_pass(cmd, target_view, extent, 4u + cur_slot, defer_bloom ? bloom_strength_ : 0.0f);
  snapshot_fg_depth(cmd, pt_depth_img);
  fg_cur_slot_ ^= 1u;
  fg_has_prev_ = true;
  fg_has_pending_real_ = false;
  return false;
}

void PostPass::record_fg_present_real(VkCommandBuffer cmd, VkImageView target_view, VkExtent2D extent,
                                      VkImage pt_depth_img) {
  if (!ready_ || !fg_ready_ || cmd == VK_NULL_HANDLE) return;
  const uint32_t cur_slot = fg_cur_slot_ & 1u;
  const bool defer_bloom =
      bloom_enabled_ && bloom_ready_ && bloom_a_.valid() && (fg_bloom_pipeline_ != VK_NULL_HANDLE);
  if (defer_bloom) run_fg_bloom_pass(cmd, cur_slot);
  run_rcas_pass(cmd, target_view, extent, 4u + cur_slot, defer_bloom ? bloom_strength_ : 0.0f);
  snapshot_fg_depth(cmd, pt_depth_img);
  fg_cur_slot_ ^= 1u;
  fg_has_prev_ = true;
  fg_has_pending_real_ = false;
}

void PostPass::destroy() {
  destroy_bloom_targets();
  destroy_upscale_targets();
  destroy_fg_targets();
  if (ctx_ && ctx_->is_valid()) {
    const VkDevice dev = ctx_->device();
    if (fg_bloom_pipeline_ != VK_NULL_HANDLE) vkDestroyPipeline(dev, fg_bloom_pipeline_, nullptr);
    if (fg_bloom_layout_ != VK_NULL_HANDLE) {
      vkDestroyPipelineLayout(dev, fg_bloom_layout_, nullptr);
    }
    if (fg_bloom_set_layout_ != VK_NULL_HANDLE) {
      vkDestroyDescriptorSetLayout(dev, fg_bloom_set_layout_, nullptr);
    }
    if (fg_bloom_comp_ != VK_NULL_HANDLE) vkDestroyShaderModule(dev, fg_bloom_comp_, nullptr);
    if (fg_scatter_pipeline_ != VK_NULL_HANDLE) vkDestroyPipeline(dev, fg_scatter_pipeline_, nullptr);
    if (fg_scatter_layout_ != VK_NULL_HANDLE) {
      vkDestroyPipelineLayout(dev, fg_scatter_layout_, nullptr);
    }
    if (fg_scatter_set_layout_ != VK_NULL_HANDLE) {
      vkDestroyDescriptorSetLayout(dev, fg_scatter_set_layout_, nullptr);
    }
    if (fg_scatter_comp_ != VK_NULL_HANDLE) vkDestroyShaderModule(dev, fg_scatter_comp_, nullptr);
    if (fg_pipeline_ != VK_NULL_HANDLE) vkDestroyPipeline(dev, fg_pipeline_, nullptr);
    if (fg_layout_ != VK_NULL_HANDLE) vkDestroyPipelineLayout(dev, fg_layout_, nullptr);
    if (fg_set_layout_ != VK_NULL_HANDLE) vkDestroyDescriptorSetLayout(dev, fg_set_layout_, nullptr);
    if (fg_comp_ != VK_NULL_HANDLE) vkDestroyShaderModule(dev, fg_comp_, nullptr);
    if (easu_pipeline_ != VK_NULL_HANDLE) vkDestroyPipeline(dev, easu_pipeline_, nullptr);
    if (easu_layout_ != VK_NULL_HANDLE) vkDestroyPipelineLayout(dev, easu_layout_, nullptr);
    if (easu_set_layout_ != VK_NULL_HANDLE) {
      vkDestroyDescriptorSetLayout(dev, easu_set_layout_, nullptr);
    }
    if (taau_pipeline_ != VK_NULL_HANDLE) vkDestroyPipeline(dev, taau_pipeline_, nullptr);
    if (taau_layout_ != VK_NULL_HANDLE) vkDestroyPipelineLayout(dev, taau_layout_, nullptr);
    if (taau_set_layout_ != VK_NULL_HANDLE) {
      vkDestroyDescriptorSetLayout(dev, taau_set_layout_, nullptr);
    }
    if (rcas_pipeline_ != VK_NULL_HANDLE) vkDestroyPipeline(dev, rcas_pipeline_, nullptr);
    if (rcas_layout_ != VK_NULL_HANDLE) vkDestroyPipelineLayout(dev, rcas_layout_, nullptr);
    if (rcas_set_layout_ != VK_NULL_HANDLE) {
      vkDestroyDescriptorSetLayout(dev, rcas_set_layout_, nullptr);
    }
    if (upscale_pool_ != VK_NULL_HANDLE) vkDestroyDescriptorPool(dev, upscale_pool_, nullptr);
    if (easu_comp_ != VK_NULL_HANDLE) vkDestroyShaderModule(dev, easu_comp_, nullptr);
    if (taau_comp_ != VK_NULL_HANDLE) vkDestroyShaderModule(dev, taau_comp_, nullptr);
    if (rcas_frag_ != VK_NULL_HANDLE) vkDestroyShaderModule(dev, rcas_frag_, nullptr);

    if (extract_pipeline_ != VK_NULL_HANDLE) vkDestroyPipeline(dev, extract_pipeline_, nullptr);
    if (extract_layout_ != VK_NULL_HANDLE) vkDestroyPipelineLayout(dev, extract_layout_, nullptr);
    if (extract_set_layout_ != VK_NULL_HANDLE) {
      vkDestroyDescriptorSetLayout(dev, extract_set_layout_, nullptr);
    }
    if (blur_pipeline_ != VK_NULL_HANDLE) vkDestroyPipeline(dev, blur_pipeline_, nullptr);
    if (blur_layout_ != VK_NULL_HANDLE) vkDestroyPipelineLayout(dev, blur_layout_, nullptr);
    if (blur_set_layout_ != VK_NULL_HANDLE) {
      vkDestroyDescriptorSetLayout(dev, blur_set_layout_, nullptr);
    }
    if (bloom_pool_ != VK_NULL_HANDLE) vkDestroyDescriptorPool(dev, bloom_pool_, nullptr);
    if (extract_comp_ != VK_NULL_HANDLE) vkDestroyShaderModule(dev, extract_comp_, nullptr);
    if (blur_comp_ != VK_NULL_HANDLE) vkDestroyShaderModule(dev, blur_comp_, nullptr);

    if (pipeline_internal_ != VK_NULL_HANDLE) vkDestroyPipeline(dev, pipeline_internal_, nullptr);
    if (pipeline_ != VK_NULL_HANDLE) vkDestroyPipeline(dev, pipeline_, nullptr);
    if (layout_ != VK_NULL_HANDLE) vkDestroyPipelineLayout(dev, layout_, nullptr);
    if (set_layout_ != VK_NULL_HANDLE) vkDestroyDescriptorSetLayout(dev, set_layout_, nullptr);
    if (pool_ != VK_NULL_HANDLE) vkDestroyDescriptorPool(dev, pool_, nullptr);
    if (nearest_sampler_ != VK_NULL_HANDLE) vkDestroySampler(dev, nearest_sampler_, nullptr);
    if (pt_sampler_ != VK_NULL_HANDLE) vkDestroySampler(dev, pt_sampler_, nullptr);
    if (vert_ != VK_NULL_HANDLE) vkDestroyShaderModule(dev, vert_, nullptr);
    if (frag_ != VK_NULL_HANDLE) vkDestroyShaderModule(dev, frag_, nullptr);
    destroy_buffer(*ctx_, lut_buffer_);
    destroy_buffer(*ctx_, look_ubo_);
  }
  fg_bloom_pipeline_ = VK_NULL_HANDLE;
  fg_bloom_layout_ = VK_NULL_HANDLE;
  fg_bloom_set_layout_ = VK_NULL_HANDLE;
  fg_bloom_comp_ = VK_NULL_HANDLE;
  for (int i = 0; i < 3; ++i) sets_fg_bloom_[i] = VK_NULL_HANDLE;
  fg_scatter_pipeline_ = VK_NULL_HANDLE;
  fg_scatter_layout_ = VK_NULL_HANDLE;
  fg_scatter_set_layout_ = VK_NULL_HANDLE;
  fg_scatter_comp_ = VK_NULL_HANDLE;
  set_fg_scatter_ = VK_NULL_HANDLE;
  fg_pipeline_ = VK_NULL_HANDLE;
  fg_layout_ = VK_NULL_HANDLE;
  fg_set_layout_ = VK_NULL_HANDLE;
  fg_comp_ = VK_NULL_HANDLE;
  fg_ready_ = false;
  sets_fg_[0] = sets_fg_[1] = VK_NULL_HANDLE;
  easu_pipeline_ = VK_NULL_HANDLE;
  easu_layout_ = VK_NULL_HANDLE;
  easu_set_layout_ = VK_NULL_HANDLE;
  taau_pipeline_ = VK_NULL_HANDLE;
  taau_layout_ = VK_NULL_HANDLE;
  taau_set_layout_ = VK_NULL_HANDLE;
  rcas_pipeline_ = VK_NULL_HANDLE;
  rcas_layout_ = VK_NULL_HANDLE;
  rcas_set_layout_ = VK_NULL_HANDLE;
  upscale_pool_ = VK_NULL_HANDLE;
  easu_comp_ = VK_NULL_HANDLE;
  taau_comp_ = VK_NULL_HANDLE;
  rcas_frag_ = VK_NULL_HANDLE;
  set_easu_ = VK_NULL_HANDLE;
  sets_taau_[0] = sets_taau_[1] = VK_NULL_HANDLE;
  for (int i = 0; i < 7; ++i) sets_rcas_[i] = VK_NULL_HANDLE;
  upscale_ready_ = false;
  display_w_ = 0;
  display_h_ = 0;

  extract_pipeline_ = VK_NULL_HANDLE;
  extract_layout_ = VK_NULL_HANDLE;
  extract_set_layout_ = VK_NULL_HANDLE;
  blur_pipeline_ = VK_NULL_HANDLE;
  blur_layout_ = VK_NULL_HANDLE;
  blur_set_layout_ = VK_NULL_HANDLE;
  bloom_pool_ = VK_NULL_HANDLE;
  extract_comp_ = VK_NULL_HANDLE;
  blur_comp_ = VK_NULL_HANDLE;
  for (int i = 0; i < 5; ++i) sets_extract_[i] = VK_NULL_HANDLE;
  for (int i = 0; i < 2; ++i) sets_blur_[i] = VK_NULL_HANDLE;
  bloom_ready_ = false;
  bloom_enabled_ = false;

  pipeline_internal_ = VK_NULL_HANDLE;
  pipeline_ = VK_NULL_HANDLE;
  layout_ = VK_NULL_HANDLE;
  set_layout_ = VK_NULL_HANDLE;
  pool_ = VK_NULL_HANDLE;
  for (int i = 0; i < 5; ++i) sets_[i] = VK_NULL_HANDLE;
  nearest_sampler_ = VK_NULL_HANDLE;
  pt_sampler_ = VK_NULL_HANDLE;
  vert_ = VK_NULL_HANDLE;
  frag_ = VK_NULL_HANDLE;
  lut_buffer_ = Buffer{};
  look_ubo_ = Buffer{};
  pt_motion_view_ = VK_NULL_HANDLE;
  pt_depth_view_ = VK_NULL_HANDLE;
  initialized_ = false;
  ready_ = false;
}

}  // namespace vkpt::render
