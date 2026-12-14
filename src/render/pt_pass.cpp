#include "render/pt_pass.hpp"

#include <algorithm>
#include <array>
#include <cstdio>

namespace vkpt::render {

PtPass::~PtPass() { destroy(); }

bool PtPass::init(const Context& ctx,
                  uint32_t internal_w,
                  uint32_t internal_h,
                  const AccelStruct& accel,
                  const PrimaryPass& primary,
                  const Buffer& frame_ubo) {
  destroy();
  ctx_ = &ctx;
  width_ = std::max(1u, internal_w);
  height_ = std::max(1u, internal_h);
  use_hw_rt_ = accel.is_hw_rt();

  // 验证两套路径追踪着色器（HW RayQuery 与 Compute-BVH）SPIR-V 均存在且合法。
  for (const char* name : {"pathtrace.comp.spv", "pathtrace_bvh.comp.spv"}) {
    const std::string p = resolve_shader_path(name);
    if (!verify_spirv_file(p)) {
      std::fprintf(stderr, "[pt_pass] missing or invalid SPIR-V: %s\n", p.c_str());
      return false;
    }
  }

  if (!ctx.is_valid()) {
    initialized_ = true;
    std::printf("[pt_pass] null-device ready (%ux%u, dispatch=%ux%u groups of 8x8)\n",
                width_, height_, (width_ + 7u) / 8u, (height_ + 7u) / 8u);
    return true;
  }

  if (!create_outputs(width_, height_) || !create_descriptors_and_pipeline(use_hw_rt_) ||
      !update_descriptors(accel, primary, frame_ubo)) {
    destroy();
    return false;
  }

  initialized_ = true;
  std::printf("[pt_pass] GPU compute pipeline initialized (%s, %ux%u)\n",
              use_hw_rt_ ? "HW-RayQuery" : "Compute-BVH", width_, height_);
  return true;
}

bool PtPass::create_outputs(uint32_t w, uint32_t h) {
  const VkImageUsageFlags usage =
      VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT;

  auto make_img = [&](VkFormat fmt) {
    ImageCreateDesc d{};
    d.width = w;
    d.height = h;
    d.mip_levels = 1;
    d.format = fmt;
    d.usage = usage;
    d.aspect = VK_IMAGE_ASPECT_COLOR_BIT;
    return create_image_2d(*ctx_, d);
  };

  outputs_.demod_diffuse = make_img(VK_FORMAT_R16G16B16A16_SFLOAT);
  outputs_.specular = make_img(VK_FORMAT_R16G16B16A16_SFLOAT);
  outputs_.emissive = make_img(VK_FORMAT_R16G16B16A16_SFLOAT);
  outputs_.hit_distance = make_img(VK_FORMAT_R32_SFLOAT);
  outputs_.albedo = make_img(VK_FORMAT_R16G16B16A16_SFLOAT);
  outputs_.normal = make_img(VK_FORMAT_R16G16_SFLOAT);
  outputs_.linear_depth = make_img(VK_FORMAT_R32_SFLOAT);
  outputs_.motion_vector = make_img(VK_FORMAT_R16G16_SFLOAT);

  return outputs_.demod_diffuse.valid() && outputs_.specular.valid() &&
         outputs_.emissive.valid() && outputs_.hit_distance.valid() &&
         outputs_.albedo.valid() && outputs_.normal.valid() &&
         outputs_.linear_depth.valid() && outputs_.motion_vector.valid();
}

void PtPass::destroy_outputs() {
  if (ctx_ && ctx_->is_valid()) {
    destroy_image(*ctx_, outputs_.demod_diffuse);
    destroy_image(*ctx_, outputs_.specular);
    destroy_image(*ctx_, outputs_.emissive);
    destroy_image(*ctx_, outputs_.hit_distance);
    destroy_image(*ctx_, outputs_.albedo);
    destroy_image(*ctx_, outputs_.normal);
    destroy_image(*ctx_, outputs_.linear_depth);
    destroy_image(*ctx_, outputs_.motion_vector);
  }
  outputs_ = PtOutputs{};
}

bool PtPass::create_descriptors_and_pipeline(bool hw_rt) {
  // Set 0: scene/accel
  std::vector<VkDescriptorSetLayoutBinding> s0_bindings{
      {0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
      {1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
      {2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
      {3, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
      {4, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
      {5, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
      {6, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 32, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
  };
  if (hw_rt) {
    s0_bindings.push_back({7, VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR, 1,
                           VK_SHADER_STAGE_COMPUTE_BIT, nullptr});
  } else {
    s0_bindings.push_back(
        {7, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr});
    s0_bindings.push_back(
        {8, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr});
  }
  // Binding 9：预烘辐照探针体（两个变体共用，见 probe.glsl）。
  s0_bindings.push_back({9, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1,
                         VK_SHADER_STAGE_COMPUTE_BIT, nullptr});
  // Binding 10：解析光表 + CDF（两个变体共用，见 light.glsl）。
  s0_bindings.push_back({10, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1,
                         VK_SHADER_STAGE_COMPUTE_BIT, nullptr});

  VkDescriptorSetLayoutCreateInfo s0_ci{};
  s0_ci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
  s0_ci.bindingCount = static_cast<uint32_t>(s0_bindings.size());
  s0_ci.pBindings = s0_bindings.data();
  if (vkCreateDescriptorSetLayout(ctx_->device(), &s0_ci, nullptr, &set0_layout_) != VK_SUCCESS) {
    return false;
  }

  // Set 1: 6 PrimaryPass samplers + 8 PT output storage images
  std::array<VkDescriptorSetLayoutBinding, 14> s1_bindings{};
  for (uint32_t i = 0; i < 6; ++i) {
    s1_bindings[i] = {i, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1,
                      VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
  }
  for (uint32_t i = 6; i < 14; ++i) {
    s1_bindings[i] = {i, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
  }

  VkDescriptorSetLayoutCreateInfo s1_ci{};
  s1_ci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
  s1_ci.bindingCount = static_cast<uint32_t>(s1_bindings.size());
  s1_ci.pBindings = s1_bindings.data();
  if (vkCreateDescriptorSetLayout(ctx_->device(), &s1_ci, nullptr, &set1_layout_) != VK_SUCCESS) {
    return false;
  }

  std::array<VkDescriptorSetLayout, 2> set_layouts{set0_layout_, set1_layout_};
  VkPipelineLayoutCreateInfo pl_ci{};
  pl_ci.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
  pl_ci.setLayoutCount = static_cast<uint32_t>(set_layouts.size());
  pl_ci.pSetLayouts = set_layouts.data();
  if (vkCreatePipelineLayout(ctx_->device(), &pl_ci, nullptr, &pipeline_layout_) != VK_SUCCESS) {
    return false;
  }

  std::vector<VkDescriptorPoolSize> pool_sizes{
      {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1},
      // set0 SB 配额：bindings 1-5 + 探针(9) +（compute-BVH 另有 7,8 bvh）⇒ hw 6 / compute 8。
      {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, hw_rt ? 7u : 9u},
      {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 38},
      {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 8},
  };
  if (hw_rt) {
    pool_sizes.push_back({VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR, 1});
  }

  VkDescriptorPoolCreateInfo dp_ci{};
  dp_ci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
  dp_ci.maxSets = 2;
  dp_ci.poolSizeCount = static_cast<uint32_t>(pool_sizes.size());
  dp_ci.pPoolSizes = pool_sizes.data();
  if (vkCreateDescriptorPool(ctx_->device(), &dp_ci, nullptr, &desc_pool_) != VK_SUCCESS) {
    return false;
  }

  VkDescriptorSetAllocateInfo ds_ai{};
  ds_ai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
  ds_ai.descriptorPool = desc_pool_;
  ds_ai.descriptorSetCount = 2;
  ds_ai.pSetLayouts = set_layouts.data();
  std::array<VkDescriptorSet, 2> sets{};
  if (vkAllocateDescriptorSets(ctx_->device(), &ds_ai, sets.data()) != VK_SUCCESS) {
    return false;
  }
  set0_ = sets[0];
  set1_ = sets[1];

  const char* shader_name = hw_rt ? "pathtrace.comp.spv" : "pathtrace_bvh.comp.spv";
  VkShaderModule mod = ctx_->load_shader_module_file(resolve_shader_path(shader_name));
  if (mod == VK_NULL_HANDLE) return false;

  VkComputePipelineCreateInfo cpci{};
  cpci.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
  cpci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
  cpci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
  cpci.stage.module = mod;
  cpci.stage.pName = "main";
  cpci.layout = pipeline_layout_;

  const VkResult res =
      vkCreateComputePipelines(ctx_->device(), ctx_->pipeline_cache(), 1, &cpci, nullptr, &pipeline_);
  vkDestroyShaderModule(ctx_->device(), mod, nullptr);
  return res == VK_SUCCESS;
}

bool PtPass::update_descriptors(const AccelStruct& accel,
                                const PrimaryPass& primary,
                                const Buffer& frame_ubo) {
  if (!ctx_ || !ctx_->is_valid()) return true;
  if (set0_ == VK_NULL_HANDLE || set1_ == VK_NULL_HANDLE) return false;

  VkDescriptorBufferInfo ubo_info{frame_ubo.handle, 0, frame_ubo.size};
  VkDescriptorBufferInfo vert_info{accel.vertex_buffer().handle, 0, accel.vertex_buffer().size};
  VkDescriptorBufferInfo tri_info{accel.triangle_buffer().handle, 0, accel.triangle_buffer().size};
  VkDescriptorBufferInfo mat_info{accel.material_buffer().handle, 0, accel.material_buffer().size};
  VkDescriptorBufferInfo em_info{accel.emissive_buffer().handle, 0, accel.emissive_buffer().size};
  VkDescriptorBufferInfo probe_info{accel.probe_buffer().handle, 0, accel.probe_buffer().size};
  VkDescriptorBufferInfo light_info{accel.light_buffer().handle, 0, accel.light_buffer().size};
  VkDescriptorBufferInfo inst_info{accel.instance_buffer().handle, 0, accel.instance_buffer().size};

  std::vector<VkWriteDescriptorSet> writes{
      {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, set0_, 0, 0, 1,
       VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, nullptr, &ubo_info, nullptr},
      {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, set0_, 1, 0, 1,
       VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &vert_info, nullptr},
      {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, set0_, 2, 0, 1,
       VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &tri_info, nullptr},
      {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, set0_, 3, 0, 1,
       VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &mat_info, nullptr},
      {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, set0_, 4, 0, 1,
       VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &em_info, nullptr},
      {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, set0_, 5, 0, 1,
       VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &inst_info, nullptr},
      {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, set0_, 6, 0,
       static_cast<uint32_t>(accel.texture_infos().size()),
       VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, accel.texture_infos().data(), nullptr, nullptr},
      {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, set0_, 9, 0, 1,
       VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &probe_info, nullptr},
      {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, set0_, 10, 0, 1,
       VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &light_info, nullptr},
  };

  VkAccelerationStructureKHR tlas_handle = accel.tlas();
  VkWriteDescriptorSetAccelerationStructureKHR as_write{};
  as_write.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET_ACCELERATION_STRUCTURE_KHR;
  as_write.accelerationStructureCount = 1;
  as_write.pAccelerationStructures = &tlas_handle;

  VkDescriptorBufferInfo bvh_node_info{};
  VkDescriptorBufferInfo bvh_tri_info{};
  if (use_hw_rt_) {
    writes.push_back({VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, &as_write, set0_, 7, 0, 1,
                      VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR, nullptr, nullptr, nullptr});
  } else {
    bvh_node_info = {accel.bvh_node_buffer().handle, 0, accel.bvh_node_buffer().size};
    bvh_tri_info = {accel.bvh_tri_index_buffer().handle, 0, accel.bvh_tri_index_buffer().size};
    writes.push_back({VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, set0_, 7, 0, 1,
                      VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &bvh_node_info, nullptr});
    writes.push_back({VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, set0_, 8, 0, 1,
                      VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &bvh_tri_info, nullptr});
  }

  const auto& gb = primary.targets();
  const VkSampler pt_sampler = primary.sampler();
  std::array<VkDescriptorImageInfo, 6> gb_infos{
      VkDescriptorImageInfo{pt_sampler, gb.world_pos_depth.view,
                            VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL},
      VkDescriptorImageInfo{pt_sampler, gb.oct_normal.view,
                            VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL},
      VkDescriptorImageInfo{pt_sampler, gb.albedo_metallic.view,
                            VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL},
      VkDescriptorImageInfo{pt_sampler, gb.rough_emissive.view,
                            VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL},
      VkDescriptorImageInfo{pt_sampler, gb.motion_vector.view,
                            VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL},
      VkDescriptorImageInfo{pt_sampler, gb.forward_radiance.view,
                            VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL},
  };
  for (uint32_t i = 0; i < 6; ++i) {
    writes.push_back({VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, set1_, i, 0, 1,
                      VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &gb_infos[i], nullptr, nullptr});
  }

  std::array<VkDescriptorImageInfo, 8> out_infos{
      VkDescriptorImageInfo{VK_NULL_HANDLE, outputs_.demod_diffuse.view, VK_IMAGE_LAYOUT_GENERAL},
      VkDescriptorImageInfo{VK_NULL_HANDLE, outputs_.specular.view, VK_IMAGE_LAYOUT_GENERAL},
      VkDescriptorImageInfo{VK_NULL_HANDLE, outputs_.emissive.view, VK_IMAGE_LAYOUT_GENERAL},
      VkDescriptorImageInfo{VK_NULL_HANDLE, outputs_.hit_distance.view, VK_IMAGE_LAYOUT_GENERAL},
      VkDescriptorImageInfo{VK_NULL_HANDLE, outputs_.albedo.view, VK_IMAGE_LAYOUT_GENERAL},
      VkDescriptorImageInfo{VK_NULL_HANDLE, outputs_.normal.view, VK_IMAGE_LAYOUT_GENERAL},
      VkDescriptorImageInfo{VK_NULL_HANDLE, outputs_.linear_depth.view, VK_IMAGE_LAYOUT_GENERAL},
      VkDescriptorImageInfo{VK_NULL_HANDLE, outputs_.motion_vector.view, VK_IMAGE_LAYOUT_GENERAL},
  };
  for (uint32_t i = 0; i < 8; ++i) {
    writes.push_back({VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, set1_, 6 + i, 0, 1,
                      VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &out_infos[i], nullptr, nullptr});
  }

  vkUpdateDescriptorSets(ctx_->device(), static_cast<uint32_t>(writes.size()), writes.data(), 0,
                         nullptr);
  return true;
}

bool PtPass::resize(uint32_t internal_w,
                    uint32_t internal_h,
                    const AccelStruct& accel,
                    const PrimaryPass& primary,
                    const Buffer& frame_ubo) {
  const uint32_t nw = std::max(1u, internal_w);
  const uint32_t nh = std::max(1u, internal_h);
  width_ = nw;
  height_ = nh;
  if (!ctx_ || !ctx_->is_valid()) return true;

  ctx_->wait_idle();
  destroy_outputs();
  return create_outputs(width_, height_) && update_descriptors(accel, primary, frame_ubo);
}

void PtPass::record(VkCommandBuffer cmd, uint32_t internal_w, uint32_t internal_h) {
  if (!initialized_ || !ctx_ || !ctx_->is_valid() || cmd == VK_NULL_HANDLE) return;

  for (Image* img : {&outputs_.demod_diffuse, &outputs_.specular, &outputs_.emissive,
                     &outputs_.hit_distance, &outputs_.albedo, &outputs_.normal,
                     &outputs_.linear_depth, &outputs_.motion_vector}) {
    cmd_transition_image(cmd, *img, VK_IMAGE_LAYOUT_GENERAL);
  }

  vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline_);
  std::array<VkDescriptorSet, 2> sets{set0_, set1_};
  vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline_layout_, 0,
                          static_cast<uint32_t>(sets.size()), sets.data(), 0, nullptr);

  const uint32_t gx = (std::max(1u, internal_w) + 7u) / 8u;
  const uint32_t gy = (std::max(1u, internal_h) + 7u) / 8u;
  vkCmdDispatch(cmd, gx, gy, 1u);

  cmd_memory_barrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                     VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT |
                         VK_PIPELINE_STAGE_TRANSFER_BIT,
                     VK_ACCESS_SHADER_WRITE_BIT,
                     VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_TRANSFER_READ_BIT);
}

void PtPass::destroy() {
  destroy_outputs();
  if (ctx_ && ctx_->is_valid()) {
    if (pipeline_ != VK_NULL_HANDLE) vkDestroyPipeline(ctx_->device(), pipeline_, nullptr);
    if (pipeline_layout_ != VK_NULL_HANDLE) {
      vkDestroyPipelineLayout(ctx_->device(), pipeline_layout_, nullptr);
    }
    if (desc_pool_ != VK_NULL_HANDLE) vkDestroyDescriptorPool(ctx_->device(), desc_pool_, nullptr);
    if (set0_layout_ != VK_NULL_HANDLE) {
      vkDestroyDescriptorSetLayout(ctx_->device(), set0_layout_, nullptr);
    }
    if (set1_layout_ != VK_NULL_HANDLE) {
      vkDestroyDescriptorSetLayout(ctx_->device(), set1_layout_, nullptr);
    }
  }
  pipeline_ = VK_NULL_HANDLE;
  pipeline_layout_ = VK_NULL_HANDLE;
  desc_pool_ = VK_NULL_HANDLE;
  set0_layout_ = VK_NULL_HANDLE;
  set1_layout_ = VK_NULL_HANDLE;
  set0_ = VK_NULL_HANDLE;
  set1_ = VK_NULL_HANDLE;
  ctx_ = nullptr;
  initialized_ = false;
}

}  // namespace vkpt::render
