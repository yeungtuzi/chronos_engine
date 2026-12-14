// post_pass.hpp — Vulkan final composite, HDR/SDR display transform, BLOOM, DOF/CA,
// and cross-vendor standard Vulkan upscaling (AMD FSR 1.0 EASU+RCAS & Output-Res TAAU+RCAS).
#pragma once

#include "core/quality_preset.hpp"
#include "render/pt_pass.hpp"
#include "render/taa_pass.hpp"
#include "shared/look.hpp"
#include "vk/buffer_image.hpp"
#include "vk/context.hpp"
#include "vk/swapchain.hpp"

namespace vkpt::render {

// LookUBO C++ mirror (matches shaders/include/look.glsl std140, 80 bytes).
struct LookUBOGpu {
  float lut_warp = 0.0f;     // (grid-1)/sqrt(vmax)
  float lut_grid_m1 = 0.0f;  // grid-1 (0 = no LUT fallback)
  float linear_gain = 1.0f;  // args.look_gain
  float output_mode = 0.0f;  // 0=SDR_UNORM, 1=SDR_SRGB, 2=HDR10_PQ, 3=HDR_SCRGB, 4=INTERNAL_PQ
  float encode_gain[4] = {1.0f, 1.0f, 1.0f, 0.0f};
  float post_params[4] = {1.0f, 0.65f, 0.85f, 0.0f};    // x=denoise, y=bloom_str, z=thresh, w=ca_str
  float dof_params[4] = {0.0f, 2.5f, 0.0f, 0.0f};       // x=coc_px, y=focus_m, z=sharpness, w=upscaler_active
  float hdr_params[4] = {1000.0f, 203.0f, 0.0f, 0.0f};  // x=peak_nits, y=paper_white, z=hdr_en, w=final_mode
};
static_assert(sizeof(LookUBOGpu) == 80, "LookUBOGpu must match std140 LookUBO (80 bytes)");

class PostPass {
 public:
  PostPass() = default;
  ~PostPass();
  PostPass(const PostPass&) = delete;
  PostPass& operator=(const PostPass&) = delete;

  bool init(const Context& ctx,
            VkFormat color_format,
            OutputColorSpace output_cs,
            VkExtent2D output_extent,
            const PtOutputs& pt,
            const shared::Look& look,
            float linear_gain);
  void destroy();

  void set_denoise_enabled(bool enabled);
  void set_bloom_enabled(bool enabled, float strength = 0.65f, float threshold = 0.85f);
  void set_ca_enabled(bool enabled, float strength = 0.0025f);
  void set_deferred_dof(bool enabled, float fstop, float focus_dist_m);
  void set_upscaler(core::UpscalerMode mode, float sharpness);
  void set_aa_enabled(bool enabled);
  void set_frame_gen(bool enabled);
  void reset_fg_history();
  void set_hdr_config(OutputColorSpace cs, float peak_nits, float paper_white_nits);

  // Pre-populate all descriptor sets (0..1 = TAA dst, 2 = direct PtPass, 3..4 = SVGF À-Trous).
  void bind_taa_sets(const PtOutputs& pt, const TaaPass& taa);
  void update_descriptors(const PtOutputs& pt);
  bool resize(const PtOutputs& pt, VkExtent2D output_extent);

  // set_index: 0/1 = TAA raw, 2 = direct PtPass, 3/4 = SVGF À-Trous denoised.
  void record(VkCommandBuffer cmd, VkImageView target_view, VkExtent2D extent,
              uint32_t set_index = 2u, float jitter_px_x = 0.0f, float jitter_px_y = 0.0f,
              bool taau_reset = false, bool use_unjitter = true);

  // Frame Generation (2x): renders real frame into fg_colors_, then if !cut && has_prev,
  // synthesizes & presents midpoint frame (returns true, setting fg_has_pending_real_ = true);
  // on cut/first frame, presents real frame directly (returns false).
  bool record_real_for_fg(VkCommandBuffer cmd, VkImageView target_view, VkExtent2D extent,
                          VkImage pt_depth_img, uint32_t set_index, float jitter_px_x,
                          float jitter_px_y, bool cut_or_reset);
  // Zero PathTrace / ZERO Composite: presents already-computed real frame N and saves depth N.
  void record_fg_present_real(VkCommandBuffer cmd, VkImageView target_view, VkExtent2D extent,
                              VkImage pt_depth_img);

  bool ready() const { return ready_; }
  bool fg_ready() const { return fg_ready_; }
  bool fg_has_pending_real() const { return fg_has_pending_real_; }
  core::UpscalerMode upscaler_mode() const { return upscaler_mode_; }
  void set_display_extent(VkExtent2D extent);
  uint32_t output_width() const { return out_w_; }
  uint32_t output_height() const { return out_h_; }

 private:
  bool is_post_chain_active() const;
  void sync_look_ubo();
  bool create_bloom_pipelines();
  bool create_upscale_pipelines();
  bool ensure_bloom_targets(uint32_t src_w, uint32_t src_h);
  bool ensure_upscale_targets(uint32_t in_w, uint32_t in_h, uint32_t out_w, uint32_t out_h);
  bool ensure_fg_targets(uint32_t in_w, uint32_t in_h, uint32_t out_w, uint32_t out_h);
  void destroy_bloom_targets();
  void destroy_upscale_targets();
  void destroy_fg_targets();
  void write_set_images(uint32_t set_idx, VkImageView demod, VkImageView albedo,
                        VkImageView spec, VkImageView emis, VkImageView norm_depth);
  void write_extract_set_images(uint32_t set_idx, VkImageView demod, VkImageView albedo,
                                VkImageView spec, VkImageView emis);
  void update_bloom_blur_sets();
  void update_upscale_sets();
  void update_fg_sets();
  void run_bloom_pass(VkCommandBuffer cmd, uint32_t s_idx);
  const Image* run_composite_and_upscale(VkCommandBuffer cmd, uint32_t s_idx, float jitter_px_x,
                                         float jitter_px_y, bool taau_reset, bool use_unjitter,
                                         uint32_t* out_rcas_set);
  void run_rcas_pass(VkCommandBuffer cmd, VkImageView target_view, VkExtent2D extent,
                     uint32_t rcas_src_set, float post_bloom_strength = 0.0f);
  void run_fg_bloom_pass(VkCommandBuffer cmd, uint32_t fg_src_idx);
  void snapshot_fg_depth(VkCommandBuffer cmd, VkImage pt_depth_img);

  const Context* ctx_ = nullptr;
  VkFormat format_ = VK_FORMAT_UNDEFINED;
  OutputColorSpace output_cs_ = OutputColorSpace::SdrUnorm;

  VkShaderModule vert_ = VK_NULL_HANDLE;
  VkShaderModule frag_ = VK_NULL_HANDLE;
  VkPipelineLayout layout_ = VK_NULL_HANDLE;
  VkPipeline pipeline_ = VK_NULL_HANDLE;           // Direct composite -> target format
  VkPipeline pipeline_internal_ = VK_NULL_HANDLE;  // Composite -> internal RGBA16F
  VkDescriptorSetLayout set_layout_ = VK_NULL_HANDLE;
  VkDescriptorPool pool_ = VK_NULL_HANDLE;
  VkDescriptorSet sets_[5] = {};
  VkSampler pt_sampler_ = VK_NULL_HANDLE;
  VkSampler nearest_sampler_ = VK_NULL_HANDLE;

  // Bloom
  VkShaderModule extract_comp_ = VK_NULL_HANDLE;
  VkShaderModule blur_comp_ = VK_NULL_HANDLE;
  VkDescriptorSetLayout extract_set_layout_ = VK_NULL_HANDLE;
  VkPipelineLayout extract_layout_ = VK_NULL_HANDLE;
  VkPipeline extract_pipeline_ = VK_NULL_HANDLE;
  VkDescriptorSetLayout blur_set_layout_ = VK_NULL_HANDLE;
  VkPipelineLayout blur_layout_ = VK_NULL_HANDLE;
  VkPipeline blur_pipeline_ = VK_NULL_HANDLE;
  VkDescriptorPool bloom_pool_ = VK_NULL_HANDLE;
  VkDescriptorSet sets_extract_[5] = {};
  VkDescriptorSet sets_blur_[2] = {};
  Image bloom_a_{};
  Image bloom_b_{};
  uint32_t bloom_w_ = 0;
  uint32_t bloom_h_ = 0;
  bool bloom_ready_ = false;
  bool bloom_enabled_ = false;
  float bloom_strength_ = 0.65f;
  float bloom_threshold_ = 0.85f;

  // FSR 1.0 (EASU+RCAS) & Output-Res TAAU
  VkShaderModule easu_comp_ = VK_NULL_HANDLE;
  VkShaderModule taau_comp_ = VK_NULL_HANDLE;
  VkShaderModule rcas_frag_ = VK_NULL_HANDLE;
  VkDescriptorSetLayout easu_set_layout_ = VK_NULL_HANDLE;
  VkPipelineLayout easu_layout_ = VK_NULL_HANDLE;
  VkPipeline easu_pipeline_ = VK_NULL_HANDLE;
  VkDescriptorSetLayout taau_set_layout_ = VK_NULL_HANDLE;
  VkPipelineLayout taau_layout_ = VK_NULL_HANDLE;
  VkPipeline taau_pipeline_ = VK_NULL_HANDLE;
  VkDescriptorSetLayout rcas_set_layout_ = VK_NULL_HANDLE;
  VkPipelineLayout rcas_layout_ = VK_NULL_HANDLE;
  VkPipeline rcas_pipeline_ = VK_NULL_HANDLE;
  VkDescriptorPool upscale_pool_ = VK_NULL_HANDLE;
  VkDescriptorSet set_easu_ = VK_NULL_HANDLE;
  VkDescriptorSet sets_taau_[2] = {};
  VkDescriptorSet sets_rcas_[7] = {};  // 0..1=taau, 2=upscaled_, 3=sdr_internal_, 4..5=fg_colors_, 6=fg_interp_
  Image sdr_internal_{};
  Image upscaled_{};
  Image taau_hist_[2]{};
  uint32_t in_w_ = 0;
  uint32_t in_h_ = 0;
  uint32_t out_w_ = 0;
  uint32_t out_h_ = 0;
  uint32_t display_w_ = 0;
  uint32_t display_h_ = 0;
  uint32_t taau_dst_ = 0;
  VkImageView pt_motion_view_ = VK_NULL_HANDLE;
  VkImageView pt_depth_view_ = VK_NULL_HANDLE;
  bool upscale_ready_ = false;

  // Cross-vendor Vulkan compute Frame Generation (fg_scatter.comp + frame_interp.comp)
  // + Post-FG Display Bloom extract (bloom_display_extract.comp)
  VkShaderModule fg_comp_ = VK_NULL_HANDLE;
  VkShaderModule fg_scatter_comp_ = VK_NULL_HANDLE;
  VkShaderModule fg_bloom_comp_ = VK_NULL_HANDLE;
  VkDescriptorSetLayout fg_set_layout_ = VK_NULL_HANDLE;
  VkDescriptorSetLayout fg_scatter_set_layout_ = VK_NULL_HANDLE;
  VkDescriptorSetLayout fg_bloom_set_layout_ = VK_NULL_HANDLE;
  VkPipelineLayout fg_layout_ = VK_NULL_HANDLE;
  VkPipelineLayout fg_scatter_layout_ = VK_NULL_HANDLE;
  VkPipelineLayout fg_bloom_layout_ = VK_NULL_HANDLE;
  VkPipeline fg_pipeline_ = VK_NULL_HANDLE;
  VkPipeline fg_scatter_pipeline_ = VK_NULL_HANDLE;
  VkPipeline fg_bloom_pipeline_ = VK_NULL_HANDLE;
  VkDescriptorSet sets_fg_[2] = {};  // 0: cur=fg_colors_[0], 1: cur=fg_colors_[1]
  VkDescriptorSet set_fg_scatter_ = VK_NULL_HANDLE;
  VkDescriptorSet sets_fg_bloom_[3] = {};  // 0=fg_colors_[0], 1=fg_colors_[1], 2=fg_interp_
  Image fg_colors_[2]{};
  Image fg_interp_{};
  Image fg_prev_depth_{};
  Image fg_mid_id_{};
  uint32_t fg_cur_slot_ = 0;
  bool fg_ready_ = false;
  bool frame_gen_enabled_ = false;
  bool fg_has_prev_ = false;
  bool fg_has_pending_real_ = false;

  core::UpscalerMode upscaler_mode_ = core::UpscalerMode::Off;
  float sharpness_ = 0.0f;
  bool aa_enabled_ = true;
  bool ca_enabled_ = false;
  float ca_strength_ = 0.0025f;
  float peak_nits_ = 1000.0f;
  float paper_white_nits_ = 203.0f;

  Buffer lut_buffer_;
  Buffer look_ubo_;
  LookUBOGpu look_ubo_val_{};
  bool initialized_ = false;
  bool ready_ = false;
};

}  // namespace vkpt::render
