#pragma once

#include "vk/buffer_image.hpp"
#include "vk/context.hpp"

#include <array>
#include <chrono>
#include <cstdint>
#include <string>
#include <vector>

namespace vkpt {

constexpr uint32_t kMaxFramesInFlight = 2;

enum class GpuStage : uint32_t {
  Primary = 0,
  PathTrace,
  Denoise,
  Post,
  Hud,
  FrameTotal,
  Count
};

enum class ColorMode : uint8_t {
  Sdr = 0,
  Hdr = 1,
  Auto = 2,
};

enum class OutputColorSpace : uint8_t {
  SdrUnorm = 0,
  SdrSrgb = 1,
  Hdr10Pq = 2,
  HdrScRgbLinear = 3,
};

const char* gpu_stage_name(GpuStage stage);
const char* color_mode_name(ColorMode mode);
const char* output_colorspace_name(OutputColorSpace cs);

struct OffscreenStats {
  double image_mean = 0.0;
  double image_variance = 0.0;
  uint64_t nan_pixels = 0;
  double hdr_peak_nits = 0.0;
  double hdr_mean_nits = 0.0;
  double hdr_pct_above_sdr = 0.0;
  bool valid = false;
};

struct FrameTimings {
  uint64_t frame_index = 0;
  double cpu_frame_ms = 0.0;
  double gpu_total_ms = 0.0;
  std::array<double, static_cast<size_t>(GpuStage::Count)> stage_ms{};
  bool gpu_timestamps_valid = false;
};

struct SwapchainConfig {
  uint32_t width = 1280;
  uint32_t height = 720;
  bool vsync = false;
  bool headless = false;
  ColorMode color_mode = ColorMode::Sdr;
  float hdr_peak_nits = 1000.0f;
  float hdr_paper_white_nits = 203.0f;
};

struct FrameSync {
  VkCommandPool command_pool = VK_NULL_HANDLE;
  VkCommandBuffer command_buffer = VK_NULL_HANDLE;
  VkFence in_flight_fence = VK_NULL_HANDLE;
  VkSemaphore image_available = VK_NULL_HANDLE;
  VkQueryPool timestamp_pool = VK_NULL_HANDLE;

  uint64_t frame_number = 0;
  uint64_t submitted_timeline_value = 0;
  bool has_submitted = false;
  std::chrono::steady_clock::time_point cpu_start{};
  double last_cpu_ms = 0.0;
  std::array<bool, static_cast<size_t>(GpuStage::Count)> stage_begun{};
  std::array<bool, static_cast<size_t>(GpuStage::Count)> stage_ended{};
};

struct FrameContext {
  uint32_t frame_slot = 0;
  uint32_t image_index = 0;
  uint64_t frame_number = 0;
  VkCommandBuffer cmd = VK_NULL_HANDLE;
  VkImage target_image = VK_NULL_HANDLE;
  VkImageView target_view = VK_NULL_HANDLE;
  VkFormat target_format = VK_FORMAT_UNDEFINED;
  VkImageLayout target_layout = VK_IMAGE_LAYOUT_UNDEFINED;
  VkExtent2D extent{};
  bool is_headless = false;
  bool is_fallback = false;
};

class Swapchain {
 public:
  Swapchain() = default;
  ~Swapchain();

  Swapchain(const Swapchain&) = delete;
  Swapchain& operator=(const Swapchain&) = delete;

  bool init(const Context& ctx, const SwapchainConfig& cfg);
  void destroy();
  bool recreate(uint32_t width, uint32_t height);
  bool set_vsync(bool vsync);
  bool set_color_mode(ColorMode mode, float hdr_peak_nits, float hdr_paper_white_nits);

  bool begin_frame(FrameContext& out_frame, bool* out_need_resize = nullptr);
  void begin_stage(FrameContext& frame, GpuStage stage);
  void end_stage(FrameContext& frame, GpuStage stage);
  bool end_and_submit_frame(FrameContext& frame,
                            VkImageLayout final_layout = VK_IMAGE_LAYOUT_UNDEFINED,
                            bool wait_for_gpu_timestamps = false);

  bool collect_frame_timings(uint32_t frame_slot,
                             FrameTimings& out_timings,
                             bool wait_if_pending = false) const;
  bool wait_previous_frame(FrameTimings* out_prev_timings = nullptr);

  bool write_offscreen_ppm(uint32_t frame_slot, const std::string& path) const;
  bool write_offscreen_hdr(uint32_t frame_slot, const std::string& path) const;
  bool compute_offscreen_stats(uint32_t frame_slot, OffscreenStats& out) const;

  VkFormat format() const { return format_; }
  bool is_srgb() const;
  ColorMode color_mode() const { return color_mode_; }
  OutputColorSpace output_color_space() const { return output_color_space_; }
  bool is_hdr() const {
    return output_color_space_ == OutputColorSpace::Hdr10Pq ||
           output_color_space_ == OutputColorSpace::HdrScRgbLinear;
  }
  bool hdr_display_supported() const { return hdr_display_supported_; }
  float hdr_peak_nits() const { return hdr_peak_nits_; }
  float hdr_paper_white_nits() const { return hdr_paper_white_nits_; }
  VkExtent2D extent() const { return extent_; }
  uint32_t image_count() const;
  VkPresentModeKHR present_mode() const { return present_mode_; }
  const char* present_mode_label() const;
  VkSemaphore timeline_semaphore() const { return timeline_semaphore_; }
  uint64_t timeline_value() const { return timeline_value_; }
  bool is_headless() const { return headless_; }
  bool is_fallback() const { return is_fallback_; }
  bool vsync() const { return vsync_; }

  VkImage image(uint32_t index) const;
  VkImageView image_view(uint32_t index) const;

 private:
  bool create_swapchain_resources(uint32_t width, uint32_t height);
  void destroy_swapchain_resources();
  bool create_offscreen_resources(uint32_t width, uint32_t height);
  void destroy_offscreen_resources();
  bool create_frame_sync();
  void destroy_frame_sync();

  const Context* ctx_ = nullptr;
  VkSwapchainKHR swapchain_ = VK_NULL_HANDLE;
  VkFormat format_ = VK_FORMAT_B8G8R8A8_UNORM;
  VkColorSpaceKHR color_space_ = VK_COLOR_SPACE_SRGB_NONLINEAR_KHR;
  VkExtent2D extent_{1280, 720};
  VkPresentModeKHR present_mode_ = VK_PRESENT_MODE_FIFO_KHR;

  std::vector<VkImage> swapchain_images_;
  std::vector<VkImageView> swapchain_views_;
  std::vector<VkImageLayout> swapchain_layouts_;
  std::vector<VkSemaphore> render_finished_sems_;

  std::array<Image, kMaxFramesInFlight> offscreen_images_{};
  std::array<FrameSync, kMaxFramesInFlight> frames_{};
  VkSemaphore timeline_semaphore_ = VK_NULL_HANDLE;
  uint64_t timeline_value_ = 0;

  uint32_t current_slot_ = 0;
  uint32_t last_submitted_slot_ = 0;
  bool has_last_submitted_ = false;
  uint64_t frame_counter_ = 0;
  ColorMode color_mode_ = ColorMode::Sdr;
  OutputColorSpace output_color_space_ = OutputColorSpace::SdrUnorm;
  float hdr_peak_nits_ = 1000.0f;
  float hdr_paper_white_nits_ = 203.0f;
  bool hdr_display_supported_ = false;
  bool vsync_ = false;
  bool headless_ = false;
  bool is_fallback_ = false;
  bool initialized_ = false;
};

}  // namespace vkpt
