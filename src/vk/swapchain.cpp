#include "vk/swapchain.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <vector>

namespace vkpt {

const char* gpu_stage_name(GpuStage stage) {
  switch (stage) {
    case GpuStage::Primary:
      return "Primary";
    case GpuStage::PathTrace:
      return "PathTrace";
    case GpuStage::Denoise:
      return "Denoise";
    case GpuStage::Post:
      return "Post";
    case GpuStage::Hud:
      return "Hud";
    case GpuStage::FrameTotal:
      return "FrameTotal";
    default:
      return "Unknown";
  }
}

const char* color_mode_name(ColorMode mode) {
  switch (mode) {
    case ColorMode::Sdr:
      return "sdr";
    case ColorMode::Hdr:
      return "hdr";
    case ColorMode::Auto:
      return "auto";
    default:
      return "sdr";
  }
}

const char* output_colorspace_name(OutputColorSpace cs) {
  switch (cs) {
    case OutputColorSpace::SdrUnorm:
      return "SDR-UNORM-sRGB";
    case OutputColorSpace::SdrSrgb:
      return "SDR-sRGB";
    case OutputColorSpace::Hdr10Pq:
      return "HDR10-ST2084-Rec2020";
    case OutputColorSpace::HdrScRgbLinear:
      return "HDR-scRGB-FP16";
    default:
      return "Unknown";
  }
}

namespace {

constexpr uint32_t kQueriesPerFrame = static_cast<uint32_t>(GpuStage::Count) * 2u;

float half_to_float(uint16_t h) {
  const uint32_t s = (static_cast<uint32_t>(h) & 0x8000u) << 16;
  const uint32_t e = (h >> 10) & 0x1Fu;
  const uint32_t m = h & 0x03FFu;
  uint32_t out = 0;
  if (e == 0u) {
    if (m == 0u) {
      out = s;
    } else {
      uint32_t mm = m;
      int exp = -14;
      while ((mm & 0x0400u) == 0u) {
        mm <<= 1;
        --exp;
      }
      mm &= 0x03FFu;
      out = s | (static_cast<uint32_t>(exp + 127) << 23) | (mm << 13);
    }
  } else if (e == 31u) {
    out = s | 0x7F800000u | (m << 13);
  } else {
    out = s | ((e + 112u) << 23) | (m << 13);
  }
  float f = 0.0f;
  std::memcpy(&f, &out, sizeof(f));
  return f;
}

uint8_t linear_to_srgb_u8(float x) {
  const float c = std::clamp(x, 0.0f, 1.0f);
  const float s = (c <= 0.0031308f) ? (c * 12.92f) : (1.055f * std::pow(c, 1.0f / 2.4f) - 0.055f);
  return static_cast<uint8_t>(std::clamp(std::lround(s * 255.0f), 0l, 255l));
}

void float_to_rgbe(float r, float g, float b, uint8_t out[4]) {
  r = std::max(0.0f, std::isfinite(r) ? r : 0.0f);
  g = std::max(0.0f, std::isfinite(g) ? g : 0.0f);
  b = std::max(0.0f, std::isfinite(b) ? b : 0.0f);
  const float v = std::max({r, g, b});
  if (v < 1e-32f) {
    out[0] = out[1] = out[2] = out[3] = 0;
    return;
  }
  int e = 0;
  const float m = std::frexp(v, &e) * 256.0f / v;
  out[0] = static_cast<uint8_t>(std::clamp(static_cast<int>(r * m), 0, 255));
  out[1] = static_cast<uint8_t>(std::clamp(static_cast<int>(g * m), 0, 255));
  out[2] = static_cast<uint8_t>(std::clamp(static_cast<int>(b * m), 0, 255));
  out[3] = static_cast<uint8_t>(std::clamp(e + 128, 0, 255));
}

VkSurfaceFormatKHR choose_surface_format(const std::vector<VkSurfaceFormatKHR>& formats,
                                         ColorMode mode,
                                         OutputColorSpace* out_cs,
                                         bool* out_hdr_supported) {
  bool has_pq = false;
  VkSurfaceFormatKHR pq_fmt{};
  bool has_scrgb = false;
  VkSurfaceFormatKHR scrgb_fmt{};
  for (const auto& f : formats) {
    if (f.format == VK_FORMAT_A2B10G10R10_UNORM_PACK32 &&
        f.colorSpace == VK_COLOR_SPACE_HDR10_ST2084_EXT) {
      has_pq = true;
      pq_fmt = f;
    } else if (f.format == VK_FORMAT_R16G16B16A16_SFLOAT &&
               f.colorSpace == VK_COLOR_SPACE_EXTENDED_SRGB_LINEAR_EXT) {
      has_scrgb = true;
      scrgb_fmt = f;
    }
  }
  if (out_hdr_supported) *out_hdr_supported = (has_pq || has_scrgb);

  if (mode == ColorMode::Hdr || mode == ColorMode::Auto) {
    if (has_pq) {
      if (out_cs) *out_cs = OutputColorSpace::Hdr10Pq;
      return pq_fmt;
    }
    if (has_scrgb) {
      if (out_cs) *out_cs = OutputColorSpace::HdrScRgbLinear;
      return scrgb_fmt;
    }
    if (mode == ColorMode::Hdr) {
      std::fprintf(stderr,
                   "[swapchain] HDR requested, but display/surface exposes SDR only -> falling back to SDR\n");
    }
  }

  for (const auto& f : formats) {
    if (f.format == VK_FORMAT_B8G8R8A8_SRGB &&
        f.colorSpace == VK_COLOR_SPACE_SRGB_NONLINEAR_KHR) {
      if (out_cs) *out_cs = OutputColorSpace::SdrSrgb;
      return f;
    }
  }
  for (const auto& f : formats) {
    if (f.format == VK_FORMAT_B8G8R8A8_UNORM &&
        f.colorSpace == VK_COLOR_SPACE_SRGB_NONLINEAR_KHR) {
      if (out_cs) *out_cs = OutputColorSpace::SdrUnorm;
      return f;
    }
  }
  if (formats.empty()) {
    if (out_cs) *out_cs = OutputColorSpace::SdrUnorm;
    return VkSurfaceFormatKHR{VK_FORMAT_B8G8R8A8_UNORM, VK_COLOR_SPACE_SRGB_NONLINEAR_KHR};
  }
  const bool is_srgb_fmt = (formats[0].format == VK_FORMAT_B8G8R8A8_SRGB ||
                            formats[0].format == VK_FORMAT_R8G8B8A8_SRGB);
  if (out_cs) *out_cs = is_srgb_fmt ? OutputColorSpace::SdrSrgb : OutputColorSpace::SdrUnorm;
  return formats[0];
}

VkPresentModeKHR choose_present_mode(const std::vector<VkPresentModeKHR>& modes, bool vsync) {
  if (vsync) {
    return VK_PRESENT_MODE_FIFO_KHR;
  }
  for (VkPresentModeKHR m : modes) {
    if (m == VK_PRESENT_MODE_IMMEDIATE_KHR) return m;
  }
  for (VkPresentModeKHR m : modes) {
    if (m == VK_PRESENT_MODE_MAILBOX_KHR) return m;
  }
  return VK_PRESENT_MODE_FIFO_KHR;
}

const char* present_mode_name(VkPresentModeKHR m) {
  switch (m) {
    case VK_PRESENT_MODE_MAILBOX_KHR:
      return "MAILBOX";
    case VK_PRESENT_MODE_IMMEDIATE_KHR:
      return "IMMEDIATE";
    case VK_PRESENT_MODE_FIFO_KHR:
      return "FIFO";
    case VK_PRESENT_MODE_FIFO_RELAXED_KHR:
      return "FIFO_RELAXED";
    default:
      return "OTHER";
  }
}

}  // namespace

const char* Swapchain::present_mode_label() const {
  return headless_ ? "HEADLESS" : present_mode_name(present_mode_);
}

Swapchain::~Swapchain() { destroy(); }

bool Swapchain::init(const Context& ctx, const SwapchainConfig& cfg) {
  destroy();
  ctx_ = &ctx;
  vsync_ = cfg.vsync;
  color_mode_ = cfg.color_mode;
  hdr_peak_nits_ = std::clamp(cfg.hdr_peak_nits, 200.0f, 4000.0f);
  hdr_paper_white_nits_ = std::clamp(cfg.hdr_paper_white_nits, 80.0f, 500.0f);
  headless_ = cfg.headless || ctx.is_headless();
  is_fallback_ = ctx.is_fallback();
  extent_.width = std::max(1u, cfg.width);
  extent_.height = std::max(1u, cfg.height);
  current_slot_ = 0;
  last_submitted_slot_ = 0;
  has_last_submitted_ = false;
  frame_counter_ = 0;
  timeline_value_ = 0;

  if (is_fallback_ || !ctx.is_valid()) {
    format_ = (color_mode_ == ColorMode::Hdr) ? VK_FORMAT_R16G16B16A16_SFLOAT
                                              : VK_FORMAT_R8G8B8A8_UNORM;
    output_color_space_ = (color_mode_ == ColorMode::Hdr) ? OutputColorSpace::HdrScRgbLinear
                                                          : OutputColorSpace::SdrUnorm;
    hdr_display_supported_ = (color_mode_ == ColorMode::Hdr);
    headless_ = true;
    is_fallback_ = true;
    initialized_ = true;
    std::printf("[swapchain] initialized in null-device fallback mode (%ux%u, %s)\n",
                extent_.width, extent_.height, output_colorspace_name(output_color_space_));
    return true;
  }

  if (!create_frame_sync()) {
    destroy();
    return false;
  }

  if (headless_) {
    if (!create_offscreen_resources(extent_.width, extent_.height)) {
      destroy();
      return false;
    }
  } else {
    if (!create_swapchain_resources(extent_.width, extent_.height)) {
      destroy();
      return false;
    }
  }

  initialized_ = true;
  return true;
}

void Swapchain::destroy() {
  if (ctx_ && ctx_->is_valid()) {
    ctx_->wait_idle();
  }
  destroy_swapchain_resources();
  destroy_offscreen_resources();
  destroy_frame_sync();
  ctx_ = nullptr;
  initialized_ = false;
  is_fallback_ = false;
  last_submitted_slot_ = 0;
  has_last_submitted_ = false;
}

bool Swapchain::create_frame_sync() {
  if (!ctx_ || !ctx_->is_valid()) return false;

  VkSemaphoreTypeCreateInfo timeline_type{};
  timeline_type.sType = VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO;
  timeline_type.semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE;
  timeline_type.initialValue = 0;

  VkSemaphoreCreateInfo timeline_ci{};
  timeline_ci.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO;
  timeline_ci.pNext = &timeline_type;
  if (vkCreateSemaphore(ctx_->device(), &timeline_ci, nullptr, &timeline_semaphore_) != VK_SUCCESS) {
    std::fprintf(stderr, "[swapchain] failed to create Vulkan 1.2 timeline semaphore\n");
    return false;
  }

  const uint32_t qf = *ctx_->queue_families().graphics;
  for (uint32_t i = 0; i < kMaxFramesInFlight; ++i) {
    auto& f = frames_[i];
    f = FrameSync{};

    VkCommandPoolCreateInfo pool_ci{};
    pool_ci.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
    pool_ci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    pool_ci.queueFamilyIndex = qf;
    if (vkCreateCommandPool(ctx_->device(), &pool_ci, nullptr, &f.command_pool) != VK_SUCCESS) {
      return false;
    }

    VkCommandBufferAllocateInfo cmd_ai{};
    cmd_ai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    cmd_ai.commandPool = f.command_pool;
    cmd_ai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cmd_ai.commandBufferCount = 1;
    if (vkAllocateCommandBuffers(ctx_->device(), &cmd_ai, &f.command_buffer) != VK_SUCCESS) {
      return false;
    }

    VkFenceCreateInfo fence_ci{};
    fence_ci.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
    fence_ci.flags = VK_FENCE_CREATE_SIGNALED_BIT;
    if (vkCreateFence(ctx_->device(), &fence_ci, nullptr, &f.in_flight_fence) != VK_SUCCESS) {
      return false;
    }

    VkSemaphoreCreateInfo sem_ci{};
    sem_ci.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO;
    if (vkCreateSemaphore(ctx_->device(), &sem_ci, nullptr, &f.image_available) != VK_SUCCESS) {
      return false;
    }

    if (ctx_->caps().timestamp_valid_bits > 0) {
      VkQueryPoolCreateInfo qp_ci{};
      qp_ci.sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO;
      qp_ci.queryType = VK_QUERY_TYPE_TIMESTAMP;
      qp_ci.queryCount = kQueriesPerFrame;
      if (vkCreateQueryPool(ctx_->device(), &qp_ci, nullptr, &f.timestamp_pool) != VK_SUCCESS) {
        f.timestamp_pool = VK_NULL_HANDLE;
      }
    }
  }
  return true;
}

void Swapchain::destroy_frame_sync() {
  if (!ctx_ || !ctx_->is_valid()) {
    for (auto& f : frames_) f = FrameSync{};
    timeline_semaphore_ = VK_NULL_HANDLE;
    return;
  }

  for (auto& f : frames_) {
    if (f.timestamp_pool != VK_NULL_HANDLE) {
      vkDestroyQueryPool(ctx_->device(), f.timestamp_pool, nullptr);
    }
    if (f.image_available != VK_NULL_HANDLE) {
      vkDestroySemaphore(ctx_->device(), f.image_available, nullptr);
    }
    if (f.in_flight_fence != VK_NULL_HANDLE) {
      vkDestroyFence(ctx_->device(), f.in_flight_fence, nullptr);
    }
    if (f.command_pool != VK_NULL_HANDLE) {
      vkDestroyCommandPool(ctx_->device(), f.command_pool, nullptr);
    }
    f = FrameSync{};
  }
  if (timeline_semaphore_ != VK_NULL_HANDLE) {
    vkDestroySemaphore(ctx_->device(), timeline_semaphore_, nullptr);
    timeline_semaphore_ = VK_NULL_HANDLE;
  }
}

bool Swapchain::create_swapchain_resources(uint32_t width, uint32_t height) {
  if (!ctx_ || !ctx_->is_valid() || ctx_->surface() == VK_NULL_HANDLE) return false;

  VkSurfaceCapabilitiesKHR caps{};
  if (vkGetPhysicalDeviceSurfaceCapabilitiesKHR(ctx_->physical_device(), ctx_->surface(), &caps) !=
      VK_SUCCESS) {
    return false;
  }

  uint32_t fmt_count = 0;
  vkGetPhysicalDeviceSurfaceFormatsKHR(ctx_->physical_device(), ctx_->surface(), &fmt_count, nullptr);
  std::vector<VkSurfaceFormatKHR> formats(fmt_count);
  vkGetPhysicalDeviceSurfaceFormatsKHR(ctx_->physical_device(), ctx_->surface(), &fmt_count,
                                       formats.data());

  uint32_t pm_count = 0;
  vkGetPhysicalDeviceSurfacePresentModesKHR(ctx_->physical_device(), ctx_->surface(), &pm_count,
                                            nullptr);
  std::vector<VkPresentModeKHR> modes(pm_count);
  vkGetPhysicalDeviceSurfacePresentModesKHR(ctx_->physical_device(), ctx_->surface(), &pm_count,
                                            modes.data());

  OutputColorSpace chosen_cs = OutputColorSpace::SdrUnorm;
  const VkSurfaceFormatKHR chosen_fmt =
      choose_surface_format(formats, color_mode_, &chosen_cs, &hdr_display_supported_);
  const VkPresentModeKHR chosen_pm = choose_present_mode(modes, vsync_);

  VkExtent2D chosen_extent{};
  if (caps.currentExtent.width != UINT32_MAX) {
    chosen_extent = caps.currentExtent;
  } else {
    chosen_extent.width = std::clamp(width, caps.minImageExtent.width, caps.maxImageExtent.width);
    chosen_extent.height =
        std::clamp(height, caps.minImageExtent.height, caps.maxImageExtent.height);
  }
  if (chosen_extent.width == 0 || chosen_extent.height == 0) {
    return false;
  }

  uint32_t desired_images = std::max(caps.minImageCount + 1, kMaxFramesInFlight);
  if (caps.maxImageCount > 0 && desired_images > caps.maxImageCount) {
    desired_images = caps.maxImageCount;
  }

  VkSwapchainCreateInfoKHR sci{};
  sci.sType = VK_STRUCTURE_TYPE_SWAPCHAIN_CREATE_INFO_KHR;
  sci.surface = ctx_->surface();
  sci.minImageCount = desired_images;
  sci.imageFormat = chosen_fmt.format;
  sci.imageColorSpace = chosen_fmt.colorSpace;
  sci.imageExtent = chosen_extent;
  sci.imageArrayLayers = 1;
  sci.imageUsage =
      VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
      (caps.supportedUsageFlags & VK_IMAGE_USAGE_TRANSFER_DST_BIT) |
      (caps.supportedUsageFlags & VK_IMAGE_USAGE_STORAGE_BIT);
  sci.imageSharingMode = VK_SHARING_MODE_EXCLUSIVE;
  sci.preTransform = (caps.supportedTransforms & VK_SURFACE_TRANSFORM_IDENTITY_BIT_KHR)
                         ? VK_SURFACE_TRANSFORM_IDENTITY_BIT_KHR
                         : caps.currentTransform;
  sci.compositeAlpha = VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR;
  sci.presentMode = chosen_pm;
  sci.clipped = VK_TRUE;
  sci.oldSwapchain = swapchain_;

  const uint32_t qf_indices[2] = {*ctx_->queue_families().graphics, *ctx_->queue_families().present};
  if (qf_indices[0] != qf_indices[1]) {
    sci.imageSharingMode = VK_SHARING_MODE_CONCURRENT;
    sci.queueFamilyIndexCount = 2;
    sci.pQueueFamilyIndices = qf_indices;
  }

  VkSwapchainKHR new_sc = VK_NULL_HANDLE;
  if (vkCreateSwapchainKHR(ctx_->device(), &sci, nullptr, &new_sc) != VK_SUCCESS) {
    return false;
  }

  destroy_swapchain_resources();
  swapchain_ = new_sc;
  format_ = chosen_fmt.format;
  color_space_ = chosen_fmt.colorSpace;
  output_color_space_ = chosen_cs;
  extent_ = chosen_extent;
  present_mode_ = chosen_pm;

  uint32_t img_count = 0;
  vkGetSwapchainImagesKHR(ctx_->device(), swapchain_, &img_count, nullptr);
  swapchain_images_.resize(img_count);
  vkGetSwapchainImagesKHR(ctx_->device(), swapchain_, &img_count, swapchain_images_.data());
  swapchain_layouts_.assign(img_count, VK_IMAGE_LAYOUT_UNDEFINED);
  swapchain_views_.resize(img_count, VK_NULL_HANDLE);

  for (uint32_t i = 0; i < img_count; ++i) {
    VkImageViewCreateInfo vci{};
    vci.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
    vci.image = swapchain_images_[i];
    vci.viewType = VK_IMAGE_VIEW_TYPE_2D;
    vci.format = format_;
    vci.subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
    vci.subresourceRange.baseMipLevel = 0;
    vci.subresourceRange.levelCount = 1;
    vci.subresourceRange.baseArrayLayer = 0;
    vci.subresourceRange.layerCount = 1;
    if (vkCreateImageView(ctx_->device(), &vci, nullptr, &swapchain_views_[i]) != VK_SUCCESS) {
      destroy_swapchain_resources();
      return false;
    }
  }
  render_finished_sems_.resize(img_count, VK_NULL_HANDLE);
  for (uint32_t i = 0; i < img_count; ++i) {
    VkSemaphoreCreateInfo sem_ci{};
    sem_ci.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO;
    if (vkCreateSemaphore(ctx_->device(), &sem_ci, nullptr, &render_finished_sems_[i]) != VK_SUCCESS) {
      destroy_swapchain_resources();
      return false;
    }
  }

  if (output_color_space_ == OutputColorSpace::Hdr10Pq && ctx_->caps().has_hdr_metadata &&
      vkSetHdrMetadataEXT != nullptr) {
    VkHdrMetadataEXT meta{};
    meta.sType = VK_STRUCTURE_TYPE_HDR_METADATA_EXT;
    // BT.2020 primaries + D65 white
    meta.displayPrimaryRed = {0.708f, 0.292f};
    meta.displayPrimaryGreen = {0.170f, 0.797f};
    meta.displayPrimaryBlue = {0.131f, 0.046f};
    meta.whitePoint = {0.3127f, 0.3290f};
    meta.maxLuminance = hdr_peak_nits_;
    meta.minLuminance = 0.005f;
    meta.maxContentLightLevel = hdr_peak_nits_;
    meta.maxFrameAverageLightLevel = hdr_paper_white_nits_;
    vkSetHdrMetadataEXT(ctx_->device(), 1, &swapchain_, &meta);
  }

  std::string avail_pm;
  for (size_t mi = 0; mi < modes.size(); ++mi) {
    if (mi > 0) avail_pm += ',';
    avail_pm += present_mode_name(modes[mi]);
  }
  std::printf("[swapchain] created %ux%u, images=%u, mode=%s (avail=[%s]), color=%s (hdr_display=%s)\n",
              extent_.width, extent_.height, img_count, present_mode_name(present_mode_),
              avail_pm.c_str(), output_colorspace_name(output_color_space_),
              hdr_display_supported_ ? "yes" : "no");
  return true;
}

void Swapchain::destroy_swapchain_resources() {
  if (ctx_ && ctx_->is_valid()) {
    for (VkSemaphore s : render_finished_sems_) {
      if (s != VK_NULL_HANDLE) vkDestroySemaphore(ctx_->device(), s, nullptr);
    }
    for (VkImageView v : swapchain_views_) {
      if (v != VK_NULL_HANDLE) vkDestroyImageView(ctx_->device(), v, nullptr);
    }
    if (swapchain_ != VK_NULL_HANDLE) {
      vkDestroySwapchainKHR(ctx_->device(), swapchain_, nullptr);
    }
  }
  render_finished_sems_.clear();
  swapchain_views_.clear();
  swapchain_images_.clear();
  swapchain_layouts_.clear();
  swapchain_ = VK_NULL_HANDLE;
}

bool Swapchain::create_offscreen_resources(uint32_t width, uint32_t height) {
  if (!ctx_ || !ctx_->is_valid()) return false;
  destroy_offscreen_resources();

  const bool want_hdr = (color_mode_ == ColorMode::Hdr);
  format_ = want_hdr ? VK_FORMAT_R16G16B16A16_SFLOAT : VK_FORMAT_R8G8B8A8_UNORM;
  output_color_space_ = want_hdr ? OutputColorSpace::HdrScRgbLinear : OutputColorSpace::SdrUnorm;
  hdr_display_supported_ = want_hdr;
  extent_ = {std::max(1u, width), std::max(1u, height)};
  for (uint32_t i = 0; i < kMaxFramesInFlight; ++i) {
    ImageCreateDesc desc{};
    desc.width = extent_.width;
    desc.height = extent_.height;
    desc.mip_levels = 1;
    desc.format = format_;
    desc.usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_STORAGE_BIT |
                 VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    offscreen_images_[i] = create_image_2d(*ctx_, desc);
    if (!offscreen_images_[i].valid()) {
      destroy_offscreen_resources();
      return false;
    }
  }
  std::printf("[swapchain] headless offscreen targets created (%ux%u x %u, %s)\n",
              extent_.width, extent_.height, kMaxFramesInFlight,
              output_colorspace_name(output_color_space_));
  return true;
}

void Swapchain::destroy_offscreen_resources() {
  if (!ctx_) return;
  for (auto& img : offscreen_images_) {
    destroy_image(*ctx_, img);
  }
}

bool Swapchain::recreate(uint32_t width, uint32_t height) {
  if (!initialized_) return false;
  if (width == 0 || height == 0) return true;
  extent_ = {width, height};
  if (is_fallback_) return true;

  ctx_->wait_idle();
  has_last_submitted_ = false;
  if (headless_) {
    return create_offscreen_resources(width, height);
  }
  return create_swapchain_resources(width, height);
}

bool Swapchain::set_vsync(bool vsync) {
  if (vsync_ == vsync) return true;
  vsync_ = vsync;
  if (!initialized_ || headless_ || is_fallback_) return true;
  return recreate(extent_.width, extent_.height);
}

bool Swapchain::set_color_mode(ColorMode mode, float hdr_peak_nits, float hdr_paper_white_nits) {
  hdr_peak_nits = std::clamp(hdr_peak_nits, 200.0f, 4000.0f);
  hdr_paper_white_nits = std::clamp(hdr_paper_white_nits, 80.0f, 500.0f);
  if (color_mode_ == mode && std::fabs(hdr_peak_nits_ - hdr_peak_nits) < 1e-3f &&
      std::fabs(hdr_paper_white_nits_ - hdr_paper_white_nits) < 1e-3f) {
    return true;
  }
  color_mode_ = mode;
  hdr_peak_nits_ = hdr_peak_nits;
  hdr_paper_white_nits_ = hdr_paper_white_nits;
  if (!initialized_) return true;
  if (is_fallback_) {
    format_ = (color_mode_ == ColorMode::Hdr) ? VK_FORMAT_R16G16B16A16_SFLOAT
                                              : VK_FORMAT_R8G8B8A8_UNORM;
    output_color_space_ = (color_mode_ == ColorMode::Hdr) ? OutputColorSpace::HdrScRgbLinear
                                                          : OutputColorSpace::SdrUnorm;
    return true;
  }
  return recreate(extent_.width, extent_.height);
}

bool Swapchain::begin_frame(FrameContext& out_frame, bool* out_need_resize) {
  if (out_need_resize) *out_need_resize = false;
  if (!initialized_) return false;

  const uint32_t slot = current_slot_;
  auto& f = frames_[slot];
  f.cpu_start = std::chrono::steady_clock::now();
  f.frame_number = frame_counter_;
  f.stage_begun.fill(false);
  f.stage_ended.fill(false);

  out_frame = FrameContext{};
  out_frame.frame_slot = slot;
  out_frame.frame_number = frame_counter_;
  out_frame.extent = extent_;
  out_frame.target_format = format_;
  out_frame.is_headless = headless_;
  out_frame.is_fallback = is_fallback_;

  if (is_fallback_) {
    out_frame.image_index = slot;
    return true;
  }

  vkWaitForFences(ctx_->device(), 1, &f.in_flight_fence, VK_TRUE, UINT64_MAX);

  uint32_t img_index = slot;
  if (!headless_) {
    const VkResult acq = vkAcquireNextImageKHR(
        ctx_->device(), swapchain_, UINT64_MAX, f.image_available, VK_NULL_HANDLE, &img_index);
    if (acq == VK_ERROR_OUT_OF_DATE_KHR) {
      if (out_need_resize) *out_need_resize = true;
      return false;
    }
    if (acq != VK_SUCCESS && acq != VK_SUBOPTIMAL_KHR) {
      return false;
    }
  }

  vkResetFences(ctx_->device(), 1, &f.in_flight_fence);
  vkResetCommandPool(ctx_->device(), f.command_pool, 0);

  VkCommandBufferBeginInfo begin_ci{};
  begin_ci.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
  begin_ci.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
  if (vkBeginCommandBuffer(f.command_buffer, &begin_ci) != VK_SUCCESS) {
    return false;
  }

  if (f.timestamp_pool != VK_NULL_HANDLE) {
    vkCmdResetQueryPool(f.command_buffer, f.timestamp_pool, 0, kQueriesPerFrame);
    vkCmdWriteTimestamp(f.command_buffer, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, f.timestamp_pool,
                        static_cast<uint32_t>(GpuStage::FrameTotal) * 2u);
    f.stage_begun[static_cast<size_t>(GpuStage::FrameTotal)] = true;
  }

  out_frame.image_index = img_index;
  out_frame.cmd = f.command_buffer;
  if (headless_) {
    out_frame.target_image = offscreen_images_[slot].handle;
    out_frame.target_view = offscreen_images_[slot].view;
    out_frame.target_layout = offscreen_images_[slot].layout;
  } else {
    out_frame.target_image = swapchain_images_[img_index];
    out_frame.target_view = swapchain_views_[img_index];
    out_frame.target_layout = swapchain_layouts_[img_index];
  }
  return true;
}

void Swapchain::begin_stage(FrameContext& frame, GpuStage stage) {
  if (is_fallback_ || frame.cmd == VK_NULL_HANDLE) return;
  auto& f = frames_[frame.frame_slot];
  if (f.timestamp_pool == VK_NULL_HANDLE) return;
  const uint32_t idx = static_cast<uint32_t>(stage);
  if (idx >= static_cast<uint32_t>(GpuStage::Count)) return;
  vkCmdWriteTimestamp(frame.cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, f.timestamp_pool, idx * 2u);
  f.stage_begun[idx] = true;
}

void Swapchain::end_stage(FrameContext& frame, GpuStage stage) {
  if (is_fallback_ || frame.cmd == VK_NULL_HANDLE) return;
  auto& f = frames_[frame.frame_slot];
  if (f.timestamp_pool == VK_NULL_HANDLE) return;
  const uint32_t idx = static_cast<uint32_t>(stage);
  if (idx >= static_cast<uint32_t>(GpuStage::Count)) return;
  vkCmdWriteTimestamp(frame.cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, f.timestamp_pool, idx * 2u + 1u);
  f.stage_ended[idx] = true;
}

bool Swapchain::end_and_submit_frame(FrameContext& frame,
                                     VkImageLayout final_layout,
                                     bool wait_for_gpu_timestamps) {
  if (!initialized_) return false;
  auto& f = frames_[frame.frame_slot];

  if (is_fallback_) {
    const auto now = std::chrono::steady_clock::now();
    f.last_cpu_ms =
        std::chrono::duration<double, std::milli>(now - f.cpu_start).count();
    f.has_submitted = true;
    last_submitted_slot_ = frame.frame_slot;
    has_last_submitted_ = true;
    ++frame_counter_;
    current_slot_ = (current_slot_ + 1u) % kMaxFramesInFlight;
    return true;
  }

  if (final_layout != VK_IMAGE_LAYOUT_UNDEFINED) {
    if (headless_) {
      offscreen_images_[frame.frame_slot].layout = final_layout;
    } else if (frame.image_index < swapchain_layouts_.size()) {
      swapchain_layouts_[frame.image_index] = final_layout;
    }
  } else if (!headless_ && frame.image_index < swapchain_layouts_.size()) {
    // Ensure windowed swapchain image ends in PRESENT_SRC_KHR before presentation.
    const VkImageLayout cur =
        (frame.target_layout != VK_IMAGE_LAYOUT_UNDEFINED) ? frame.target_layout
                                                           : swapchain_layouts_[frame.image_index];
    if (cur != VK_IMAGE_LAYOUT_PRESENT_SRC_KHR) {
      cmd_transition_image(frame.cmd, frame.target_image, VK_IMAGE_ASPECT_COLOR_BIT,
                           cur, VK_IMAGE_LAYOUT_PRESENT_SRC_KHR, 0, 1);
      swapchain_layouts_[frame.image_index] = VK_IMAGE_LAYOUT_PRESENT_SRC_KHR;
    }
  }

  if (f.timestamp_pool != VK_NULL_HANDLE) {
    const uint32_t total_idx = static_cast<uint32_t>(GpuStage::FrameTotal);
    vkCmdWriteTimestamp(frame.cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, f.timestamp_pool,
                        total_idx * 2u + 1u);
    f.stage_ended[total_idx] = true;
  }

  if (vkEndCommandBuffer(frame.cmd) != VK_SUCCESS) {
    return false;
  }

  const uint64_t next_tl = ++timeline_value_;
  f.submitted_timeline_value = next_tl;

  std::vector<VkSemaphore> wait_sems;
  std::vector<VkPipelineStageFlags> wait_stages;
  std::vector<uint64_t> wait_vals;
  if (!headless_) {
    wait_sems.push_back(f.image_available);
    wait_stages.push_back(VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT);
    wait_vals.push_back(0);  // ignored for binary semaphore
  }

  const VkSemaphore render_fin =
      (!headless_ && frame.image_index < render_finished_sems_.size())
          ? render_finished_sems_[frame.image_index]
          : VK_NULL_HANDLE;

  std::vector<VkSemaphore> sig_sems;
  std::vector<uint64_t> sig_vals;
  if (!headless_ && render_fin != VK_NULL_HANDLE) {
    sig_sems.push_back(render_fin);
    sig_vals.push_back(0);  // ignored for binary semaphore
  }
  sig_sems.push_back(timeline_semaphore_);
  sig_vals.push_back(next_tl);

  VkTimelineSemaphoreSubmitInfo tl_submit{};
  tl_submit.sType = VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO;
  tl_submit.waitSemaphoreValueCount = static_cast<uint32_t>(wait_vals.size());
  tl_submit.pWaitSemaphoreValues = wait_vals.empty() ? nullptr : wait_vals.data();
  tl_submit.signalSemaphoreValueCount = static_cast<uint32_t>(sig_vals.size());
  tl_submit.pSignalSemaphoreValues = sig_vals.data();

  VkSubmitInfo submit{};
  submit.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
  submit.pNext = &tl_submit;
  submit.waitSemaphoreCount = static_cast<uint32_t>(wait_sems.size());
  submit.pWaitSemaphores = wait_sems.empty() ? nullptr : wait_sems.data();
  submit.pWaitDstStageMask = wait_stages.empty() ? nullptr : wait_stages.data();
  submit.commandBufferCount = 1;
  submit.pCommandBuffers = &frame.cmd;
  submit.signalSemaphoreCount = static_cast<uint32_t>(sig_sems.size());
  submit.pSignalSemaphores = sig_sems.data();

  if (vkQueueSubmit(ctx_->graphics_queue(), 1, &submit, f.in_flight_fence) != VK_SUCCESS) {
    return false;
  }

  if (!headless_) {
    VkPresentInfoKHR pi{};
    pi.sType = VK_STRUCTURE_TYPE_PRESENT_INFO_KHR;
    pi.waitSemaphoreCount = (render_fin != VK_NULL_HANDLE) ? 1u : 0u;
    pi.pWaitSemaphores = (render_fin != VK_NULL_HANDLE) ? &render_fin : nullptr;
    pi.swapchainCount = 1;
    pi.pSwapchains = &swapchain_;
    pi.pImageIndices = &frame.image_index;
    const VkResult pres = vkQueuePresentKHR(ctx_->present_queue(), &pi);
    if (pres != VK_SUCCESS && pres != VK_SUBOPTIMAL_KHR && pres != VK_ERROR_OUT_OF_DATE_KHR) {
      return false;
    }
  }

  if (wait_for_gpu_timestamps) {
    vkWaitForFences(ctx_->device(), 1, &f.in_flight_fence, VK_TRUE, UINT64_MAX);
  }

  const auto now = std::chrono::steady_clock::now();
  f.last_cpu_ms = std::chrono::duration<double, std::milli>(now - f.cpu_start).count();
  f.has_submitted = true;
  last_submitted_slot_ = frame.frame_slot;
  has_last_submitted_ = true;

  ++frame_counter_;
  current_slot_ = (current_slot_ + 1u) % kMaxFramesInFlight;
  return true;
}

bool Swapchain::wait_previous_frame(FrameTimings* out_prev_timings) {
  if (!initialized_ || !has_last_submitted_) return false;
  if (is_fallback_ || !ctx_ || !ctx_->is_valid()) {
    if (out_prev_timings) {
      return collect_frame_timings(last_submitted_slot_, *out_prev_timings, false);
    }
    return true;
  }
  const auto& prev = frames_[last_submitted_slot_];
  if (prev.in_flight_fence != VK_NULL_HANDLE) {
    vkWaitForFences(ctx_->device(), 1, &prev.in_flight_fence, VK_TRUE, UINT64_MAX);
  }
  if (out_prev_timings) {
    return collect_frame_timings(last_submitted_slot_, *out_prev_timings, false);
  }
  return true;
}

bool Swapchain::collect_frame_timings(uint32_t frame_slot,
                                      FrameTimings& out_timings,
                                      bool wait_if_pending) const {
  out_timings = FrameTimings{};
  if (frame_slot >= kMaxFramesInFlight) return false;
  const auto& f = frames_[frame_slot];
  if (!f.has_submitted) return false;

  out_timings.frame_index = f.frame_number;
  out_timings.cpu_frame_ms = f.last_cpu_ms;

  if (is_fallback_ || !ctx_ || !ctx_->is_valid() || f.timestamp_pool == VK_NULL_HANDLE) {
    out_timings.gpu_timestamps_valid = false;
    return true;
  }

  if (wait_if_pending) {
    vkWaitForFences(ctx_->device(), 1, &f.in_flight_fence, VK_TRUE, UINT64_MAX);
  } else if (vkGetFenceStatus(ctx_->device(), f.in_flight_fence) != VK_SUCCESS) {
    return false;
  }

  std::array<uint64_t, kQueriesPerFrame> stamps{};
  const VkResult qr = vkGetQueryPoolResults(
      ctx_->device(), f.timestamp_pool, 0, kQueriesPerFrame, sizeof(stamps), stamps.data(),
      sizeof(uint64_t), VK_QUERY_RESULT_64_BIT | (wait_if_pending ? VK_QUERY_RESULT_WAIT_BIT : 0));
  if (qr != VK_SUCCESS) {
    out_timings.gpu_timestamps_valid = false;
    return true;
  }

  const double ns_to_ms = static_cast<double>(ctx_->caps().timestamp_period_ns) * 1e-6;
  const uint32_t valid_bits = ctx_->caps().timestamp_valid_bits;
  const uint64_t mask = (valid_bits >= 64) ? ~uint64_t(0) : ((uint64_t(1) << valid_bits) - 1u);

  for (size_t i = 0; i < static_cast<size_t>(GpuStage::Count); ++i) {
    if (f.stage_begun[i] && f.stage_ended[i]) {
      const uint64_t t0 = stamps[i * 2u] & mask;
      const uint64_t t1 = stamps[i * 2u + 1u] & mask;
      const uint64_t delta = (t1 >= t0) ? (t1 - t0) : 0;
      out_timings.stage_ms[i] = static_cast<double>(delta) * ns_to_ms;
    }
  }
  out_timings.gpu_total_ms = out_timings.stage_ms[static_cast<size_t>(GpuStage::FrameTotal)];
  out_timings.gpu_timestamps_valid = true;
  return true;
}

bool Swapchain::write_offscreen_ppm(uint32_t frame_slot, const std::string& path) const {
  if (!initialized_ || path.empty()) return false;

  const uint32_t w = extent_.width;
  const uint32_t h = extent_.height;
  std::vector<uint8_t> rgb(static_cast<size_t>(w) * static_cast<size_t>(h) * 3u, 0);

  if (!is_fallback_ && headless_ && ctx_ && ctx_->is_valid() &&
      frame_slot < kMaxFramesInFlight && offscreen_images_[frame_slot].valid()) {
    const Image& img = offscreen_images_[frame_slot];
    const bool is_fp16 = (format_ == VK_FORMAT_R16G16B16A16_SFLOAT);
    const VkDeviceSize bpp = is_fp16 ? 8u : 4u;
    const VkDeviceSize byte_size = static_cast<VkDeviceSize>(w) * static_cast<VkDeviceSize>(h) * bpp;
    Buffer staging = create_staging_buffer(*ctx_, byte_size);
    if (!staging.valid() || !staging.mapped) {
      destroy_buffer(*ctx_, staging);
      return false;
    }

    const bool ok = ctx_->immediate_submit([&](VkCommandBuffer cmd) {
      const VkImageLayout prev = img.layout;
      cmd_transition_image(cmd, img.handle, img.aspect, prev,
                           VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, 0, 1);

      VkBufferImageCopy region{};
      region.imageSubresource.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
      region.imageSubresource.mipLevel = 0;
      region.imageSubresource.baseArrayLayer = 0;
      region.imageSubresource.layerCount = 1;
      region.imageExtent = {w, h, 1};
      vkCmdCopyImageToBuffer(cmd, img.handle, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                             staging.handle, 1, &region);

      const VkImageLayout restore =
          (prev == VK_IMAGE_LAYOUT_UNDEFINED) ? VK_IMAGE_LAYOUT_GENERAL : prev;
      cmd_transition_image(cmd, img.handle, img.aspect,
                           VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, restore, 0, 1);
    });

    if (!ok) {
      destroy_buffer(*ctx_, staging);
      return false;
    }

    const size_t n_px = static_cast<size_t>(w) * static_cast<size_t>(h);
    if (is_fp16) {
      // scRGB FP16 (1.0 = 80 nits) -> tone-mapped SDR preview in sRGB for PPM output
      const auto* hpx = static_cast<const uint16_t*>(staging.mapped);
      const float inv_pw = 80.0f / std::max(hdr_paper_white_nits_, 80.0f);
      auto tm_preview = [inv_pw](float v) {
        const float rel = std::max(0.0f, std::isfinite(v) ? (v * inv_pw) : 0.0f);
        const float compressed = rel / (1.0f + 0.55f * rel);
        return linear_to_srgb_u8(compressed);
      };
      for (size_t i = 0; i < n_px; ++i) {
        rgb[i * 3u + 0u] = tm_preview(half_to_float(hpx[i * 4u + 0u]));
        rgb[i * 3u + 1u] = tm_preview(half_to_float(hpx[i * 4u + 1u]));
        rgb[i * 3u + 2u] = tm_preview(half_to_float(hpx[i * 4u + 2u]));
      }
    } else {
      const auto* rgba = static_cast<const uint8_t*>(staging.mapped);
      for (size_t i = 0; i < n_px; ++i) {
        rgb[i * 3u + 0u] = rgba[i * 4u + 0u];
        rgb[i * 3u + 1u] = rgba[i * 4u + 1u];
        rgb[i * 3u + 2u] = rgba[i * 4u + 2u];
      }
    }
    destroy_buffer(*ctx_, staging);
  } else {
    // Fallback null-device gradient smoke image.
    for (uint32_t y = 0; y < h; ++y) {
      for (uint32_t x = 0; x < w; ++x) {
        const size_t idx = (static_cast<size_t>(y) * w + x) * 3u;
        rgb[idx + 0] = static_cast<uint8_t>((x * 255u) / std::max(1u, w - 1u));
        rgb[idx + 1] = static_cast<uint8_t>((y * 255u) / std::max(1u, h - 1u));
        rgb[idx + 2] = 64;
      }
    }
  }

  std::ofstream ofs(path, std::ios::binary);
  if (!ofs.is_open()) return false;
  ofs << "P6\n" << w << " " << h << "\n255\n";
  ofs.write(reinterpret_cast<const char*>(rgb.data()), static_cast<std::streamsize>(rgb.size()));
  return ofs.good();
}

bool Swapchain::write_offscreen_hdr(uint32_t frame_slot, const std::string& path) const {
  if (!initialized_ || path.empty()) return false;
  const uint32_t w = extent_.width;
  const uint32_t h = extent_.height;
  const size_t n_px = static_cast<size_t>(w) * static_cast<size_t>(h);
  std::vector<uint8_t> rgbe(n_px * 4u, 0);

  if (!is_fallback_ && headless_ && ctx_ && ctx_->is_valid() &&
      frame_slot < kMaxFramesInFlight && offscreen_images_[frame_slot].valid()) {
    const Image& img = offscreen_images_[frame_slot];
    const bool is_fp16 = (format_ == VK_FORMAT_R16G16B16A16_SFLOAT);
    const VkDeviceSize bpp = is_fp16 ? 8u : 4u;
    const VkDeviceSize byte_size = static_cast<VkDeviceSize>(n_px) * bpp;
    Buffer staging = create_staging_buffer(*ctx_, byte_size);
    if (!staging.valid() || !staging.mapped) {
      destroy_buffer(*ctx_, staging);
      return false;
    }
    const bool ok = ctx_->immediate_submit([&](VkCommandBuffer cmd) {
      const VkImageLayout prev = img.layout;
      cmd_transition_image(cmd, img.handle, img.aspect, prev,
                           VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, 0, 1);
      VkBufferImageCopy region{};
      region.imageSubresource.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
      region.imageSubresource.layerCount = 1;
      region.imageExtent = {w, h, 1};
      vkCmdCopyImageToBuffer(cmd, img.handle, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                             staging.handle, 1, &region);
      const VkImageLayout restore =
          (prev == VK_IMAGE_LAYOUT_UNDEFINED) ? VK_IMAGE_LAYOUT_GENERAL : prev;
      cmd_transition_image(cmd, img.handle, img.aspect,
                           VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, restore, 0, 1);
    });
    if (!ok) {
      destroy_buffer(*ctx_, staging);
      return false;
    }

    if (is_fp16) {
      // Scale scRGB linear (1.0 = 80 nits) relative to paper white so 1.0 = paper_white nits
      // and peak highlights scale cleanly to peak_nits / paper_white_nits.
      const auto* hpx = static_cast<const uint16_t*>(staging.mapped);
      const float scale = 80.0f / std::max(hdr_paper_white_nits_, 1.0f);
      for (size_t i = 0; i < n_px; ++i) {
        float_to_rgbe(half_to_float(hpx[i * 4u + 0u]) * scale,
                      half_to_float(hpx[i * 4u + 1u]) * scale,
                      half_to_float(hpx[i * 4u + 2u]) * scale,
                      &rgbe[i * 4u]);
      }
    } else {
      const auto* rgba = static_cast<const uint8_t*>(staging.mapped);
      auto srgb_to_lin = [](uint8_t u) {
        const float c = static_cast<float>(u) / 255.0f;
        return (c <= 0.04045f) ? (c / 12.92f) : std::pow((c + 0.055f) / 1.055f, 2.4f);
      };
      for (size_t i = 0; i < n_px; ++i) {
        float_to_rgbe(srgb_to_lin(rgba[i * 4u + 0u]),
                      srgb_to_lin(rgba[i * 4u + 1u]),
                      srgb_to_lin(rgba[i * 4u + 2u]),
                      &rgbe[i * 4u]);
      }
    }
    destroy_buffer(*ctx_, staging);
  }

  std::ofstream ofs(path, std::ios::binary);
  if (!ofs.is_open()) return false;
  ofs << "#?RADIANCE\n";
  ofs << "# vk_pt_demo paper_white_nits=" << hdr_paper_white_nits_
      << " peak_nits=" << hdr_peak_nits_ << "\n";
  ofs << "FORMAT=32-bit_rle_rgbe\n\n";
  ofs << "-Y " << h << " +X " << w << "\n";
  ofs.write(reinterpret_cast<const char*>(rgbe.data()), static_cast<std::streamsize>(rgbe.size()));
  return ofs.good();
}

bool Swapchain::compute_offscreen_stats(uint32_t frame_slot, OffscreenStats& out) const {
  out = OffscreenStats{};
  if (!initialized_ || is_fallback_ || !headless_ || !ctx_ || !ctx_->is_valid() ||
      frame_slot >= kMaxFramesInFlight || !offscreen_images_[frame_slot].valid()) {
    return false;
  }
  const uint32_t w = extent_.width;
  const uint32_t h = extent_.height;
  const size_t n_px = static_cast<size_t>(w) * static_cast<size_t>(h);
  if (n_px == 0) return false;
  const Image& img = offscreen_images_[frame_slot];
  const bool is_fp16 = (format_ == VK_FORMAT_R16G16B16A16_SFLOAT);
  const VkDeviceSize byte_size = static_cast<VkDeviceSize>(n_px) * (is_fp16 ? 8u : 4u);
  Buffer staging = create_staging_buffer(*ctx_, byte_size);
  if (!staging.valid() || !staging.mapped) {
    destroy_buffer(*ctx_, staging);
    return false;
  }

  const bool ok = ctx_->immediate_submit([&](VkCommandBuffer cmd) {
    const VkImageLayout prev = img.layout;
    cmd_transition_image(cmd, img.handle, img.aspect, prev,
                         VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, 0, 1);
    VkBufferImageCopy region{};
    region.imageSubresource.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
    region.imageSubresource.layerCount = 1;
    region.imageExtent = {w, h, 1};
    vkCmdCopyImageToBuffer(cmd, img.handle, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                           staging.handle, 1, &region);
    const VkImageLayout restore =
        (prev == VK_IMAGE_LAYOUT_UNDEFINED) ? VK_IMAGE_LAYOUT_GENERAL : prev;
    cmd_transition_image(cmd, img.handle, img.aspect,
                         VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, restore, 0, 1);
  });
  if (!ok) {
    destroy_buffer(*ctx_, staging);
    return false;
  }

  double sum_l = 0.0;
  double sum_l2 = 0.0;
  double sum_nits = 0.0;
  double max_nits = 0.0;
  uint64_t above_sdr = 0;
  uint64_t nans = 0;
  const double pw = static_cast<double>(std::max(hdr_paper_white_nits_, 80.0f));

  if (is_fp16) {
    const auto* hpx = static_cast<const uint16_t*>(staging.mapped);
    for (size_t i = 0; i < n_px; ++i) {
      const float r = half_to_float(hpx[i * 4u + 0u]);
      const float g = half_to_float(hpx[i * 4u + 1u]);
      const float b = half_to_float(hpx[i * 4u + 2u]);
      if (!std::isfinite(r) || !std::isfinite(g) || !std::isfinite(b)) {
        ++nans;
        continue;
      }
      const double y = std::max(0.0, 0.2126 * r + 0.7152 * g + 0.0722 * b);
      const double nits = y * 80.0;
      const double max_ch_nits = std::max({static_cast<double>(r), static_cast<double>(g), static_cast<double>(b)}) * 80.0;
      sum_nits += nits;
      max_nits = std::max(max_nits, max_ch_nits);
      if (max_ch_nits > pw * 1.02) ++above_sdr;
      // Normalized display-relative luma [0..] for variance parity
      const double rel = y * (80.0 / pw);
      sum_l += rel;
      sum_l2 += rel * rel;
    }
  } else {
    const auto* rgba = static_cast<const uint8_t*>(staging.mapped);
    for (size_t i = 0; i < n_px; ++i) {
      const double y = (0.2126 * rgba[i * 4u + 0u] + 0.7152 * rgba[i * 4u + 1u] +
                        0.0722 * rgba[i * 4u + 2u]) / 255.0;
      sum_l += y;
      sum_l2 += y * y;
    }
    sum_nits = sum_l * 100.0;
    max_nits = 100.0;
  }

  destroy_buffer(*ctx_, staging);
  const double valid_px = static_cast<double>(std::max<size_t>(1, n_px - nans));
  const double mean_l = sum_l / valid_px;
  out.image_mean = mean_l;
  out.image_variance = std::max(0.0, (sum_l2 / valid_px) - mean_l * mean_l);
  out.nan_pixels = nans;
  out.hdr_mean_nits = sum_nits / valid_px;
  out.hdr_peak_nits = max_nits;
  out.hdr_pct_above_sdr = is_fp16 ? (100.0 * static_cast<double>(above_sdr) / valid_px) : 0.0;
  out.valid = true;
  return true;
}

bool Swapchain::is_srgb() const {
  return format_ == VK_FORMAT_B8G8R8A8_SRGB || format_ == VK_FORMAT_R8G8B8A8_SRGB;
}

uint32_t Swapchain::image_count() const {
  if (is_fallback_) return kMaxFramesInFlight;
  if (headless_) return kMaxFramesInFlight;
  return static_cast<uint32_t>(swapchain_images_.size());
}

VkImage Swapchain::image(uint32_t index) const {
  if (is_fallback_) return VK_NULL_HANDLE;
  if (headless_) {
    return index < kMaxFramesInFlight ? offscreen_images_[index].handle : VK_NULL_HANDLE;
  }
  return index < swapchain_images_.size() ? swapchain_images_[index] : VK_NULL_HANDLE;
}

VkImageView Swapchain::image_view(uint32_t index) const {
  if (is_fallback_) return VK_NULL_HANDLE;
  if (headless_) {
    return index < kMaxFramesInFlight ? offscreen_images_[index].view : VK_NULL_HANDLE;
  }
  return index < swapchain_views_.size() ? swapchain_views_[index] : VK_NULL_HANDLE;
}

}  // namespace vkpt
