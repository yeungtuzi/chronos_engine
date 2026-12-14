#pragma once

#include <cstdint>
#include <functional>
#include <optional>
#include <string>
#include <vector>

#ifdef VKPT_USE_VOLK
#include <volk.h>
#else
#include <vulkan/vulkan.h>
#endif

namespace vkpt {

class Window;

const char* vk_result_to_string(VkResult result);

struct ContextConfig {
  std::string app_name = "vk_pt_demo";
  bool headless = false;
#ifndef NDEBUG
  bool enable_validation = true;
#else
  bool enable_validation = false;
#endif
  bool force_compute_bvh = false;
  bool allow_no_device_fallback = true;
};

struct QueueFamilyIndices {
  std::optional<uint32_t> graphics;
  std::optional<uint32_t> present;
  std::optional<uint32_t> compute;
  std::optional<uint32_t> transfer;

  bool is_complete(bool require_present) const {
    if (!graphics.has_value() || !compute.has_value()) return false;
    if (require_present && !present.has_value()) return false;
    return true;
  }
};

struct DeviceCapabilities {
  std::string device_name = "Uninitialized";
  uint32_t api_version = 0;
  uint32_t driver_version = 0;
  uint32_t vendor_id = 0;
  uint32_t device_id = 0;
  VkPhysicalDeviceType device_type = VK_PHYSICAL_DEVICE_TYPE_OTHER;

  bool validation_enabled = false;
  bool has_debug_utils = false;
  bool has_ray_query = false;
  bool has_accel_struct = false;
  bool has_hw_rt = false;
  bool use_compute_bvh = true;
  bool is_fallback_null_device = false;

  bool has_buffer_device_address = false;
  bool has_descriptor_indexing = false;
  bool has_scalar_block_layout = false;
  bool has_timeline_semaphore = false;
  bool has_sampler_anisotropy = false;

  // Cross-vendor Vulkan 1.2 / 1.3 advanced features (no vendor-proprietary extensions)
  bool has_vulkan_13 = false;
  bool has_dynamic_rendering = false;
  bool has_synchronization2 = false;
  bool has_maintenance4 = false;
  bool has_subgroup_size_control = false;
  bool has_shader_float16 = false;
  bool has_storage_16bit = false;
  bool has_shader_int8 = false;
  bool has_host_query_reset = false;
  bool has_dedicated_compute_queue = false;
  bool has_swapchain_colorspace = false;
  bool has_hdr_metadata = false;
  uint32_t subgroup_size = 0;
  uint32_t subgroup_supported_stages = 0;
  uint32_t subgroup_supported_ops = 0;

  float max_sampler_anisotropy = 1.0f;
  float timestamp_period_ns = 0.0f;
  uint32_t timestamp_valid_bits = 0;

  VkPhysicalDeviceAccelerationStructurePropertiesKHR as_props{};
};

class Context {
 public:
  Context() = default;
  ~Context();

  Context(const Context&) = delete;
  Context& operator=(const Context&) = delete;

  bool init(const ContextConfig& cfg, Window* window);
  void destroy();
  void wait_idle() const;

  VkInstance instance() const { return instance_; }
  VkPhysicalDevice physical_device() const { return physical_device_; }
  VkDevice device() const { return device_; }
  VkSurfaceKHR surface() const { return surface_; }

  VkQueue graphics_queue() const { return graphics_queue_; }
  VkQueue present_queue() const { return present_queue_; }
  VkQueue compute_queue() const { return compute_queue_; }
  VkQueue transfer_queue() const { return transfer_queue_; }

  const QueueFamilyIndices& queue_families() const { return queue_families_; }
  const DeviceCapabilities& caps() const { return caps_; }
  const VkPhysicalDeviceProperties& device_props() const { return device_props_; }
  const VkPhysicalDeviceMemoryProperties& memory_props() const { return memory_props_; }
  VkCommandPool transient_command_pool() const { return transient_command_pool_; }
  VkPipelineCache pipeline_cache() const { return pipeline_cache_; }

  bool is_valid() const { return device_ != VK_NULL_HANDLE && !caps_.is_fallback_null_device; }
  bool is_fallback() const { return caps_.is_fallback_null_device; }
  bool is_headless() const { return headless_; }

  std::optional<uint32_t> find_memory_type(uint32_t type_filter,
                                           VkMemoryPropertyFlags properties) const;
  bool immediate_submit(const std::function<void(VkCommandBuffer)>& fn) const;

  VkShaderModule create_shader_module(const std::vector<uint32_t>& spirv) const;
  VkShaderModule load_shader_module_file(const std::string& path) const;

 private:
  void cleanup_partial();
  bool enter_fallback_null_device(const char* reason);

  VkInstance instance_ = VK_NULL_HANDLE;
  VkDebugUtilsMessengerEXT debug_messenger_ = VK_NULL_HANDLE;
  VkSurfaceKHR surface_ = VK_NULL_HANDLE;
  VkPhysicalDevice physical_device_ = VK_NULL_HANDLE;
  VkDevice device_ = VK_NULL_HANDLE;

  VkQueue graphics_queue_ = VK_NULL_HANDLE;
  VkQueue present_queue_ = VK_NULL_HANDLE;
  VkQueue compute_queue_ = VK_NULL_HANDLE;
  VkQueue transfer_queue_ = VK_NULL_HANDLE;

  VkCommandPool transient_command_pool_ = VK_NULL_HANDLE;
  VkPipelineCache pipeline_cache_ = VK_NULL_HANDLE;

  QueueFamilyIndices queue_families_{};
  DeviceCapabilities caps_{};
  VkPhysicalDeviceProperties device_props_{};
  VkPhysicalDeviceMemoryProperties memory_props_{};
  bool headless_ = false;
};

}  // namespace vkpt
