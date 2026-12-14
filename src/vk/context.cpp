#include "vk/context.hpp"

#include "platform/window.hpp"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <set>
#include <vector>

#ifdef __APPLE__
#include <cstdlib>
#include <dlfcn.h>
#include <filesystem>
#include <mach-o/dyld.h>
#endif

namespace vkpt {

const char* vk_result_to_string(VkResult result) {
  switch (result) {
    case VK_SUCCESS:
      return "VK_SUCCESS";
    case VK_NOT_READY:
      return "VK_NOT_READY";
    case VK_TIMEOUT:
      return "VK_TIMEOUT";
    case VK_EVENT_SET:
      return "VK_EVENT_SET";
    case VK_EVENT_RESET:
      return "VK_EVENT_RESET";
    case VK_INCOMPLETE:
      return "VK_INCOMPLETE";
    case VK_SUBOPTIMAL_KHR:
      return "VK_SUBOPTIMAL_KHR";
    case VK_ERROR_OUT_OF_HOST_MEMORY:
      return "VK_ERROR_OUT_OF_HOST_MEMORY";
    case VK_ERROR_OUT_OF_DEVICE_MEMORY:
      return "VK_ERROR_OUT_OF_DEVICE_MEMORY";
    case VK_ERROR_INITIALIZATION_FAILED:
      return "VK_ERROR_INITIALIZATION_FAILED";
    case VK_ERROR_DEVICE_LOST:
      return "VK_ERROR_DEVICE_LOST";
    case VK_ERROR_MEMORY_MAP_FAILED:
      return "VK_ERROR_MEMORY_MAP_FAILED";
    case VK_ERROR_LAYER_NOT_PRESENT:
      return "VK_ERROR_LAYER_NOT_PRESENT";
    case VK_ERROR_EXTENSION_NOT_PRESENT:
      return "VK_ERROR_EXTENSION_NOT_PRESENT";
    case VK_ERROR_FEATURE_NOT_PRESENT:
      return "VK_ERROR_FEATURE_NOT_PRESENT";
    case VK_ERROR_INCOMPATIBLE_DRIVER:
      return "VK_ERROR_INCOMPATIBLE_DRIVER";
    case VK_ERROR_TOO_MANY_OBJECTS:
      return "VK_ERROR_TOO_MANY_OBJECTS";
    case VK_ERROR_FORMAT_NOT_SUPPORTED:
      return "VK_ERROR_FORMAT_NOT_SUPPORTED";
    case VK_ERROR_SURFACE_LOST_KHR:
      return "VK_ERROR_SURFACE_LOST_KHR";
    case VK_ERROR_OUT_OF_DATE_KHR:
      return "VK_ERROR_OUT_OF_DATE_KHR";
    default:
      return "VK_RESULT_UNKNOWN";
  }
}

namespace {

constexpr const char* kValidationLayerName = "VK_LAYER_KHRONOS_validation";

VKAPI_ATTR VkBool32 VKAPI_CALL debug_callback(
    VkDebugUtilsMessageSeverityFlagBitsEXT severity,
    VkDebugUtilsMessageTypeFlagsEXT /*type*/,
    const VkDebugUtilsMessengerCallbackDataEXT* callback_data,
    void* /*user_data*/) {
  const char* sev = "INFO";
  if (severity & VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT) {
    sev = "ERROR";
  } else if (severity & VK_DEBUG_UTILS_MESSAGE_SEVERITY_WARNING_BIT_EXT) {
    sev = "WARN";
  }
  std::fprintf(stderr, "[vk-validation][%s] %s\n", sev,
               callback_data && callback_data->pMessage ? callback_data->pMessage : "");
  return VK_FALSE;
}

bool has_extension(const std::vector<VkExtensionProperties>& exts, const char* name) {
  for (const auto& e : exts) {
    if (std::strcmp(e.extensionName, name) == 0) return true;
  }
  return false;
}

bool has_layer(const std::vector<VkLayerProperties>& layers, const char* name) {
  for (const auto& l : layers) {
    if (std::strcmp(l.layerName, name) == 0) return true;
  }
  return false;
}

QueueFamilyIndices find_queue_families(VkPhysicalDevice phys, VkSurfaceKHR surface) {
  QueueFamilyIndices indices{};
  uint32_t count = 0;
  vkGetPhysicalDeviceQueueFamilyProperties(phys, &count, nullptr);
  std::vector<VkQueueFamilyProperties> props(count);
  vkGetPhysicalDeviceQueueFamilyProperties(phys, &count, props.data());

  for (uint32_t i = 0; i < count; ++i) {
    const auto& q = props[i];
    if (q.queueCount == 0) continue;

    if ((q.queueFlags & VK_QUEUE_GRAPHICS_BIT) && (q.queueFlags & VK_QUEUE_COMPUTE_BIT)) {
      if (!indices.graphics.has_value()) indices.graphics = i;
    }

    if ((q.queueFlags & VK_QUEUE_COMPUTE_BIT) && !(q.queueFlags & VK_QUEUE_GRAPHICS_BIT)) {
      if (!indices.compute.has_value()) indices.compute = i;
    }

    if ((q.queueFlags & VK_QUEUE_TRANSFER_BIT) && !(q.queueFlags & VK_QUEUE_GRAPHICS_BIT) &&
        !(q.queueFlags & VK_QUEUE_COMPUTE_BIT)) {
      if (!indices.transfer.has_value()) indices.transfer = i;
    }

    if (surface != VK_NULL_HANDLE) {
      VkBool32 present_support = VK_FALSE;
      vkGetPhysicalDeviceSurfaceSupportKHR(phys, i, surface, &present_support);
      if (present_support == VK_TRUE && !indices.present.has_value()) {
        indices.present = i;
      }
    }
  }

  // Fallback to unified graphics+compute family when dedicated queues are absent.
  if (!indices.graphics.has_value()) {
    for (uint32_t i = 0; i < count; ++i) {
      if (props[i].queueCount > 0 && (props[i].queueFlags & VK_QUEUE_GRAPHICS_BIT)) {
        indices.graphics = i;
        break;
      }
    }
  }
  if (!indices.compute.has_value()) {
    for (uint32_t i = 0; i < count; ++i) {
      if (props[i].queueCount > 0 && (props[i].queueFlags & VK_QUEUE_COMPUTE_BIT)) {
        indices.compute = i;
        break;
      }
    }
  }
  if (!indices.transfer.has_value()) {
    indices.transfer = indices.graphics;
  }
  if (surface != VK_NULL_HANDLE && indices.graphics.has_value()) {
    VkBool32 present_ok = VK_FALSE;
    vkGetPhysicalDeviceSurfaceSupportKHR(phys, *indices.graphics, surface, &present_ok);
    if (present_ok == VK_TRUE) {
      indices.present = indices.graphics;
    }
  }
  return indices;
}

struct CandidateDevice {
  VkPhysicalDevice phys = VK_NULL_HANDLE;
  int score = -1;
  QueueFamilyIndices queues{};
  VkPhysicalDeviceProperties props{};
  VkPhysicalDeviceVulkan11Features vk11_supported{};
  VkPhysicalDeviceVulkan12Features vk12_supported{};
  VkPhysicalDeviceVulkan13Features vk13_supported{};
  VkPhysicalDeviceDynamicRenderingFeaturesKHR dyn_khr_supported{};
  VkPhysicalDeviceSynchronization2FeaturesKHR sync2_khr_supported{};
  VkPhysicalDeviceSubgroupProperties subgroup_props{};
  bool has_vulkan_13 = false;
  bool has_dyn_khr_ext = false;
  bool has_sync2_khr_ext = false;
  bool has_hdr_metadata_ext = false;
  bool has_portability_subset = false;
  bool has_rt_exts = false;
  bool has_rt_features = false;
  bool has_anisotropy = false;
  VkPhysicalDeviceAccelerationStructurePropertiesKHR as_props{};
};

template <typename T>
void append_pnext(VkBaseOutStructure* head, T& ext_struct) {
  ext_struct.pNext = nullptr;
  auto* cur = head;
  while (cur->pNext != nullptr) {
    cur = cur->pNext;
  }
  cur->pNext = reinterpret_cast<VkBaseOutStructure*>(&ext_struct);
}

CandidateDevice evaluate_physical_device(VkPhysicalDevice phys,
                                         VkSurfaceKHR surface,
                                         bool require_present) {
  CandidateDevice out{};
  out.phys = phys;

  vkGetPhysicalDeviceProperties(phys, &out.props);
  if (out.props.apiVersion < VK_API_VERSION_1_2) {
    return out;
  }

  uint32_t ext_count = 0;
  vkEnumerateDeviceExtensionProperties(phys, nullptr, &ext_count, nullptr);
  std::vector<VkExtensionProperties> exts(ext_count);
  vkEnumerateDeviceExtensionProperties(phys, nullptr, &ext_count, exts.data());

  if (require_present && !has_extension(exts, VK_KHR_SWAPCHAIN_EXTENSION_NAME)) {
    return out;
  }

  out.queues = find_queue_families(phys, surface);
  if (!out.queues.is_complete(require_present)) {
    return out;
  }

  if (require_present) {
    uint32_t fmt_count = 0;
    uint32_t pm_count = 0;
    vkGetPhysicalDeviceSurfaceFormatsKHR(phys, surface, &fmt_count, nullptr);
    vkGetPhysicalDeviceSurfacePresentModesKHR(phys, surface, &pm_count, nullptr);
    if (fmt_count == 0 || pm_count == 0) {
      return out;
    }
  }

  out.has_vulkan_13 = (out.props.apiVersion >= VK_API_VERSION_1_3);
  out.has_dyn_khr_ext = has_extension(exts, VK_KHR_DYNAMIC_RENDERING_EXTENSION_NAME);
  out.has_sync2_khr_ext = has_extension(exts, VK_KHR_SYNCHRONIZATION_2_EXTENSION_NAME);
  out.has_hdr_metadata_ext = has_extension(exts, VK_EXT_HDR_METADATA_EXTENSION_NAME);
  out.has_portability_subset = has_extension(exts, "VK_KHR_portability_subset");

  out.has_rt_exts = has_extension(exts, VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME) &&
                    has_extension(exts, VK_KHR_RAY_QUERY_EXTENSION_NAME) &&
                    has_extension(exts, VK_KHR_DEFERRED_HOST_OPERATIONS_EXTENSION_NAME);

  VkPhysicalDeviceRayQueryFeaturesKHR rq_feat{};
  rq_feat.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_QUERY_FEATURES_KHR;

  VkPhysicalDeviceAccelerationStructureFeaturesKHR as_feat{};
  as_feat.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_FEATURES_KHR;

  out.vk11_supported.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES;
  out.vk12_supported.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES;
  out.vk13_supported.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES;
  out.dyn_khr_supported.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DYNAMIC_RENDERING_FEATURES_KHR;
  out.sync2_khr_supported.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SYNCHRONIZATION_2_FEATURES_KHR;

  VkPhysicalDeviceFeatures2 feat2{};
  feat2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
  auto* feat_head = reinterpret_cast<VkBaseOutStructure*>(&feat2);
  append_pnext(feat_head, out.vk11_supported);
  append_pnext(feat_head, out.vk12_supported);
  if (out.has_vulkan_13) {
    append_pnext(feat_head, out.vk13_supported);
  } else {
    if (out.has_dyn_khr_ext) append_pnext(feat_head, out.dyn_khr_supported);
    if (out.has_sync2_khr_ext) append_pnext(feat_head, out.sync2_khr_supported);
  }
  if (out.has_rt_exts) {
    append_pnext(feat_head, as_feat);
    append_pnext(feat_head, rq_feat);
  }
  vkGetPhysicalDeviceFeatures2(phys, &feat2);

  if (!out.vk12_supported.bufferDeviceAddress || !out.vk12_supported.descriptorIndexing ||
      !out.vk12_supported.scalarBlockLayout || !out.vk12_supported.timelineSemaphore) {
    return out;
  }

  out.has_anisotropy = (feat2.features.samplerAnisotropy == VK_TRUE);
  out.has_rt_features = out.has_rt_exts && (as_feat.accelerationStructure == VK_TRUE) &&
                        (rq_feat.rayQuery == VK_TRUE);

  out.subgroup_props.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES;
  VkPhysicalDeviceProperties2 props2{};
  props2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
  auto* props_head = reinterpret_cast<VkBaseOutStructure*>(&props2);
  append_pnext(props_head, out.subgroup_props);
  if (out.has_rt_features) {
    out.as_props.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_PROPERTIES_KHR;
    append_pnext(props_head, out.as_props);
  }
  vkGetPhysicalDeviceProperties2(phys, &props2);

  int score = 0;
  if (out.props.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU) {
    score += 10000;
  } else if (out.props.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU) {
    score += 2000;
  } else if (out.props.deviceType == VK_PHYSICAL_DEVICE_TYPE_VIRTUAL_GPU) {
    score += 500;
  } else {
    score += 100;
  }
  if (out.has_rt_features) score += 1000;
  if (out.has_vulkan_13) score += 100;
  out.score = score;
  return out;
}

}  // namespace

Context::~Context() { destroy(); }

void Context::cleanup_partial() {
  if (device_ != VK_NULL_HANDLE) {
    vkDeviceWaitIdle(device_);
    if (pipeline_cache_ != VK_NULL_HANDLE) {
      vkDestroyPipelineCache(device_, pipeline_cache_, nullptr);
      pipeline_cache_ = VK_NULL_HANDLE;
    }
    if (transient_command_pool_ != VK_NULL_HANDLE) {
      vkDestroyCommandPool(device_, transient_command_pool_, nullptr);
      transient_command_pool_ = VK_NULL_HANDLE;
    }
    vkDestroyDevice(device_, nullptr);
    device_ = VK_NULL_HANDLE;
  }
  if (surface_ != VK_NULL_HANDLE && instance_ != VK_NULL_HANDLE) {
    vkDestroySurfaceKHR(instance_, surface_, nullptr);
    surface_ = VK_NULL_HANDLE;
  }
  if (debug_messenger_ != VK_NULL_HANDLE && instance_ != VK_NULL_HANDLE &&
      vkDestroyDebugUtilsMessengerEXT) {
    vkDestroyDebugUtilsMessengerEXT(instance_, debug_messenger_, nullptr);
    debug_messenger_ = VK_NULL_HANDLE;
  }
  if (instance_ != VK_NULL_HANDLE) {
    vkDestroyInstance(instance_, nullptr);
    instance_ = VK_NULL_HANDLE;
  }
  physical_device_ = VK_NULL_HANDLE;
  graphics_queue_ = VK_NULL_HANDLE;
  present_queue_ = VK_NULL_HANDLE;
  compute_queue_ = VK_NULL_HANDLE;
  transfer_queue_ = VK_NULL_HANDLE;
}

bool Context::enter_fallback_null_device(const char* reason) {
  cleanup_partial();
  caps_ = DeviceCapabilities{};
  caps_.is_fallback_null_device = true;
  caps_.device_name = "Fallback-Null-Device (no Vulkan ICD)";
  caps_.use_compute_bvh = true;
  caps_.timestamp_period_ns = 1.0f;
  std::printf("[vk] WARNING: %s -> entering headless null-device fallback (%s)\n",
              reason, caps_.device_name.c_str());
  return true;
}

bool Context::init(const ContextConfig& cfg, Window* window) {
  destroy();
  caps_ = DeviceCapabilities{};
  queue_families_ = QueueFamilyIndices{};
  headless_ = cfg.headless || (window && window->is_headless()) || !window;

#ifdef __APPLE__
  // Ensure Vulkan loader / MoltenVK ICD discovery works both in self-contained ~/pipedream-vk
  // bundles and standard Homebrew / LunarG installs.
  {
    namespace fs = std::filesystem;
    std::error_code ec;
    fs::path exe_dir;
    uint32_t path_sz = 0;
    _NSGetExecutablePath(nullptr, &path_sz);
    if (path_sz > 0) {
      std::string raw(path_sz, '\0');
      if (_NSGetExecutablePath(raw.data(), &path_sz) == 0) {
        exe_dir = fs::weakly_canonical(fs::path(raw.c_str()), ec).parent_path();
      }
    }
    const char* env_drv = std::getenv("VK_DRIVER_FILES");
    const char* env_icd = std::getenv("VK_ICD_FILENAMES");
    if ((!env_drv || !*env_drv) && (!env_icd || !*env_icd)) {
      const fs::path icd_candidates[] = {
          exe_dir / "icd" / "MoltenVK_icd.json",
          exe_dir / "MoltenVK_icd.json",
          fs::path("icd") / "MoltenVK_icd.json",
          fs::path("/opt/homebrew/etc/vulkan/icd.d/MoltenVK_icd.json"),
          fs::path("/opt/homebrew/share/vulkan/icd.d/MoltenVK_icd.json"),
          fs::path("/usr/local/etc/vulkan/icd.d/MoltenVK_icd.json"),
          fs::path("/usr/local/share/vulkan/icd.d/MoltenVK_icd.json"),
      };
      for (const auto& c : icd_candidates) {
        if (!c.empty() && fs::exists(c, ec)) {
          setenv("VK_DRIVER_FILES", c.c_str(), 0);
          setenv("VK_ICD_FILENAMES", c.c_str(), 0);
          break;
        }
      }
    }
  }
#endif

#ifdef VKPT_USE_VOLK
  VkResult volk_res = volkInitialize();
#ifdef __APPLE__
  if (volk_res != VK_SUCCESS) {
    namespace fs = std::filesystem;
    std::error_code ec;
    fs::path exe_dir;
    uint32_t path_sz = 0;
    _NSGetExecutablePath(nullptr, &path_sz);
    if (path_sz > 0) {
      std::string raw(path_sz, '\0');
      if (_NSGetExecutablePath(raw.data(), &path_sz) == 0) {
        exe_dir = fs::weakly_canonical(fs::path(raw.c_str()), ec).parent_path();
      }
    }
    const std::string lib_candidates[] = {
        exe_dir.empty() ? std::string() : (exe_dir / "lib" / "libvulkan.1.dylib").string(),
        exe_dir.empty() ? std::string() : (exe_dir / "lib" / "libMoltenVK.dylib").string(),
        std::string("/opt/homebrew/lib/libvulkan.1.dylib"),
        std::string("/opt/homebrew/lib/libMoltenVK.dylib"),
        std::string("/usr/local/lib/libvulkan.1.dylib"),
        std::string("/usr/local/lib/libMoltenVK.dylib"),
    };
    for (const auto& lp : lib_candidates) {
      if (lp.empty()) continue;
      if (void* mod = dlopen(lp.c_str(), RTLD_NOW | RTLD_LOCAL)) {
        if (auto pfn = reinterpret_cast<PFN_vkGetInstanceProcAddr>(
                dlsym(mod, "vkGetInstanceProcAddr"))) {
          volkInitializeCustom(pfn);
          volk_res = VK_SUCCESS;
          break;
        }
      }
    }
  }
#endif
  if (volk_res != VK_SUCCESS) {
    if (headless_ && cfg.allow_no_device_fallback) {
      return enter_fallback_null_device("volkInitialize failed (loader missing)");
    }
    std::fprintf(stderr, "[vk] volkInitialize failed: %s\n", vk_result_to_string(volk_res));
    return false;
  }
#endif

  uint32_t loader_api_version = VK_API_VERSION_1_2;
  if (vkEnumerateInstanceVersion) {
    uint32_t v = 0;
    if (vkEnumerateInstanceVersion(&v) == VK_SUCCESS && v >= VK_API_VERSION_1_3) {
      loader_api_version = VK_API_VERSION_1_3;
    }
  }

  uint32_t layer_count = 0;
  vkEnumerateInstanceLayerProperties(&layer_count, nullptr);
  std::vector<VkLayerProperties> avail_layers(layer_count);
  vkEnumerateInstanceLayerProperties(&layer_count, avail_layers.data());

  uint32_t ext_count = 0;
  vkEnumerateInstanceExtensionProperties(nullptr, &ext_count, nullptr);
  std::vector<VkExtensionProperties> avail_exts(ext_count);
  vkEnumerateInstanceExtensionProperties(nullptr, &ext_count, avail_exts.data());

  std::vector<const char*> enabled_layers;
  if (cfg.enable_validation) {
    if (has_layer(avail_layers, kValidationLayerName)) {
      enabled_layers.push_back(kValidationLayerName);
      caps_.validation_enabled = true;
    } else {
      std::printf("[vk] %s not installed -> validation disabled gracefully\n",
                  kValidationLayerName);
    }
  }

  std::vector<const char*> enabled_exts;
  if (!headless_) {
    for (const char* ext : Window::required_vulkan_extensions(false)) {
      if (!has_extension(avail_exts, ext)) {
        std::fprintf(stderr, "[vk] missing required surface extension: %s\n", ext);
        return false;
      }
      enabled_exts.push_back(ext);
    }
  }

  const bool swapchain_cs_avail =
      !headless_ && has_extension(avail_exts, VK_EXT_SWAPCHAIN_COLOR_SPACE_EXTENSION_NAME);
  if (swapchain_cs_avail) {
    enabled_exts.push_back(VK_EXT_SWAPCHAIN_COLOR_SPACE_EXTENSION_NAME);
    caps_.has_swapchain_colorspace = true;
  }

  const bool debug_utils_avail = has_extension(avail_exts, VK_EXT_DEBUG_UTILS_EXTENSION_NAME);
  if (caps_.validation_enabled && debug_utils_avail) {
    enabled_exts.push_back(VK_EXT_DEBUG_UTILS_EXTENSION_NAME);
    caps_.has_debug_utils = true;
  }

  VkApplicationInfo app_info{};
  app_info.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
  app_info.pApplicationName = cfg.app_name.c_str();
  app_info.applicationVersion = VK_MAKE_VERSION(0, 2, 0);
  app_info.pEngineName = "vkpt";
  app_info.engineVersion = VK_MAKE_VERSION(0, 2, 0);
  app_info.apiVersion = loader_api_version;

  VkDebugUtilsMessengerCreateInfoEXT debug_ci{};
  debug_ci.sType = VK_STRUCTURE_TYPE_DEBUG_UTILS_MESSENGER_CREATE_INFO_EXT;
  debug_ci.messageSeverity = VK_DEBUG_UTILS_MESSAGE_SEVERITY_WARNING_BIT_EXT |
                             VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT;
  debug_ci.messageType = VK_DEBUG_UTILS_MESSAGE_TYPE_GENERAL_BIT_EXT |
                         VK_DEBUG_UTILS_MESSAGE_TYPE_VALIDATION_BIT_EXT |
                         VK_DEBUG_UTILS_MESSAGE_TYPE_PERFORMANCE_BIT_EXT;
  debug_ci.pfnUserCallback = debug_callback;

  VkInstanceCreateInfo inst_ci{};
  inst_ci.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
#ifdef VK_KHR_PORTABILITY_ENUMERATION_EXTENSION_NAME
  if (has_extension(avail_exts, VK_KHR_PORTABILITY_ENUMERATION_EXTENSION_NAME)) {
    enabled_exts.push_back(VK_KHR_PORTABILITY_ENUMERATION_EXTENSION_NAME);
    inst_ci.flags |= VK_INSTANCE_CREATE_ENUMERATE_PORTABILITY_BIT_KHR;
  }
#endif
  inst_ci.pApplicationInfo = &app_info;
  inst_ci.enabledLayerCount = static_cast<uint32_t>(enabled_layers.size());
  inst_ci.ppEnabledLayerNames = enabled_layers.empty() ? nullptr : enabled_layers.data();
  inst_ci.enabledExtensionCount = static_cast<uint32_t>(enabled_exts.size());
  inst_ci.ppEnabledExtensionNames = enabled_exts.empty() ? nullptr : enabled_exts.data();
  if (caps_.has_debug_utils) {
    inst_ci.pNext = &debug_ci;
  }

  const VkResult inst_res = vkCreateInstance(&inst_ci, nullptr, &instance_);
  if (inst_res != VK_SUCCESS) {
    if (headless_ && cfg.allow_no_device_fallback) {
      return enter_fallback_null_device("vkCreateInstance failed (likely no Vulkan ICD)");
    }
    std::fprintf(stderr, "[vk] vkCreateInstance failed: %s\n", vk_result_to_string(inst_res));
    return false;
  }

#ifdef VKPT_USE_VOLK
  volkLoadInstance(instance_);
#endif

  if (caps_.has_debug_utils && vkCreateDebugUtilsMessengerEXT) {
    if (vkCreateDebugUtilsMessengerEXT(instance_, &debug_ci, nullptr, &debug_messenger_) !=
        VK_SUCCESS) {
      debug_messenger_ = VK_NULL_HANDLE;
      caps_.has_debug_utils = false;
    }
  }

  if (!headless_ && window) {
    const VkResult surf_res = window->create_vulkan_surface(instance_, &surface_);
    if (surf_res != VK_SUCCESS) {
      std::fprintf(stderr, "[vk] create_vulkan_surface failed: %s\n", vk_result_to_string(surf_res));
      cleanup_partial();
      return false;
    }
  }

  uint32_t gpu_count = 0;
  const VkResult enum_res = vkEnumeratePhysicalDevices(instance_, &gpu_count, nullptr);
  if ((enum_res != VK_SUCCESS && enum_res != VK_INCOMPLETE) || gpu_count == 0) {
    if (headless_ && cfg.allow_no_device_fallback) {
      return enter_fallback_null_device("vkEnumeratePhysicalDevices returned 0 devices");
    }
    std::fprintf(stderr, "[vk] no Vulkan physical devices found (%s)\n",
                 vk_result_to_string(enum_res));
    cleanup_partial();
    return false;
  }

  std::vector<VkPhysicalDevice> gpus(gpu_count);
  vkEnumeratePhysicalDevices(instance_, &gpu_count, gpus.data());

  CandidateDevice best{};
  for (VkPhysicalDevice gpu : gpus) {
    CandidateDevice cand = evaluate_physical_device(gpu, surface_, !headless_);
    if (cand.score > best.score) {
      best = cand;
    }
  }

  if (best.score < 0 || best.phys == VK_NULL_HANDLE) {
    if (headless_ && cfg.allow_no_device_fallback) {
      return enter_fallback_null_device("no physical device satisfies Vulkan 1.2 core features");
    }
    std::fprintf(stderr, "[vk] no suitable Vulkan 1.2 physical device found\n");
    cleanup_partial();
    return false;
  }

  physical_device_ = best.phys;
  queue_families_ = best.queues;
  device_props_ = best.props;
  vkGetPhysicalDeviceMemoryProperties(physical_device_, &memory_props_);

  std::set<uint32_t> unique_families;
  unique_families.insert(*queue_families_.graphics);
  if (queue_families_.present.has_value()) unique_families.insert(*queue_families_.present);
  if (queue_families_.compute.has_value()) unique_families.insert(*queue_families_.compute);
  if (queue_families_.transfer.has_value()) unique_families.insert(*queue_families_.transfer);

  const float queue_priority = 1.0f;
  std::vector<VkDeviceQueueCreateInfo> queue_cis;
  queue_cis.reserve(unique_families.size());
  for (uint32_t fam : unique_families) {
    VkDeviceQueueCreateInfo qci{};
    qci.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
    qci.queueFamilyIndex = fam;
    qci.queueCount = 1;
    qci.pQueuePriorities = &queue_priority;
    queue_cis.push_back(qci);
  }

  std::vector<const char*> device_exts;
  if (best.has_portability_subset) {
    device_exts.push_back("VK_KHR_portability_subset");
  }
  if (!headless_) {
    device_exts.push_back(VK_KHR_SWAPCHAIN_EXTENSION_NAME);
    if (best.has_hdr_metadata_ext) {
      device_exts.push_back(VK_EXT_HDR_METADATA_EXTENSION_NAME);
    }
  }

  const bool enable_hw_rt = best.has_rt_features && !cfg.force_compute_bvh;
  if (enable_hw_rt) {
    device_exts.push_back(VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME);
    device_exts.push_back(VK_KHR_RAY_QUERY_EXTENSION_NAME);
    device_exts.push_back(VK_KHR_DEFERRED_HOST_OPERATIONS_EXTENSION_NAME);
  }

  const bool enable_dyn_khr = !best.has_vulkan_13 && best.has_dyn_khr_ext &&
                              (best.dyn_khr_supported.dynamicRendering == VK_TRUE);
  const bool enable_sync2_khr = !best.has_vulkan_13 && best.has_sync2_khr_ext &&
                                (best.sync2_khr_supported.synchronization2 == VK_TRUE);
  if (enable_dyn_khr) {
    device_exts.push_back(VK_KHR_DYNAMIC_RENDERING_EXTENSION_NAME);
  }
  if (enable_sync2_khr) {
    device_exts.push_back(VK_KHR_SYNCHRONIZATION_2_EXTENSION_NAME);
  }

  VkPhysicalDeviceRayQueryFeaturesKHR rq_enable{};
  rq_enable.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_QUERY_FEATURES_KHR;
  rq_enable.rayQuery = VK_TRUE;

  VkPhysicalDeviceAccelerationStructureFeaturesKHR as_enable{};
  as_enable.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_FEATURES_KHR;
  as_enable.accelerationStructure = VK_TRUE;

  VkPhysicalDeviceVulkan11Features vk11_enable{};
  vk11_enable.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES;
  vk11_enable.storageBuffer16BitAccess = best.vk11_supported.storageBuffer16BitAccess;

  VkPhysicalDeviceVulkan12Features vk12_enable{};
  vk12_enable.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES;
  vk12_enable.bufferDeviceAddress = VK_TRUE;
  vk12_enable.descriptorIndexing = VK_TRUE;
  vk12_enable.scalarBlockLayout = VK_TRUE;
  vk12_enable.timelineSemaphore = VK_TRUE;
  vk12_enable.shaderFloat16 = best.vk12_supported.shaderFloat16;
  vk12_enable.shaderInt8 = best.vk12_supported.shaderInt8;
  vk12_enable.hostQueryReset = best.vk12_supported.hostQueryReset;
  // Enable bindless descriptor indexing sub-features when supported for T4-T8.
  vk12_enable.shaderSampledImageArrayNonUniformIndexing =
      best.vk12_supported.shaderSampledImageArrayNonUniformIndexing;
  vk12_enable.shaderStorageBufferArrayNonUniformIndexing =
      best.vk12_supported.shaderStorageBufferArrayNonUniformIndexing;
  vk12_enable.runtimeDescriptorArray = best.vk12_supported.runtimeDescriptorArray;
  vk12_enable.descriptorBindingPartiallyBound = best.vk12_supported.descriptorBindingPartiallyBound;
  vk12_enable.descriptorBindingVariableDescriptorCount =
      best.vk12_supported.descriptorBindingVariableDescriptorCount;

  VkPhysicalDeviceVulkan13Features vk13_enable{};
  vk13_enable.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES;
  vk13_enable.dynamicRendering = best.vk13_supported.dynamicRendering;
  vk13_enable.synchronization2 = best.vk13_supported.synchronization2;
  vk13_enable.maintenance4 = best.vk13_supported.maintenance4;
  vk13_enable.subgroupSizeControl = best.vk13_supported.subgroupSizeControl;

  VkPhysicalDeviceDynamicRenderingFeaturesKHR dyn_khr_enable{};
  dyn_khr_enable.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DYNAMIC_RENDERING_FEATURES_KHR;
  dyn_khr_enable.dynamicRendering = VK_TRUE;

  VkPhysicalDeviceSynchronization2FeaturesKHR sync2_khr_enable{};
  sync2_khr_enable.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SYNCHRONIZATION_2_FEATURES_KHR;
  sync2_khr_enable.synchronization2 = VK_TRUE;

  VkPhysicalDeviceFeatures2 feat2_enable{};
  feat2_enable.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
  feat2_enable.features.samplerAnisotropy = best.has_anisotropy ? VK_TRUE : VK_FALSE;
  auto* enable_head = reinterpret_cast<VkBaseOutStructure*>(&feat2_enable);
  append_pnext(enable_head, vk11_enable);
  append_pnext(enable_head, vk12_enable);
  if (best.has_vulkan_13) {
    append_pnext(enable_head, vk13_enable);
  } else {
    if (enable_dyn_khr) append_pnext(enable_head, dyn_khr_enable);
    if (enable_sync2_khr) append_pnext(enable_head, sync2_khr_enable);
  }
  if (enable_hw_rt) {
    append_pnext(enable_head, as_enable);
    append_pnext(enable_head, rq_enable);
  }

  VkDeviceCreateInfo dev_ci{};
  dev_ci.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
  dev_ci.pNext = &feat2_enable;
  dev_ci.queueCreateInfoCount = static_cast<uint32_t>(queue_cis.size());
  dev_ci.pQueueCreateInfos = queue_cis.data();
  dev_ci.enabledExtensionCount = static_cast<uint32_t>(device_exts.size());
  dev_ci.ppEnabledExtensionNames = device_exts.empty() ? nullptr : device_exts.data();

  const VkResult dev_res = vkCreateDevice(physical_device_, &dev_ci, nullptr, &device_);
  if (dev_res != VK_SUCCESS) {
    std::fprintf(stderr, "[vk] vkCreateDevice failed: %s\n", vk_result_to_string(dev_res));
    cleanup_partial();
    return false;
  }

#ifdef VKPT_USE_VOLK
  volkLoadDevice(device_);
  if (!vkCmdBeginRendering && vkCmdBeginRenderingKHR) vkCmdBeginRendering = vkCmdBeginRenderingKHR;
  if (!vkCmdEndRendering && vkCmdEndRenderingKHR) vkCmdEndRendering = vkCmdEndRenderingKHR;
#endif

  vkGetDeviceQueue(device_, *queue_families_.graphics, 0, &graphics_queue_);
  compute_queue_ = graphics_queue_;
  transfer_queue_ = graphics_queue_;
  if (queue_families_.compute.has_value()) {
    vkGetDeviceQueue(device_, *queue_families_.compute, 0, &compute_queue_);
  }
  if (queue_families_.transfer.has_value()) {
    vkGetDeviceQueue(device_, *queue_families_.transfer, 0, &transfer_queue_);
  }
  if (queue_families_.present.has_value()) {
    vkGetDeviceQueue(device_, *queue_families_.present, 0, &present_queue_);
  }

  VkCommandPoolCreateInfo pool_ci{};
  pool_ci.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
  pool_ci.flags = VK_COMMAND_POOL_CREATE_TRANSIENT_BIT |
                  VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
  pool_ci.queueFamilyIndex = *queue_families_.graphics;
  if (vkCreateCommandPool(device_, &pool_ci, nullptr, &transient_command_pool_) != VK_SUCCESS) {
    std::fprintf(stderr, "[vk] failed to create transient command pool\n");
    cleanup_partial();
    return false;
  }

  {
    VkPipelineCacheCreateInfo pc_ci{};
    pc_ci.sType = VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO;
    if (vkCreatePipelineCache(device_, &pc_ci, nullptr, &pipeline_cache_) != VK_SUCCESS) {
      pipeline_cache_ = VK_NULL_HANDLE;
    }
  }

  uint32_t qf_count = 0;
  vkGetPhysicalDeviceQueueFamilyProperties(physical_device_, &qf_count, nullptr);
  std::vector<VkQueueFamilyProperties> qf_props(qf_count);
  vkGetPhysicalDeviceQueueFamilyProperties(physical_device_, &qf_count, qf_props.data());

  caps_.device_name = device_props_.deviceName;
  caps_.api_version = device_props_.apiVersion;
  caps_.driver_version = device_props_.driverVersion;
  caps_.vendor_id = device_props_.vendorID;
  caps_.device_id = device_props_.deviceID;
  caps_.device_type = device_props_.deviceType;
  caps_.has_accel_struct = best.has_rt_features;
  caps_.has_ray_query = best.has_rt_features;
  caps_.has_hw_rt = enable_hw_rt;
  caps_.use_compute_bvh = !enable_hw_rt;
  caps_.is_fallback_null_device = false;
  caps_.has_buffer_device_address = true;
  caps_.has_descriptor_indexing = true;
  caps_.has_scalar_block_layout = true;
  caps_.has_timeline_semaphore = true;
  caps_.has_sampler_anisotropy = best.has_anisotropy;
  caps_.has_vulkan_13 = best.has_vulkan_13;
  caps_.has_dynamic_rendering =
      (best.has_vulkan_13 && vk13_enable.dynamicRendering == VK_TRUE) || enable_dyn_khr;
  caps_.has_synchronization2 =
      (best.has_vulkan_13 && vk13_enable.synchronization2 == VK_TRUE) || enable_sync2_khr;
  caps_.has_maintenance4 = best.has_vulkan_13 && (vk13_enable.maintenance4 == VK_TRUE);
  caps_.has_subgroup_size_control =
      best.has_vulkan_13 && (vk13_enable.subgroupSizeControl == VK_TRUE);
  caps_.has_shader_float16 = (vk12_enable.shaderFloat16 == VK_TRUE);
  caps_.has_storage_16bit = (vk11_enable.storageBuffer16BitAccess == VK_TRUE);
  caps_.has_shader_int8 = (vk12_enable.shaderInt8 == VK_TRUE);
  caps_.has_host_query_reset = (vk12_enable.hostQueryReset == VK_TRUE);
  caps_.has_dedicated_compute_queue =
      queue_families_.compute.has_value() && (*queue_families_.compute != *queue_families_.graphics);
  caps_.has_hdr_metadata = !headless_ && best.has_hdr_metadata_ext;
  caps_.subgroup_size = best.subgroup_props.subgroupSize;
  caps_.subgroup_supported_stages = best.subgroup_props.supportedStages;
  caps_.subgroup_supported_ops = best.subgroup_props.supportedOperations;
  caps_.max_sampler_anisotropy =
      best.has_anisotropy ? device_props_.limits.maxSamplerAnisotropy : 1.0f;
  caps_.timestamp_period_ns = device_props_.limits.timestampPeriod;
  caps_.timestamp_valid_bits = qf_props[*queue_families_.graphics].timestampValidBits;
  caps_.as_props = best.as_props;

  std::printf("[vk] GPU: %s (Vulkan %u.%u.%u, RT=%s, Validation=%s)\n",
              caps_.device_name.c_str(),
              VK_VERSION_MAJOR(caps_.api_version),
              VK_VERSION_MINOR(caps_.api_version),
              VK_VERSION_PATCH(caps_.api_version),
              caps_.has_hw_rt ? "HW RayQuery" : "Compute BVH Fallback",
              caps_.validation_enabled ? "ON" : "OFF");
  std::printf(
      "[vk] features: dyn_render=%s sync2=%s maint4=%s fp16=%s 16bit_ssbo=%s subgroup=%u "
      "ded_compute=%s aniso=%.0fx pipeline_cache=%s (vendor-neutral, zero NV ext)\n",
      caps_.has_dynamic_rendering ? "on" : "off",
      caps_.has_synchronization2 ? "on" : "off",
      caps_.has_maintenance4 ? "on" : "off",
      caps_.has_shader_float16 ? "on" : "off",
      caps_.has_storage_16bit ? "on" : "off",
      caps_.subgroup_size,
      caps_.has_dedicated_compute_queue ? "yes" : "no",
      static_cast<double>(caps_.max_sampler_anisotropy),
      pipeline_cache_ != VK_NULL_HANDLE ? "on" : "off");
  return true;
}

void Context::destroy() {
  cleanup_partial();
  caps_ = DeviceCapabilities{};
  queue_families_ = QueueFamilyIndices{};
  headless_ = false;
}

void Context::wait_idle() const {
  if (device_ != VK_NULL_HANDLE) {
    vkDeviceWaitIdle(device_);
  }
}

std::optional<uint32_t> Context::find_memory_type(uint32_t type_filter,
                                                  VkMemoryPropertyFlags properties) const {
  for (uint32_t i = 0; i < memory_props_.memoryTypeCount; ++i) {
    if ((type_filter & (1u << i)) &&
        (memory_props_.memoryTypes[i].propertyFlags & properties) == properties) {
      return i;
    }
  }
  return std::nullopt;
}

bool Context::immediate_submit(const std::function<void(VkCommandBuffer)>& fn) const {
  if (!is_valid() || transient_command_pool_ == VK_NULL_HANDLE || !fn) return false;

  VkCommandBufferAllocateInfo alloc_info{};
  alloc_info.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
  alloc_info.commandPool = transient_command_pool_;
  alloc_info.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
  alloc_info.commandBufferCount = 1;

  VkCommandBuffer cmd = VK_NULL_HANDLE;
  if (vkAllocateCommandBuffers(device_, &alloc_info, &cmd) != VK_SUCCESS) {
    return false;
  }

  VkCommandBufferBeginInfo begin_info{};
  begin_info.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
  begin_info.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
  if (vkBeginCommandBuffer(cmd, &begin_info) != VK_SUCCESS) {
    vkFreeCommandBuffers(device_, transient_command_pool_, 1, &cmd);
    return false;
  }

  fn(cmd);

  if (vkEndCommandBuffer(cmd) != VK_SUCCESS) {
    vkFreeCommandBuffers(device_, transient_command_pool_, 1, &cmd);
    return false;
  }

  VkFenceCreateInfo fence_ci{};
  fence_ci.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
  VkFence fence = VK_NULL_HANDLE;
  if (vkCreateFence(device_, &fence_ci, nullptr, &fence) != VK_SUCCESS) {
    vkFreeCommandBuffers(device_, transient_command_pool_, 1, &cmd);
    return false;
  }

  VkSubmitInfo submit{};
  submit.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
  submit.commandBufferCount = 1;
  submit.pCommandBuffers = &cmd;

  const VkResult sub_res = vkQueueSubmit(graphics_queue_, 1, &submit, fence);
  if (sub_res == VK_SUCCESS) {
    vkWaitForFences(device_, 1, &fence, VK_TRUE, UINT64_MAX);
  }
  vkDestroyFence(device_, fence, nullptr);
  vkFreeCommandBuffers(device_, transient_command_pool_, 1, &cmd);
  return sub_res == VK_SUCCESS;
}

VkShaderModule Context::create_shader_module(const std::vector<uint32_t>& spirv) const {
  if (!is_valid() || spirv.empty()) return VK_NULL_HANDLE;
  VkShaderModuleCreateInfo ci{};
  ci.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
  ci.codeSize = spirv.size() * sizeof(uint32_t);
  ci.pCode = spirv.data();
  VkShaderModule mod = VK_NULL_HANDLE;
  if (vkCreateShaderModule(device_, &ci, nullptr, &mod) != VK_SUCCESS) {
    return VK_NULL_HANDLE;
  }
  return mod;
}

VkShaderModule Context::load_shader_module_file(const std::string& path) const {
  if (!is_valid()) return VK_NULL_HANDLE;
  std::ifstream ifs(path, std::ios::binary | std::ios::ate);
  if (!ifs.is_open()) return VK_NULL_HANDLE;
  const std::streamsize bytes = ifs.tellg();
  if (bytes <= 0 || (bytes % 4) != 0) return VK_NULL_HANDLE;
  ifs.seekg(0, std::ios::beg);
  std::vector<uint32_t> code(static_cast<size_t>(bytes / 4));
  if (!ifs.read(reinterpret_cast<char*>(code.data()), bytes)) {
    return VK_NULL_HANDLE;
  }
  return create_shader_module(code);
}

}  // namespace vkpt
