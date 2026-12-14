#pragma once

#include <array>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#ifdef VKPT_USE_VOLK
#include <volk.h>
#else
#include <vulkan/vulkan.h>
#endif

namespace vkpt {

enum class Key : uint8_t {
  W = 0,
  A,
  S,
  D,
  Q,
  E,
  Shift,
  Space,
  Escape,
  Key1,
  Key2,
  Key3,
  F1,
  F2,
  G,
  N,
  C,
  H,
  O,
  L,      // T9：循环播放开关
  R,      // T9：回到 cinematic 机位
  I,      // Vulkan compute frame generation (2x)
  Count
};

struct InputState {
  static constexpr size_t kKeyCount = static_cast<size_t>(Key::Count);
  std::array<bool, kKeyCount> keys_down{};
  std::array<bool, kKeyCount> keys_pressed{};

  bool mouse_left_down = false;
  bool mouse_right_down = false;
  // T9：左键拖拽 = orbit（left_drag_dx/dy 只在左键按下期间累计）；
  // mouse_dx/dy 为任意按键下的位移（保留给 T4 相机旧路径）。
  double mouse_x = 0.0;
  double mouse_y = 0.0;
  double mouse_dx = 0.0;
  double mouse_dy = 0.0;
  double left_drag_dx = 0.0;
  double left_drag_dy = 0.0;
  // 滚轮累计格数（正 = 向前滚 / 放大）。
  double scroll_delta = 0.0;
  // 最近一次窗口像素尺寸（HUD 布局用；headless 下 = 配置尺寸）。
  uint32_t viewport_w = 0;
  uint32_t viewport_h = 0;

  bool is_down(Key k) const {
    const auto idx = static_cast<size_t>(k);
    return idx < kKeyCount ? keys_down[idx] : false;
  }

  bool was_pressed(Key k) const {
    const auto idx = static_cast<size_t>(k);
    return idx < kKeyCount ? keys_pressed[idx] : false;
  }

  void clear_transient() {
    keys_pressed.fill(false);
    mouse_dx = 0.0;
    mouse_dy = 0.0;
    left_drag_dx = 0.0;
    left_drag_dy = 0.0;
    scroll_delta = 0.0;
  }
};

struct WindowConfig {
  uint32_t width = 1280;
  uint32_t height = 720;
  std::string title = "vk_pt_demo";
  bool headless = false;
  bool resizable = true;
};

class Window {
 public:
  Window();
  ~Window();

  Window(const Window&) = delete;
  Window& operator=(const Window&) = delete;
  Window(Window&&) noexcept;
  Window& operator=(Window&&) noexcept;

  bool init(const WindowConfig& cfg);
  void destroy();
  void poll_events();

  VkResult create_vulkan_surface(VkInstance instance, VkSurfaceKHR* out_surface) const;
  static std::vector<const char*> required_vulkan_extensions(bool headless);

  bool is_headless() const;
  bool should_close() const;
  void request_close();

  uint32_t width() const;
  uint32_t height() const;
  uint32_t dpi() const;  // 系统 DPI（HiDPI ui_scale 来源；linux 恒 96）
  bool consume_resize();

  const InputState& input() const;
  void set_title(const std::string& title);

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace vkpt
