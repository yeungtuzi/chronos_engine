#include "platform/window.hpp"

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <windowsx.h>

#include <cstdio>

namespace vkpt {

namespace {

Key map_vk(WPARAM vk) {
  switch (vk) {
    case 'W':
      return Key::W;
    case 'A':
      return Key::A;
    case 'S':
      return Key::S;
    case 'D':
      return Key::D;
    case 'Q':
      return Key::Q;
    case 'E':
      return Key::E;
    case VK_SHIFT:
    case VK_LSHIFT:
    case VK_RSHIFT:
      return Key::Shift;
    case VK_SPACE:
      return Key::Space;
    case VK_ESCAPE:
      return Key::Escape;
    case '1':
      return Key::Key1;
    case '2':
      return Key::Key2;
    case '3':
      return Key::Key3;
    case VK_F1:
      return Key::F1;
    case VK_F2:
      return Key::F2;
    case 'G':
      return Key::G;
    case 'N':
      return Key::N;
    case 'C':
      return Key::C;
    case 'H':
      return Key::H;
    case 'O':
      return Key::O;
    case 'L':
      return Key::L;
    case 'R':
      return Key::R;
    case 'I':
      return Key::I;
    default:
      return Key::Count;
  }
}

std::wstring utf8_to_wide(const std::string& s) {
  if (s.empty()) return {};
  const int len = MultiByteToWideChar(CP_UTF8, 0, s.c_str(), -1, nullptr, 0);
  if (len <= 0) return L"vk_pt_demo";
  std::wstring out(static_cast<size_t>(len), L'\0');
  MultiByteToWideChar(CP_UTF8, 0, s.c_str(), -1, out.data(), len);
  if (!out.empty() && out.back() == L'\0') out.pop_back();
  return out;
}

}  // namespace

struct Window::Impl {
  HINSTANCE hinstance = nullptr;
  HWND hwnd = nullptr;
  const wchar_t* class_name = L"vk_pt_demo_window_class";
  bool class_registered = false;

  uint32_t width = 1280;
  uint32_t height = 720;
  uint32_t dpi = 96;  // WM_DPICHANGED wParam（HiDPI ui_scale 来源）
  bool headless = false;
  bool should_close = false;
  bool resized = false;
  bool has_prev_mouse = false;
  InputState input{};

  static LRESULT CALLBACK wnd_proc(HWND hwnd, UINT msg, WPARAM wparam, LPARAM lparam) {
    if (msg == WM_NCCREATE) {
      auto* cs = reinterpret_cast<CREATESTRUCTW*>(lparam);
      SetWindowLongPtrW(hwnd, GWLP_USERDATA, reinterpret_cast<LONG_PTR>(cs->lpCreateParams));
      return DefWindowProcW(hwnd, msg, wparam, lparam);
    }
    auto* self = reinterpret_cast<Impl*>(GetWindowLongPtrW(hwnd, GWLP_USERDATA));
    if (!self) return DefWindowProcW(hwnd, msg, wparam, lparam);

    switch (msg) {
      case WM_CLOSE:
        self->should_close = true;
        return 0;
      case WM_DESTROY:
        self->should_close = true;
        return 0;
      case WM_DPICHANGED: {
        self->dpi = static_cast<uint32_t>(LOWORD(wparam));
        const RECT* rg = reinterpret_cast<const RECT*>(lparam);
        SetWindowPos(self->hwnd, nullptr, rg->left, rg->top, rg->right - rg->left,
                     rg->bottom - rg->top, SWP_NOZORDER | SWP_NOACTIVATE);
        return 0;
      }
      case WM_SIZE: {
        const uint32_t nw = static_cast<uint32_t>(LOWORD(lparam));
        const uint32_t nh = static_cast<uint32_t>(HIWORD(lparam));
        if (nw != self->width || nh != self->height) {
          self->width = nw;
          self->height = nh;
          self->input.viewport_w = nw;
          self->input.viewport_h = nh;
          self->resized = true;
        }
        return 0;
      }
      case WM_KEYDOWN:
      case WM_SYSKEYDOWN: {
        const Key k = map_vk(wparam);
        if (k != Key::Count) {
          const size_t idx = static_cast<size_t>(k);
          if (!self->input.keys_down[idx]) {
            self->input.keys_pressed[idx] = true;
          }
          self->input.keys_down[idx] = true;
          if (k == Key::Escape) {
            self->should_close = true;
          }
        }
        return 0;
      }
      case WM_KEYUP:
      case WM_SYSKEYUP: {
        const Key k = map_vk(wparam);
        if (k != Key::Count) {
          self->input.keys_down[static_cast<size_t>(k)] = false;
        }
        return 0;
      }
      case WM_LBUTTONDOWN:
        self->input.mouse_left_down = true;
        return 0;
      case WM_LBUTTONUP:
        self->input.mouse_left_down = false;
        return 0;
      case WM_RBUTTONDOWN:
        self->input.mouse_right_down = true;
        return 0;
      case WM_RBUTTONUP:
        self->input.mouse_right_down = false;
        return 0;
      case WM_MOUSEMOVE: {
        const double mx = static_cast<double>(GET_X_LPARAM(lparam));
        const double my = static_cast<double>(GET_Y_LPARAM(lparam));
        if (self->has_prev_mouse) {
          self->input.mouse_dx += mx - self->input.mouse_x;
          self->input.mouse_dy += my - self->input.mouse_y;
          if (self->input.mouse_left_down) {  // T9：左键拖拽 = orbit
            self->input.left_drag_dx += mx - self->input.mouse_x;
            self->input.left_drag_dy += my - self->input.mouse_y;
          }
        }
        self->input.mouse_x = mx;
        self->input.mouse_y = my;
        self->has_prev_mouse = true;
        return 0;
      }
      case WM_MOUSEWHEEL: {
        const short delta = GET_WHEEL_DELTA_WPARAM(wparam);
        self->input.scroll_delta += static_cast<double>(delta) / static_cast<double>(WHEEL_DELTA);
        return 0;
      }
      default:
        return DefWindowProcW(hwnd, msg, wparam, lparam);
    }
  }
};

Window::Window() : impl_(std::make_unique<Impl>()) {}
Window::~Window() { destroy(); }
Window::Window(Window&&) noexcept = default;
Window& Window::operator=(Window&&) noexcept = default;

bool Window::init(const WindowConfig& cfg) {
  destroy();
  impl_ = std::make_unique<Impl>();
  impl_->width = cfg.width > 0 ? cfg.width : 1280;
  impl_->height = cfg.height > 0 ? cfg.height : 720;
  impl_->headless = cfg.headless;

  if (cfg.headless) {
    impl_->input.viewport_w = impl_->width;
    impl_->input.viewport_h = impl_->height;
    std::printf("[window] initialized in headless mode (%ux%u)\n", impl_->width, impl_->height);
    return true;
  }

  impl_->hinstance = GetModuleHandleW(nullptr);
  // HiDPI：per-monitor v2 awareness。缺失时进程被 DWM 虚拟化缩放：swapchain 跑
  // 逻辑像素再由 DWM 位图上采样（画面软、噪声放大）。GetProcAddress 避免硬依赖
  // Win10-1703 导入；失败则保持 unaware 行为不变。
  if (const HMODULE u32h = GetModuleHandleW(L"user32.dll")) {
    if (const auto fn = reinterpret_cast<BOOL(WINAPI*)(void*)>(reinterpret_cast<void*>(
            GetProcAddress(u32h, "SetProcessDpiAwarenessContext")))) {
      fn(reinterpret_cast<void*>(-4));  // DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2
    }
  }
  WNDCLASSEXW wc{};
  wc.cbSize = sizeof(WNDCLASSEXW);
  wc.style = CS_HREDRAW | CS_VREDRAW;
  wc.lpfnWndProc = Impl::wnd_proc;
  wc.hInstance = impl_->hinstance;
  wc.hCursor = LoadCursorW(nullptr, reinterpret_cast<LPCWSTR>(IDC_ARROW));
  wc.lpszClassName = impl_->class_name;

  if (!RegisterClassExW(&wc)) {
    const DWORD err = GetLastError();
    if (err != ERROR_CLASS_ALREADY_EXISTS) {
      std::printf("[window] RegisterClassExW failed (%lu)\n", err);
      return false;
    }
  }
  impl_->class_registered = true;

  DWORD style = WS_OVERLAPPEDWINDOW;
  if (!cfg.resizable) {
    style &= ~(WS_THICKFRAME | WS_MAXIMIZEBOX);
  }

  RECT rc{0, 0, static_cast<LONG>(impl_->width), static_cast<LONG>(impl_->height)};
  AdjustWindowRect(&rc, style, FALSE);

  const std::wstring wtitle = utf8_to_wide(cfg.title);
  impl_->hwnd = CreateWindowExW(
      0, impl_->class_name, wtitle.c_str(), style, CW_USEDEFAULT, CW_USEDEFAULT,
      rc.right - rc.left, rc.bottom - rc.top, nullptr, nullptr, impl_->hinstance, impl_.get());
  if (!impl_->hwnd) {
    std::printf("[window] CreateWindowExW failed (%lu)\n", GetLastError());
    destroy();
    return false;
  }

  ShowWindow(impl_->hwnd, SW_SHOW);
  UpdateWindow(impl_->hwnd);
  std::printf("[window] Win32 window created (%ux%u)\n", impl_->width, impl_->height);
  return true;
}

void Window::destroy() {
  if (!impl_) return;
  if (impl_->hwnd) {
    DestroyWindow(impl_->hwnd);
    impl_->hwnd = nullptr;
  }
  if (impl_->class_registered && impl_->hinstance) {
    UnregisterClassW(impl_->class_name, impl_->hinstance);
    impl_->class_registered = false;
  }
}

void Window::poll_events() {
  if (!impl_) return;
  impl_->input.clear_transient();
  if (impl_->headless || !impl_->hwnd) return;

  MSG msg{};
  while (PeekMessageW(&msg, nullptr, 0, 0, PM_REMOVE)) {
    TranslateMessage(&msg);
    DispatchMessageW(&msg);
  }
}

VkResult Window::create_vulkan_surface(VkInstance instance, VkSurfaceKHR* out_surface) const {
  if (!out_surface) return VK_ERROR_INITIALIZATION_FAILED;
  *out_surface = VK_NULL_HANDLE;
  if (!impl_ || impl_->headless || !impl_->hwnd || !impl_->hinstance) {
    return VK_ERROR_INITIALIZATION_FAILED;
  }
#ifdef VK_USE_PLATFORM_WIN32_KHR
  if (!vkCreateWin32SurfaceKHR) return VK_ERROR_EXTENSION_NOT_PRESENT;
  VkWin32SurfaceCreateInfoKHR ci{};
  ci.sType = VK_STRUCTURE_TYPE_WIN32_SURFACE_CREATE_INFO_KHR;
  ci.hinstance = impl_->hinstance;
  ci.hwnd = impl_->hwnd;
  return vkCreateWin32SurfaceKHR(instance, &ci, nullptr, out_surface);
#else
  (void)instance;
  return VK_ERROR_EXTENSION_NOT_PRESENT;
#endif
}

std::vector<const char*> Window::required_vulkan_extensions(bool headless) {
  if (headless) return {};
  return {VK_KHR_SURFACE_EXTENSION_NAME, VK_KHR_WIN32_SURFACE_EXTENSION_NAME};
}

bool Window::is_headless() const { return !impl_ || impl_->headless; }
bool Window::should_close() const { return impl_ && impl_->should_close; }
void Window::request_close() {
  if (impl_) impl_->should_close = true;
}
uint32_t Window::width() const { return impl_ ? impl_->width : 0; }
uint32_t Window::height() const { return impl_ ? impl_->height : 0; }
uint32_t Window::dpi() const { return impl_ ? impl_->dpi : 96; }

bool Window::consume_resize() {
  if (!impl_ || !impl_->resized) return false;
  impl_->resized = false;
  return true;
}

const InputState& Window::input() const {
  static const InputState empty{};
  return impl_ ? impl_->input : empty;
}

void Window::set_title(const std::string& title) {
  if (impl_ && !impl_->headless && impl_->hwnd) {
    const std::wstring wtitle = utf8_to_wide(title);
    SetWindowTextW(impl_->hwnd, wtitle.c_str());
  }
}

}  // namespace vkpt
