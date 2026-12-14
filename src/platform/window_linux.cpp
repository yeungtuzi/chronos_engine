#include "platform/window.hpp"

#include <X11/Xlib.h>
#include <X11/Xutil.h>
#include <X11/keysym.h>

// Prevent Xlib macros from colliding with project or standard identifiers.
#ifdef None
#undef None
#endif
#ifdef Bool
#undef Bool
#endif
#ifdef Status
#undef Status
#endif
#ifdef Success
#undef Success
#endif

#include <cstdio>

namespace vkpt {

namespace {

Key map_keysym(KeySym ks) {
  switch (ks) {
    case XK_w:
    case XK_W:
      return Key::W;
    case XK_a:
    case XK_A:
      return Key::A;
    case XK_s:
    case XK_S:
      return Key::S;
    case XK_d:
    case XK_D:
      return Key::D;
    case XK_q:
    case XK_Q:
      return Key::Q;
    case XK_e:
    case XK_E:
      return Key::E;
    case XK_Shift_L:
    case XK_Shift_R:
      return Key::Shift;
    case XK_space:
      return Key::Space;
    case XK_Escape:
      return Key::Escape;
    case XK_1:
      return Key::Key1;
    case XK_2:
      return Key::Key2;
    case XK_3:
      return Key::Key3;
    case XK_F1:
      return Key::F1;
    case XK_F2:
      return Key::F2;
    case XK_g:
    case XK_G:
      return Key::G;
    case XK_n:
    case XK_N:
      return Key::N;
    case XK_c:
    case XK_C:
      return Key::C;
    case XK_h:
    case XK_H:
      return Key::H;
    case XK_o:
    case XK_O:
      return Key::O;
    case XK_l:
    case XK_L:
      return Key::L;
    case XK_r:
    case XK_R:
      return Key::R;
    case XK_i:
    case XK_I:
      return Key::I;
    default:
      return Key::Count;
  }
}

}  // namespace

struct Window::Impl {
  Display* display = nullptr;
  ::Window xwindow = 0;
  Atom wm_delete_window = 0;

  uint32_t width = 1280;
  uint32_t height = 720;
  bool headless = false;
  bool should_close = false;
  bool resized = false;
  bool has_prev_mouse = false;
  InputState input{};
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

  Display* dpy = XOpenDisplay(nullptr);
  if (!dpy) {
    std::printf("[window] XOpenDisplay(nullptr) failed (no DISPLAY) -> falling back to headless (%ux%u)\n",
                impl_->width, impl_->height);
    impl_->headless = true;
    return true;
  }

  const int screen = DefaultScreen(dpy);
  ::Window root = RootWindow(dpy, screen);

  XSetWindowAttributes swa{};
  swa.event_mask = ExposureMask | StructureNotifyMask | KeyPressMask | KeyReleaseMask |
                   ButtonPressMask | ButtonReleaseMask | PointerMotionMask;

  ::Window win = XCreateWindow(
      dpy, root, 0, 0, impl_->width, impl_->height, 0, CopyFromParent, InputOutput,
      CopyFromParent, CWEventMask, &swa);
  if (!win) {
    std::printf("[window] XCreateWindow failed -> falling back to headless\n");
    XCloseDisplay(dpy);
    impl_->headless = true;
    return true;
  }

  if (!cfg.resizable) {
    XSizeHints* hints = XAllocSizeHints();
    if (hints) {
      hints->flags = PMinSize | PMaxSize;
      hints->min_width = static_cast<int>(impl_->width);
      hints->max_width = static_cast<int>(impl_->width);
      hints->min_height = static_cast<int>(impl_->height);
      hints->max_height = static_cast<int>(impl_->height);
      XSetWMNormalHints(dpy, win, hints);
      XFree(hints);
    }
  }

  Atom wm_delete = XInternAtom(dpy, "WM_DELETE_WINDOW", False);
  XSetWMProtocols(dpy, win, &wm_delete, 1);
  XStoreName(dpy, win, cfg.title.c_str());
  XMapWindow(dpy, win);
  XFlush(dpy);

  impl_->input.viewport_w = impl_->width;
  impl_->input.viewport_h = impl_->height;
  impl_->display = dpy;
  impl_->xwindow = win;
  impl_->wm_delete_window = wm_delete;
  std::printf("[window] X11 window created (%ux%u)\n", impl_->width, impl_->height);
  return true;
}

void Window::destroy() {
  if (!impl_) return;
  if (impl_->display) {
    if (impl_->xwindow) {
      XDestroyWindow(impl_->display, impl_->xwindow);
      impl_->xwindow = 0;
    }
    XCloseDisplay(impl_->display);
    impl_->display = nullptr;
  }
}

void Window::poll_events() {
  if (!impl_) return;
  impl_->input.clear_transient();
  if (impl_->headless || !impl_->display) return;

  while (XPending(impl_->display) > 0) {
    XEvent ev{};
    XNextEvent(impl_->display, &ev);
    switch (ev.type) {
      case ClientMessage: {
        if (static_cast<Atom>(ev.xclient.data.l[0]) == impl_->wm_delete_window) {
          impl_->should_close = true;
        }
        break;
      }
      case ConfigureNotify: {
        const uint32_t nw = static_cast<uint32_t>(ev.xconfigure.width > 0 ? ev.xconfigure.width : 0);
        const uint32_t nh = static_cast<uint32_t>(ev.xconfigure.height > 0 ? ev.xconfigure.height : 0);
        if (nw != impl_->width || nh != impl_->height) {
          impl_->width = nw;
          impl_->height = nh;
          impl_->input.viewport_w = nw;
          impl_->input.viewport_h = nh;
          impl_->resized = true;
        }
        break;
      }
      case KeyPress: {
        const KeySym ks = XLookupKeysym(&ev.xkey, 0);
        const Key k = map_keysym(ks);
        if (k != Key::Count) {
          const size_t idx = static_cast<size_t>(k);
          if (!impl_->input.keys_down[idx]) {
            impl_->input.keys_pressed[idx] = true;
          }
          impl_->input.keys_down[idx] = true;
          if (k == Key::Escape) {
            impl_->should_close = true;
          }
        }
        break;
      }
      case KeyRelease: {
        // Suppress synthetic X11 autorepeat KeyRelease followed immediately by KeyPress.
        if (XEventsQueued(impl_->display, QueuedAfterReading) > 0) {
          XEvent next{};
          XPeekEvent(impl_->display, &next);
          if (next.type == KeyPress && next.xkey.time == ev.xkey.time &&
              next.xkey.keycode == ev.xkey.keycode) {
            break;
          }
        }
        const KeySym ks = XLookupKeysym(&ev.xkey, 0);
        const Key k = map_keysym(ks);
        if (k != Key::Count) {
          impl_->input.keys_down[static_cast<size_t>(k)] = false;
        }
        break;
      }
      case ButtonPress: {
        if (ev.xbutton.button == Button1) impl_->input.mouse_left_down = true;
        if (ev.xbutton.button == Button3) impl_->input.mouse_right_down = true;
        if (ev.xbutton.button == Button4) impl_->input.scroll_delta += 1.0;
        if (ev.xbutton.button == Button5) impl_->input.scroll_delta -= 1.0;
        break;
      }
      case ButtonRelease: {
        if (ev.xbutton.button == Button1) impl_->input.mouse_left_down = false;
        if (ev.xbutton.button == Button3) impl_->input.mouse_right_down = false;
        break;
      }
      case MotionNotify: {
        const double mx = static_cast<double>(ev.xmotion.x);
        const double my = static_cast<double>(ev.xmotion.y);
        if (impl_->has_prev_mouse) {
          impl_->input.mouse_dx += mx - impl_->input.mouse_x;
          impl_->input.mouse_dy += my - impl_->input.mouse_y;
          if (impl_->input.mouse_left_down) {  // T9：左键拖拽 = orbit
            impl_->input.left_drag_dx += mx - impl_->input.mouse_x;
            impl_->input.left_drag_dy += my - impl_->input.mouse_y;
          }
        }
        impl_->input.mouse_x = mx;
        impl_->input.mouse_y = my;
        impl_->has_prev_mouse = true;
        break;
      }
      default:
        break;
    }
  }
}

VkResult Window::create_vulkan_surface(VkInstance instance, VkSurfaceKHR* out_surface) const {
  if (!out_surface) return VK_ERROR_INITIALIZATION_FAILED;
  *out_surface = VK_NULL_HANDLE;
  if (!impl_ || impl_->headless || !impl_->display || !impl_->xwindow) {
    return VK_ERROR_INITIALIZATION_FAILED;
  }
#ifdef VK_USE_PLATFORM_XLIB_KHR
  if (!vkCreateXlibSurfaceKHR) return VK_ERROR_EXTENSION_NOT_PRESENT;
  VkXlibSurfaceCreateInfoKHR ci{};
  ci.sType = VK_STRUCTURE_TYPE_XLIB_SURFACE_CREATE_INFO_KHR;
  ci.dpy = impl_->display;
  ci.window = impl_->xwindow;
  return vkCreateXlibSurfaceKHR(instance, &ci, nullptr, out_surface);
#else
  (void)instance;
  return VK_ERROR_EXTENSION_NOT_PRESENT;
#endif
}

std::vector<const char*> Window::required_vulkan_extensions(bool headless) {
  if (headless) return {};
  return {VK_KHR_SURFACE_EXTENSION_NAME, VK_KHR_XLIB_SURFACE_EXTENSION_NAME};
}

bool Window::is_headless() const { return !impl_ || impl_->headless; }
bool Window::should_close() const { return impl_ && impl_->should_close; }
void Window::request_close() {
  if (impl_) impl_->should_close = true;
}
uint32_t Window::width() const { return impl_ ? impl_->width : 0; }
uint32_t Window::height() const { return impl_ ? impl_->height : 0; }
uint32_t Window::dpi() const { return 96; }  // X11 侧无 per-monitor DPI 来源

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
  if (impl_ && !impl_->headless && impl_->display && impl_->xwindow) {
    XStoreName(impl_->display, impl_->xwindow, title.c_str());
    XFlush(impl_->display);
  }
}

}  // namespace vkpt
