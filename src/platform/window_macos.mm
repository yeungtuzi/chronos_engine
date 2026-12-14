#include "platform/window.hpp"

#import <Cocoa/Cocoa.h>
#import <QuartzCore/QuartzCore.h>

#include <algorithm>
#include <cmath>
#include <cstdio>

namespace {

vkpt::Key map_macos_keycode(unsigned short kc) {
  switch (kc) {
    case 13:  // kVK_ANSI_W
      return vkpt::Key::W;
    case 0:   // kVK_ANSI_A
      return vkpt::Key::A;
    case 1:   // kVK_ANSI_S
      return vkpt::Key::S;
    case 2:   // kVK_ANSI_D
      return vkpt::Key::D;
    case 12:  // kVK_ANSI_Q
      return vkpt::Key::Q;
    case 14:  // kVK_ANSI_E
      return vkpt::Key::E;
    case 49:  // kVK_Space
      return vkpt::Key::Space;
    case 53:  // kVK_Escape
      return vkpt::Key::Escape;
    case 18:  // kVK_ANSI_1
      return vkpt::Key::Key1;
    case 19:  // kVK_ANSI_2
      return vkpt::Key::Key2;
    case 20:  // kVK_ANSI_3
      return vkpt::Key::Key3;
    case 122:  // kVK_F1
      return vkpt::Key::F1;
    case 120:  // kVK_F2
      return vkpt::Key::F2;
    case 5:   // kVK_ANSI_G
      return vkpt::Key::G;
    case 45:  // kVK_ANSI_N
      return vkpt::Key::N;
    case 8:   // kVK_ANSI_C
      return vkpt::Key::C;
    case 4:   // kVK_ANSI_H
      return vkpt::Key::H;
    case 31:  // kVK_ANSI_O
      return vkpt::Key::O;
    case 37:  // kVK_ANSI_L
      return vkpt::Key::L;
    case 15:  // kVK_ANSI_R
      return vkpt::Key::R;
    case 34:  // kVK_ANSI_I
      return vkpt::Key::I;
    default:
      return vkpt::Key::Count;
  }
}

}  // namespace

@interface VkptMetalView : NSView
@property(nonatomic, readonly) CAMetalLayer* metalLayer;
@end

@implementation VkptMetalView
+ (Class)layerClass {
  return [CAMetalLayer class];
}
- (BOOL)wantsUpdateLayer {
  return YES;
}
- (CALayer*)makeBackingLayer {
  CAMetalLayer* layer = [CAMetalLayer layer];
  layer.wantsExtendedDynamicRangeContent = YES;
  return layer;
}
- (CAMetalLayer*)metalLayer {
  return (CAMetalLayer*)self.layer;
}
- (BOOL)acceptsFirstResponder {
  return YES;
}
@end

@interface VkptWindowDelegate : NSObject <NSWindowDelegate>
@property(nonatomic, assign) struct VkptMacWindowBridge* bridge;
@end

struct VkptMacWindowBridge {
  uint32_t* width = nullptr;
  uint32_t* height = nullptr;
  uint32_t* dpi = nullptr;
  bool* resized = nullptr;
  bool* should_close = nullptr;
  vkpt::InputState* input = nullptr;
  __unsafe_unretained NSWindow* nswindow = nil;
  __unsafe_unretained VkptMetalView* view = nil;
  __unsafe_unretained CAMetalLayer* metal_layer = nil;

  void sync_backing_size(bool mark_resized) {
    if (!view || !nswindow) return;
    const CGFloat scale = std::max<CGFloat>(1.0, [nswindow backingScaleFactor]);
    const NSRect bounds = [view bounds];
    const uint32_t pw = static_cast<uint32_t>(std::max<CGFloat>(0.0, std::llround(bounds.size.width * scale)));
    const uint32_t ph = static_cast<uint32_t>(std::max<CGFloat>(0.0, std::llround(bounds.size.height * scale)));
    const uint32_t ndpi = static_cast<uint32_t>(std::lround(96.0 * scale));
    if (metal_layer) {
      metal_layer.contentsScale = scale;
      if (pw > 0 && ph > 0) {
        metal_layer.drawableSize = CGSizeMake(pw, ph);
      }
    }
    if (dpi) *dpi = ndpi;
    if (width && height && (*width != pw || *height != ph)) {
      *width = pw;
      *height = ph;
      if (input) {
        input->viewport_w = pw;
        input->viewport_h = ph;
      }
      if (resized && mark_resized) *resized = true;
    }
  }
};

@implementation VkptWindowDelegate
- (BOOL)windowShouldClose:(NSWindow*)sender {
  (void)sender;
  if (_bridge && _bridge->should_close) {
    *(_bridge->should_close) = true;
  }
  return NO;
}
- (void)windowWillClose:(NSNotification*)notification {
  (void)notification;
  if (_bridge && _bridge->should_close) {
    *(_bridge->should_close) = true;
  }
}
- (void)windowDidResize:(NSNotification*)notification {
  (void)notification;
  if (_bridge) _bridge->sync_backing_size(true);
}
- (void)windowDidChangeBackingProperties:(NSNotification*)notification {
  (void)notification;
  if (_bridge) _bridge->sync_backing_size(true);
}
- (void)windowDidMiniaturize:(NSNotification*)notification {
  (void)notification;
  if (!_bridge) return;
  if (_bridge->width) *(_bridge->width) = 0;
  if (_bridge->height) *(_bridge->height) = 0;
  if (_bridge->input) {
    _bridge->input->viewport_w = 0;
    _bridge->input->viewport_h = 0;
  }
  if (_bridge->resized) *(_bridge->resized) = true;
}
- (void)windowDidDeminiaturize:(NSNotification*)notification {
  (void)notification;
  if (_bridge) _bridge->sync_backing_size(true);
}
@end

namespace vkpt {

struct Window::Impl {
  NSWindow* nswindow = nil;
  VkptMetalView* view = nil;
  CAMetalLayer* metal_layer = nil;
  VkptWindowDelegate* delegate = nil;
  VkptMacWindowBridge bridge{};

  uint32_t width = 1280;
  uint32_t height = 720;
  uint32_t dpi = 96;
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

  @autoreleasepool {
    [NSApplication sharedApplication];
    [NSApp setActivationPolicy:NSApplicationActivationPolicyRegular];

    NSScreen* screen = [NSScreen mainScreen];
    const CGFloat scale = screen ? std::max<CGFloat>(1.0, [screen backingScaleFactor]) : 1.0;
    const NSRect vis = screen ? [screen visibleFrame] : NSMakeRect(0, 0, 1440, 900);
    CGFloat pt_w = static_cast<CGFloat>(impl_->width) / scale;
    CGFloat pt_h = static_cast<CGFloat>(impl_->height) / scale;
    if (pt_w > vis.size.width * 0.95) pt_w = std::floor(vis.size.width * 0.95);
    if (pt_h > vis.size.height * 0.92) pt_h = std::floor(vis.size.height * 0.92);
    pt_w = std::max<CGFloat>(320.0, pt_w);
    pt_h = std::max<CGFloat>(240.0, pt_h);

    NSWindowStyleMask style = NSWindowStyleMaskTitled | NSWindowStyleMaskClosable |
                              NSWindowStyleMaskMiniaturizable;
    if (cfg.resizable) {
      style |= NSWindowStyleMaskResizable;
    }

    const NSRect rect = NSMakeRect(vis.origin.x + (vis.size.width - pt_w) * 0.5,
                                   vis.origin.y + (vis.size.height - pt_h) * 0.5, pt_w, pt_h);
    impl_->nswindow = [[NSWindow alloc] initWithContentRect:rect
                                                  styleMask:style
                                                    backing:NSBackingStoreBuffered
                                                      defer:NO];
    if (!impl_->nswindow) {
      std::fprintf(stderr, "[window] NSWindow creation failed\n");
      destroy();
      return false;
    }
    [impl_->nswindow setReleasedWhenClosed:NO];
    [impl_->nswindow setAcceptsMouseMovedEvents:YES];
    NSString* ns_title = [NSString stringWithUTF8String:cfg.title.c_str()];
    [impl_->nswindow setTitle:(ns_title ? ns_title : @"vk_pt_demo")];

    impl_->view = [[VkptMetalView alloc] initWithFrame:NSMakeRect(0, 0, pt_w, pt_h)];
    [impl_->view setWantsLayer:YES];
    [impl_->nswindow setContentView:impl_->view];
    [impl_->nswindow makeFirstResponder:impl_->view];
    impl_->metal_layer = [impl_->view metalLayer];
    if (!impl_->metal_layer) {
      std::fprintf(stderr, "[window] CAMetalLayer creation failed\n");
      destroy();
      return false;
    }

    impl_->bridge.width = &impl_->width;
    impl_->bridge.height = &impl_->height;
    impl_->bridge.dpi = &impl_->dpi;
    impl_->bridge.resized = &impl_->resized;
    impl_->bridge.should_close = &impl_->should_close;
    impl_->bridge.input = &impl_->input;
    impl_->bridge.nswindow = impl_->nswindow;
    impl_->bridge.view = impl_->view;
    impl_->bridge.metal_layer = impl_->metal_layer;

    impl_->delegate = [[VkptWindowDelegate alloc] init];
    impl_->delegate.bridge = &impl_->bridge;
    [impl_->nswindow setDelegate:impl_->delegate];

    [impl_->nswindow makeKeyAndOrderFront:nil];
    [NSApp finishLaunching];
    [NSApp activateIgnoringOtherApps:YES];

    impl_->bridge.sync_backing_size(false);
    std::printf("[window] macOS Cocoa/Metal window created (%ux%u backing @ dpi=%u)\n",
                impl_->width, impl_->height, impl_->dpi);
  }
  return true;
}

void Window::destroy() {
  if (!impl_) return;
  if (!impl_->headless && impl_->nswindow) {
    @autoreleasepool {
      impl_->delegate.bridge = nullptr;
      [impl_->nswindow setDelegate:nil];
      [impl_->nswindow close];
      impl_->metal_layer = nil;
      impl_->view = nil;
      impl_->delegate = nil;
      impl_->nswindow = nil;
    }
  }
  impl_->headless = false;
  impl_->should_close = false;
  impl_->resized = false;
}

void Window::poll_events() {
  if (!impl_) return;
  impl_->input.clear_transient();
  if (impl_->headless || !impl_->nswindow) return;

  @autoreleasepool {
    const CGFloat scale = std::max<CGFloat>(1.0, [impl_->nswindow backingScaleFactor]);
    for (;;) {
      NSEvent* ev = [NSApp nextEventMatchingMask:NSEventMaskAny
                                       untilDate:[NSDate distantPast]
                                          inMode:NSDefaultRunLoopMode
                                         dequeue:YES];
      if (!ev) break;

      const NSEventType type = [ev type];
      bool suppress_app_dispatch = false;

      switch (type) {
        case NSEventTypeKeyDown: {
          const bool is_cmd = ([ev modifierFlags] & NSEventModifierFlagCommand) != 0;
          if (!is_cmd) {
            const Key k = map_macos_keycode([ev keyCode]);
            if (k != Key::Count) {
              const size_t idx = static_cast<size_t>(k);
              if (![ev isARepeat] && !impl_->input.keys_down[idx]) {
                impl_->input.keys_pressed[idx] = true;
              }
              impl_->input.keys_down[idx] = true;
              if (k == Key::Escape) {
                impl_->should_close = true;
              }
            }
            suppress_app_dispatch = true;  // Prevent macOS alert beep on game keys
          }
          break;
        }
        case NSEventTypeKeyUp: {
          const Key k = map_macos_keycode([ev keyCode]);
          if (k != Key::Count) {
            impl_->input.keys_down[static_cast<size_t>(k)] = false;
          }
          if (([ev modifierFlags] & NSEventModifierFlagCommand) == 0) {
            suppress_app_dispatch = true;
          }
          break;
        }
        case NSEventTypeFlagsChanged: {
          const bool shift_down = ([ev modifierFlags] & NSEventModifierFlagShift) != 0;
          impl_->input.keys_down[static_cast<size_t>(Key::Shift)] = shift_down;
          break;
        }
        case NSEventTypeLeftMouseDown:
          impl_->input.mouse_left_down = true;
          break;
        case NSEventTypeLeftMouseUp:
          impl_->input.mouse_left_down = false;
          break;
        case NSEventTypeRightMouseDown:
          impl_->input.mouse_right_down = true;
          break;
        case NSEventTypeRightMouseUp:
          impl_->input.mouse_right_down = false;
          break;
        case NSEventTypeMouseMoved:
        case NSEventTypeLeftMouseDragged:
        case NSEventTypeRightMouseDragged: {
          if ([ev window] == impl_->nswindow) {
            const NSPoint pt = [ev locationInWindow];
            const NSRect bounds = [impl_->view bounds];
            const double mx = static_cast<double>(pt.x * scale);
            const double my = static_cast<double>((bounds.size.height - pt.y) * scale);
            if (impl_->has_prev_mouse) {
              impl_->input.mouse_dx += mx - impl_->input.mouse_x;
              impl_->input.mouse_dy += my - impl_->input.mouse_y;
              if (impl_->input.mouse_left_down) {
                impl_->input.left_drag_dx += mx - impl_->input.mouse_x;
                impl_->input.left_drag_dy += my - impl_->input.mouse_y;
              }
            }
            impl_->input.mouse_x = mx;
            impl_->input.mouse_y = my;
            impl_->has_prev_mouse = true;
          }
          break;
        }
        case NSEventTypeScrollWheel: {
          const double dy = [ev hasPreciseScrollingDeltas]
                                ? static_cast<double>([ev scrollingDeltaY]) * 0.1
                                : static_cast<double>([ev scrollingDeltaY]);
          impl_->input.scroll_delta += dy;
          break;
        }
        default:
          break;
      }

      if (!suppress_app_dispatch) {
        [NSApp sendEvent:ev];
      }
    }
    [NSApp updateWindows];
  }
}

VkResult Window::create_vulkan_surface(VkInstance instance, VkSurfaceKHR* out_surface) const {
  if (!out_surface) return VK_ERROR_INITIALIZATION_FAILED;
  *out_surface = VK_NULL_HANDLE;
  if (!impl_ || impl_->headless || !impl_->metal_layer) {
    return VK_ERROR_INITIALIZATION_FAILED;
  }
#ifdef VK_USE_PLATFORM_METAL_EXT
  if (!vkCreateMetalSurfaceEXT) return VK_ERROR_EXTENSION_NOT_PRESENT;
  VkMetalSurfaceCreateInfoEXT ci{};
  ci.sType = VK_STRUCTURE_TYPE_METAL_SURFACE_CREATE_INFO_EXT;
  ci.pLayer = impl_->metal_layer;
  return vkCreateMetalSurfaceEXT(instance, &ci, nullptr, out_surface);
#else
  (void)instance;
  return VK_ERROR_EXTENSION_NOT_PRESENT;
#endif
}

std::vector<const char*> Window::required_vulkan_extensions(bool headless) {
  if (headless) return {};
  return {VK_KHR_SURFACE_EXTENSION_NAME, VK_EXT_METAL_SURFACE_EXTENSION_NAME};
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
  if (impl_ && !impl_->headless && impl_->nswindow) {
    @autoreleasepool {
      NSString* s = [NSString stringWithUTF8String:title.c_str()];
      if (s) [impl_->nswindow setTitle:s];
    }
  }
}

}  // namespace vkpt
