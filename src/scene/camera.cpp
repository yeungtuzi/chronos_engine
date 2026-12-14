// camera.cpp — 第一人称相机实现。矩阵约定见 camera.hpp 顶部注释。
#include "scene/camera.hpp"

#include <cmath>
#include <cstdio>

namespace vkpt::scene {
namespace {

// 预设机位坐标是相对中庭中心 (0, 0, 0) 的「建筑坐标」：
//   机位 A 在回廊内（X = -7.5），B 在中庭中心上方，C 在东端入口拱附近。
// 为了对齐场景的 Y 轴向上与「朝向 -Z 起步」，这里让 yaw 的 0 指向 -Z，
// 并在旋转矩阵中按「世界 Y = 建筑 Y」映射。
constexpr CameraPose kPresets[kCameraPresetCount] = {
    // A. 回廊视点：站在西侧回廊内，朝东（+X）看向拱廊与球阵（yaw = -90° 朝 +X）
    {{-7.6f, 1.65f, -2.0f}, -90.0f * kPi / 180.0f, -0.03f, "gallery_eye"},
    // B. 中庭中央俯视：站在入口上方，朝 -Z 俯看球阵与旋转雕塑
    {{0.0f, 3.2f, 9.5f}, 0.0f, -0.20f, "triton_fountain"},
    // C. 东端柱廊转角：贴近东北角，朝西南看天窗光柱与拱券剪影
    {{7.2f, 1.55f, 12.0f}, 125.0f * kPi / 180.0f, 0.08f, "arch_corner"},
};

}  // namespace

// ============================================================ Halton
double halton(size_t index, uint32_t base) {
  double f = 1.0;
  double r = 0.0;
  size_t i = index + 1;  // 第 0 项弃用（全 0 与无抖动不可区分）
  while (i > 0) {
    f /= static_cast<double>(base);
    r += f * static_cast<double>(i % base);
    i /= base;
  }
  return r;
}

Vec2 halton_jitter(size_t frame_index) {
  constexpr size_t kPeriod = 64;  // 2^6 与 3^4 的最小公倍周期取 64 项足够平稳
  const size_t idx = (frame_index % kPeriod) + 1;
  return {static_cast<float>(halton(idx, 2)) - 0.5f, static_cast<float>(halton(idx, 3)) - 0.5f};
}

Vec2 jitter_to_ndc(Vec2 jitter_px, uint32_t render_w, uint32_t render_h) {
  const float w = static_cast<float>(render_w > 0 ? render_w : 1);
  const float h = static_cast<float>(render_h > 0 ? render_h : 1);
  // Vulkan：NDC y 向下为正，而像素 y 也向下 ⇒ y 不翻号；x 同号。
  return {2.0f * jitter_px.x / w, 2.0f * jitter_px.y / h};
}

const std::array<CameraPose, kCameraPresetCount>& camera_presets() {
  static const std::array<CameraPose, kCameraPresetCount> presets = {kPresets[0], kPresets[1],
                                                                    kPresets[2]};
  return presets;
}

// ============================================================ Camera
void Camera::init(const CameraConfig& cfg) {
  cfg_ = cfg;
  first_frame_ = true;
  frame_index_ = 0;
  prev_view_proj_ = Mat4{};
  prev_view_proj_inv_ = Mat4{};
  set_preset(0);
}

Vec3 Camera::forward() const {
  const float cp = std::cos(pitch_);
  return {-std::sin(yaw_) * cp, std::sin(pitch_), -std::cos(yaw_) * cp};
}

Vec3 Camera::right() const {
  // 视线 forward × 世界 up 的归一化；水平朝向（pitch 不影响 right）
  return {std::cos(yaw_), 0.0f, -std::sin(yaw_)};
}

Vec3 Camera::up() const {
  const Vec3 f = forward();
  return normalize(cross(right(), f));
}

void Camera::set_preset(size_t index) {
  if (index >= kCameraPresetCount) index = 0;
  preset_index_ = index;
  set_pose(camera_presets()[index]);
}

void Camera::set_pose(const CameraPose& pose) {
  position_ = pose.position;
  yaw_ = pose.yaw;
  pitch_ = pose.pitch;
  apply_look();
}

void Camera::set_render_extent(uint32_t width, uint32_t height) {
  render_w_ = width ? width : 1;
  render_h_ = height ? height : 1;
  recompute_matrices();
}

void Camera::set_aperture(float aperture_mm) {
  cfg_.aperture_mm = aperture_mm > 0.0f ? aperture_mm : 0.0f;
}

void Camera::set_focus_distance(float meters) {
  cfg_.focus_distance_m = meters > cfg_.near_plane ? meters : cfg_.near_plane;
}

void Camera::set_fov_y_deg(float deg) {
  cfg_.fov_y_deg = clampf(deg, cfg_.min_fov_y_deg, cfg_.max_fov_y_deg);
}

void Camera::update_pose(const CameraPose& pose, float fov_y_deg, bool jump, float dt_seconds) {
  (void)dt_seconds;  // 位姿已由外部插值（CameraController 阻尼 / 成片轨迹采样）
  set_fov_y_deg(fov_y_deg);
  position_ = pose.position;
  yaw_ = pose.yaw;
  pitch_ = clampf(pose.pitch, -1.4835f, 1.4835f);  // ±85°（T9 交互约束）
  if (jump) first_frame_ = true;
  apply_look();
  advance_frame();
}

void Camera::update(const vkpt::InputState* input, float dt_seconds) {
  if (dt_seconds < 0.0f) dt_seconds = 0.0f;
  // 上一帧矩阵 = 更新前的 view_proj（首帧 / 机位跳变后 = 等于当前）。
  prev_view_proj_ = view_proj_;
  prev_view_proj_inv_ = view_proj_inv_;
  if (input) {
    // C 键循环机位（was_pressed 保证只在按下沿触发一次）。
    if (input->was_pressed(vkpt::Key::C)) {
        set_preset((preset_index_ + 1) % kCameraPresetCount);
      first_frame_ = true;  // 机位跳变 ⇒ 不许用旧 prev 重投影（避免 TAA 拖影）
    }
    // 鼠标右键拖动 = 看向（窗口层已累计 mouse_dx/dy）。
    if (input->mouse_right_down) {
      yaw_ += static_cast<float>(input->mouse_dx) * cfg_.mouse_sensitivity;
      pitch_ -= static_cast<float>(input->mouse_dy) * cfg_.mouse_sensitivity;
      const float kMaxPitch = 1.5533f;  // ±89°
      pitch_ = clampf(pitch_, -kMaxPitch, kMaxPitch);
      if (yaw_ > kPi) yaw_ -= 2.0f * kPi;
      if (yaw_ < -kPi) yaw_ += 2.0f * kPi;
    }
    // 滚轮：焦距（FOV）微调。
    if (input->scroll_delta != 0.0) {
      cfg_.fov_y_deg *= static_cast<float>(1.0 - input->scroll_delta * cfg_.zoom_scroll_step);
      cfg_.fov_y_deg = clampf(cfg_.fov_y_deg, cfg_.min_fov_y_deg, cfg_.max_fov_y_deg);
    }
    // WASD / QE
    float mx = 0.0f, mz = 0.0f, my = 0.0f;
    if (input->is_down(vkpt::Key::W)) mz += 1.0f;
    if (input->is_down(vkpt::Key::S)) mz -= 1.0f;
    if (input->is_down(vkpt::Key::D)) mx += 1.0f;
    if (input->is_down(vkpt::Key::A)) mx -= 1.0f;
    if (input->is_down(vkpt::Key::E)) my += 1.0f;
    if (input->is_down(vkpt::Key::Q)) my -= 1.0f;
    if (mx != 0.0f || my != 0.0f || mz != 0.0f) {
      float speed = cfg_.move_speed;
      if (input->is_down(vkpt::Key::Shift)) speed *= cfg_.sprint_multiplier;
      const Vec3 f = forward();
      const Vec3 r = right();
      const Vec3 delta = (f * mz + r * mx + Vec3{0.0f, 1.0f, 0.0f} * my) * (speed * dt_seconds);
      position_ += delta;
    }
  }
  apply_look();
  advance_frame();
}

void Camera::advance_frame() {
  if (first_frame_) {
    prev_view_proj_ = view_proj_;
    prev_view_proj_inv_ = view_proj_inv_;
    first_frame_ = false;
  }
  ++frame_index_;
}

void Camera::apply_look() {
  // View：基 (right, up, -forward)，平移 -R·pos（R 为世界→相机旋转）。
  Mat4 v{};
  const Vec3 f = forward();
  const Vec3 r = right();
  const Vec3 u = cross(r, f);
  v.m[0][0] = r.x;
  v.m[0][1] = u.x;
  v.m[0][2] = -f.x;
  v.m[1][0] = r.y;
  v.m[1][1] = u.y;
  v.m[1][2] = -f.y;
  v.m[2][0] = r.z;
  v.m[2][1] = u.z;
  v.m[2][2] = -f.z;
  v.m[3][0] = -dot(r, position_);
  v.m[3][1] = -dot(u, position_);
  v.m[3][2] = dot(f, position_);
  v.m[3][3] = 1.0f;
  view_ = v;
  view_inv_ = inverse(view_);
  recompute_matrices();
}

void Camera::recompute_matrices() {
  // 透视投影（Vulkan：深度 [0,1]，y 向下为正的 NDC）。
  const float aspect = static_cast<float>(render_w_) / static_cast<float>(render_h_);
  const float t = std::tan(0.5f * deg2rad(cfg_.fov_y_deg));
  Mat4 p{};
  p.m[0][0] = 1.0f / (aspect * t);      // x：y 手性不变
  p.m[1][1] = -1.0f / t;                // y 翻转（Vulkan NDC y 向下）
  const float n = cfg_.near_plane, fm = cfg_.far_plane;
  p.m[2][2] = fm / (n - fm);
  p.m[2][3] = -1.0f;
  p.m[3][2] = (n * fm) / (n - fm);
  p.m[3][3] = 0.0f;
  proj_ = p;
  proj_inv_ = inverse(proj_);
  view_proj_ = mul(proj_, view_);
  view_proj_inv_ = inverse(view_proj_);
  // 抖动：只作为**独立输出**（jitter_px / jitter_ndc）提供给采样器，不改写 view_proj；
  // 主射线 = unproject(NDC + jitter_ndc)。这样同一 view_proj 既可做非抖动参考渲染，
  // 也可做 TAA 抖动渲染（CPU 后端的真值图因此不被污染）。
  // 本帧抖动必须先算：首帧 prev 用「未抖动」的 view_proj，保证静态场景首帧无重投影误差。
  jitter_px_ = halton_jitter(frame_index_);
  jitter_ndc_ = jitter_to_ndc(jitter_px_, render_w_, render_h_);
  // 焦距（mm）：f = sensor_h/2 / tan(fov_y/2)。
  focal_length_mm_ = 0.5f * cfg_.sensor_height_mm / t;
}

float Camera::fov_x_deg() const {
  const float aspect = static_cast<float>(render_w_) / static_cast<float>(render_h_);
  return 2.0f * std::atan(std::tan(0.5f * deg2rad(cfg_.fov_y_deg)) * aspect) / kPi * 180.0f;
}

float Camera::lens_radius_m() const {
  if (cfg_.aperture_mm <= 0.0f) return 0.0f;
  return 0.5f * (focal_length_mm_ / cfg_.aperture_mm) * 0.001f;
}

std::string camera_summary(const Camera& c) {
  char buf[256];
  const Vec3 p = c.position();
  std::snprintf(buf, sizeof(buf),
                "preset=%zu(%s) pos=(%.2f %.2f %.2f) yaw=%.1f pitch=%.1f f=%.1fmm N=%.1f "
                "lens_r=%.4fm focus=%.2fm jitter=(%.3f %.3f)px",
                c.preset_index(),
                std::string(camera_presets()[c.preset_index()].name).c_str(), p.x, p.y, p.z,
                c.yaw() * 180.0 / static_cast<double>(kPi),
                c.pitch() * 180.0 / static_cast<double>(kPi), c.focal_length_mm(),
                c.aperture_f_stop(), c.lens_radius_m(), c.focus_distance_m(), c.jitter_px().x,
                c.jitter_px().y);
  return std::string(buf);
}

}  // namespace vkpt::scene
