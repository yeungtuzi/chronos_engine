#include "ui/camera_controller.hpp"

#include <algorithm>
#include <cmath>

namespace vkpt::ui {
namespace {
constexpr float kPi = 3.14159265358979323846f;
}

void CameraController::init(const scene::CameraPose& cinematic, const CameraControllerConfig& cfg) {
  cfg_ = cfg;
  cinematic_ = cinematic;
  user_owned_ = false;
  current_.yaw = cinematic.yaw;
  current_.pitch = cinematic.pitch;
  current_.fov_deg = cfg_.cinematic_fov_deg;
  target_yaw_ = current_.yaw;
  target_pitch_ = current_.pitch;
  target_fov_ = current_.fov_deg;
}

CameraOutput CameraController::update(const scene::CameraPose& cinematic_in, const InputState& input,
                                      float dt_seconds) {
  cinematic_ = cinematic_in;
  const float dt = std::clamp(dt_seconds, 0.0f, 0.1f);
  const float limit = cfg_.pitch_limit_deg * kPi / 180.0f;

  // R：交还 cinematic（平滑回位，不做硬切）。
  if (input.was_pressed(Key::R)) {
    user_owned_ = false;
  }

  // 左键拖拽 ⇒ 接管 orbit。拖拽只是相机输入，不触碰时间轴。
  if (input.mouse_left_down && (input.left_drag_dx != 0.0 || input.left_drag_dy != 0.0)) {
    if (!user_owned_) {
      // 接管瞬间以当前 cinematic 姿态为基准，避免跳变。
      target_yaw_ = current_.yaw;
      target_pitch_ = current_.pitch;
      user_owned_ = true;
    }
    target_yaw_ += static_cast<float>(input.left_drag_dx) * cfg_.orbit_sensitivity_rad_per_px;
    target_pitch_ += static_cast<float>(input.left_drag_dy) * cfg_.orbit_sensitivity_rad_per_px;
    target_pitch_ = std::clamp(target_pitch_, -limit, limit);
    if (target_yaw_ > kPi) target_yaw_ -= 2.0f * kPi;
    if (target_yaw_ < -kPi) target_yaw_ += 2.0f * kPi;
  }

  // 滚轮 ⇒ zoom（FOV），两种模式下都生效。
  if (input.scroll_delta != 0.0) {
    target_fov_ *= static_cast<float>(1.0 - input.scroll_delta * cfg_.zoom_scroll_step);
    target_fov_ = std::clamp(target_fov_, cfg_.min_fov_deg, cfg_.max_fov_deg);
  }

  if (user_owned_) {
    // 一阶阻尼：α = dt/(tau+dt)，tau = 80 ms。
    const float alpha = (cfg_.damping_tau_s <= 1e-5f) ? 1.0f
                                                      : dt / (cfg_.damping_tau_s + dt);
    current_.yaw += (target_yaw_ - current_.yaw) * alpha;
    current_.pitch += (target_pitch_ - current_.pitch) * alpha;
    current_.fov_deg += (target_fov_ - current_.fov_deg) * alpha;
    if (std::fabs(std::remainder(target_yaw_ - current_.yaw, 2.0f * kPi)) < 1e-4f) {
      current_.yaw = target_yaw_;
    }
    return current_;
  }

  // cinematic：直接跟随成片轨迹，FOV 阻尼回到档位默认值。
  current_.yaw = cinematic_.yaw;
  current_.pitch = static_cast<float>(cinematic_.pitch);
  const float alpha = (cfg_.damping_tau_s <= 1e-5f) ? 1.0f : dt / (cfg_.damping_tau_s + dt);
  current_.fov_deg += (cfg_.cinematic_fov_deg - current_.fov_deg) * alpha;
  target_yaw_ = current_.yaw;
  target_pitch_ = current_.pitch;
  target_fov_ = current_.fov_deg;
  return current_;
}

}  // namespace vkpt::ui
