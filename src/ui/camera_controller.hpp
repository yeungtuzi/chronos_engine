// camera_controller.hpp — T9 相机接口层：cinematic 成片机位 ↔ 用户 orbit/zoom 接管。
//
// 用户可操作面（与 T4c pd_asset 成片机位轨迹对接前的接口约定）：
//   * 默认 cinematic：每帧由外部的成片轨迹（T4c pd_asset；未接入时用现有
//     scene::Camera 预设机位）给出 CameraPose + FOV；
//   * 左键拖拽 ⇒ 立即接管（orbit：yaw/pitch，pitch 夹 ±85°），约 80 ms 阻尼；
//   * 滚轮 ⇒ zoom（改 FOV，夹在 [min_fov, max_fov]），拖拽与缩放都不打断时间轴；
//   * R ⇒ 回到 cinematic 并平滑回位。
// 本类不依赖 Vulkan，CPU 与 Vulkan 两条后端共用。
#pragma once

#include "platform/window.hpp"
#include "scene/camera.hpp"

#include <cstdint>

namespace vkpt::ui {

struct CameraControllerConfig {
  float orbit_sensitivity_rad_per_px = 0.0045f;
  float pitch_limit_deg = 85.0f;
  float zoom_scroll_step = 0.08f;   // 每格滚轮：fov *= (1 - step)
  float min_fov_deg = 15.0f;
  float max_fov_deg = 90.0f;
  float damping_tau_s = 0.08f;      // 80 ms 阻尼
  float cinematic_fov_deg = 45.0f;
};

struct CameraOutput {
  float yaw = 0.0f;
  float pitch = 0.0f;
  float fov_deg = 45.0f;
};

class CameraController {
 public:
  void init(const scene::CameraPose& cinematic, const CameraControllerConfig& cfg = {});

  // 每帧调用：cinematic_in 为成片轨迹当前时刻的机位（T4c 接入点）。
  // 返回本帧应按哪个机位渲染；jump=true 表示应当作镜头切换（prev 置当前，避免拖影）。
  CameraOutput update(const scene::CameraPose& cinematic_in, const InputState& input,
                      float dt_seconds);

  bool user_owned() const { return user_owned_; }
  void request_cinematic() { user_owned_ = false; }
  const CameraControllerConfig& config() const { return cfg_; }

 private:
  CameraControllerConfig cfg_{};
  scene::CameraPose cinematic_{};
  bool user_owned_ = false;
  CameraOutput current_{};
  float target_yaw_ = 0.0f;
  float target_pitch_ = 0.0f;
  float target_fov_ = 45.0f;
};

}  // namespace vkpt::ui
