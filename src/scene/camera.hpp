// camera.hpp — 第一人称漫游相机 + 3 个评测机位 + Halton(2,3) 抖动 + 上一帧矩阵。
//
// 内置场景相机轨与评测机位定义。
//   * 输入：WASD 平移（相机空间）、Q/E 升降、Shift 加速、鼠标右键拖动看向（窗口层上报
//     mouse_right_down + mouse_dx/dy）、C 循环 3 个预设机位；scroll 调焦距。
//   * 输出（每帧，供 path tracer）：
//       view / proj / view_proj                 当前帧；
//       prev_view_proj / prev_view_proj_inv     上一帧（Motion Vectors / TAA 重投影）；
//       view_proj_inv / proj_inv / view_inv     逆矩阵（屏幕射线重建、命中点反投影）；
//       jitter_px / jitter_ndc                  Halton(2,3) 亚像素抖动（TAA/TAAU）；
//       physical_focal_length_mm / aperture_radius_mm / focus_distance_m  物理景深参数。
//   * 矩阵约定与 scene/math.hpp 一致：列主序、右手、forward = -Z_view、深度 [0,1]（Vulkan）。
//     着色器里 u = NDC.x, v = -NDC.y（Vulkan Y 向下）。
//
// 3 个评测机位（固定，便于截图对比与 CPU/Vulkan 双后端 PSNR 对比）：
//   A. GalleryEye   （回廊内视点，沿 -X 看向拱廊与中庭，宽画幅，日光斜射主光）
//   B. TritonFountain（中庭中央俯视球阵与雕塑，看全 9 只球与反射）
//   C. ArchCorner   （东端柱廊转角，逆光看天窗光柱与拱券剪影）
#pragma once

#include <array>
#include <cstdint>
#include <string>
#include <string_view>

#include "platform/window.hpp"  // vkpt::InputState / vkpt::Key
#include "scene/math.hpp"

namespace vkpt::scene {

// Halton(基 b) 第 index 项；index 从 1 开始（0 项 = 0）。
double halton(size_t index, uint32_t base);
// Halton(2,3) 亚像素偏移：按 frame_index 取第 (frame_index % 64 + 1) 项，
// 返回像素单位偏移 ∈ [-0.5, 0.5)^2（以 (x,y) = +0.5 为原点）。
Vec2 halton_jitter(size_t frame_index);
// 把像素偏移映射到 NDC（考虑渲染分辨率、Y 向下翻转）。
Vec2 jitter_to_ndc(Vec2 jitter_px, uint32_t render_w, uint32_t render_h);

struct CameraPose {
  Vec3 position;
  float yaw;          // 弧度：0 = 朝 -Z，绕 +Y 正向旋转（右手）
  float pitch;        // 弧度：正 = 抬头（朝 +Y）
  std::string_view name;
};

// 3 个预设评测机位（建议渲染分辨率 1920x1080）。
constexpr size_t kCameraPresetCount = 3;
const std::array<CameraPose, kCameraPresetCount>& camera_presets();

struct CameraConfig {
  float fov_y_deg = 45.0f;
  float near_plane = 0.05f;
  float far_plane = 100.0f;
  float sensor_height_mm = 24.0f;   // 全画幅高度（36x24）
  float aperture_mm = 8.0f;         // 光圈直径 mm → r = f/(2N)（N = 8 时）
  float focus_distance_m = 4.0f;    // 对焦距离（可由 set_focus 更新，默认 4m）
  float move_speed = 3.0f;          // m/s
  float sprint_multiplier = 4.0f;   // Shift 加速
  float mouse_sensitivity = 0.0022f;  // rad / 像素
  float zoom_scroll_step = 0.05f;   // 每格滚轮：焦距乘 (1 - step)
  float min_fov_y_deg = 10.0f;
  float max_fov_y_deg = 100.0f;
  bool  smooth_preset_transition = false;  // 机位切换瞬时（评测机位必须可复现）
};

class Camera {
 public:
  // 初始化到第 0 个预设机位并更新矩阵（首帧 prev = 当前）。
  void init(const CameraConfig& cfg = CameraConfig{});
  // 切换到第 index 个预设机位（0..2），立即更新矩阵并把 prev 置为当前（不产生运动矢量）。
  void set_preset(size_t index);
  size_t preset_index() const { return preset_index_; }

  // 每帧调用一次：消费输入（可为 nullptr，表示无输入/脚本驱动），推进相机并更新矩阵。
  //   dt_seconds：帧间隔（nullptr 输入时用它做无操作推进）
  void update(const vkpt::InputState* input, float dt_seconds);
  // 无输入的直接位姿设置（脚本/截图工具/CPU 后端联调用）。
  void set_pose(const CameraPose& pose);
  // 外部驱动的相机参数（T4c 成片轨迹 / T9 CameraController）：只应用位姿与 FOV，
  // 不消费 InputState。jump=true 时把 prev 置为当前（不平滑），否则保留运动矢量。
  void update_pose(const CameraPose& pose, float fov_y_deg, bool jump, float dt_seconds);
  void set_fov_y_deg(float deg);
  // 渲染分辨率变化时调用（抖动的 NDC 换算依赖它）。
  void set_render_extent(uint32_t width, uint32_t height);
  void set_aperture(float aperture_mm);
  void set_focus_distance(float meters);

  // ---- 输出（每帧 update 后有效）
  Mat4 view() const { return view_; }
  Mat4 proj() const { return proj_; }
  Mat4 view_proj() const { return view_proj_; }
  Mat4 view_inv() const { return view_inv_; }
  Mat4 proj_inv() const { return proj_inv_; }
  Mat4 view_proj_inv() const { return view_proj_inv_; }
  Mat4 prev_view_proj() const { return prev_view_proj_; }
  // 注意：view_proj 本身**不含**抖动；主射线 = unproject(NDC + jitter_ndc)。
  // prev_view_proj 在每次 update 时取上一帧 view_proj（首帧 = 当前帧）。
  Mat4 prev_view_proj_inv() const { return prev_view_proj_inv_; }
  Vec2 jitter_px() const { return jitter_px_; }
  Vec2 jitter_ndc() const { return jitter_ndc_; }
  size_t frame_index() const { return frame_index_; }

  Vec3 position() const { return position_; }
  float yaw() const { return yaw_; }
  float pitch() const { return pitch_; }
  Vec3 forward() const;
  Vec3 right() const;
  Vec3 up() const;

  // ---- 物理相机参数（DOF）
  float fov_y_deg() const { return cfg_.fov_y_deg; }
  float fov_x_deg() const;
  float focal_length_mm() const { return focal_length_mm_; }
  float aperture_radius_mm() const { return 0.5f * cfg_.aperture_mm; }
  float aperture_f_stop() const { return cfg_.aperture_mm > 0.0f ? focal_length_mm_ / cfg_.aperture_mm : 0.0f; }
  // 薄透镜采样半径（透镜平面，世界单位 = 米）：(f/N)/2，f 由竖直 FOV 与传感器高度推出。
  float lens_radius_m() const;
  float focus_distance_m() const { return cfg_.focus_distance_m; }
  const CameraConfig& config() const { return cfg_; }

 private:
  void recompute_matrices();
  void apply_look();
  // 矩阵更新后由 update() 调用：滚动 prev 并推进 frame_index。
  void advance_frame();

  CameraConfig cfg_{};
  Vec3 position_{0.0f, 1.6f, 0.0f};
  float yaw_ = 0.0f;
  float pitch_ = 0.0f;
  size_t preset_index_ = 0;

  Mat4 view_{}, proj_{}, view_proj_{}, view_inv_{}, proj_inv_{}, view_proj_inv_{};
  Mat4 prev_view_proj_{}, prev_view_proj_inv_{};
  Vec2 jitter_px_{}, jitter_ndc_{};
  size_t frame_index_ = 0;
  uint32_t render_w_ = 1920, render_h_ = 1080;
  float focal_length_mm_ = 24.0f;
  bool first_frame_ = true;
};

std::string camera_summary(const Camera& camera);  // 一行摘要（日志/HUD 用）

}  // namespace vkpt::scene
