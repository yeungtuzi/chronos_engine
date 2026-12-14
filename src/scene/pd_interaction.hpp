// pd_interaction.hpp — Interaction scope controllers for Pipe Dream:
//   1. Timeline          : 204.0686 s timeline with loop toggle (L key) & pause, syncs anim & events
//   2. CameraController  : seamless Cinematic <-> User orbit around scene center, hard room-bounds clamping
//   3. QualitySwitch     : 1/2/3 preset switching with dirty-flag resource rebuild (no process restart)
#pragma once

#include "core/quality_preset.hpp"
#include "cpu/cpu_renderer.hpp"
#include "platform/window.hpp"
#include "scene/math.hpp"
#include "scene/pd_asset.hpp"
#include "shared/material.hpp"

#include <cstdint>
#include <vector>

namespace vkpt::scene {

// ============================================================ 1. Timeline
class Timeline {
 public:
  static constexpr double kDefaultDurationSec = 204.0686;
  static constexpr double kDefaultFps = 30.0;
  static constexpr uint32_t kDefaultFrameCount = 6123u;
  static constexpr uint32_t kSceneFrameStart = 301u;

  void init(double initial_time_sec = 0.0, bool loop_enabled = true,
            double duration_sec = kDefaultDurationSec, double fps = kDefaultFps,
            uint32_t frame_count = kDefaultFrameCount);

  void advance(double dt_sec);
  void set_time(double time_sec);

  void set_loop(bool enabled) { loop_enabled_ = enabled; }
  bool toggle_loop() {
    loop_enabled_ = !loop_enabled_;
    return loop_enabled_;
  }
  bool loop_enabled() const { return loop_enabled_; }

  void set_paused(bool paused) { paused_ = paused; }
  bool toggle_paused() {
    paused_ = !paused_;
    return paused_;
  }
  bool paused() const { return paused_; }

  double time_sec() const { return time_sec_; }
  float frame_f() const;
  uint32_t frame_index() const;
  uint32_t scene_frame() const { return kSceneFrameStart + frame_index(); }
  bool wrapped_last_step() const { return wrapped_last_; }
  bool at_end() const { return !loop_enabled_ && time_sec_ >= duration_sec_ - 1e-6; }

  std::vector<const PdNoteEvent*> collect_triggered_events(const std::vector<PdNoteEvent>& events,
                                                           double prev_time_sec) const;

 private:
  double time_sec_ = 0.0;
  double duration_sec_ = kDefaultDurationSec;
  double fps_ = kDefaultFps;
  uint32_t frame_count_ = kDefaultFrameCount;
  bool loop_enabled_ = true;
  bool paused_ = false;
  bool wrapped_last_ = false;
};

// ============================================================ 2. CameraController
class CameraController {
 public:
  enum class Mode : uint8_t { Cinematic = 0, User = 1 };

  static constexpr float kDampingTauSec = 0.080f;  // ~80 ms damping
  static constexpr float kMinFocalMm = 22.0f;
  static constexpr float kMaxFocalMm = 85.0f;
  static constexpr float kSensorHeightMm = 24.0f;
  static constexpr float kMaxPitchRad = 80.0f * (kPi / 180.0f);
  static constexpr float kMinOrbitDistM = 0.35f;
  static constexpr float kMaxOrbitDistM = 2.40f;
  // Minimum clearance from all 6 room shell walls/floor/ceiling (near plane is 0.02 m in User mode).
  static constexpr float kRoomMarginM = 0.16f;
  static constexpr float kCenterMarginM = 0.35f;

  void init(Mode initial_mode, const CameraTrack& track, float initial_frame_f,
            uint32_t render_w, uint32_t render_h);

  void set_render_extent(uint32_t width, uint32_t height);

  // Orbit drag (left mouse button): rotates around locked scene center without shifting pivot.
  void on_mouse_drag(float dx_px, float dy_px);
  // Zoom scroll wheel: adjusts equivalent focal length in [22, 85] mm (damped).
  void on_scroll(float scroll_delta);
  // Pan (right mouse button): translates center inside inner safe box.
  void on_pan(float dx_px, float dy_px);
  // R key: return to Cinematic track.
  void reset_to_cinematic();
  void process_input(const vkpt::InputState& input);

  // Advance camera state for current animation frame & dt; updates matrices and prev_view_proj.
  void update(const CameraTrack& track, float frame_f, float dt_sec);
  // Instant jump to a frame with zero motion vector (prev_view_proj == view_proj).
  void snap_to_frame(const CameraTrack& track, float frame_f);

  Mode mode() const { return mode_; }
  bool cut_occurred() const { return cut_occurred_; }

  Vec3 position() const { return cur_pos_; }
  Vec3 target() const { return cur_target_; }
  Vec3 forward() const { return cur_fwd_; }
  Vec3 right() const { return cur_right_; }
  Vec3 up() const { return cur_up_; }
  float fov_y_deg() const { return cur_fov_y_deg_; }
  float focal_length_mm() const { return cur_focal_mm_; }
  float near_plane() const { return near_plane_; }
  float far_plane() const { return far_plane_; }
  float focus_distance_m() const { return focus_dist_; }
  float lens_radius_m() const { return lens_radius_m_; }

  Mat4 view() const { return view_; }
  Mat4 proj() const { return proj_; }
  Mat4 view_proj() const { return view_proj_; }
  Mat4 view_proj_inv() const { return view_proj_inv_; }
  Mat4 prev_view_proj() const { return prev_view_proj_; }

  shared::CameraParams to_shared_camera() const;

  void set_room_bounds(const Vec3& lo, const Vec3& hi);
  Vec3 scene_center() const;
  Vec3 orbit_center() const { return cur_orbit_center_; }
  Vec3 target_orbit_center() const { return target_orbit_center_; }
  Vec3 cam_pos() const { return cur_pos_; }
  Vec3 safe_box_min() const;
  Vec3 safe_box_max() const;

 private:
  void seed_user_from_pose(const Vec3& pos, const Vec3& fwd, float focal_mm);
  Vec3 clamp_center_to_box(const Vec3& c) const;
  Vec3 clamp_pos_to_safe_box(const Vec3& p) const;
  float max_dist_in_safe_box(const Vec3& origin, const Vec3& unit_dir) const;
  Vec3 unit_offset_dir(float yaw, float pitch) const;
  void recompute_matrices();

  Mode mode_ = Mode::Cinematic;
  uint32_t render_w_ = 1920;
  uint32_t render_h_ = 1080;

  Vec3 room_min_{-3.106f, 0.098f, -0.481f};
  Vec3 room_max_{0.781f, 2.319f, 2.629f};
  bool has_room_bounds_ = true;

  Vec3 target_orbit_center_{-1.1625f, 1.2085f, 1.074f};
  Vec3 cur_orbit_center_{-1.1625f, 1.2085f, 1.074f};
  float target_yaw_ = 0.0f;
  float target_pitch_ = 0.0f;
  float target_distance_ = 1.5f;
  float target_focal_mm_ = 35.0f;

  float cur_yaw_ = 0.0f;
  float cur_pitch_ = 0.0f;
  float cur_distance_ = 1.5f;
  float cur_focal_mm_ = 35.0f;

  Vec3 cur_pos_{0.0f, 1.0f, 2.0f};
  Vec3 cur_target_{-1.1625f, 1.2085f, 1.074f};
  Vec3 cur_fwd_{0.0f, 0.0f, -1.0f};
  Vec3 cur_right_{1.0f, 0.0f, 0.0f};
  Vec3 cur_up_{0.0f, 1.0f, 0.0f};
  float cur_fov_y_deg_ = 20.11f;
  float near_plane_ = 0.01f;
  float far_plane_ = 50.0f;
  float focus_dist_ = 3.0f;
  float lens_radius_m_ = 0.0f;

  float prev_frame_f_ = 0.0f;
  bool first_update_ = true;
  bool cut_occurred_ = false;

  Mat4 view_{}, proj_{}, view_proj_{}, view_proj_inv_{}, prev_view_proj_{};
};

// ============================================================ 3. QualitySwitch
class QualitySwitch {
 public:
  explicit QualitySwitch(core::QualityPresetManager* mgr = nullptr) : mgr_(mgr) {}

  void bind(core::QualityPresetManager* mgr) { mgr_ = mgr; }

  bool select(core::QualityLevel level);
  bool handle_input(const vkpt::InputState& input);
  bool apply_cpu(cpu::CpuRenderer& renderer);
  uint32_t consume_dirty();

  core::QualityLevel level() const {
    return mgr_ ? mgr_->level() : core::QualityLevel::Medium;
  }

 private:
  core::QualityPresetManager* mgr_ = nullptr;
};

}  // namespace vkpt::scene
