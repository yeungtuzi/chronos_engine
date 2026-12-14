#include "scene/pd_interaction.hpp"

#include "scene/camera.hpp"

#include <algorithm>
#include <cmath>

namespace vkpt::scene {
namespace {

float focal_mm_to_fov_y_deg(float focal_mm, float sensor_h_mm) {
  return 2.0f * std::atan(sensor_h_mm / (2.0f * std::max(1.0f, focal_mm))) * (180.0f / kPi);
}

float fov_y_deg_to_focal_mm(float fov_y_deg, float sensor_h_mm) {
  const float t = std::tan(0.5f * deg2rad(clampf(fov_y_deg, 5.0f, 120.0f)));
  return sensor_h_mm / (2.0f * std::max(1e-4f, t));
}

Mat4 make_view_matrix(const Vec3& eye, const Vec3& fwd, const Vec3& up_hint) {
  const Vec3 f = normalize(fwd);
  Vec3 r = cross(f, up_hint);
  if (length(r) < 1e-5f) {
    r = cross(f, {0.0f, 0.0f, 1.0f});
  }
  r = normalize(r);
  const Vec3 u = normalize(cross(r, f));

  Mat4 m{};
  m.m[0][0] = r.x;
  m.m[1][0] = r.y;
  m.m[2][0] = r.z;
  m.m[3][0] = -dot(r, eye);

  m.m[0][1] = u.x;
  m.m[1][1] = u.y;
  m.m[2][1] = u.z;
  m.m[3][1] = -dot(u, eye);

  m.m[0][2] = -f.x;
  m.m[1][2] = -f.y;
  m.m[2][2] = -f.z;
  m.m[3][2] = dot(f, eye);

  m.m[0][3] = 0.0f;
  m.m[1][3] = 0.0f;
  m.m[2][3] = 0.0f;
  m.m[3][3] = 1.0f;
  return m;
}

// Vulkan [0,1] depth, Y-down in clip/NDC consistent with Camera::proj
Mat4 make_proj_matrix(float fov_y_deg, float aspect, float near_p, float far_p) {
  const float f = 1.0f / std::tan(0.5f * deg2rad(fov_y_deg));
  Mat4 p{};
  std::fill(&p.m[0][0], &p.m[0][0] + 16, 0.0f);
  p.m[0][0] = f / std::max(1e-4f, aspect);
  p.m[1][1] = -f;  // Vulkan Y down
  p.m[2][2] = far_p / (near_p - far_p);
  p.m[2][3] = -1.0f;
  p.m[3][2] = (far_p * near_p) / (near_p - far_p);
  return p;
}

}  // namespace

// ============================================================ Timeline
void Timeline::init(double initial_time_sec, bool loop_enabled, double duration_sec, double fps,
                    uint32_t frame_count) {
  duration_sec_ = std::max(0.1, duration_sec);
  fps_ = std::max(1.0, fps);
  frame_count_ = std::max(1u, frame_count);
  loop_enabled_ = loop_enabled;
  paused_ = false;
  wrapped_last_ = false;
  set_time(initial_time_sec);
}

void Timeline::set_time(double time_sec) {
  if (loop_enabled_) {
    double t = std::fmod(time_sec, duration_sec_);
    if (t < 0.0) t += duration_sec_;
    time_sec_ = t;
  } else {
    time_sec_ = std::clamp(time_sec, 0.0, duration_sec_);
  }
}

void Timeline::advance(double dt_sec) {
  wrapped_last_ = false;
  if (paused_ || dt_sec <= 0.0) return;
  const double next_t = time_sec_ + dt_sec;
  if (loop_enabled_) {
    if (next_t >= duration_sec_) {
      wrapped_last_ = true;
      time_sec_ = std::fmod(next_t, duration_sec_);
    } else {
      time_sec_ = next_t;
    }
  } else {
    time_sec_ = std::min(next_t, duration_sec_);
  }
}

float Timeline::frame_f() const {
  const double max_f = static_cast<double>(frame_count_ - 1u);
  return static_cast<float>(std::clamp(time_sec_ * fps_, 0.0, max_f));
}

uint32_t Timeline::frame_index() const {
  const int idx = static_cast<int>(std::floor(frame_f() + 0.5f));
  return static_cast<uint32_t>(std::clamp(idx, 0, static_cast<int>(frame_count_ - 1u)));
}

std::vector<const PdNoteEvent*> Timeline::collect_triggered_events(
    const std::vector<PdNoteEvent>& events, double prev_time_sec) const {
  std::vector<const PdNoteEvent*> out;
  if (events.empty()) return out;
  if (wrapped_last_) {
    for (const auto& e : events) {
      if (e.time_sec > prev_time_sec || e.time_sec <= time_sec_) {
        out.push_back(&e);
      }
    }
  } else if (time_sec_ > prev_time_sec) {
    for (const auto& e : events) {
      if (e.time_sec > prev_time_sec && e.time_sec <= time_sec_) {
        out.push_back(&e);
      }
    }
  }
  return out;
}

// ============================================================ CameraController
void CameraController::init(Mode initial_mode, const CameraTrack& track, float initial_frame_f,
                            uint32_t render_w, uint32_t render_h) {
  mode_ = initial_mode;
  render_w_ = std::max(1u, render_w);
  render_h_ = std::max(1u, render_h);
  prev_frame_f_ = initial_frame_f;
  first_update_ = true;
  cut_occurred_ = false;

  const PdCameraFrame cf = track.sample(initial_frame_f);
  const Mat4 rot = mat4_from_trs({0, 0, 0}, {cf.quat[0], cf.quat[1], cf.quat[2], cf.quat[3]}, {1, 1, 1});
  const Vec3 fwd = normalize(transform_direction(rot, {0.0f, 0.0f, -1.0f}));
  const Vec3 up = normalize(transform_direction(rot, {0.0f, 1.0f, 0.0f}));

  cur_pos_ = {cf.pos[0], cf.pos[1], cf.pos[2]};
  cur_fwd_ = fwd;
  cur_up_ = up;
  cur_right_ = normalize(cross(cur_fwd_, cur_up_));
  cur_fov_y_deg_ = cf.fov_y_deg > 1.0f ? cf.fov_y_deg : 20.11f;
  near_plane_ = std::max(0.01f, cf.near_plane);
  far_plane_ = std::max(50.0f, cf.far_plane);
  focus_dist_ = std::max(1.0f, cf.focus_dist);
  cur_target_ = cur_pos_ + cur_fwd_ * focus_dist_;

  const float init_focal = clampf(fov_y_deg_to_focal_mm(cur_fov_y_deg_, kSensorHeightMm),
                                  kMinFocalMm, kMaxFocalMm);
  seed_user_from_pose(cur_pos_, cur_fwd_, init_focal);

  if (mode_ == Mode::User) {
    target_yaw_ += deg2rad(24.0f);
    target_pitch_ = clampf(target_pitch_ + deg2rad(8.0f), -kMaxPitchRad, kMaxPitchRad);
    const Vec3 u = unit_offset_dir(target_yaw_, target_pitch_);
    target_distance_ = clampf(target_distance_, kMinOrbitDistM,
                              std::min(kMaxOrbitDistM, max_dist_in_safe_box(target_orbit_center_, u)));
    target_focal_mm_ = 32.0f;
    cur_yaw_ = target_yaw_;
    cur_pitch_ = target_pitch_;
    cur_distance_ = target_distance_;
    cur_focal_mm_ = target_focal_mm_;
    cur_fov_y_deg_ = focal_mm_to_fov_y_deg(cur_focal_mm_, kSensorHeightMm);
  }

  update(track, initial_frame_f, 0.0f);
}

void CameraController::set_render_extent(uint32_t width, uint32_t height) {
  render_w_ = std::max(1u, width);
  render_h_ = std::max(1u, height);
}

void CameraController::set_room_bounds(const Vec3& lo, const Vec3& hi) {
  room_min_ = lo;
  room_max_ = hi;
  has_room_bounds_ = (lo.x < hi.x && lo.y < hi.y && lo.z < hi.z);
  const Vec3 c = scene_center();
  target_orbit_center_ = clamp_center_to_box(c);
  cur_orbit_center_ = target_orbit_center_;
  if (mode_ == Mode::User) {
    const Vec3 u = unit_offset_dir(target_yaw_, target_pitch_);
    target_distance_ = clampf(target_distance_, kMinOrbitDistM,
                              std::min(kMaxOrbitDistM, max_dist_in_safe_box(target_orbit_center_, u)));
    cur_distance_ = std::min(cur_distance_, max_dist_in_safe_box(cur_orbit_center_,
                                                                 unit_offset_dir(cur_yaw_, cur_pitch_)));
    cur_pos_ = clamp_pos_to_safe_box(cur_orbit_center_ + unit_offset_dir(cur_yaw_, cur_pitch_) * cur_distance_);
    recompute_matrices();
  }
}

Vec3 CameraController::scene_center() const {
  return Vec3{0.5f * (room_min_.x + room_max_.x),
              0.5f * (room_min_.y + room_max_.y),
              0.5f * (room_min_.z + room_max_.z)};
}

Vec3 CameraController::safe_box_min() const {
  const Vec3 c = scene_center();
  return Vec3{std::min(c.x, room_min_.x + kRoomMarginM),
              std::min(c.y, room_min_.y + kRoomMarginM),
              std::min(c.z, room_min_.z + kRoomMarginM)};
}

Vec3 CameraController::safe_box_max() const {
  const Vec3 c = scene_center();
  return Vec3{std::max(c.x, room_max_.x - kRoomMarginM),
              std::max(c.y, room_max_.y - kRoomMarginM),
              std::max(c.z, room_max_.z - kRoomMarginM)};
}

Vec3 CameraController::clamp_center_to_box(const Vec3& c) const {
  if (!has_room_bounds_) return c;
  const Vec3 mid = scene_center();
  const Vec3 lo{std::min(mid.x, room_min_.x + kCenterMarginM),
                std::min(mid.y, room_min_.y + kCenterMarginM),
                std::min(mid.z, room_min_.z + kCenterMarginM)};
  const Vec3 hi{std::max(mid.x, room_max_.x - kCenterMarginM),
                std::max(mid.y, room_max_.y - kCenterMarginM),
                std::max(mid.z, room_max_.z - kCenterMarginM)};
  return Vec3{clampf(c.x, lo.x, hi.x), clampf(c.y, lo.y, hi.y), clampf(c.z, lo.z, hi.z)};
}

Vec3 CameraController::clamp_pos_to_safe_box(const Vec3& p) const {
  if (!has_room_bounds_) return p;
  const Vec3 lo = safe_box_min();
  const Vec3 hi = safe_box_max();
  return Vec3{clampf(p.x, lo.x, hi.x), clampf(p.y, lo.y, hi.y), clampf(p.z, lo.z, hi.z)};
}

Vec3 CameraController::unit_offset_dir(float yaw, float pitch) const {
  const float cp = std::cos(pitch);
  const float sp = std::sin(pitch);
  const float sy = std::sin(yaw);
  const float cy = std::cos(yaw);
  return Vec3{cp * sy, sp, cp * cy};
}

float CameraController::max_dist_in_safe_box(const Vec3& origin, const Vec3& unit_dir) const {
  if (!has_room_bounds_) return kMaxOrbitDistM;
  const Vec3 bmin = safe_box_min();
  const Vec3 bmax = safe_box_max();
  float t_max = kMaxOrbitDistM;
  const float o[3] = {origin.x, origin.y, origin.z};
  const float d[3] = {unit_dir.x, unit_dir.y, unit_dir.z};
  const float mn[3] = {bmin.x, bmin.y, bmin.z};
  const float mx[3] = {bmax.x, bmax.y, bmax.z};
  for (int k = 0; k < 3; ++k) {
    if (d[k] > 1e-6f) {
      t_max = std::min(t_max, (mx[k] - o[k]) / d[k]);
    } else if (d[k] < -1e-6f) {
      t_max = std::min(t_max, (mn[k] - o[k]) / d[k]);
    }
  }
  return std::max(0.05f, t_max);
}

void CameraController::seed_user_from_pose(const Vec3& pos, const Vec3& /*fwd*/, float focal_mm) {
  // Always lock orbit pivot to scene center (midpoint of closed room interior).
  target_orbit_center_ = clamp_center_to_box(scene_center());
  cur_orbit_center_ = target_orbit_center_;

  const Vec3 offset = pos - target_orbit_center_;
  const float horiz = std::sqrt(offset.x * offset.x + offset.z * offset.z);
  target_yaw_ = (horiz > 1e-5f) ? std::atan2(offset.x, offset.z) : 0.0f;
  target_pitch_ = clampf(std::atan2(offset.y, std::max(1e-5f, horiz)), -kMaxPitchRad, kMaxPitchRad);

  const float raw_dist = std::sqrt(offset.x * offset.x + offset.y * offset.y + offset.z * offset.z);
  const Vec3 u = unit_offset_dir(target_yaw_, target_pitch_);
  const float max_d = std::min(kMaxOrbitDistM, max_dist_in_safe_box(target_orbit_center_, u));
  target_distance_ = clampf(raw_dist, std::min(kMinOrbitDistM, max_d), max_d);
  target_focal_mm_ = clampf(focal_mm, kMinFocalMm, kMaxFocalMm);

  cur_yaw_ = target_yaw_;
  cur_pitch_ = target_pitch_;
  cur_distance_ = target_distance_;
  cur_focal_mm_ = target_focal_mm_;
}

void CameraController::on_mouse_drag(float dx_px, float dy_px) {
  if (std::abs(dx_px) < 1e-4f && std::abs(dy_px) < 1e-4f) return;
  if (mode_ != Mode::User) {
    mode_ = Mode::User;
    seed_user_from_pose(cur_pos_, cur_fwd_,
                        fov_y_deg_to_focal_mm(cur_fov_y_deg_, kSensorHeightMm));
  }
  constexpr float kOrbitSens = 0.0045f;
  target_yaw_ -= dx_px * kOrbitSens;
  target_pitch_ = clampf(target_pitch_ + dy_px * kOrbitSens, -kMaxPitchRad, kMaxPitchRad);
  // Pivot stays strictly locked at target_orbit_center_ during orbit!
}

void CameraController::on_scroll(float scroll_delta) {
  if (std::abs(scroll_delta) < 1e-4f) return;
  if (mode_ != Mode::User) {
    mode_ = Mode::User;
    seed_user_from_pose(cur_pos_, cur_fwd_,
                        fov_y_deg_to_focal_mm(cur_fov_y_deg_, kSensorHeightMm));
  }
  target_focal_mm_ = clampf(target_focal_mm_ * std::pow(1.12f, scroll_delta), kMinFocalMm, kMaxFocalMm);
}

void CameraController::on_pan(float dx_px, float dy_px) {
  const float s = 0.0012f * cur_distance_;
  target_orbit_center_ = clamp_center_to_box(
      target_orbit_center_ - cur_right_ * (dx_px * s) + cur_up_ * (dy_px * s));
}

void CameraController::reset_to_cinematic() {
  mode_ = Mode::Cinematic;
  cut_occurred_ = true;
}

void CameraController::process_input(const vkpt::InputState& input) {
  if (input.was_pressed(vkpt::Key::R)) {
    reset_to_cinematic();
  }
  const double dx = (std::abs(input.left_drag_dx) > 0.0 || std::abs(input.left_drag_dy) > 0.0)
                        ? input.left_drag_dx
                        : (input.mouse_left_down ? input.mouse_dx : 0.0);
  const double dy = (std::abs(input.left_drag_dx) > 0.0 || std::abs(input.left_drag_dy) > 0.0)
                        ? input.left_drag_dy
                        : (input.mouse_left_down ? input.mouse_dy : 0.0);
  if (std::abs(dx) > 0.0 || std::abs(dy) > 0.0) {
    on_mouse_drag(static_cast<float>(dx), static_cast<float>(dy));
  }
  if (input.mouse_right_down &&
      (std::abs(input.mouse_dx) > 0.0 || std::abs(input.mouse_dy) > 0.0)) {
    if (mode_ != Mode::User) {
      mode_ = Mode::User;
      seed_user_from_pose(cur_pos_, cur_fwd_,
                          fov_y_deg_to_focal_mm(cur_fov_y_deg_, kSensorHeightMm));
    }
    on_pan(static_cast<float>(input.mouse_dx), static_cast<float>(input.mouse_dy));
  }
  if (std::abs(input.scroll_delta) > 0.0) {
    on_scroll(static_cast<float>(input.scroll_delta));
  }
}

void CameraController::snap_to_frame(const CameraTrack& track, float frame_f) {
  first_update_ = true;
  update(track, frame_f, 0.0f);
}

void CameraController::update(const CameraTrack& track, float frame_f, float dt_sec) {
  const bool cut = !first_update_ && track.is_cut_between(prev_frame_f_, frame_f);
  cut_occurred_ = cut;
  prev_frame_f_ = frame_f;

  if (mode_ == Mode::Cinematic) {
    const PdCameraFrame cf = track.sample(frame_f);
    const Mat4 rot = mat4_from_trs({0, 0, 0}, {cf.quat[0], cf.quat[1], cf.quat[2], cf.quat[3]}, {1, 1, 1});
    const Vec3 raw_pos{cf.pos[0], cf.pos[1], cf.pos[2]};
    const Vec3 raw_fwd = normalize(transform_direction(rot, {0.0f, 0.0f, -1.0f}));
    const Vec3 raw_up = normalize(transform_direction(rot, {0.0f, 1.0f, 0.0f}));
    const float raw_fov = cf.fov_y_deg > 1.0f ? cf.fov_y_deg : 20.11f;

    cur_pos_ = raw_pos;
    cur_fwd_ = raw_fwd;
    cur_up_ = raw_up;
    cur_right_ = normalize(cross(cur_fwd_, cur_up_));
    cur_fov_y_deg_ = raw_fov;
    cur_focal_mm_ = fov_y_deg_to_focal_mm(cur_fov_y_deg_, kSensorHeightMm);
    near_plane_ = std::max(0.01f, cf.near_plane);
    far_plane_ = std::max(50.0f, cf.far_plane);
    focus_dist_ = std::max(1.0f, cf.focus_dist);
    cur_target_ = cur_pos_ + cur_fwd_ * focus_dist_;
    lens_radius_m_ = (cf.f_stop > 0.1f) ? (0.5f * (cur_focal_mm_ * 0.001f) / cf.f_stop) : 0.0f;
  } else {
    const float alpha = (dt_sec > 0.0f) ? (1.0f - std::exp(-dt_sec / kDampingTauSec)) : 1.0f;
    cur_yaw_ += (target_yaw_ - cur_yaw_) * alpha;
    cur_pitch_ += (target_pitch_ - cur_pitch_) * alpha;
    cur_distance_ += (target_distance_ - cur_distance_) * alpha;
    cur_focal_mm_ += (target_focal_mm_ - cur_focal_mm_) * alpha;
    cur_orbit_center_ = clamp_center_to_box(
        cur_orbit_center_ + (target_orbit_center_ - cur_orbit_center_) * alpha);
    cur_fov_y_deg_ = focal_mm_to_fov_y_deg(cur_focal_mm_, kSensorHeightMm);

    const Vec3 u = unit_offset_dir(cur_yaw_, cur_pitch_);
    const float max_d = max_dist_in_safe_box(cur_orbit_center_, u);
    const float eff_d = std::min(cur_distance_, max_d);
    cur_target_ = cur_orbit_center_;
    cur_pos_ = clamp_pos_to_safe_box(cur_orbit_center_ + u * eff_d);

    Vec3 to_ctr = cur_target_ - cur_pos_;
    if (length(to_ctr) < 1e-4f) {
      to_ctr = Vec3{-u.x, -u.y, -u.z};
    }
    cur_fwd_ = normalize(to_ctr);
    cur_right_ = cross(cur_fwd_, {0.0f, 1.0f, 0.0f});
    if (length(cur_right_) < 1e-4f) {
      cur_right_ = cross(cur_fwd_, {0.0f, 0.0f, 1.0f});
    }
    cur_right_ = normalize(cur_right_);
    cur_up_ = normalize(cross(cur_right_, cur_fwd_));
    near_plane_ = 0.02f;
    far_plane_ = 50.0f;
    focus_dist_ = std::max(0.25f, length(cur_target_ - cur_pos_));
    lens_radius_m_ = 0.003f;
  }

  recompute_matrices();
  if (first_update_ || cut) {
    prev_view_proj_ = view_proj_;
  }
  first_update_ = false;
}

void CameraController::recompute_matrices() {
  prev_view_proj_ = view_proj_;
  view_ = make_view_matrix(cur_pos_, cur_fwd_, cur_up_);
  const float aspect = static_cast<float>(render_w_) / static_cast<float>(std::max(1u, render_h_));
  proj_ = make_proj_matrix(cur_fov_y_deg_, aspect, near_plane_, far_plane_);
  view_proj_ = mul(proj_, view_);
  view_proj_inv_ = inverse(view_proj_);
}

shared::CameraParams CameraController::to_shared_camera() const {
  shared::CameraParams cp{};
  cp.position = {cur_pos_.x, cur_pos_.y, cur_pos_.z};
  cp.look_at = {cur_target_.x, cur_target_.y, cur_target_.z};
  cp.world_up = {cur_up_.x, cur_up_.y, cur_up_.z};
  cp.fov_y_deg = cur_fov_y_deg_;
  cp.aperture = lens_radius_m_;
  cp.focus_dist = focus_dist_;
  return cp;
}

// ============================================================ QualitySwitch
bool QualitySwitch::select(core::QualityLevel level) {
  if (!mgr_) return false;
  const uint32_t dirty = mgr_->set_level(level);
  return dirty != core::kDirtyNone;
}

bool QualitySwitch::handle_input(const vkpt::InputState& input) {
  if (input.was_pressed(vkpt::Key::Key1)) return select(core::QualityLevel::Low);
  if (input.was_pressed(vkpt::Key::Key2)) return select(core::QualityLevel::Medium);
  if (input.was_pressed(vkpt::Key::Key3)) return select(core::QualityLevel::High);
  return false;
}

bool QualitySwitch::apply_cpu(cpu::CpuRenderer& renderer) {
  if (!mgr_) return false;
  const uint32_t dirty = mgr_->consume_dirty();
  if (dirty == core::kDirtyNone) return false;
  renderer.reconfigure_quality(mgr_->current(), mgr_->level());
  return true;
}

uint32_t QualitySwitch::consume_dirty() {
  if (!mgr_) return core::kDirtyNone;
  return mgr_->consume_dirty();
}

}  // namespace vkpt::scene
