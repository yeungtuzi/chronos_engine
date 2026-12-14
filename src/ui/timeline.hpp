// timeline.hpp — T9 成片时间轴：0 → 204.0686 s，循环 / 停在最后一帧。
//
// 数据来源约定（T4c pd_asset 落地后直接接 sample 接口）：
//   * 机位轨迹：pd_asset 给出的每帧 CameraPose（cinematic 模式）；
//   * 动画采样：场景实例变换 = pd_asset 在 t 时刻的采样结果。
// 在 pd_asset 落地前，本类只负责时间推进与循环语义；机位仍取自现有
// scene::Camera 预设（3 个评测机位按 3 段等分轮播作为演示轨迹）。
#pragma once

#include <cmath>
#include <cstdint>

namespace vkpt::ui {

constexpr double kPdTotalSeconds = 204.0686;  // Pipe Dream realtime 成片时长

class Timeline {
 public:
  void init(double total_seconds = kPdTotalSeconds, bool loop = true) {
    total_ = total_seconds > 0.0 ? total_seconds : kPdTotalSeconds;
    loop_ = loop;
    t_ = 0.0;
    paused_ = false;
    loop_count_ = 0;
  }

  // 推进 dt；关循环时停在最后一帧（返回 false）。
  void advance(double dt_seconds) {
    if (dt_seconds > 0.0) last_dt_ = dt_seconds;
    if (paused_) return;
    t_ += dt_seconds;
    if (t_ >= total_) {
      if (loop_) {
        // 204.0686 s 回绕：保留余量，保证采样连续。
        t_ = (total_ > 1e-9) ? std::fmod(t_, total_) : 0.0;
        ++loop_count_;
      } else {
        t_ = total_;
        paused_ = true;
      }
    }
  }

  // 滑条拖拽（HUD 上不提供，留给脚本/录制器）：不打断循环状态。
  void seek(double t) { t_ = (t < 0.0) ? 0.0 : (t > total_ ? total_ : t); }

  void toggle_loop() {
    loop_ = !loop_;
    if (loop_ && paused_) {  // 重新打开循环后从末尾续播
      paused_ = false;
      t_ = 0.0;
    }
  }
  void set_loop(bool v) { loop_ = v; }
  void toggle_pause() { paused_ = !paused_; }

  double time() const { return t_; }
  double total() const { return total_; }
  double progress() const { return total_ > 1e-9 ? t_ / total_ : 0.0; }
  double last_dt() const { return last_dt_; }
  bool loop() const { return loop_; }
  bool paused() const { return paused_; }
  bool finished() const { return paused_ && t_ >= total_ - 1e-9; }
  uint64_t loops() const { return loop_count_; }

  // 机位分段编号（pd_asset 前的演示轨迹：3 个评测机位等分整个时长）。
  uint32_t shot_index() const {
    const double seg = total_ / 3.0;
    const uint32_t i = static_cast<uint32_t>(t_ / seg);
    return i > 2u ? 2u : i;
  }

 private:
  double total_ = kPdTotalSeconds;
  double t_ = 0.0;
  double last_dt_ = 1.0 / 60.0;
  bool loop_ = true;
  bool paused_ = false;
  uint64_t loop_count_ = 0;
};

}  // namespace vkpt::ui
