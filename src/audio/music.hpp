#pragma once
// music.hpp — 连续主时钟音频播放器（winmm waveOut / macOS AudioQueue / Linux stub）。
// 音频独立线程持续喂声卡且运行期绝不回拉 reset，始终由音频作唯一主时钟，
// 渲染主循环无条件对齐 position_sec()（显卡慢时自然丢帧追上音频，零音频卡顿）。
#include <atomic>
#include <cstdint>
#include <mutex>
#include <string>
#include <vector>

namespace vkpt::audio {

class MusicPlayer {
 public:
  // 解 RIFF PCM s16 wav；win 另开 waveOut + 高优先级推送线程。失败返回 false（main 降级静音）。
  bool init(const std::string& wav_path, double start_time_sec = 0.0);
  // 记录渲染侧时间轴游标（诊断用途；音频作为主时钟不再反向拉回回退）。
  void set_sync_target(float t_sec);
  void set_loop(bool enabled) { loop_.store(enabled); }
  void shutdown();
  bool ready() const { return ready_; }
  const char* backend() const { return backend_; }
  double duration_sec() const { return duration_sec_; }
  // 唯一主时钟：返回当前音频真实播放位置（秒，Win32 带亚毫秒 PLL 平滑插值，循环模式下自动无缝 fmod 回绕）；
  // 无音频线程时恒 0 ⇒ 调用方降级 wall-clock dt 推进。
  float position_sec() const;

 private:
  bool load_wav(const std::string& path);
  std::vector<uint8_t> pcm_;
  uint32_t sample_rate_ = 44100;
  uint16_t channels_ = 2;
  uint32_t block_align_ = 4;  // 字节/帧 = channels * bits/8
  bool ready_ = false;
  const char* backend_ = "off";
  double start_time_sec_ = 0.0;
  double duration_sec_ = 0.0;
  std::atomic<bool> loop_{true};
  std::atomic<float> pos_sec_{0.0f};
#ifdef _WIN32
  void push_loop();            // worker：无锁连续 chunk 排队（仅 win）
  void* wave_out_ = nullptr;   // HWAVEOUT
  void* thread_ = nullptr;     // HANDLE（推送线程）
  std::atomic<bool> running_{false};
  std::atomic<float> target_{0.0f};
  mutable std::mutex clock_mu_;
  double anchor_audio_sec_ = 0.0;
  int64_t anchor_steady_ns_ = 0;
  bool anchor_valid_ = false;
#elif defined(__APPLE__)
  void refill_buffer(void* aq_ref, void* buf_ref);
  void* aq_ = nullptr;         // AudioQueueRef
  void* bufs_[4] = {};         // AudioQueueBufferRef[4]
  uint32_t read_frame_ = 0;
  uint32_t total_frames_ = 0;
  double origin_sec_ = 0.0;
  std::atomic<bool> running_{false};
  std::atomic<float> target_{0.0f};
#endif
};

}  // namespace vkpt::audio