#include "audio/music.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#include <mmsystem.h>
#elif defined(__APPLE__)
#include <AudioToolbox/AudioToolbox.h>
#include <mutex>
#else
#include <cstdio>
#endif

namespace vkpt::audio {

namespace {
// RIFF walker：取 "fmt "（PCM tag=1, channels, rate, block_align, bits）与 "data"。
// 非 PCM s16 或块缺失 ⇒ false（main 降级静音）。
struct WavInfo {
  uint16_t channels = 0;
  uint32_t rate = 0;
  uint32_t block_align = 0;
  uint16_t bits = 0;
};
bool parse_fmt(const uint8_t* p, size_t n, WavInfo& w) {
  if (n < 16) return false;
  const uint16_t tag = p[0] | (uint16_t)(p[1] << 8);
  if (tag != 1) return false;  // PCM only
  w.channels = (uint16_t)(p[2] | (uint16_t)(p[3] << 8));
  w.rate = (uint32_t)(p[4] | (uint32_t)(p[5] << 8) | (uint32_t)(p[6] << 16) |
                      (uint32_t)(p[7] << 24));
  w.block_align = (uint32_t)p[12] | ((uint32_t)p[13] << 8);
  w.bits = (uint16_t)(p[14] | (uint16_t)(p[15] << 8));
  return w.channels > 0 && w.rate > 0 && w.bits == 16;
}
}  // namespace

bool MusicPlayer::load_wav(const std::string& path) {
  std::FILE* f = std::fopen(path.c_str(), "rb");
  if (!f) return false;
  std::uint8_t head[12];
  if (std::fread(head, 1, 12, f) != 12) {
    std::fclose(f);
    return false;
  }
  if (std::memcmp(head, "RIFF", 4) != 0 || std::memcmp(head + 8, "WAVE", 4) != 0) {
    std::fclose(f);
    return false;
  }
  WavInfo w{};
  bool have_fmt = false;
  std::vector<uint8_t> data;
  for (;;) {
    std::uint8_t ch[8];
    if (std::fread(ch, 1, 8, f) != 8) break;
    const uint32_t csize = (uint32_t)ch[4] | ((uint32_t)ch[5] << 8) | ((uint32_t)ch[6] << 16) |
                           ((uint32_t)ch[7] << 24);
    std::fprintf(stderr, "[music] chunk '%.4s' sz %u\n", (const char*)ch, csize);
    if (std::memcmp(ch, "fmt ", 4) == 0) {
      std::vector<uint8_t> fmt(csize);
      if (std::fread(fmt.data(), 1, csize, f) != csize) break;
      if (parse_fmt(fmt.data(), csize, w)) have_fmt = true;
    } else if (std::memcmp(ch, "data", 4) == 0) {
      data.resize(csize);
      if (std::fread(data.data(), 1, csize, f) != csize) break;
    } else {
      std::fseek(f, (long)csize, SEEK_CUR);
    }
    if (csize & 1) std::fseek(f, 1, SEEK_CUR);  // RIFF word 对齐
  }
  std::fclose(f);
  if (!have_fmt) std::fprintf(stderr, "[music] fmt chunk missing/bad\n");
  if (data.empty()) std::fprintf(stderr, "[music] data chunk empty\n");
  if (!have_fmt || data.empty()) return false;
  channels_ = w.channels;
  sample_rate_ = w.rate;
  block_align_ = w.block_align ? w.block_align : (uint32_t)(w.channels * 2);
  pcm_ = std::move(data);
  duration_sec_ = (sample_rate_ > 0 && block_align_ > 0)
                      ? static_cast<double>(pcm_.size() / block_align_) /
                            static_cast<double>(sample_rate_)
                      : 0.0;
  return true;
}

bool MusicPlayer::init(const std::string& wav_path, double start_time_sec) {
  ready_ = false;
  backend_ = "off";
  pos_sec_.store(0.0f);
  if (!load_wav(wav_path)) return false;
  start_time_sec_ =
      (duration_sec_ > 1e-6)
          ? std::fmod(std::max(0.0, start_time_sec), duration_sec_)
          : 0.0;
  pos_sec_.store(static_cast<float>(start_time_sec_));
#ifdef _WIN32
  {
    std::lock_guard<std::mutex> lk(clock_mu_);
    anchor_audio_sec_ = start_time_sec_;
    anchor_steady_ns_ = std::chrono::steady_clock::now().time_since_epoch().count();
    anchor_valid_ = false;
  }
  WAVEFORMATEX wfx{};
  wfx.wFormatTag = WAVE_FORMAT_PCM;
  wfx.nChannels = channels_;
  wfx.nSamplesPerSec = sample_rate_;
  wfx.wBitsPerSample = 16;
  wfx.nBlockAlign = block_align_;
  wfx.nAvgBytesPerSec = sample_rate_ * block_align_;
  HWAVEOUT h = nullptr;
  if (waveOutOpen(&h, WAVE_MAPPER, &wfx, 0, 0, CALLBACK_NULL) != MMSYSERR_NOERROR || !h) {
    backend_ = "no-waveout";  // wav 已解但无声卡设备（容器/wine 常见）
    return false;
  }
  wave_out_ = h;
  backend_ = "waveout";
  running_.store(true);
  DWORD tid = 0;
  thread_ = (void*)CreateThread(nullptr, 0,
      +[](void* self) -> DWORD {
        static_cast<MusicPlayer*>(self)->push_loop();
        return 0;
      },
      this, 0, &tid);
  if (thread_) {
    SetThreadPriority((HANDLE)thread_, THREAD_PRIORITY_HIGHEST);
  }
  ready_ = true;
#elif defined(__APPLE__)
  total_frames_ = block_align_ ? static_cast<uint32_t>(pcm_.size() / block_align_) : 0u;
  if (total_frames_ == 0u) {
    backend_ = "no-audioqueue";
    return false;
  }
  AudioStreamBasicDescription fmt{};
  fmt.mSampleRate = static_cast<Float64>(sample_rate_);
  fmt.mFormatID = kAudioFormatLinearPCM;
  fmt.mFormatFlags = kAudioFormatFlagIsSignedInteger | kAudioFormatFlagIsPacked;
  fmt.mBytesPerPacket = block_align_;
  fmt.mFramesPerPacket = 1;
  fmt.mBytesPerFrame = block_align_;
  fmt.mChannelsPerFrame = channels_;
  fmt.mBitsPerChannel = 16;

  AudioQueueRef aq = nullptr;
  auto aq_cb = +[](void* user, AudioQueueRef q, AudioQueueBufferRef buf) {
    static_cast<MusicPlayer*>(user)->refill_buffer(q, buf);
  };
  if (AudioQueueNewOutput(&fmt, aq_cb, this, nullptr, nullptr, 0, &aq) != noErr || !aq) {
    backend_ = "no-audioqueue";
    return false;
  }
  aq_ = aq;
  read_frame_ = static_cast<uint32_t>(start_time_sec_ * static_cast<double>(sample_rate_)) % total_frames_;
  origin_sec_ = start_time_sec_;
  running_.store(true);
  const UInt32 chunk_bytes = std::max<UInt32>(block_align_, (sample_rate_ / 4u) * block_align_);
  for (int i = 0; i < 4; ++i) {
    AudioQueueBufferRef buf = nullptr;
    if (AudioQueueAllocateBuffer(aq, chunk_bytes, &buf) != noErr || !buf) {
      shutdown();
      backend_ = "no-audioqueue";
      return false;
    }
    bufs_[i] = buf;
    refill_buffer(aq, buf);
  }
  if (AudioQueueStart(aq, nullptr) != noErr) {
    shutdown();
    backend_ = "no-audioqueue";
    return false;
  }
  backend_ = "coreaudio";
  ready_ = true;
#else
  backend_ = "stub";
  ready_ = true;
#endif
  return true;
}

void MusicPlayer::set_sync_target(float t_sec) {
#ifdef _WIN32
  target_.store(t_sec);
#elif defined(__APPLE__)
  target_.store(t_sec);
  if (!ready_ || !aq_ || total_frames_ == 0u) return;
  AudioQueueRef aq = static_cast<AudioQueueRef>(aq_);
  AudioTimeStamp ts{};
  if (AudioQueueGetCurrentTime(aq, nullptr, &ts, nullptr) == noErr) {
    const double dur = static_cast<double>(total_frames_) / static_cast<double>(sample_rate_);
    const double raw_sec = origin_sec_ + std::max(0.0, ts.mSampleTime) / static_cast<double>(sample_rate_);
    const double played = loop_.load() ? std::fmod(raw_sec, dur) : std::min(raw_sec, dur);
    pos_sec_.store(static_cast<float>(played));
  }
#else
  (void)t_sec;
#endif
}

float MusicPlayer::position_sec() const {
#ifdef _WIN32
  if (ready_) {
    std::lock_guard<std::mutex> lk(clock_mu_);
    if (anchor_valid_) {
      const int64_t now_ns = std::chrono::steady_clock::now().time_since_epoch().count();
      const double elapsed =
          std::clamp(static_cast<double>(now_ns - anchor_steady_ns_) * 1e-9, 0.0, 0.08);
      const double raw_sec = anchor_audio_sec_ + elapsed;
      const double dur = duration_sec_;
      if (dur > 1e-6) {
        const double wrapped = loop_.load() ? std::fmod(raw_sec, dur) : std::min(raw_sec, dur);
        return static_cast<float>(wrapped);
      }
      return static_cast<float>(raw_sec);
    }
  }
#endif
  return pos_sec_.load();
}

void MusicPlayer::shutdown() {
#ifdef _WIN32
  running_.store(false);
  if (thread_) {
    if (WaitForSingleObject((HANDLE)thread_, 800) != WAIT_OBJECT_0) {
      TerminateThread((HANDLE)thread_, 0);
    }
    CloseHandle((HANDLE)thread_);
    thread_ = nullptr;
  }
  if (wave_out_) {
    waveOutReset((HWAVEOUT)wave_out_);
    waveOutClose((HWAVEOUT)wave_out_);
    wave_out_ = nullptr;
  }
#elif defined(__APPLE__)
  running_.store(false);
  if (aq_) {
    AudioQueueRef aq = static_cast<AudioQueueRef>(aq_);
    AudioQueueStop(aq, true);
    AudioQueueDispose(aq, true);
    aq_ = nullptr;
  }
  for (int i = 0; i < 4; ++i) bufs_[i] = nullptr;
#endif
  ready_ = false;
}

#ifdef __APPLE__
void MusicPlayer::refill_buffer(void* aq_ref, void* buf_ref) {
  if (!running_.load() || !aq_ref || !buf_ref || total_frames_ == 0u) return;
  AudioQueueRef aq = static_cast<AudioQueueRef>(aq_ref);
  AudioQueueBufferRef buf = static_cast<AudioQueueBufferRef>(buf_ref);
  static std::mutex s_mu;
  std::lock_guard<std::mutex> lk(s_mu);
  if (!running_.load()) return;
  const uint32_t frames_cap = buf->mAudioDataBytesCapacity / block_align_;
  uint32_t rem = frames_cap;
  uint8_t* dst = static_cast<uint8_t*>(buf->mAudioData);
  while (rem > 0u) {
    const uint32_t avail = total_frames_ - read_frame_;
    const uint32_t take = std::min(rem, avail);
    const size_t bytes = static_cast<size_t>(take) * block_align_;
    std::memcpy(dst, pcm_.data() + static_cast<size_t>(read_frame_) * block_align_, bytes);
    dst += bytes;
    rem -= take;
    read_frame_ = (read_frame_ + take) % total_frames_;
  }
  buf->mAudioDataByteSize = frames_cap * block_align_;
  AudioQueueEnqueueBuffer(aq, buf, 0, nullptr);
}
#endif

#ifdef _WIN32
// push_loop：高优先级线程连续喂声卡（8×250 ms 环形缓冲，维持 >=1 s 预排队）。
// 音频绝不在运行期调用 waveOutReset 或回拉到画面时刻，曲尾无缝回绕续播；
// 唯一发布 pos_sec_ 给主循环作渲染主时钟。
void MusicPlayer::push_loop() {
  HWAVEOUT h = (HWAVEOUT)wave_out_;
  const uint64_t total = block_align_ ? static_cast<uint64_t>(pcm_.size() / block_align_) : 0ull;
  if (total == 0ull || sample_rate_ == 0u) return;
  const uint32_t chunk = std::max<uint32_t>(1024u, sample_rate_ / 4u);  // 250 ms/slot
  struct Slot {
    WAVEHDR hdr{};
    bool prepared = false;
  };
  Slot slots[8]{};

  const uint64_t start_frame =
      static_cast<uint64_t>(std::llround(std::max(0.0, start_time_sec_) *
                                         static_cast<double>(sample_rate_))) %
      total;

  auto read_hw_frames = [&](uint32_t& out_raw) -> bool {
    MMTIME mt{};
    mt.wType = TIME_SAMPLES;
    if (waveOutGetPosition(h, &mt, sizeof(mt)) != MMSYSERR_NOERROR) return false;
    if (mt.wType == TIME_SAMPLES) {
      out_raw = mt.u.sample;
    } else if (mt.wType == TIME_BYTES) {
      out_raw = block_align_ ? (mt.u.cb / block_align_) : 0u;
    } else if (mt.wType == TIME_MS) {
      out_raw = static_cast<uint32_t>(
          (static_cast<uint64_t>(mt.u.ms) * static_cast<uint64_t>(sample_rate_)) / 1000ull);
    } else {
      return false;
    }
    return true;
  };

  uint32_t prev_raw = 0u;
  read_hw_frames(prev_raw);
  uint64_t played_frames = 0ull;
  uint64_t queued_frames = 0ull;
  uint64_t write_cursor = start_frame;
  bool eof_reached = false;
  const double dur =
      (duration_sec_ > 1e-6) ? duration_sec_
                             : (static_cast<double>(total) / static_cast<double>(sample_rate_));

  while (running_.load()) {
    bool hw_advanced = false;
    uint32_t cur_raw = prev_raw;
    if (read_hw_frames(cur_raw)) {
      const uint32_t delta = cur_raw - prev_raw;  // 无符号 32 位自然回绕差分
      if (delta > 0u) {
        hw_advanced = true;
      }
      prev_raw = cur_raw;
      played_frames += static_cast<uint64_t>(delta);
    }
    if (played_frames > queued_frames) {
      played_frames = queued_frames;
    }
    const double abs_sec =
        static_cast<double>(start_frame + played_frames) / static_cast<double>(sample_rate_);
    const double pos_wrapped = loop_.load() ? std::fmod(abs_sec, dur) : std::min(abs_sec, dur);
    pos_sec_.store(static_cast<float>(pos_wrapped));
    if (hw_advanced) {
      const int64_t now_ns = std::chrono::steady_clock::now().time_since_epoch().count();
      std::lock_guard<std::mutex> lk(clock_mu_);
      if (!anchor_valid_) {
        anchor_audio_sec_ = abs_sec;
        anchor_steady_ns_ = now_ns;
        anchor_valid_ = true;
      } else {
        const double elapsed =
            std::clamp(static_cast<double>(now_ns - anchor_steady_ns_) * 1e-9, 0.0, 0.25);
        const double est = anchor_audio_sec_ + elapsed;
        const double err = abs_sec - est;
        anchor_audio_sec_ = (std::abs(err) > 0.12) ? abs_sec : (est + err * 0.20);
        anchor_steady_ns_ = now_ns;
      }
    }

    for (auto& sl : slots) {
      if (sl.prepared && (sl.hdr.dwFlags & WHDR_DONE) != 0u) {
        waveOutUnprepareHeader(h, &sl.hdr, sizeof(sl.hdr));
        sl.prepared = false;
      }
    }

    while (running_.load() && queued_frames < played_frames + 4ull * static_cast<uint64_t>(chunk)) {
      if (!loop_.load() && eof_reached) break;
      Slot* s = nullptr;
      for (auto& sl : slots) {
        if (!sl.prepared) {
          s = &sl;
          break;
        }
      }
      if (!s) break;
      const uint64_t avail = total - write_cursor;
      const uint32_t len = static_cast<uint32_t>(std::min<uint64_t>(chunk, avail));
      if (len == 0u) {
        if (loop_.load()) {
          write_cursor = 0ull;
          continue;
        }
        eof_reached = true;
        break;
      }
      s->hdr = WAVEHDR{};
      s->hdr.lpData = reinterpret_cast<LPSTR>(&pcm_[static_cast<size_t>(write_cursor) * block_align_]);
      s->hdr.dwBufferLength = static_cast<DWORD>(len * block_align_);
      if (waveOutPrepareHeader(h, &s->hdr, sizeof(s->hdr)) != MMSYSERR_NOERROR) break;
      s->prepared = true;
      if (waveOutWrite(h, &s->hdr, sizeof(s->hdr)) != MMSYSERR_NOERROR) {
        waveOutUnprepareHeader(h, &s->hdr, sizeof(s->hdr));
        s->prepared = false;
        break;
      }
      queued_frames += static_cast<uint64_t>(len);
      write_cursor += static_cast<uint64_t>(len);
      if (write_cursor >= total) {
        if (loop_.load()) {
          write_cursor = 0ull;
        } else {
          eof_reached = true;
          break;
        }
      }
    }
    Sleep(8);
  }

  waveOutReset(h);
  for (auto& sl : slots) {
    if (sl.prepared) {
      waveOutUnprepareHeader(h, &sl.hdr, sizeof(sl.hdr));
      sl.prepared = false;
    }
  }
}
#endif

}  // namespace vkpt::audio