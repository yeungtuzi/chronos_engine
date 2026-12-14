#include "scene/pd_asset.hpp"

#include "shared/look.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace vkpt::scene {
namespace {

// ---- Minimal self-contained JSON parser (same design style as quality_preset.cpp) ----
struct JsonValue {
  enum Type { Null, Bool, Number, String, Array, Object };
  Type type = Null;
  bool bool_val = false;
  double num_val = 0.0;
  std::string str_val;
  std::vector<JsonValue> arr_val;
  std::vector<std::pair<std::string, JsonValue>> obj_val;

  const JsonValue* get(const char* key) const {
    if (type != Object) return nullptr;
    for (const auto& kv : obj_val) {
      if (kv.first == key) return &kv.second;
    }
    return nullptr;
  }
  double as_num(double def = 0.0) const { return type == Number ? num_val : def; }
  bool as_bool(bool def = false) const { return type == Bool ? bool_val : def; }
  std::string as_str(const std::string& def = {}) const { return type == String ? str_val : def; }
};

class JsonParser {
 public:
  explicit JsonParser(const std::string& s) : s_(s) {}

  bool parse(JsonValue& out) {
    skip_ws();
    if (!parse_value(out)) return false;
    skip_ws();
    return pos_ == s_.size();
  }

 private:
  void skip_ws() {
    while (pos_ < s_.size() && std::isspace(static_cast<unsigned char>(s_[pos_]))) ++pos_;
  }
  bool match(char c) {
    skip_ws();
    if (pos_ < s_.size() && s_[pos_] == c) {
      ++pos_;
      return true;
    }
    return false;
  }
  bool parse_value(JsonValue& out) {
    skip_ws();
    if (pos_ >= s_.size()) return false;
    char c = s_[pos_];
    if (c == '{') return parse_object(out);
    if (c == '[') return parse_array(out);
    if (c == '"') {
      out = JsonValue{};
      out.type = JsonValue::String;
      return parse_string(out.str_val);
    }
    if (c == 't') {
      if (s_.compare(pos_, 4, "true") == 0) {
        pos_ += 4;
        out = JsonValue{};
        out.type = JsonValue::Bool;
        out.bool_val = true;
        return true;
      }
      return false;
    }
    if (c == 'f') {
      if (s_.compare(pos_, 5, "false") == 0) {
        pos_ += 5;
        out = JsonValue{};
        out.type = JsonValue::Bool;
        out.bool_val = false;
        return true;
      }
      return false;
    }
    if (c == 'n') {
      if (s_.compare(pos_, 4, "null") == 0) {
        pos_ += 4;
        out = JsonValue{};
        out.type = JsonValue::Null;
        return true;
      }
      return false;
    }
    if (c == '-' || std::isdigit(static_cast<unsigned char>(c))) {
      char* end = nullptr;
      const double v = std::strtod(s_.c_str() + pos_, &end);
      if (end == s_.c_str() + pos_) return false;
      pos_ = static_cast<size_t>(end - s_.c_str());
      out = JsonValue{};
      out.type = JsonValue::Number;
      out.num_val = v;
      return true;
    }
    return false;
  }

  bool parse_string(std::string& out) {
    if (pos_ >= s_.size() || s_[pos_] != '"') return false;
    ++pos_;
    out.clear();
    while (pos_ < s_.size()) {
      char c = s_[pos_++];
      if (c == '"') return true;
      if (c == '\\') {
        if (pos_ >= s_.size()) return false;
        char e = s_[pos_++];
        switch (e) {
          case '"': out.push_back('"'); break;
          case '\\': out.push_back('\\'); break;
          case '/': out.push_back('/'); break;
          case 'b': out.push_back('\b'); break;
          case 'f': out.push_back('\f'); break;
          case 'n': out.push_back('\n'); break;
          case 'r': out.push_back('\r'); break;
          case 't': out.push_back('\t'); break;
          case 'u':
            if (pos_ + 4 > s_.size()) return false;
            pos_ += 4;
            out.push_back('?');
            break;
          default: out.push_back(e); break;
        }
      } else {
        out.push_back(c);
      }
    }
    return false;
  }

  bool parse_array(JsonValue& out) {
    if (!match('[')) return false;
    out = JsonValue{};
    out.type = JsonValue::Array;
    if (match(']')) return true;
    for (;;) {
      JsonValue elem;
      if (!parse_value(elem)) return false;
      out.arr_val.push_back(std::move(elem));
      if (match(']')) return true;
      if (!match(',')) return false;
    }
  }

  bool parse_object(JsonValue& out) {
    if (!match('{')) return false;
    out = JsonValue{};
    out.type = JsonValue::Object;
    if (match('}')) return true;
    for (;;) {
      skip_ws();
      std::string k;
      if (!parse_string(k)) return false;
      if (!match(':')) return false;
      JsonValue v;
      if (!parse_value(v)) return false;
      out.obj_val.emplace_back(std::move(k), std::move(v));
      if (match('}')) return true;
      if (!match(',')) return false;
    }
  }

  const std::string& s_;
  size_t pos_ = 0;
};

bool read_text_file(const std::string& path, std::string& out, std::string* err) {
  std::ifstream ifs(path, std::ios::binary);
  if (!ifs) {
    if (err) *err = "failed to open " + path;
    return false;
  }
  std::ostringstream oss;
  oss << ifs.rdbuf();
  out = oss.str();
  return true;
}

// Budget cap for the offline display-transform LUTs (look.json / AgX 3D LUT).
constexpr size_t kMaxLookLutBytes = 8u * 1024u * 1024u;

// Frames the camera track and the animated nodes are sampled at. Source of the
// 2026-12-11 "cinematic camera drifts" defect (see PdAsset::time_warp()).
Vec3 parse_vec3(const JsonValue* v, Vec3 def) {
  if (!v || v->type != JsonValue::Array || v->arr_val.size() < 3) return def;
  return {
      static_cast<float>(v->arr_val[0].as_num(def.x)),
      static_cast<float>(v->arr_val[1].as_num(def.y)),
      static_cast<float>(v->arr_val[2].as_num(def.z)),
  };
}

Vec4 normalize_quat(Vec4 q) {
  const float len = std::sqrt(q.x * q.x + q.y * q.y + q.z * q.z + q.w * q.w);
  if (len < 1e-8f) return {0.0f, 0.0f, 0.0f, 1.0f};
  const float inv = 1.0f / len;
  return {q.x * inv, q.y * inv, q.z * inv, q.w * inv};
}

Vec4 slerp_quat(Vec4 a, Vec4 b, float t) {
  a = normalize_quat(a);
  b = normalize_quat(b);
  float d = a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
  if (d < 0.0f) {
    b = {-b.x, -b.y, -b.z, -b.w};
    d = -d;
  }
  if (d > 0.9995f) {
    return normalize_quat({
        a.x + (b.x - a.x) * t,
        a.y + (b.y - a.y) * t,
        a.z + (b.z - a.z) * t,
        a.w + (b.w - a.w) * t,
    });
  }
  const float theta0 = std::acos(clampf(d, -1.0f, 1.0f));
  const float theta = theta0 * t;
  const float sin_theta = std::sin(theta);
  const float sin_theta0 = std::sin(theta0);
  const float s0 = std::cos(theta) - d * sin_theta / sin_theta0;
  const float s1 = sin_theta / sin_theta0;
  return normalize_quat({
      s0 * a.x + s1 * b.x,
      s0 * a.y + s1 * b.y,
      s0 * a.z + s1 * b.z,
      s0 * a.w + s1 * b.w,
  });
}

inline float dequant_i16(int16_t q, float vmin, float vscale) {
  return vmin + (static_cast<float>(static_cast<int32_t>(q) + 32767) / 65534.0f) * vscale;
}

}  // namespace

Mat4 mat4_from_trs(const Vec3& pos, const Vec4& quat_xyzw, const Vec3& scale) {
  const Vec4 q = normalize_quat(quat_xyzw);
  const float xx = q.x * q.x, yy = q.y * q.y, zz = q.z * q.z;
  const float xy = q.x * q.y, xz = q.x * q.z, yz = q.y * q.z;
  const float wx = q.w * q.x, wy = q.w * q.y, wz = q.w * q.z;

  Mat4 m{};
  m.m[0][0] = (1.0f - 2.0f * (yy + zz)) * scale.x;
  m.m[0][1] = (2.0f * (xy + wz)) * scale.x;
  m.m[0][2] = (2.0f * (xz - wy)) * scale.x;
  m.m[0][3] = 0.0f;

  m.m[1][0] = (2.0f * (xy - wz)) * scale.y;
  m.m[1][1] = (1.0f - 2.0f * (xx + zz)) * scale.y;
  m.m[1][2] = (2.0f * (yz + wx)) * scale.y;
  m.m[1][3] = 0.0f;

  m.m[2][0] = (2.0f * (xz + wy)) * scale.z;
  m.m[2][1] = (2.0f * (yz - wx)) * scale.z;
  m.m[2][2] = (1.0f - 2.0f * (xx + yy)) * scale.z;
  m.m[2][3] = 0.0f;

  m.m[3][0] = pos.x;
  m.m[3][1] = pos.y;
  m.m[3][2] = pos.z;
  m.m[3][3] = 1.0f;
  return m;
}

// ============================================================ MmapFile
MmapFile::~MmapFile() { close(); }

MmapFile::MmapFile(MmapFile&& other) noexcept {
  *this = std::move(other);
}

MmapFile& MmapFile::operator=(MmapFile&& other) noexcept {
  if (this == &other) return *this;
  close();
  data_ = other.data_;
  size_ = other.size_;
  other.data_ = nullptr;
  other.size_ = 0;
#ifdef _WIN32
  file_handle_ = other.file_handle_;
  map_handle_ = other.map_handle_;
  other.file_handle_ = nullptr;
  other.map_handle_ = nullptr;
#else
  fd_ = other.fd_;
  other.fd_ = -1;
#endif
  return *this;
}

bool MmapFile::open(const std::string& path, std::string* err) {
  close();
#ifdef _WIN32
  HANDLE fh = CreateFileA(path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
                          FILE_ATTRIBUTE_NORMAL, nullptr);
  if (fh == INVALID_HANDLE_VALUE) {
    if (err) *err = "CreateFileA failed for " + path;
    return false;
  }
  LARGE_INTEGER fsize{};
  if (!GetFileSizeEx(fh, &fsize) || fsize.QuadPart <= 0) {
    CloseHandle(fh);
    if (err) *err = "GetFileSizeEx failed for " + path;
    return false;
  }
  HANDLE mh = CreateFileMappingA(fh, nullptr, PAGE_READONLY, 0, 0, nullptr);
  if (!mh) {
    CloseHandle(fh);
    if (err) *err = "CreateFileMappingA failed for " + path;
    return false;
  }
  void* ptr = MapViewOfFile(mh, FILE_MAP_READ, 0, 0, 0);
  if (!ptr) {
    CloseHandle(mh);
    CloseHandle(fh);
    if (err) *err = "MapViewOfFile failed for " + path;
    return false;
  }
  file_handle_ = fh;
  map_handle_ = mh;
  data_ = static_cast<const uint8_t*>(ptr);
  size_ = static_cast<size_t>(fsize.QuadPart);
  return true;
#else
  int fd = ::open(path.c_str(), O_RDONLY);
  if (fd < 0) {
    if (err) *err = "open() failed for " + path;
    return false;
  }
  struct stat st {};
  if (::fstat(fd, &st) != 0 || st.st_size <= 0) {
    ::close(fd);
    if (err) *err = "fstat() failed for " + path;
    return false;
  }
  void* ptr = ::mmap(nullptr, static_cast<size_t>(st.st_size), PROT_READ, MAP_PRIVATE, fd, 0);
  if (ptr == MAP_FAILED) {
    ::close(fd);
    if (err) *err = "mmap() failed for " + path;
    return false;
  }
  fd_ = fd;
  data_ = static_cast<const uint8_t*>(ptr);
  size_ = static_cast<size_t>(st.st_size);
  return true;
#endif
}

void MmapFile::close() {
#ifdef _WIN32
  if (data_) UnmapViewOfFile(data_);
  if (map_handle_) CloseHandle(static_cast<HANDLE>(map_handle_));
  if (file_handle_) CloseHandle(static_cast<HANDLE>(file_handle_));
  file_handle_ = nullptr;
  map_handle_ = nullptr;
#else
  if (data_) ::munmap(const_cast<uint8_t*>(data_), size_);
  if (fd_ >= 0) ::close(fd_);
  fd_ = -1;
#endif
  data_ = nullptr;
  size_ = 0;
}

// ============================================================ AnimSampler
bool AnimSampler::bind(const uint8_t* blob, size_t size, std::string* err) {
  if (!blob || size < sizeof(PdAnimHeader)) {
    if (err) *err = "anim.bin too small";
    return false;
  }
  hdr_ = reinterpret_cast<const PdAnimHeader*>(blob);
  if (hdr_->magic != kPdAnimMagic || hdr_->version != kPdAssetVersion) {
    if (err) *err = "anim.bin invalid magic/version";
    return false;
  }
  const size_t need_nodes = hdr_->nodes_offset + size_t(hdr_->node_count) * sizeof(PdNodeRest);
  const size_t need_quant = hdr_->quant_offset + size_t(hdr_->dynamic_node_count) * sizeof(PdTrackQuant);
  const size_t need_trs =
      hdr_->trs_offset + size_t(hdr_->sample_count) * size_t(hdr_->dynamic_node_count) * sizeof(PdQuantTRS);
  const size_t need_vis =
      hdr_->vis_offset + size_t(hdr_->vis_track_count) * size_t(hdr_->vis_bytes_per_track);
  const size_t need_lt =
      hdr_->light_offset + size_t(hdr_->sample_count) * size_t(hdr_->light_track_count) * sizeof(PdLightKey);
  if (std::max({need_nodes, need_quant, need_trs, need_vis, need_lt}) > size) {
    if (err) *err = "anim.bin truncated sections";
    return false;
  }
  nodes_ = reinterpret_cast<const PdNodeRest*>(blob + hdr_->nodes_offset);
  quant_ = reinterpret_cast<const PdTrackQuant*>(blob + hdr_->quant_offset);
  trs_ = reinterpret_cast<const PdQuantTRS*>(blob + hdr_->trs_offset);
  vis_ = blob + hdr_->vis_offset;
  lights_ = reinterpret_cast<const PdLightKey*>(blob + hdr_->light_offset);
  return true;
}

PdTrs AnimSampler::sample_trs(uint32_t node_index, float frame_f) const {
  PdTrs out{};
  if (!hdr_ || node_index >= hdr_->node_count) return out;
  const PdNodeRest& nr = nodes_[node_index];
  if (nr.dynamic_index < 0 || hdr_->sample_count == 0u) {
    out.pos = {nr.rest_pos[0], nr.rest_pos[1], nr.rest_pos[2]};
    out.quat = {nr.rest_quat[0], nr.rest_quat[1], nr.rest_quat[2], nr.rest_quat[3]};
    out.scale = {nr.rest_scale[0], nr.rest_scale[1], nr.rest_scale[2]};
    return out;
  }

  const uint32_t di = static_cast<uint32_t>(nr.dynamic_index);
  const float step = (hdr_->sample_fps > 1e-3f) ? (hdr_->fps / hdr_->sample_fps) : 1.0f;
  const float clamped_f = clampf(frame_f, 0.0f, static_cast<float>(hdr_->frame_count - 1u));
  const float s_pos = clamped_f / step;
  const uint32_t s0 = std::min(static_cast<uint32_t>(std::floor(s_pos)), hdr_->sample_count - 1u);
  const uint32_t s1 = std::min(s0 + 1u, hdr_->sample_count - 1u);
  const float frac = clampf(s_pos - static_cast<float>(s0), 0.0f, 1.0f);

  const PdTrackQuant& qm = quant_[di];
  auto decode = [&](uint32_t si) -> PdTrs {
    const PdQuantTRS& qt = trs_[static_cast<size_t>(si) * hdr_->dynamic_node_count + di];
    PdTrs r{};
    r.pos = {
        dequant_i16(qt.pos[0], qm.pos_min[0], qm.pos_scale[0]),
        dequant_i16(qt.pos[1], qm.pos_min[1], qm.pos_scale[1]),
        dequant_i16(qt.pos[2], qm.pos_min[2], qm.pos_scale[2]),
    };
    r.quat = normalize_quat({
        static_cast<float>(qt.quat[0]) / 32767.0f,
        static_cast<float>(qt.quat[1]) / 32767.0f,
        static_cast<float>(qt.quat[2]) / 32767.0f,
        static_cast<float>(qt.quat[3]) / 32767.0f,
    });
    r.scale = {
        dequant_i16(qt.scale[0], qm.scale_min[0], qm.scale_scale[0]),
        dequant_i16(qt.scale[1], qm.scale_min[1], qm.scale_scale[1]),
        dequant_i16(qt.scale[2], qm.scale_min[2], qm.scale_scale[2]),
    };
    return r;
  };

  const PdTrs t0 = decode(s0);
  if (s0 == s1 || frac < 1e-4f) return t0;
  const PdTrs t1 = decode(s1);
  out.pos = lerp(t0.pos, t1.pos, frac);
  out.quat = slerp_quat(t0.quat, t1.quat, frac);
  out.scale = lerp(t0.scale, t1.scale, frac);
  return out;
}

Mat4 AnimSampler::sample_world_matrix(uint32_t node_index, float frame_f) const {
  const PdTrs t = sample_trs(node_index, frame_f);
  return mat4_from_trs(t.pos, t.quat, t.scale);
}

Mat4 AnimSampler::sample_deform_matrix(uint32_t node_index, float frame_f) const {
  if (!hdr_ || node_index >= hdr_->node_count) return identity4();
  const PdNodeRest& nr = nodes_[node_index];
  const Mat4 world = sample_world_matrix(node_index, frame_f);
  if ((nr.flags & 2u) != 0u) {
    return world;  // halo_local vertices are in local space; world IS deform matrix
  }
  Mat4 inv_bind{};
  std::memcpy(&inv_bind.m[0][0], nr.inv_bind, 16 * sizeof(float));
  return mul(world, inv_bind);
}

void AnimSampler::build_deform_palette(float frame_f, std::vector<Mat4>& out_palette) const {
  if (!hdr_) {
    out_palette.clear();
    return;
  }
  out_palette.resize(hdr_->node_count);
  for (uint32_t i = 0; i < hdr_->node_count; ++i) {
    out_palette[i] = sample_deform_matrix(i, frame_f);
  }
}

bool AnimSampler::is_visible(int32_t vis_track_id, uint32_t frame_idx) const {
  if (vis_track_id < 0 || !hdr_) return true;
  const uint32_t tid = static_cast<uint32_t>(vis_track_id);
  if (tid >= hdr_->vis_track_count) return true;
  const uint32_t fi = std::min(frame_idx, hdr_->frame_count - 1u);
  const size_t off = static_cast<size_t>(tid) * hdr_->vis_bytes_per_track + (fi >> 3);
  return (vis_[off] & (1u << (fi & 7u))) != 0u;
}

PdLightKey AnimSampler::sample_light(int32_t anim_track_id, float frame_f) const {
  PdLightKey out{0.0f, 0.0f, 0.0f, 0.0f};
  if (anim_track_id < 0 || !hdr_ || hdr_->sample_count == 0u) return out;
  const uint32_t tid = static_cast<uint32_t>(anim_track_id);
  if (tid >= hdr_->light_track_count) return out;

  const float step = (hdr_->sample_fps > 1e-3f) ? (hdr_->fps / hdr_->sample_fps) : 1.0f;
  const float clamped_f = clampf(frame_f, 0.0f, static_cast<float>(hdr_->frame_count - 1u));
  const float s_pos = clamped_f / step;
  const uint32_t s0 = std::min(static_cast<uint32_t>(std::floor(s_pos)), hdr_->sample_count - 1u);
  const uint32_t s1 = std::min(s0 + 1u, hdr_->sample_count - 1u);
  const float frac = clampf(s_pos - static_cast<float>(s0), 0.0f, 1.0f);

  const PdLightKey& a = lights_[static_cast<size_t>(s0) * hdr_->light_track_count + tid];
  if (s0 == s1 || frac < 1e-4f) return a;
  const PdLightKey& b = lights_[static_cast<size_t>(s1) * hdr_->light_track_count + tid];
  out.r = a.r + (b.r - a.r) * frac;
  out.g = a.g + (b.g - a.g) * frac;
  out.b = a.b + (b.b - a.b) * frac;
  out.energy = a.energy + (b.energy - a.energy) * frac;
  return out;
}

// ============================================================ CameraTrack
bool CameraTrack::bind(const uint8_t* blob, size_t size, std::string* err) {
  if (!blob || size < sizeof(PdCamerasHeader)) {
    if (err) *err = "cameras.bin too small";
    return false;
  }
  hdr_ = reinterpret_cast<const PdCamerasHeader*>(blob);
  if (hdr_->magic != kPdCamerasMagic || hdr_->version != kPdAssetVersion) {
    if (err) *err = "cameras.bin invalid magic/version";
    return false;
  }
  const size_t need_cuts = hdr_->cuts_offset + size_t(hdr_->cut_count) * sizeof(uint32_t);
  const size_t need_frames = hdr_->frames_offset + size_t(hdr_->frame_count) * sizeof(PdCameraFrame);
  if (std::max(need_cuts, need_frames) > size) {
    if (err) *err = "cameras.bin truncated";
    return false;
  }
  cut_frames_.resize(hdr_->cut_count);
  if (hdr_->cut_count > 0) {
    std::memcpy(cut_frames_.data(), blob + hdr_->cuts_offset, size_t(hdr_->cut_count) * sizeof(uint32_t));
  }
  frames_ = reinterpret_cast<const PdCameraFrame*>(blob + hdr_->frames_offset);
  return true;
}

bool CameraTrack::is_cut_between(float prev_frame_f, float cur_frame_f) const {
  if (cut_frames_.empty()) return false;
  // `cut_frames_` and both arguments are LOCAL asset frame indices (0-based, 30 Hz), i.e. the
  // same clock the timeline uses since TL_SPAN_FIX (0..6122). The previous runtime clock ran at
  // LOCAL_FPS = 6123/204.0686 fps and passed t*LOCAL_FPS, so by the end of the film the cut test
  // looked ~3 frames late and CameraController::update() drew one frame from the *other* side of
  // the cut during the interpolation step (the t=122.5 s "wrong camera" report).
  const uint32_t a = static_cast<uint32_t>(std::max(0, static_cast<int>(std::floor(prev_frame_f))));
  const uint32_t b = static_cast<uint32_t>(std::max(0, static_cast<int>(std::floor(cur_frame_f))));
  if (b < a) return true;  // timeline looped/rewound
  for (uint32_t cf : cut_frames_) {
    if (cf > a && cf <= b) return true;
  }
  return false;
}

// 时间轴索引约定（不要"修"成 +301）：cameras.bin 第 0 条 = 场景帧 301 = 成片 0.0 s，301 的偏移已在
// 导出时吸收进帧表；--time 给成片秒数，frame_f = t*fps（t=2.5 -> i=75 -> 场景帧 376，与
// final_4k.blend 的 scene.frame_current=376 的位置/朝向逐项吻合）。
PdCameraFrame CameraTrack::sample(float frame_f) const {
  PdCameraFrame out{};
  if (!hdr_ || hdr_->frame_count == 0u) return out;
  const float clamped = clampf(frame_f, 0.0f, static_cast<float>(hdr_->frame_count - 1u));
  const uint32_t f0 = std::min(static_cast<uint32_t>(std::floor(clamped)), hdr_->frame_count - 1u);
  const uint32_t f1 = std::min(f0 + 1u, hdr_->frame_count - 1u);
  const float frac = clampf(clamped - static_cast<float>(f0), 0.0f, 1.0f);

  // Quaternion field order. The exporter writes PdCameraFrame.quat as (x, y, z, w) — do not
  // reorder here: the stored order already IS (x, y, z, w) and it reproduces the blend exactly.
  // Verified 2026-12-11 against `final_4k.blend` at frame 1681 (t=46 s): stored
  // quat=(-0.1533,-0.3492,-0.0580,0.9226) read as xyzw gives fwd=(0.6266,-0.3234,-0.7091),
  // up=(0.2141,0.9463,-0.2423) — identical to the scene camera's matrix_world columns. Reading
  // it as (w,x,y,z) yields fwd.y=+0.214 (pitch +12 deg instead of -18.9 deg) and roll 167 deg,
  // i.e. the camera looks at the ceiling-side wall. Earlier revisions reordered the tuple in
  // THIS function while callers (pd_camera_to_shared, CameraController::init/update) built the
  // rotation from quat[0..3] directly, so the two orders disagreed and only one of them could be
  // right at a time. Contract now: sample() returns the stored (x, y, z, w) untouched, and all
  // consumers pass quat[0..3] to mat4_from_trs as (x, y, z, w).
  auto quat_xyzw = [](const PdCameraFrame& f) -> Vec4 {
    return {f.quat[0], f.quat[1], f.quat[2], f.quat[3]};
  };
  const PdCameraFrame& a = frames_[f0];
  if (f0 == f1 || frac < 1e-4f || is_cut_between(static_cast<float>(f0), static_cast<float>(f1))) {
    out = a;
    const Vec4 q = normalize_quat(quat_xyzw(out));
    out.quat[0] = q.x;
    out.quat[1] = q.y;
    out.quat[2] = q.z;
    out.quat[3] = q.w;
    return out;
  }
  const PdCameraFrame& b = frames_[f1];
  out.pos[0] = a.pos[0] + (b.pos[0] - a.pos[0]) * frac;
  out.pos[1] = a.pos[1] + (b.pos[1] - a.pos[1]) * frac;
  out.pos[2] = a.pos[2] + (b.pos[2] - a.pos[2]) * frac;
  out.fov_y_deg = a.fov_y_deg + (b.fov_y_deg - a.fov_y_deg) * frac;
  const Vec4 q = slerp_quat(quat_xyzw(a), quat_xyzw(b), frac);
  out.quat[0] = q.x;
  out.quat[1] = q.y;
  out.quat[2] = q.z;
  out.quat[3] = q.w;
  out.near_plane = a.near_plane;
  out.far_plane = a.far_plane;
  out.focus_dist = a.focus_dist + (b.focus_dist - a.focus_dist) * frac;
  out.f_stop = a.f_stop;
  return out;
}

// ============================================================ PdAsset
bool PdAsset::load(const std::string& asset_dir, std::string* err) {
  namespace fs = std::filesystem;
  loaded_ = false;
  asset_dir_ = asset_dir;
  look_ = PdLookDesc{};

  const std::string meshes_path = (fs::path(asset_dir) / "meshes.bin").string();
  const std::string anim_path = (fs::path(asset_dir) / "anim.bin").string();
  const std::string cams_path = (fs::path(asset_dir) / "cameras.bin").string();
  const std::string mats_path = (fs::path(asset_dir) / "materials.json").string();
  const std::string lights_path = (fs::path(asset_dir) / "lights.json").string();
  const std::string events_path = (fs::path(asset_dir) / "events.json").string();
  const std::string manifest_path = (fs::path(asset_dir) / "manifest.json").string();

  for (const auto& p :
       {meshes_path, anim_path, cams_path, mats_path, lights_path, events_path, manifest_path}) {
    std::error_code ec;
    if (!fs::exists(p, ec)) {
      if (err) *err = "missing required asset file: " + p;
      return false;
    }
  }

  if (!meshes_mmap_.open(meshes_path, err)) return false;
  if (!anim_mmap_.open(anim_path, err)) return false;
  if (!cameras_mmap_.open(cams_path, err)) return false;

  if (meshes_mmap_.size() < sizeof(PdMeshesHeader)) {
    if (err) *err = "meshes.bin too small";
    return false;
  }
  meshes_hdr_ = reinterpret_cast<const PdMeshesHeader*>(meshes_mmap_.data());
  if (meshes_hdr_->magic != kPdMeshesMagic || meshes_hdr_->version != kPdAssetVersion) {
    if (err) *err = "meshes.bin invalid magic/version";
    return false;
  }
  const size_t need_verts =
      meshes_hdr_->verts_offset + size_t(meshes_hdr_->vertex_count) * sizeof(PdVertex);
  const size_t need_idx =
      meshes_hdr_->indices_offset + size_t(meshes_hdr_->index_count) * sizeof(uint32_t);
  const size_t need_sub =
      meshes_hdr_->submeshes_offset + size_t(meshes_hdr_->submesh_count) * sizeof(PdSubmesh);
  const size_t need_th =
      meshes_hdr_->tex_hdrs_offset + size_t(meshes_hdr_->texture_count) * sizeof(PdTextureHeader);
  const size_t need_tb = meshes_hdr_->tex_blob_offset + size_t(meshes_hdr_->tex_blob_bytes);
  if (std::max({need_verts, need_idx, need_sub, need_th, need_tb}) > meshes_mmap_.size()) {
    if (err) *err = "meshes.bin truncated sections";
    return false;
  }

  vertices_ = reinterpret_cast<const PdVertex*>(meshes_mmap_.data() + meshes_hdr_->verts_offset);
  indices_ = reinterpret_cast<const uint32_t*>(meshes_mmap_.data() + meshes_hdr_->indices_offset);
  submeshes_ = reinterpret_cast<const PdSubmesh*>(meshes_mmap_.data() + meshes_hdr_->submeshes_offset);
  tex_headers_ =
      reinterpret_cast<const PdTextureHeader*>(meshes_mmap_.data() + meshes_hdr_->tex_hdrs_offset);

  if (!anim_.bind(anim_mmap_.data(), anim_mmap_.size(), err)) return false;
  if (!cameras_.bind(cameras_mmap_.data(), cameras_mmap_.size(), err)) return false;
  if (!load_textures(err)) return false;
  if (!load_materials_json(mats_path, err)) return false;
  if (!load_lights_json(lights_path, err)) return false;
  // look.json（离线显示变换）为可选文件：缺失时 look_ 保持默认（ACES，无曝光偏移），
  // 并用旧行为运行（向后兼容）。
  {
    const std::string look_path = (fs::path(asset_dir) / "look.json").string();
    std::error_code ec;
    if (fs::exists(look_path, ec)) {
      std::string look_err;
      if (!load_look_json(look_path, &look_err)) {
        if (err) *err = look_err;
        return false;
      }
      look_.loaded = true;
    }
  }
  // 预烘间接辐照探针（可选；缺失时漫反射间接项为 0）。
  {
    const std::string pp = (fs::path(asset_dir) / "probes.bin").string();
    std::string perr;
    if (!load_probes(pp, &perr)) {
      std::fprintf(stderr, "[probes] not loaded (%s): %s\n", pp.c_str(), perr.c_str());
    }
  }
  // 离线环境反射贴图（可选；用于 Cycles TEX_ENVIRONMENT 材质还原）。
  {
    const std::string ep = (fs::path(asset_dir) / "env_maps.bin").string();
    std::string eerr;
    std::error_code ec;
    if (fs::exists(ep, ec) && !load_env_maps(ep, &eerr)) {
      std::fprintf(stderr, "[env_maps] not loaded (%s): %s\n", ep.c_str(), eerr.c_str());
    }
  }
  if (!load_events_json(events_path, err)) return false;

  // Read duration_sec from manifest if present
  std::string mtxt;
  if (read_text_file(manifest_path, mtxt, nullptr)) {
    JsonValue root;
    JsonParser jp(mtxt);
    if (jp.parse(root)) {
      if (const auto* dv = root.get("duration_sec")) {
        duration_sec_ = static_cast<float>(dv->as_num(204.0686));
      }
    }
  }

  loaded_ = true;
  return true;
}

Vec3 PdLightDesc::sample_direction(float frame_f) const {
  if (dir_keyframes.empty()) return normalize(direction);
  if (dir_keyframes.size() == 1u || frame_f <= dir_keyframes.front().frame) {
    return dir_keyframes.front().dir;
  }
  if (frame_f >= dir_keyframes.back().frame) {
    return dir_keyframes.back().dir;
  }
  auto it = std::lower_bound(
      dir_keyframes.begin(), dir_keyframes.end(), frame_f,
      [](const DirKeyframe& kf, float f) { return kf.frame < f; });
  if (it == dir_keyframes.begin()) return it->dir;
  const DirKeyframe& b = *it;
  const DirKeyframe& a = *(it - 1);
  const float span = b.frame - a.frame;
  if (span <= 1e-5f) return b.dir;
  const float t = clampf((frame_f - a.frame) / span, 0.0f, 1.0f);
  const Vec3 blended{
      a.dir.x + (b.dir.x - a.dir.x) * t,
      a.dir.y + (b.dir.y - a.dir.y) * t,
      a.dir.z + (b.dir.z - a.dir.z) * t,
  };
  const float len = std::sqrt(blended.x * blended.x + blended.y * blended.y + blended.z * blended.z);
  if (len < 1e-5f) return a.dir;
  const float inv = 1.0f / len;
  return {blended.x * inv, blended.y * inv, blended.z * inv};
}

bool PdAsset::load_textures(std::string* err) {
  textures_.clear();
  textures_.resize(meshes_hdr_->texture_count);
  const uint8_t* base = meshes_mmap_.data();
  for (uint32_t i = 0; i < meshes_hdr_->texture_count; ++i) {
    const PdTextureHeader& th = tex_headers_[i];
    if (th.data_offset + th.data_bytes > meshes_mmap_.size()) {
      if (err) *err = "texture data out of range";
      return false;
    }
    auto& chain = textures_[i];
    chain.is_srgb = (th.is_srgb != 0u);
    chain.mips.resize(th.mip_count);
    uint32_t w = th.width;
    uint32_t h = th.height;
    size_t off = th.data_offset;
    for (uint32_t m = 0; m < th.mip_count; ++m) {
      const size_t bytes = size_t(w) * size_t(h) * 4u;
      if (off + bytes > th.data_offset + th.data_bytes) {
        if (err) *err = "texture mip out of range";
        return false;
      }
      chain.mips[m].width = w;
      chain.mips[m].height = h;
      chain.mips[m].rgba8.assign(base + off, base + off + bytes);
      off += bytes;
      w = std::max(1u, w / 2u);
      h = std::max(1u, h / 2u);
    }
  }
  return true;
}

bool PdAsset::load_materials_json(const std::string& path, std::string* err) {
  std::string txt;
  if (!read_text_file(path, txt, err)) return false;
  JsonValue root;
  JsonParser jp(txt);
  if (!jp.parse(root)) {
    if (err) *err = "failed to parse materials.json";
    return false;
  }
  const JsonValue* arr = root.get("materials");
  if (!arr || arr->type != JsonValue::Array) {
    if (err) *err = "materials.json missing materials array";
    return false;
  }
  materials_.clear();
  materials_.reserve(arr->arr_val.size());
  for (const auto& mv : arr->arr_val) {
    PdMaterialDesc md{};
    if (const auto* v = mv.get("id")) md.id = static_cast<uint32_t>(v->as_num());
    if (const auto* v = mv.get("name")) md.name = v->as_str();
    md.base_color = parse_vec3(mv.get("base_color"), md.base_color);
    if (const auto* v = mv.get("metallic")) md.metallic = static_cast<float>(v->as_num());
    if (const auto* v = mv.get("roughness")) md.roughness = static_cast<float>(v->as_num(0.5));
    if (const auto* v = mv.get("ior")) md.ior = static_cast<float>(v->as_num(1.45));
    if (const auto* v = mv.get("transmission")) md.transmission = static_cast<float>(v->as_num());
    md.emission_color = parse_vec3(mv.get("emission_color"), md.emission_color);
    if (const auto* v = mv.get("emission_strength"))
      md.emission_strength = static_cast<float>(v->as_num());
    if (const auto* v = mv.get("alpha_mode")) md.alpha_mode = v->as_str("OPAQUE");
    if (const auto* v = mv.get("alpha_cutoff")) md.alpha_cutoff = static_cast<float>(v->as_num(0.5));
    if (const auto* v = mv.get("double_sided")) md.double_sided = v->as_bool(true);
    if (const auto* v = mv.get("albedo_tex")) md.albedo_tex = static_cast<int32_t>(v->as_num(-1));
    if (const auto* v = mv.get("normal_tex")) md.normal_tex = static_cast<int32_t>(v->as_num(-1));
    if (const auto* v = mv.get("roughness_tex"))
      md.roughness_tex = static_cast<int32_t>(v->as_num(-1));
    if (const auto* v = mv.get("emissive_tex")) md.emissive_tex = static_cast<int32_t>(v->as_num(-1));
    if (const auto* kfs = mv.get("emission_keyframes"); kfs && kfs->type == JsonValue::Array) {
      md.emission_keyframes.reserve(kfs->arr_val.size());
      for (const auto& pair : kfs->arr_val) {
        if (pair.type == JsonValue::Array && pair.arr_val.size() >= 2) {
          md.emission_keyframes.emplace_back(static_cast<float>(pair.arr_val[0].as_num()),
                                             static_cast<float>(pair.arr_val[1].as_num()));
        }
      }
      std::sort(md.emission_keyframes.begin(), md.emission_keyframes.end(),
                [](const auto& a, const auto& b) { return a.first < b.first; });
    }
    // Restore exact TEX_ENVIRONMENT mappings (slots 11=water00, 12=chrome00, 13=autocubemap03)
    // and warm incandescent emission color on keyed marimba bars.
    const bool is_env_fallback_col =
        (std::fabs(md.emission_color.x - 0.65f) < 0.02f &&
         std::fabs(md.emission_color.y - 0.72f) < 0.02f &&
         std::fabs(md.emission_color.z - 0.85f) < 0.02f);
    if (is_env_fallback_col) {
      md.env_reflect = true;
      const bool is_marimba_glow =
          !md.emission_keyframes.empty() && md.name.size() >= 5u &&
          md.name.compare(md.name.size() - 5u, 5u, "_glow") == 0;
      if (is_marimba_glow) {
        md.emissive_tex = 12;
        md.emission_color = {1.0f, 0.72f, 0.42f};
      } else if (md.name.find("dyn_001_") != std::string::npos ||
                 md.name.find("dyn_015_") != std::string::npos) {
        md.emissive_tex = 12;
        md.emission_color = {1.0f, 1.0f, 1.0f};
      } else {
        md.emissive_tex = 11;
        md.emission_color = {1.0f, 1.0f, 1.0f};
      }
    }
    materials_.push_back(std::move(md));
  }
  return true;
}

bool PdAsset::load_lights_json(const std::string& path, std::string* err) {
  std::string txt;
  if (!read_text_file(path, txt, err)) return false;
  JsonValue root;
  JsonParser jp(txt);
  if (!jp.parse(root)) {
    if (err) *err = "failed to parse lights.json";
    return false;
  }

  world_ = shared::WorldParams{};
  world_.use_preetham_sky = false;
  if (const auto* wv = root.get("world")) {
    const Vec3 bgc = parse_vec3(wv->get("bg_color"), {0.01f, 0.013f, 0.022f});
    world_.bg_color = {bgc.x, bgc.y, bgc.z};
    if (const auto* v = wv->get("bg_strength")) world_.bg_strength = static_cast<float>(v->as_num(0.5));
    const Vec3 vc = parse_vec3(wv->get("volume_color"), {0.72f, 0.82f, 1.0f});
    world_.volume_color = {vc.x, vc.y, vc.z};
    if (const auto* v = wv->get("volume_density"))
      world_.volume_density = static_cast<float>(v->as_num(0.01));
    if (const auto* v = wv->get("volume_anisotropy"))
      world_.volume_anisotropy = static_cast<float>(v->as_num(0.2));
  }

  const JsonValue* arr = root.get("lights");
  if (!arr || arr->type != JsonValue::Array) {
    if (err) *err = "lights.json missing lights array";
    return false;
  }
  lights_.clear();
  lights_.reserve(arr->arr_val.size());
  for (const auto& lv : arr->arr_val) {
    PdLightDesc ld{};
    if (const auto* v = lv.get("id")) ld.id = static_cast<uint32_t>(v->as_num());
    if (const auto* v = lv.get("name")) ld.name = v->as_str();
    if (const auto* v = lv.get("type")) {
      const std::string ts = v->as_str("POINT");
      if (ts == "SPOT")
        ld.type = shared::AnalyticLightType::Spot;
      else if (ts == "SUN")
        ld.type = shared::AnalyticLightType::Sun;
      else if (ts == "AREA")
        ld.type = shared::AnalyticLightType::AreaDisk;
      else
        ld.type = shared::AnalyticLightType::Point;
    }
    ld.position = parse_vec3(lv.get("position"), ld.position);
    ld.direction = parse_vec3(lv.get("direction"), ld.direction);
    ld.up = parse_vec3(lv.get("up"), ld.up);
    ld.color = parse_vec3(lv.get("color"), ld.color);
    if (const auto* v = lv.get("energy")) ld.energy = static_cast<float>(v->as_num());
    if (const auto* v = lv.get("radius")) ld.radius = static_cast<float>(v->as_num(0.1));
    if (const auto* v = lv.get("size")) ld.size = static_cast<float>(v->as_num(0.25));
    if (const auto* v = lv.get("size_y")) ld.size_y = static_cast<float>(v->as_num(0.25));
    if (const auto* v = lv.get("spot_outer_rad"))
      ld.spot_outer_rad = static_cast<float>(v->as_num(0.61));
    if (const auto* v = lv.get("spot_inner_rad"))
      ld.spot_inner_rad = static_cast<float>(v->as_num(0.305));
    if (const auto* v = lv.get("follow_camera")) ld.follow_camera = v->as_bool(false);
    if (const auto* v = lv.get("animated")) ld.animated = v->as_bool(false);
    if (const auto* v = lv.get("anim_track_id"))
      ld.anim_track_id = static_cast<int32_t>(v->as_num(-1));
    if (const auto* kfs = lv.get("dir_keyframes"); kfs && kfs->type == JsonValue::Array) {
      ld.dir_keyframes.reserve(kfs->arr_val.size());
      for (const auto& entry : kfs->arr_val) {
        if (entry.type != JsonValue::Array) continue;
        float kf_frame = 0.0f;
        Vec3 raw{};
        bool parsed_kf = false;
        if (entry.arr_val.size() >= 4) {
          kf_frame = static_cast<float>(entry.arr_val[0].as_num());
          raw = {
              static_cast<float>(entry.arr_val[1].as_num()),
              static_cast<float>(entry.arr_val[2].as_num()),
              static_cast<float>(entry.arr_val[3].as_num()),
          };
          parsed_kf = true;
        } else if (entry.arr_val.size() >= 2 && entry.arr_val[1].type == JsonValue::Array &&
                   entry.arr_val[1].arr_val.size() >= 3) {
          kf_frame = static_cast<float>(entry.arr_val[0].as_num());
          raw = {
              static_cast<float>(entry.arr_val[1].arr_val[0].as_num()),
              static_cast<float>(entry.arr_val[1].arr_val[1].as_num()),
              static_cast<float>(entry.arr_val[1].arr_val[2].as_num()),
          };
          parsed_kf = true;
        }
        if (parsed_kf) {
          PdLightDesc::DirKeyframe kf{};
          kf.frame = kf_frame;
          const float len = std::sqrt(raw.x * raw.x + raw.y * raw.y + raw.z * raw.z);
          kf.dir = (len > 1e-6f) ? Vec3{raw.x / len, raw.y / len, raw.z / len} : normalize(ld.direction);
          ld.dir_keyframes.push_back(kf);
        }
      }
      std::sort(ld.dir_keyframes.begin(), ld.dir_keyframes.end(),
                [](const PdLightDesc::DirKeyframe& a, const PdLightDesc::DirKeyframe& b) {
                  return a.frame < b.frame;
                });
    }
    // Lift bone-parented marimba glow lights above bars (matches final_4k.blend) and pull
    // slightly inward toward the marimba ring center to prevent bar self-occlusion.
    if (ld.name.size() >= 10u && ld.name.compare(ld.name.size() - 10u, 10u, "_GlowLight") == 0) {
      ld.position.y += 0.040f;
      const float dx = -1.17f - ld.position.x;
      const float dz = 0.80f - ld.position.z;
      const float dlen = std::sqrt(dx * dx + dz * dz);
      if (dlen > 1e-4f) {
        const float step = std::min(0.07f, dlen * 0.5f);
        ld.position.x += (dx / dlen) * step;
        ld.position.z += (dz / dlen) * step;
      }
    }
    lights_.push_back(std::move(ld));
  }
  size_t anim_dir_spots = 0;
  size_t total_dir_kfs = 0;
  for (const auto& l : lights_) {
    if (!l.dir_keyframes.empty()) {
      ++anim_dir_spots;
      total_dir_kfs += l.dir_keyframes.size();
    }
  }
  std::printf("[lights] loaded %zu lights (%zu animated-dir spots, total_dir_kfs=%zu)\n",
              lights_.size(), anim_dir_spots, total_dir_kfs);
  return true;
}

bool PdAsset::load_env_maps(const std::string& path, std::string* err) {
  env_maps_.clear();
  std::ifstream ifs(path, std::ios::binary | std::ios::ate);
  if (!ifs.is_open()) {
    if (err) *err = "cannot open env_maps.bin";
    return false;
  }
  const std::streamsize sz = ifs.tellg();
  if (sz < 16) {
    if (err) *err = "env_maps.bin too small";
    return false;
  }
  ifs.seekg(0, std::ios::beg);
  uint32_t hdr[4]{};
  if (!ifs.read(reinterpret_cast<char*>(hdr), 16)) {
    if (err) *err = "env_maps.bin header read failed";
    return false;
  }
  if (hdr[0] != 0x564E4550u || hdr[1] == 0u || hdr[1] > 5u || hdr[2] == 0u || hdr[3] == 0u) {
    if (err) *err = "env_maps.bin invalid header";
    return false;
  }
  const uint32_t count = hdr[1];
  const uint32_t w = hdr[2];
  const uint32_t h = hdr[3];
  const size_t plane_bytes = size_t(w) * h * 4u;
  if (size_t(sz) < 16u + size_t(count) * plane_bytes) {
    if (err) *err = "env_maps.bin truncated";
    return false;
  }
  env_maps_.resize(count);
  for (uint32_t i = 0; i < count; ++i) {
    env_maps_[i].width = w;
    env_maps_[i].height = h;
    env_maps_[i].rgba.resize(plane_bytes);
    if (!ifs.read(reinterpret_cast<char*>(env_maps_[i].rgba.data()),
                  static_cast<std::streamsize>(plane_bytes))) {
      env_maps_.clear();
      if (err) *err = "env_maps.bin pixel read failed";
      return false;
    }
  }
  std::printf("[env_maps] loaded %u equirect maps (%ux%u)\n", count, w, h);
  return true;
}

bool PdAsset::load_hd_textures(std::string* err) {
  if (hd_textures_loaded_) return !hd_textures_.empty();
  hd_textures_loaded_ = true;
  hd_textures_.clear();
  if (asset_dir_.empty()) {
    if (err) *err = "asset_dir empty";
    return false;
  }
  const std::string path = (std::filesystem::path(asset_dir_) / "hd_textures.bin").string();
  std::ifstream ifs(path, std::ios::binary | std::ios::ate);
  if (!ifs.is_open()) {
    if (err) *err = "hd_textures.bin not found (" + path + ")";
    return false;
  }
  const std::streamsize sz = ifs.tellg();
  if (sz < 32) {
    if (err) *err = "hd_textures.bin too small";
    return false;
  }
  ifs.seekg(0, std::ios::beg);
  uint32_t hdr[8]{};
  if (!ifs.read(reinterpret_cast<char*>(hdr), 32) || hdr[0] != 0x44484450u || hdr[1] != 1u ||
      hdr[2] == 0u || hdr[2] > 128u) {
    if (err) *err = "hd_textures.bin invalid header";
    return false;
  }
  const uint32_t count = hdr[2];
  struct HdDiskEntry {
    uint32_t base_slot, kind, width, height, is_srgb, rsv0;
    uint64_t data_offset, data_bytes, rsv1;
  };
  static_assert(sizeof(HdDiskEntry) == 48, "HdDiskEntry must be 48 bytes");
  if (static_cast<uint64_t>(sz) < 32ull + static_cast<uint64_t>(count) * 48ull) {
    if (err) *err = "hd_textures.bin entry table truncated";
    return false;
  }
  std::vector<HdDiskEntry> entries(count);
  if (!ifs.read(reinterpret_cast<char*>(entries.data()),
                static_cast<std::streamsize>(count) * 48)) {
    if (err) *err = "hd_textures.bin entry table read failed";
    return false;
  }

  hd_textures_.reserve(count);
  for (const auto& e : entries) {
    const uint64_t expected = static_cast<uint64_t>(e.width) * e.height * 4ull;
    if (e.width == 0u || e.height == 0u || e.data_bytes != expected ||
        e.data_offset + e.data_bytes > static_cast<uint64_t>(sz)) {
      hd_textures_.clear();
      if (err) *err = "hd_textures.bin entry payload invalid";
      return false;
    }
    PdHdTexture tex{};
    tex.base_slot = e.base_slot;
    tex.kind = e.kind;
    tex.width = e.width;
    tex.height = e.height;
    tex.is_srgb = (e.is_srgb != 0u);
    tex.rgba.resize(static_cast<size_t>(e.data_bytes));
    ifs.seekg(static_cast<std::streamoff>(e.data_offset), std::ios::beg);
    if (!ifs.read(reinterpret_cast<char*>(tex.rgba.data()),
                  static_cast<std::streamsize>(e.data_bytes))) {
      hd_textures_.clear();
      if (err) *err = "hd_textures.bin pixel read failed";
      return false;
    }
    hd_textures_.push_back(std::move(tex));
  }
  std::printf("[hd_textures] loaded %zu Nano Banana PBR textures from %s\n",
              hd_textures_.size(), path.c_str());
  return true;
}

float PdLookDesc::Curve::at(float x) const {
  if (n == 0u || v.size() != n) return 0.0f;
  for (int c = 0; c < 3; ++c) {
    if (to[c] > from[c]) {
      const float t = clampf((x - from[c]) / (to[c] - from[c]), 0.0f, 1.0f);
      const float idx = t * static_cast<float>(n - 1u);
      const uint32_t i0 = static_cast<uint32_t>(idx);
      const uint32_t i1 = std::min(i0 + 1u, n - 1u);
      const float f = idx - static_cast<float>(i0);
      return v[i0] + (v[i1] - v[i0]) * f;
    }
  }
  // 各通道 From 相等（单通道 LUT）：用第 0 个通道的域。
  return v[0];
}

// look.json: {"view_transform": "AgX", "look": "AgX - Medium High Contrast", "exposure_ev": -2.0,
//             "encode_gain": [1, 0.91, 1],
//             "agx_cube": {"file": "look_agx_srgb.cube", "domain_min": [...], "domain_max": [...]},
//             "contrast_curve": {"file": ...}, "contrast_base": {"file": ...}, "look_mix": 0.2,
//             "scene_scale": [1,1,1], "matrix_rec709_to_egamut": [[...]], "shaper": {...}}
// 读 assets/look/agx_baked_lut.{json,bin}：float16、C 序 [b][g][r][channel]、值已编码为显示 sRGB。
static bool load_baked_lut(const std::string& dir, scene::PdLookDesc::Baked* out, std::string* err) {
  namespace fs = std::filesystem;
  const fs::path jp = fs::path(dir) / "agx_baked_lut.json";
  const fs::path bp = fs::path(dir) / "agx_baked_lut.bin";
  std::error_code ec;
  if (!fs::exists(jp, ec) || !fs::exists(bp, ec)) {
    if (err) *err = "baked AgX LUT missing: " + jp.string();
    return false;
  }
  std::string txt;
  if (!read_text_file(jp.string(), txt, err)) return false;
  JsonValue root;
  JsonParser jp_parser(txt);
  if (!jp_parser.parse(root)) {
    if (err) *err = "agx_baked_lut.json: parse error";
    return false;
  }
  uint32_t grid = 0;
  float vmax = 4.0f;
  std::string order = "b,g,r,channel";
  if (const auto* v = root.get("grid")) grid = static_cast<uint32_t>(v->as_num(0));
  if (const auto* v = root.get("vmax")) vmax = static_cast<float>(v->as_num(4.0));
  if (const auto* v = root.get("axis_order")) order = v->as_str("b,g,r,channel");
  if (grid < 2u) {
    if (err) *err = "agx_baked_lut.json: bad grid";
    return false;
  }
  if (order != "b,g,r,channel") {
    if (err) *err = "agx_baked_lut.json: unsupported axis_order " + order;
    return false;
  }
  std::string blob;
  if (!read_text_file(bp.string(), blob, err)) return false;
  const size_t need = size_t(grid) * grid * grid * 3u * 2u;
  if (blob.size() != need) {
    if (err) *err = "agx_baked_lut.bin: size " + std::to_string(blob.size()) + " != " +
                           std::to_string(need);
    return false;
  }
  const auto* h = reinterpret_cast<const uint16_t*>(blob.data());
  out->rgb.resize(size_t(grid) * grid * grid * 3u);
  for (size_t i = 0; i < out->rgb.size(); ++i) out->rgb[i] = shared::half_to_float(h[i]);
  out->grid = grid;
  out->vmax = vmax;
  out->path = bp.string();
  return out->valid();
}

// 读 assets/pipedream/probes.bin：PDPB + uint32 version + float32[9] header + float16[3] 体素。
bool PdAsset::load_probes(const std::string& path, std::string* err) {
  std::string blob;
  if (!read_text_file(path, blob, err)) return false;
  const size_t hdr_bytes = 4u + 4u + 9u * 4u;
  if (blob.size() < hdr_bytes || blob.compare(0, 4, "PDPB") != 0) {
    if (err) *err = "probes.bin: bad magic/size";
    return false;
  }
  const auto* h = reinterpret_cast<const float*>(blob.data() + 8);
  const uint32_t nx = static_cast<uint32_t>(h[0]), ny = static_cast<uint32_t>(h[1]),
                 nz = static_cast<uint32_t>(h[2]);
  const size_t n = size_t(nx) * ny * nz * 3u;
  if (blob.size() != hdr_bytes + n * 2u) {
    if (err) *err = "probes.bin: payload size mismatch";
    return false;
  }
  probes_.grid[0] = nx;
  probes_.grid[1] = ny;
  probes_.grid[2] = nz;
  for (int i = 0; i < 3; ++i) {
    probes_.bbox_min[i] = h[3 + i];
    probes_.bbox_max[i] = h[6 + i];
  }
  const auto* src = reinterpret_cast<const uint16_t*>(blob.data() + hdr_bytes);
  probes_.rgb.resize(n);
  for (size_t i = 0; i < n; ++i) probes_.rgb[i] = shared::half_to_float(src[i]);
  std::printf("[probes] %ux%ux%u bbox=(%.2f %.2f %.2f)..(%.2f %.2f %.2f) bytes=%zu\n", nx, ny, nz,
              h[3], h[4], h[5], h[6], h[7], h[8], blob.size());
  return probes_.valid();
}

bool PdAsset::load_look_json(const std::string& path, std::string* err) {
  namespace fs = std::filesystem;
  std::string txt;
  if (!read_text_file(path, txt, err)) return false;
  JsonValue root;
  JsonParser jp(txt);
  if (!jp.parse(root)) {
    if (err) *err = "failed to parse " + path;
    return false;
  }
  PdLookDesc d{};
  if (const auto* v = root.get("view_transform")) d.view_transform = v->as_str("agx");
  if (const auto* v = root.get("look")) d.look = v->as_str();
  if (const auto* v = root.get("exposure_ev")) d.exposure_ev = static_cast<float>(v->as_num(-2.0));
  if (const auto* v = root.get("encode_gain")) d.encode_gain = parse_vec3(v, d.encode_gain);
  if (const auto* v = root.get("ocio_config")) d.ocio_config = v->as_str();
  if (const auto* v = root.get("shaper")) {
    if (const auto* mn = v->get("min")) d.shaper_min = static_cast<float>(mn->as_num(d.shaper_min));
    if (const auto* mx = v->get("max")) d.shaper_max = static_cast<float>(mx->as_num(d.shaper_max));
  }

  const fs::path base = fs::path(path).parent_path();

  auto read_cube = [&](const JsonValue* cv, PdLookDesc::Cube& out) -> bool {
    if (!cv) return false;
    const std::string file = cv->get("file") ? cv->get("file")->as_str() : std::string{};
    if (file.empty()) return false;
    std::string ct;
    std::ifstream ifs(base / file, std::ios::binary);
    if (!ifs) {
      if (err) *err = "look.json: missing LUT " + file;
      return false;
    }
    std::ostringstream oss;
    oss << ifs.rdbuf();
    ct = oss.str();
    if (ct.size() > kMaxLookLutBytes) {
      if (err) *err = "look.json: LUT too large " + file;
      return false;
    }
    // .cube（RGB float 文本，DOMAIN_MIN/MAX + LUT_3D_SIZE + size^3 行 r g b）
    std::istringstream is(ct);
    std::string tok;
    uint32_t size = 0;
    float dmin[3] = {0.0f, 0.0f, 0.0f}, dmax[3] = {1.0f, 1.0f, 1.0f};
    std::string line;
    while (std::getline(is, line)) {
      std::istringstream ls(line);
      std::string key;
      if (!(ls >> key)) continue;
      if (key == "LUT_3D_SIZE") {
        ls >> size;
      } else if (key == "DOMAIN_MIN") {
        ls >> dmin[0] >> dmin[1] >> dmin[2];
      } else if (key == "DOMAIN_MAX") {
        ls >> dmax[0] >> dmax[1] >> dmax[2];
      } else if ((key[0] >= '0' && key[0] <= '9') || key[0] == '-' || key[0] == '.') {
        float r = 0.0f, g = 0.0f, b = 0.0f;
        r = std::strtof(key.c_str(), nullptr);
        ls >> g >> b;
        out.rgb.push_back(r);
        out.rgb.push_back(g);
        out.rgb.push_back(b);
      }
    }
    out.size = size;
    out.path = file;
    for (int c = 0; c < 3; ++c) {
      out.domain_min[c] = dmin[c];
      out.domain_max[c] = dmax[c];
    }
    if (!out.valid()) {
      if (err) *err = "look.json: bad LUT " + file;
      return false;
    }
    return true;
  };

  auto read_curve = [&](const JsonValue* cv, PdLookDesc::Curve& out) -> bool {
    if (!cv) return false;
    const std::string file = cv->get("file") ? cv->get("file")->as_str() : std::string{};
    if (file.empty()) return false;
    std::ifstream ifs(base / file, std::ios::binary);
    if (!ifs) {
      if (err) *err = "look.json: missing curve " + file;
      return false;
    }
    std::string line;
    uint32_t n = 0;
    while (std::getline(ifs, line)) {
      std::istringstream ls(line);
      std::string key;
      if (!(ls >> key)) continue;
      if (key == "From") {
        ls >> out.from[0] >> out.from[1] >> out.from[2];
      } else if (key == "To") {
        ls >> out.to[0] >> out.to[1] >> out.to[2];
      } else if (key == "Length") {
        ls >> out.n;
        n = out.n;
        out.v.reserve(n);
      } else if (key == "{") {
        continue;
      } else if ((key[0] >= '0' && key[0] <= '9') || key[0] == '-' || key[0] == '.') {
        out.v.push_back(std::strtof(key.c_str(), nullptr));
      }
    }
    out.path = file;
    if (out.n < 2u || out.v.size() != out.n) {
      if (err) *err = "look.json: bad curve " + file;
      return false;
    }
    return true;
  };

  if (const auto* v = root.get("agx_cube")) {
    if (!read_cube(v, d.agx_cube)) return false;
  }
  // 曲线字段的 JSON 形状是 {"file": "..."}；read_curve 需要文件名，用 get(...)->get("file")。
  auto read_curve_ref = [&](const JsonValue* cv, PdLookDesc::Curve& out) -> bool {
    if (!cv) return true;  // 可选字段
    const JsonValue* fv = cv->get("file");
    if (!fv) return true;
    JsonValue tmp;
    tmp.type = JsonValue::Object;
    tmp.obj_val.emplace_back("file", *fv);
    return read_curve(&tmp, out);
  };
  if (!read_curve_ref(root.get("contrast_curve"), d.contrast_curve)) return false;
  if (!read_curve_ref(root.get("contrast_base"), d.contrast_base)) return false;
  if (const auto* v = root.get("look_mix")) d.look_mix = static_cast<float>(v->as_num(0.2));
  if (const auto* v = root.get("scene_scale")) {
    const Vec3 ss = parse_vec3(v, {1.0f, 1.0f, 1.0f});
    d.scene_scale[0] = ss.x;
    d.scene_scale[1] = ss.y;
    d.scene_scale[2] = ss.z;
  }
  if (const auto* v = root.get("matrix_rec709_to_egamut")) {
    if (v->type == JsonValue::Array && v->arr_val.size() >= 3) {
      for (int r = 0; r < 3; ++r) {
        const JsonValue& row = v->arr_val[static_cast<size_t>(r)];
        for (int c = 0; c < 3; ++c) {
          d.matrix_rec709_to_egamut[r][c] = (row.type == JsonValue::Array &&
                                             row.arr_val.size() >= 3)
                                                ? static_cast<float>(row.arr_val[static_cast<size_t>(c)].as_num(0.0))
                                                : (r == c ? 1.0f : 0.0f);
        }
      }
    }
  }
  look_ = std::move(d);
  // 烘焙 LUT 与 look.json 并列：存在就以它为准（AgX 的权威实现，见 pd_asset.hpp Baked）。
  const std::string lut_dir = (fs::path(path).parent_path() / "look").string();
  // LUT 放在 assets/look/（与 assets/pipedream/ 同级），所以还要检查上一级下的 look/。
  std::string lerr;
  if (!load_baked_lut(lut_dir, &look_.baked_lut, &lerr)) {
    const std::string alt = (fs::path(path).parent_path().parent_path() / "look").string();
    if (load_baked_lut(alt, &look_.baked_lut, &lerr) && !look_.loaded) {
    }
    if (!look_.baked_lut.valid()) {
      std::fprintf(stderr, "[look] baked AgX LUT not found (%s / %s): %s\n", lut_dir.c_str(),
                   alt.c_str(), lerr.c_str());
    }
  }
  if (look_.baked_lut.valid()) {
    std::printf("[look] baked AgX LUT: grid=%u vmax=%.2f (%s)\n", look_.baked_lut.grid,
                look_.baked_lut.vmax, look_.baked_lut.path.c_str());
  }
  return true;
}

bool PdAsset::load_events_json(const std::string& path, std::string* err) {
  std::string txt;
  if (!read_text_file(path, txt, err)) return false;
  JsonValue root;
  JsonParser jp(txt);
  if (!jp.parse(root)) {
    if (err) *err = "failed to parse events.json";
    return false;
  }
  const JsonValue* arr = root.get("events");
  if (!arr || arr->type != JsonValue::Array) {
    if (err) *err = "events.json missing events array";
    return false;
  }
  events_.clear();
  events_.reserve(arr->arr_val.size());
  for (const auto& ev : arr->arr_val) {
    PdNoteEvent ne{};
    if (const auto* v = ev.get("frame")) ne.frame = static_cast<uint32_t>(v->as_num());
    if (const auto* v = ev.get("time")) ne.time_sec = static_cast<float>(v->as_num());
    if (const auto* v = ev.get("instrument_id"))
      ne.instrument_id = static_cast<uint32_t>(v->as_num());
    if (const auto* v = ev.get("instrument")) ne.instrument = v->as_str();
    if (const auto* v = ev.get("intensity")) ne.intensity = static_cast<float>(v->as_num());
    events_.push_back(std::move(ne));
  }
  return true;
}

float PdAsset::sample_material_emission(uint32_t mat_id, float frame_f) const {
  if (mat_id >= materials_.size()) return 0.0f;
  const PdMaterialDesc& md = materials_[mat_id];
  if (md.emission_keyframes.empty()) return md.emission_strength;
  if (frame_f <= md.emission_keyframes.front().first) return md.emission_keyframes.front().second;
  if (frame_f >= md.emission_keyframes.back().first) return md.emission_keyframes.back().second;

  auto it = std::lower_bound(
      md.emission_keyframes.begin(), md.emission_keyframes.end(), frame_f,
      [](const auto& kv, float f) { return kv.first < f; });
  if (it == md.emission_keyframes.begin()) return it->second;
  const auto& b = *it;
  const auto& a = *(it - 1);
  const float span = std::max(1e-4f, b.first - a.first);
  const float t = clampf((frame_f - a.first) / span, 0.0f, 1.0f);
  return a.second + (b.second - a.second) * t;
}

void PdAsset::populate_materials_and_lights(float frame_f,
                                            const shared::CameraParams& cam_for_camfill,
                                            shared::SceneData& out_scene) const {
  out_scene.materials.resize(materials_.size());
  for (size_t i = 0; i < materials_.size(); ++i) {
    const PdMaterialDesc& md = materials_[i];
    shared::Material sm{};
    sm.base_color[0] = md.base_color.x;
    sm.base_color[1] = md.base_color.y;
    sm.base_color[2] = md.base_color.z;
    sm.metallic = md.metallic;
    sm.roughness = clampf(md.roughness, 0.04f, 1.0f);
    sm.ior = md.ior;
    const float em_s = (md.env_reflect && md.emission_keyframes.empty())
                           ? 0.0f
                           : sample_material_emission(static_cast<uint32_t>(i), frame_f);
    sm.emissive[0] = md.emission_color.x * em_s;
    sm.emissive[1] = md.emission_color.y * em_s;
    sm.emissive[2] = md.emission_color.z * em_s;
    sm.flags = 0u;
    if (em_s > 1e-4f) sm.flags |= shared::kSharedMatFlagEmissive;
    if (md.metallic > 0.5f) sm.flags |= shared::kSharedMatFlagMetal;
    if (md.transmission > 0.5f) sm.flags |= shared::kSharedMatFlagThinGlass;
    if (!md.double_sided) sm.flags |= shared::kSharedMatFlagBackfaceCull;
    if (md.alpha_mode == "BLEND") sm.flags |= shared::kSharedMatFlagNoShadow;
    sm.albedo_tex = md.albedo_tex;
    sm.normal_tex = md.normal_tex;
    sm.roughness_tex = md.roughness_tex;
    sm.emissive_tex = md.env_reflect ? -1 : md.emissive_tex;
    out_scene.materials[i] = sm;
  }

  out_scene.lights.clear();
  out_scene.lights.reserve(lights_.size());
  for (const auto& ld : lights_) {
    shared::AnalyticLight al{};
    al.type = static_cast<uint32_t>(ld.type);
    Vec3 pos = ld.position;
    Vec3 dir = ld.sample_direction(frame_f);
    if (ld.follow_camera) {
      pos = {cam_for_camfill.position.x, cam_for_camfill.position.y, cam_for_camfill.position.z};
      const Vec3 fwd = normalize(Vec3{cam_for_camfill.look_at.x - cam_for_camfill.position.x,
                                      cam_for_camfill.look_at.y - cam_for_camfill.position.y,
                                      cam_for_camfill.look_at.z - cam_for_camfill.position.z});
      dir = fwd;
    }
    al.pos[0] = pos.x;
    al.pos[1] = pos.y;
    al.pos[2] = pos.z;
    al.dir[0] = dir.x;
    al.dir[1] = dir.y;
    al.dir[2] = dir.z;

    Vec3 col = ld.color;
    float en = ld.energy;
    if (ld.animated && ld.anim_track_id >= 0) {
      const PdLightKey lk = anim_.sample_light(ld.anim_track_id, frame_f);
      col = {lk.r, lk.g, lk.b};
      en = lk.energy;
    }
    al.color[0] = col.x;
    al.color[1] = col.y;
    al.color[2] = col.z;
    al.energy = en;

    if (ld.type == shared::AnalyticLightType::AreaDisk) {
      al.radius = 0.5f * ld.size;
      al.area = kPi * al.radius * al.radius;
    } else {
      al.radius = ld.radius;
      al.area = 4.0f * kPi * ld.radius * ld.radius;
    }
    if (ld.type == shared::AnalyticLightType::Spot) {
      al.spot_cos_outer = std::cos(0.5f * ld.spot_outer_rad);
      al.spot_cos_inner = std::cos(0.5f * ld.spot_inner_rad);
    } else {
      al.spot_cos_outer = -1.0f;
      al.spot_cos_inner = 1.0f;
    }
    out_scene.lights.push_back(al);
  }
}

void PdAsset::build_cpu_scene(float frame_f, const shared::CameraParams& cam_for_camfill,
                              shared::SceneData& out_scene, bool rebuild_textures) const {
  if (!loaded_) return;
  if (rebuild_textures) {
    out_scene.textures = textures_;
  }
  out_scene.world = world_;
  out_scene.probes = probes_;
  out_scene.default_camera = cam_for_camfill;

  std::vector<Mat4> palette;
  anim_.build_deform_palette(frame_f, palette);

  const uint32_t fi = static_cast<uint32_t>(
      std::clamp(static_cast<int>(std::round(frame_f)), 0, static_cast<int>(anim_.frame_count()) - 1));

  out_scene.vertices.clear();
  out_scene.triangles.clear();
  out_scene.vertices.reserve(meshes_hdr_->vertex_count);
  out_scene.triangles.reserve(meshes_hdr_->index_count / 3u);

  for (uint32_t si = 0; si < meshes_hdr_->submesh_count; ++si) {
    const PdSubmesh& sm = submeshes_[si];
    if (!anim_.is_visible(sm.vis_track_id, fi)) continue;
    // Skip transparent additive glow halo geometry completely in CPU path tracer.
    if (sm.material_id < materials_.size() &&
        (materials_[sm.material_id].alpha_mode == "BLEND" ||
         materials_[sm.material_id].name.find("_halo") != std::string::npos)) {
      continue;
    }

    const uint32_t out_base_v = static_cast<uint32_t>(out_scene.vertices.size());
    const bool has_node = (sm.node_index >= 0 && static_cast<uint32_t>(sm.node_index) < palette.size());
    const Mat4 M = has_node ? palette[static_cast<uint32_t>(sm.node_index)] : identity4();
    const Mat3 N = has_node ? normal_matrix(M) : Mat3{};

    for (uint32_t k = 0; k < sm.vertex_count; ++k) {
      const PdVertex& src = vertices_[sm.first_vertex + k];
      shared::Vertex dst{};
      if (has_node) {
        const Vec3 wp = transform_point(M, {src.pos[0], src.pos[1], src.pos[2]});
        const Vec3 wn = normalize(mul(N, {src.normal[0], src.normal[1], src.normal[2]}));
        const Vec3 wt = normalize(mul(N, {src.tangent[0], src.tangent[1], src.tangent[2]}));
        dst.pos[0] = wp.x;
        dst.pos[1] = wp.y;
        dst.pos[2] = wp.z;
        dst.normal[0] = wn.x;
        dst.normal[1] = wn.y;
        dst.normal[2] = wn.z;
        dst.tangent[0] = wt.x;
        dst.tangent[1] = wt.y;
        dst.tangent[2] = wt.z;
      } else {
        dst.pos[0] = src.pos[0];
        dst.pos[1] = src.pos[1];
        dst.pos[2] = src.pos[2];
        dst.normal[0] = src.normal[0];
        dst.normal[1] = src.normal[1];
        dst.normal[2] = src.normal[2];
        dst.tangent[0] = src.tangent[0];
        dst.tangent[1] = src.tangent[1];
        dst.tangent[2] = src.tangent[2];
      }
      dst.u = src.u;
      dst.v = src.v;
      dst.tangent[3] = src.tangent[3];
      out_scene.vertices.push_back(dst);
    }

    const uint32_t tri_cnt = sm.index_count / 3u;
    for (uint32_t t = 0; t < tri_cnt; ++t) {
      const uint32_t i0 = out_base_v + (indices_[sm.first_index + t * 3u + 0u] - sm.first_vertex);
      const uint32_t i1 = out_base_v + (indices_[sm.first_index + t * 3u + 1u] - sm.first_vertex);
      const uint32_t i2 = out_base_v + (indices_[sm.first_index + t * 3u + 2u] - sm.first_vertex);
      out_scene.triangles.push_back(shared::Triangle{i0, i1, i2, sm.material_id});
    }
  }

  populate_materials_and_lights(frame_f, cam_for_camfill, out_scene);
  shared::rebuild_emissive_table(out_scene);
}

// 时间对齐诊断（见头文件注释）。
//
// 运动强度：对每个动态节点比较 sample_trs(n, f) 与 sample_trs(n, f-1) 的位移，
// 超过 2 mm 记 1；再按 1/30 s 分桶求平均。音符强度：events.json 的 frame 字段（scene 帧）
// 直接落到同一分桶网格 —— 这同时验证 events.json 用的是 scene 帧还是相机本地帧。
namespace {
struct NodeProbe {
  float travel = 0.0f;
  float radius = 0.0f;
  uint32_t node = 0;
  bool dynamic = false;
};

// 每个动态节点在 [t0,t1] 的累计行程，以及它相对全部节点均值的最大偏移（判断是否是"骨骼局部"节点）。
void compute_node_probes(const AnimSampler& anim, float t0_sec, float t1_sec,
                         std::vector<NodeProbe>* out) {
  out->clear();
  const float fps = anim.fps() > 1.0f ? anim.fps() : 30.0f;
  const float f0 = t0_sec * fps, f1 = t1_sec * fps;
  const uint32_t n_nodes = anim.node_count();
  out->resize(n_nodes);
  for (uint32_t n = 0; n < n_nodes; ++n) {
    (*out)[n].node = n;
    const PdNodeRest nrest = anim.nodes()[n];
    (*out)[n].dynamic = nrest.dynamic_index >= 0;
  }
  // 动态节点：逐节点沿时间积分 |dp|
  for (uint32_t n = 0; n < n_nodes; ++n) {
    if (!(*out)[n].dynamic) continue;
    float travel = 0.0f;
    PdTrs prev = anim.sample_trs(n, f0);
    for (float f = f0 + 1.0f; f <= f1; f += 1.0f) {
      const PdTrs cur = anim.sample_trs(n, f);
      const float dx = cur.pos.x - prev.pos.x, dy = cur.pos.y - prev.pos.y, dz = cur.pos.z - prev.pos.z;
      travel += std::sqrt(dx * dx + dy * dy + dz * dz);
      prev = cur;
    }
    (*out)[n].travel = travel;
  }
  // radius：相对所有节点位置均值的最大距离（只在 t0 时刻算一次）
  Vec3 mean{0, 0, 0};
  for (uint32_t n = 0; n < n_nodes; ++n) {
    const PdTrs t = anim.sample_trs(n, f0);
    mean.x += t.pos.x;
    mean.y += t.pos.y;
    mean.z += t.pos.z;
  }
  if (n_nodes > 0u) {
    mean.x /= static_cast<float>(n_nodes);
    mean.y /= static_cast<float>(n_nodes);
    mean.z /= static_cast<float>(n_nodes);
  }
  for (uint32_t n = 0; n < n_nodes; ++n) {
    const PdTrs t = anim.sample_trs(n, f0);
    const float dx = t.pos.x - mean.x, dy = t.pos.y - mean.y, dz = t.pos.z - mean.z;
    (*out)[n].radius = std::sqrt(dx * dx + dy * dy + dz * dz);
  }
}
}

namespace {
// 运动强度 + 事件序列（1/30 s 分桶）：见 PdAsset::event_correlation 说明。
// min_radius > 0 时只统计离节点均值超过该距离的节点（见 correlation_series_far）。
void build_clock_series(const AnimSampler& anim, const std::vector<PdNoteEvent>& events,
                        uint32_t scene_frame_start, float t0_sec, float t1_sec,
                        std::vector<float>* motion_out, std::vector<float>* events_out,
                        float min_radius = 0.0f) {
  const float fps = anim.fps() > 1.0f ? anim.fps() : 30.0f;
  const uint32_t bins = static_cast<uint32_t>(std::max(1.0f, std::round((t1_sec - t0_sec) * fps)));
  std::vector<float> motion(std::max(1u, bins), 0.0f);
  std::vector<float> evs(std::max(1u, bins), 0.0f);
  const float start_f = t0_sec * fps;
  const uint32_t n_nodes = anim.dynamic_node_count();
  // 半径过滤：t0 时刻各动态节点相对均值的距离
  std::vector<uint8_t> use(n_nodes, 1u);
  if (min_radius > 0.0f) {
    std::vector<float> rad;
    {
      std::vector<NodeProbe> probes;
      compute_node_probes(anim, t0_sec, t0_sec, &probes);
      rad.resize(n_nodes);
      for (uint32_t d = 0; d < n_nodes; ++d) rad[d] = probes[d].radius;
    }
    for (uint32_t n = 0; n < n_nodes; ++n) use[n] = (rad[n] > min_radius) ? 1u : 0u;
  }
  for (uint32_t n = 0; n < n_nodes; ++n) {
    if (!use[n]) continue;
    for (uint32_t b = 0; b < bins; ++b) {
      const float f = start_f + static_cast<float>(b);
      if (f < 1.0f) continue;
      const PdTrs a = anim.sample_trs(n, f);
      const PdTrs c = anim.sample_trs(n, f - 1.0f);
      const float dx = a.pos.x - c.pos.x, dy = a.pos.y - c.pos.y, dz = a.pos.z - c.pos.z;
      if (dx * dx + dy * dy + dz * dz > 4e-6f) motion[b] += 1.0f;
    }
  }
  for (float& m : motion) m = std::log1p(m);
  for (const PdNoteEvent& ev : events) {
    // events.json 的 frame 字段按 scene 帧给出；超出本地帧范围时换算为本地帧。
    float local_f = static_cast<float>(ev.frame);
    if (local_f == 0.0f) local_f = ev.time_sec * fps;
    if (local_f > static_cast<float>(anim.frame_count())) local_f -= static_cast<float>(scene_frame_start);
    const float bf = local_f - start_f;
    if (bf >= 0.0f && bf < static_cast<float>(bins)) evs[static_cast<size_t>(bf)] += ev.intensity;
  }
  *motion_out = std::move(motion);
  *events_out = std::move(evs);
}
}  // namespace

float PdAsset::node_travel(uint32_t node_index, float t0_sec, float t1_sec) const {
  const float fps = anim_.fps() > 1.0f ? anim_.fps() : 30.0f;
  const float f0 = t0_sec * fps, f1 = t1_sec * fps;
  float travel = 0.0f;
  for (float f = f0 + 1.0f; f <= f1; f += 1.0f) {
    const PdTrs a = anim_.sample_trs(node_index, f);
    const PdTrs b = anim_.sample_trs(node_index, f - 1.0f);
    const float dx = a.pos.x - b.pos.x, dy = a.pos.y - b.pos.y, dz = a.pos.z - b.pos.z;
    travel += std::sqrt(dx * dx + dy * dy + dz * dz);
  }
  return travel;
}

std::vector<float> PdAsset::node_travel_all(float t0_sec, float t1_sec) const {
  std::vector<NodeProbe> probes;
  compute_node_probes(anim_, t0_sec, t1_sec, &probes);
  std::vector<float> out(probes.size());
  for (size_t i = 0; i < probes.size(); ++i) out[i] = probes[i].travel;
  return out;
}

std::vector<float> PdAsset::node_radius_all(float t0_sec) const {
  std::vector<NodeProbe> probes;
  compute_node_probes(anim_, t0_sec, t0_sec, &probes);
  std::vector<float> out(probes.size());
  for (size_t i = 0; i < probes.size(); ++i) out[i] = probes[i].radius;
  return out;
}

std::vector<uint8_t> PdAsset::submesh_visibility(uint32_t frame_index) const {
  std::vector<uint8_t> out(submesh_count(), 0u);
  for (uint32_t i = 0; i < submesh_count(); ++i) {
    out[i] = anim_.is_visible(submeshes_[i].vis_track_id, frame_index) ? 1u : 0u;
  }
  return out;
}

std::vector<float> PdAsset::correlation_series_far(float t0_sec, float t1_sec,
                                                   float min_radius) const {
  std::vector<float> motion, evs;
  build_clock_series(anim_, events_, anim_.scene_frame_start(), t0_sec, t1_sec, &motion, &evs,
                     min_radius);
  std::vector<float> out;
  out.reserve(motion.size() * 2u);
  out.insert(out.end(), motion.begin(), motion.end());
  out.insert(out.end(), evs.begin(), evs.end());
  return out;
}

std::vector<float> PdAsset::correlation_series(float t0_sec, float t1_sec) const {
  std::vector<float> motion, evs;
  build_clock_series(anim_, events_, anim_.scene_frame_start(), t0_sec, t1_sec, &motion, &evs);
  std::vector<float> out;
  out.reserve(motion.size() * 2u);
  out.insert(out.end(), motion.begin(), motion.end());
  out.insert(out.end(), evs.begin(), evs.end());
  return out;
}

PdAsset::ClockAlignment PdAsset::event_correlation(float t0_sec, float t1_sec,
                                                   float max_shift_frames) const {
  ClockAlignment out{};
  if (!loaded_ || !cameras_.frame_count()) return out;
  const float fps = anim_.fps() > 1.0f ? anim_.fps() : 30.0f;
  std::vector<float> motion, events;
  build_clock_series(anim_, events_, anim_.scene_frame_start(), t0_sec, t1_sec, &motion, &events);
  const uint32_t bins = static_cast<uint32_t>(motion.size());
  if (bins < 8u) return out;
  out.t0_sec = t0_sec;
  out.t1_sec = t1_sec;
  out.motion_bins = bins;
  out.event_bins = bins;
  // 事件先做 +/-2 帧平滑（音符抬手/落槌相对节点运动有少量先后）。
  std::vector<float> ev_s(bins, 0.0f);
  for (uint32_t b = 0; b < bins; ++b) {
    float acc = 0.0f;
    for (int d = -2; d <= 2; ++d) {
      const int j = static_cast<int>(b) + d;
      if (j >= 0 && j < static_cast<int>(bins)) acc += events[static_cast<size_t>(j)];
    }
    ev_s[b] = acc;
  }
  auto score_at = [&](float shift) {
    double sm = 0, se = 0, smm = 0, see = 0, sme = 0;
    uint32_t cnt = 0;
    for (uint32_t b = 0; b < bins; ++b) {
      const float eb = static_cast<float>(b) + shift;
      if (eb < 0.0f || eb >= static_cast<float>(bins - 1u)) continue;
      const uint32_t e0 = static_cast<uint32_t>(eb);
      const float fr = eb - static_cast<float>(e0);
      const float evv = ev_s[e0] * (1.0f - fr) + ev_s[e0 + 1u] * fr;
      sm += motion[b];
      se += evv;
      smm += double(motion[b]) * motion[b];
      see += double(evv) * evv;
      sme += double(motion[b]) * evv;
      ++cnt;
    }
    if (cnt < 8u) return 0.0f;
    const double n = static_cast<double>(cnt);
    const double cov = sme - sm * se / n;
    const double vm = smm - sm * sm / n;
    const double ve = see - se * se / n;
    if (vm <= 1e-9 || ve <= 1e-9) return 0.0f;
    return static_cast<float>(cov / std::sqrt(vm * ve));
  };
  float best = -2.0f;
  float best_shift = 0.0f;
  for (float sh = -max_shift_frames; sh <= max_shift_frames + 1e-3f; sh += 0.25f) {
    const float sc = score_at(sh);
    if (sc > best) {
      best = sc;
      best_shift = sh;
    }
  }
  out.best_shift_frames = best_shift;
  out.best_score = best;
  out.score_at_zero = score_at(0.0f);
  return out;
}

void PdAsset::update_cpu_scene(float frame_f, const shared::CameraParams& cam_for_camfill,
                               shared::SceneData& scene) const {
  // set_prev_camera() 把上一帧的相机位姿挂给 SceneData，供 CPU 降噪的时间重投影使用
  // （场景动态更新会把 SceneData 换掉，历史跨度不能依赖渲染器自持的相机快照）。
  scene.prev_camera = prev_camera_;
  build_cpu_scene(frame_f, cam_for_camfill, scene, false);
}

bool PdAsset::compute_room_bounds(Vec3& out_min, Vec3& out_max) const {
  // Exact closed room enclosure from static cedar floor & steel plate walls/ceiling.
  Vec3 mn{1e9f, 1e9f, 1e9f};
  Vec3 mx{-1e9f, -1e9f, -1e9f};
  bool any = false;
  if (loaded_ && submeshes_ && meshes_hdr_) {
    for (uint32_t i = 0; i < meshes_hdr_->submesh_count; ++i) {
      const PdSubmesh& sm = submeshes_[i];
      if (sm.node_index >= 0) continue;
      if (sm.material_id >= materials_.size()) continue;
      const std::string& mname = materials_[sm.material_id].name;
      if (mname.find("cedfence") == std::string::npos &&
          mname.find("steelplt") == std::string::npos &&
          mname.find("room_floor") == std::string::npos &&
          mname.find("room_wall") == std::string::npos &&
          mname.find("room_ceiling") == std::string::npos) {
        continue;
      }
      mn.x = std::min(mn.x, sm.bounds_min[0]);
      mn.y = std::min(mn.y, sm.bounds_min[1]);
      mn.z = std::min(mn.z, sm.bounds_min[2]);
      mx.x = std::max(mx.x, sm.bounds_max[0]);
      mx.y = std::max(mx.y, sm.bounds_max[1]);
      mx.z = std::max(mx.z, sm.bounds_max[2]);
      any = true;
    }
  }
  if (!any || mn.x >= mx.x || mn.y >= mx.y || mn.z >= mx.z) {
    out_min = Vec3{-3.106f, 0.098f, -0.481f};
    out_max = Vec3{0.781f, 2.319f, 2.629f};
    return false;
  }
  out_min = mn;
  out_max = mx;
  return true;
}

std::string resolve_pipedream_assets_dir(const std::string& explicit_dir) {
  namespace fs = std::filesystem;
  std::error_code ec;
  if (!explicit_dir.empty()) {
    return explicit_dir;
  }
  const char* candidates[] = {
      "assets/chronos_original",
      "chronos_engine/assets/chronos_original",
      "../assets/chronos_original",
#ifdef VKPT_SOURCE_ASSETS_DIR
      VKPT_SOURCE_ASSETS_DIR,
#endif
  };
  for (const char* c : candidates) {
    if (c && c[0] != '\0' && fs::exists(fs::path(c) / "manifest.json", ec)) {
      return std::string(c);
    }
  }
  return {};
}

shared::CameraParams pd_camera_to_shared(const PdCameraFrame& cf) {
  // cf.quat is (x, y, z, w) — see CameraTrack::sample for the verification against the blend.
  const Mat4 rot = mat4_from_trs({0, 0, 0}, {cf.quat[0], cf.quat[1], cf.quat[2], cf.quat[3]}, {1, 1, 1});
  const Vec3 fwd = normalize(transform_direction(rot, {0.0f, 0.0f, -1.0f}));
  const Vec3 up = normalize(transform_direction(rot, {0.0f, 1.0f, 0.0f}));

  shared::CameraParams cp{};
  cp.position = {cf.pos[0], cf.pos[1], cf.pos[2]};
  const float dist = std::max(1.0f, cf.focus_dist);
  cp.look_at = {cp.position.x + fwd.x * dist, cp.position.y + fwd.y * dist,
                cp.position.z + fwd.z * dist};
  cp.world_up = {up.x, up.y, up.z};
  cp.fov_y_deg = cf.fov_y_deg;
  cp.focus_dist = dist;
  // Convert f_stop + focal length -> aperture radius (meters)
  const float f_mm = 24.0f / (2.0f * std::tan(0.5f * deg2rad(cf.fov_y_deg)));
  cp.aperture = (cf.f_stop > 0.1f) ? (0.5f * (f_mm * 0.001f) / cf.f_stop) : 0.0f;
  return cp;
}

}  // namespace vkpt::scene
