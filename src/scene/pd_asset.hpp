// pd_asset.hpp — Pipe Dream binary & JSON asset loader (mmap + std430 alignment + AnimSampler + CameraTrack).
//
// All binary structs match tools/export_realtime_assets.py and GLSL std430 alignment rules:
//   - PdVertex         (48 B, alignas(16)): matches shaders/include/material.glsl :: GpuVertex
//   - PdSubmesh        (64 B, alignas(16)): mesh subrange + node_index + vis_track_id + AABB
//   - PdTextureHeader  (96 B, alignas(8)) : RGBA8 + full mip chain descriptor inside meshes.bin
//   - PdNodeRest      (192 B, alignas(16)): node hierarchy + rest TRS + inv_bind (col-major mat4) + name
//   - PdTrackQuant     (64 B, alignas(16)): int16 dequantization min/scale for pos & scale
//   - PdQuantTRS       (20 B, align 2)     : 10 x int16 (pos[3], quat[4], scale[3])
//   - PdLightKey       (16 B, alignas(16)): rgb + energy per sample
//   - PdCameraFrame    (48 B, alignas(16)): pos+fov_y, quat_xyzw, near/far/focus/fstop
#pragma once

#include "scene/math.hpp"
#include "shared/material.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace vkpt::scene {

// ============================================================ Binary file contracts
inline constexpr uint32_t kPdMeshesMagic = 0x534D4450u;   // 'PDMS'
inline constexpr uint32_t kPdAnimMagic = 0x4E414450u;     // 'PDAN'
inline constexpr uint32_t kPdCamerasMagic = 0x4D434450u;  // 'PDCM'
inline constexpr uint32_t kPdAssetVersion = 1u;

#pragma pack(push, 1)
struct PdMeshesHeader {
  uint32_t magic;
  uint32_t version;
  uint32_t vertex_count;
  uint32_t index_count;
  uint32_t submesh_count;
  uint32_t texture_count;
  uint64_t verts_offset;
  uint64_t indices_offset;
  uint64_t submeshes_offset;
  uint64_t tex_hdrs_offset;
  uint64_t tex_blob_offset;
  uint64_t tex_blob_bytes;
  uint64_t reserved0;
  uint64_t reserved1;
  uint8_t pad[40];
};
static_assert(sizeof(PdMeshesHeader) == 128, "PdMeshesHeader must be 128 bytes");

struct PdVertex {
  float pos[3];
  float u;
  float normal[3];
  float v;
  float tangent[4];
};
static_assert(sizeof(PdVertex) == 48, "PdVertex must be 48 bytes (std430 GpuVertex)");

struct PdSubmesh {
  uint32_t first_vertex;
  uint32_t vertex_count;
  uint32_t first_index;
  uint32_t index_count;
  uint32_t material_id;
  int32_t node_index;
  int32_t vis_track_id;
  uint32_t flags;  // bit0: dynamic, bit1: double_sided, bit2: emissive
  float bounds_min[3];
  uint32_t pad0;
  float bounds_max[3];
  uint32_t pad1;
};
static_assert(sizeof(PdSubmesh) == 64, "PdSubmesh must be 64 bytes (std430)");

struct PdTextureHeader {
  char name[64];
  uint32_t width;
  uint32_t height;
  uint32_t mip_count;
  uint32_t is_srgb;
  uint64_t data_offset;
  uint64_t data_bytes;
};
static_assert(sizeof(PdTextureHeader) == 96, "PdTextureHeader must be 96 bytes");

struct PdAnimHeader {
  uint32_t magic;
  uint32_t version;
  float fps;
  float sample_fps;
  uint32_t scene_frame_start;
  uint32_t frame_count;
  uint32_t sample_count;
  uint32_t node_count;
  uint32_t dynamic_node_count;
  uint32_t vis_track_count;
  uint32_t vis_bytes_per_track;
  uint32_t light_track_count;
  uint32_t reserved0;
  uint64_t nodes_offset;
  uint64_t quant_offset;
  uint64_t trs_offset;
  uint64_t vis_offset;
  uint64_t light_offset;
  uint8_t pad[36];
};
static_assert(sizeof(PdAnimHeader) == 128, "PdAnimHeader must be 128 bytes");

struct PdNodeRest {
  int32_t parent_index;
  int32_t dynamic_index;
  uint32_t flags;  // bit0: dynamic, bit1: halo_local
  uint32_t pad0;
  float rest_pos[3];
  uint32_t pad1;
  float rest_quat[4];  // xyzw
  float rest_scale[3];
  uint32_t pad2;
  float inv_bind[16];  // column-major 4x4
  char name[64];
};
static_assert(sizeof(PdNodeRest) == 192, "PdNodeRest must be 192 bytes (std430)");

struct PdTrackQuant {
  float pos_min[3];
  uint32_t pad0;
  float pos_scale[3];
  uint32_t pad1;
  float scale_min[3];
  uint32_t pad2;
  float scale_scale[3];
  uint32_t pad3;
};
static_assert(sizeof(PdTrackQuant) == 64, "PdTrackQuant must be 64 bytes (std430)");

struct PdQuantTRS {
  int16_t pos[3];
  int16_t quat[4];  // xyzw normalized * 32767
  int16_t scale[3];
};
static_assert(sizeof(PdQuantTRS) == 20, "PdQuantTRS must be 20 bytes");

struct PdLightKey {
  float r, g, b, energy;
};
static_assert(sizeof(PdLightKey) == 16, "PdLightKey must be 16 bytes (std430)");

struct PdCamerasHeader {
  uint32_t magic;
  uint32_t version;
  uint32_t scene_frame_start;
  uint32_t frame_count;
  uint32_t cut_count;
  uint32_t primary_cut_count;
  uint32_t reserved0;
  uint64_t cuts_offset;
  uint64_t frames_offset;
  float fov_y_deg_default;
  float near_plane;
  float far_plane;
  uint8_t pad[8];
};
static_assert(sizeof(PdCamerasHeader) == 64, "PdCamerasHeader must be 64 bytes");

struct PdCameraFrame {
  float pos[3];
  float fov_y_deg;
  float quat[4];  // xyzw
  float near_plane;
  float far_plane;
  float focus_dist;
  float f_stop;
};
static_assert(sizeof(PdCameraFrame) == 48, "PdCameraFrame must be 48 bytes (std430)");
#pragma pack(pop)

// ============================================================ Runtime types
// ---- Offline display transform (look.json) -------------------------------------------
// 离线成片的观感 = Blender view transform AgX + look "AgX - Medium High Contrast"
// + 烘进 blend 的曝光（-2.0 EV）+ 编码端 G 增益（0.91）。look.json 由
// tools/gen_look_luts.py 用 Blender 自带 OCIO config 烘焙成可移植的 LUT/参数表，
// 运行时由 shared/look.hpp 复刻（CPU 后处理与 Vulkan post shader 共用同一契约）。
struct PdLookDesc {
  std::string view_transform = "aces";  // "agx" | "aces" | "none"（look.json 缺失时的旧行为）
  std::string look = "AgX - Medium High Contrast";
  float exposure_ev = -2.0f;
  Vec3 encode_gain{1.0f, 1.0f, 1.0f};
  bool loaded = false;  // look.json 存在且解析成功

  // AgX display view（OCIO AgX Base sRGB）：scene-linear(Rec.709) -> E-gamut log2 -> 3D LUT ->
  // power 2.4 -> (Linear Rec.709 -> sRGB). lut3d 为 N^3 * 3 的连续 rgb 表。
  struct Cube {
    std::string path;          // 相对 look.json 的文件名（诊断用）
    uint32_t size = 0;
    float domain_min[3]{0.0f, 0.0f, 0.0f};
    float domain_max[3]{1.0f, 1.0f, 1.0f};
    std::vector<float> rgb;    // 长度 size^3 * 3
    bool valid() const { return size >= 2u && rgb.size() == size_t(size) * size * size * 3u; }
  };
  float shaper_min = -12.47393f;     // AllocationTransform lg2 输入域（与 OCIO config 一致）
  float shaper_max = 12.5260688117f;
  Cube agx_cube;                     // look_agx_srgb.cube（AgX Base sRGB 的 formation LUT）

  // look "AgX - Medium High Contrast"：模型（display-referred，逐通道）
  //   y = look_mix * lu(e(y)) + (1 - look_mix) * y
  // e = filmic_to_0-85_1-011、lu = filmic_to_0-70_1-03（spi1d，按 OCIO 语义在幂 2.2 编码空间内
  // 使用）。look_mix = 0.2 由离线成片（120p 样片 t=8.5 / t=45.3）与实时 HDR 逐对拟合得出，见
  // tools/check_look.py；Blender/OCIO 直接探针在该 look 的 1D 灰度上不是良定义的。
  struct Curve {
    std::string path;                // 来源 LUT（诊断用）
    uint32_t n = 0;
    float from[3]{0.0f, 0.0f, 0.0f};  // spi1d 的 From 三元组
    float to[3]{0.0f, 0.0f, 0.0f};    // spi1d 的 To 三元组
    std::vector<float> v;             // 长度 n
    float at(float x) const;          // 分段线性采样（越界钳位）
  };
  Curve contrast_curve;  // filmic_to_0-85_1-011.spi1d（e）
  Curve contrast_base;   // filmic_to_0-70_1-03.spi1d（lu）
  float look_mix = 0.2f;  // 对比度分量权重（0 = 关闭 look）

  // 烘焙 AgX LUT（assets/look/agx_baked_lut.{bin,json}）：由 final_4k.blend 自己的
  // view_transform=AgX + look "AgX - Medium High Contrast" + exposure -2.0 经 save_render
  // 烘成，值是 *已编码的显示 sRGB*。采样域为 u = sqrt(x/vmax)*(N-1) 的三线性插值，
  // CPU 与 Vulkan 共用（shared/look.hpp :: Look::sample_baked）。
  // 这是 AgX 的唯一权威实现：不要在本文件再叠加任何 OCIO 参数化（shaper/pow/sRGB 编码）。
  struct Baked {
    uint32_t grid = 0;              // 64
    float vmax = 4.0f;
    std::vector<float> rgb;         // grid^3 * 3，C 序 [b][g][r][channel]，已解码为 float
    std::string path;
    bool valid() const { return grid >= 2u && rgb.size() == size_t(grid) * grid * grid * 3u; }
  };
  Baked baked_lut;
  float matrix_rec709_to_egamut[3][3] = {{1, 0, 0}, {0, 1, 0}, {0, 0, 1}};
  // scene-linear -> AgX 链的分通道附加增益（曝光扫描标定用，默认 1）。
  float scene_scale[3] = {1.0f, 1.0f, 1.0f};

  // 生成 LUT 时使用的配置/来源（写 stderr 做诊断，不参与渲染）
  std::string ocio_config;
};

struct PdTrs {
  Vec3 pos{0.0f, 0.0f, 0.0f};
  Vec4 quat{0.0f, 0.0f, 0.0f, 1.0f};  // xyzw
  Vec3 scale{1.0f, 1.0f, 1.0f};
};

struct PdMaterialDesc {
  uint32_t id = 0;
  std::string name;
  Vec3 base_color{0.8f, 0.8f, 0.8f};
  float metallic = 0.0f;
  float roughness = 0.5f;
  float ior = 1.45f;
  float transmission = 0.0f;
  Vec3 emission_color{0.0f, 0.0f, 0.0f};
  float emission_strength = 0.0f;
  std::string alpha_mode = "OPAQUE";
  float alpha_cutoff = 0.5f;
  bool double_sided = true;
  int32_t albedo_tex = -1;
  int32_t normal_tex = -1;
  int32_t roughness_tex = -1;
  int32_t emissive_tex = -1;
  bool env_reflect = false;
  std::vector<std::pair<float, float>> emission_keyframes;
};

struct PdLightDesc {
  struct DirKeyframe {
    float frame = 0.0f;
    Vec3 dir{0.0f, -1.0f, 0.0f};
  };

  uint32_t id = 0;
  std::string name;
  shared::AnalyticLightType type = shared::AnalyticLightType::Point;
  Vec3 position{0.0f, 0.0f, 0.0f};
  Vec3 direction{0.0f, -1.0f, 0.0f};
  Vec3 up{0.0f, 1.0f, 0.0f};
  Vec3 color{1.0f, 1.0f, 1.0f};
  float energy = 0.0f;
  float radius = 0.1f;
  float size = 0.25f;
  float size_y = 0.25f;
  float spot_outer_rad = 0.61f;
  float spot_inner_rad = 0.305f;
  bool follow_camera = false;
  bool animated = false;
  int32_t anim_track_id = -1;
  std::vector<DirKeyframe> dir_keyframes;

  Vec3 sample_direction(float frame_f) const;
};

struct PdNoteEvent {
  uint32_t frame = 0;
  float time_sec = 0.0f;
  uint32_t instrument_id = 0;
  std::string instrument;
  float intensity = 0.0f;
};

// Cross-platform read-only mmap wrapper
class MmapFile {
 public:
  MmapFile() = default;
  ~MmapFile();

  MmapFile(const MmapFile&) = delete;
  MmapFile& operator=(const MmapFile&) = delete;
  MmapFile(MmapFile&& other) noexcept;
  MmapFile& operator=(MmapFile&& other) noexcept;

  bool open(const std::string& path, std::string* err = nullptr);
  void close();

  bool valid() const { return data_ != nullptr; }
  const uint8_t* data() const { return data_; }
  size_t size() const { return size_; }

 private:
  const uint8_t* data_ = nullptr;
  size_t size_ = 0;
#ifdef _WIN32
  void* file_handle_ = nullptr;
  void* map_handle_ = nullptr;
#else
  int fd_ = -1;
#endif
};

// ============================================================ Samplers
class AnimSampler {
 public:
  bool bind(const uint8_t* blob, size_t size, std::string* err = nullptr);

  float fps() const { return hdr_ ? hdr_->fps : 30.0f; }
  float sample_fps() const { return hdr_ ? hdr_->sample_fps : 30.0f; }
  uint32_t scene_frame_start() const { return hdr_ ? hdr_->scene_frame_start : 301u; }
  uint32_t frame_count() const { return hdr_ ? hdr_->frame_count : 0u; }
  uint32_t sample_count() const { return hdr_ ? hdr_->sample_count : 0u; }
  uint32_t node_count() const { return hdr_ ? hdr_->node_count : 0u; }
  uint32_t dynamic_node_count() const { return hdr_ ? hdr_->dynamic_node_count : 0u; }
  uint32_t vis_track_count() const { return hdr_ ? hdr_->vis_track_count : 0u; }
  uint32_t light_track_count() const { return hdr_ ? hdr_->light_track_count : 0u; }

  const PdNodeRest* nodes() const { return nodes_; }

  PdTrs sample_trs(uint32_t node_index, float frame_f) const;
  Mat4 sample_world_matrix(uint32_t node_index, float frame_f) const;
  // Deform matrix for skinned/rigid bone-driven submesh: world(frame) * inv_bind (for bone), or world(frame) (for halo_local).
  Mat4 sample_deform_matrix(uint32_t node_index, float frame_f) const;
  void build_deform_palette(float frame_f, std::vector<Mat4>& out_palette) const;

  bool is_visible(int32_t vis_track_id, uint32_t frame_idx) const;
  PdLightKey sample_light(int32_t anim_track_id, float frame_f) const;

 private:
  const PdAnimHeader* hdr_ = nullptr;
  const PdNodeRest* nodes_ = nullptr;
  const PdTrackQuant* quant_ = nullptr;
  const PdQuantTRS* trs_ = nullptr;
  const uint8_t* vis_ = nullptr;
  const PdLightKey* lights_ = nullptr;
};

class CameraTrack {
 public:
  bool bind(const uint8_t* blob, size_t size, std::string* err = nullptr);

  uint32_t frame_count() const { return hdr_ ? hdr_->frame_count : 0u; }
  uint32_t scene_frame_start() const { return hdr_ ? hdr_->scene_frame_start : 301u; }
  float default_fov_y_deg() const { return hdr_ ? hdr_->fov_y_deg_default : 20.11f; }
  float near_plane() const { return hdr_ ? hdr_->near_plane : 0.01f; }
  float far_plane() const { return hdr_ ? hdr_->far_plane : 50.0f; }

  PdCameraFrame sample(float frame_f) const;
  bool is_cut_between(float prev_frame_f, float cur_frame_f) const;
  const std::vector<uint32_t>& cut_frames() const { return cut_frames_; }

 private:
  const PdCamerasHeader* hdr_ = nullptr;
  const PdCameraFrame* frames_ = nullptr;
  std::vector<uint32_t> cut_frames_;
};

// ============================================================ PdAsset
class PdAsset {
 public:
  bool load(const std::string& asset_dir, std::string* err = nullptr);
  bool is_loaded() const { return loaded_; }
  const shared::SceneData::IrradianceProbe& probes() const { return probes_; }
  const std::string& asset_dir() const { return asset_dir_; }

  // Populate CPU-neutral SceneData at animation frame `frame_f` (0..6122).
  // `cam_for_camfill` positions camera-attached fill lights (`CamFill`).
  void build_cpu_scene(float frame_f, const shared::CameraParams& cam_for_camfill,
                       shared::SceneData& out_scene, bool rebuild_textures = true) const;

  // Update only animated vertex positions/normals, lights & material emissions on an existing SceneData.
  void update_cpu_scene(float frame_f, const shared::CameraParams& cam_for_camfill,
                        shared::SceneData& scene) const;
  // 上一帧的相机位姿（时间重投影用）；由主循环每帧设置。
  void set_prev_camera(const shared::CameraParams& cam) { prev_camera_ = cam; }

  const PdVertex* vertices() const { return vertices_; }
  uint32_t vertex_count() const { return meshes_hdr_ ? meshes_hdr_->vertex_count : 0u; }
  const uint32_t* indices() const { return indices_; }
  uint32_t index_count() const { return meshes_hdr_ ? meshes_hdr_->index_count : 0u; }
  const PdSubmesh* submeshes() const { return submeshes_; }
  uint32_t submesh_count() const { return meshes_hdr_ ? meshes_hdr_->submesh_count : 0u; }

  const std::vector<PdMaterialDesc>& materials() const { return materials_; }
  const std::vector<PdLightDesc>& lights() const { return lights_; }
  const std::vector<shared::TextureMipChain>& textures() const { return textures_; }
  struct PdEnvMap {
    uint32_t width = 0;
    uint32_t height = 0;
    std::vector<uint8_t> rgba;
  };
  const std::vector<PdEnvMap>& env_maps() const { return env_maps_; }
  struct PdHdTexture {
    uint32_t base_slot = 0;
    uint32_t kind = 0;  // 0 = albedo_override, 1 = normal_map, 2 = roughness_map
    uint32_t width = 0;
    uint32_t height = 0;
    bool is_srgb = false;
    std::vector<uint8_t> rgba;
  };
  bool load_hd_textures(std::string* err = nullptr);
  const std::vector<PdHdTexture>& hd_textures() const { return hd_textures_; }
  const std::vector<PdNoteEvent>& events() const { return events_; }
  const shared::WorldParams& world() const { return world_; }
  const PdLookDesc& look() const { return look_; }

  const AnimSampler& anim() const { return anim_; }
  const CameraTrack& camera_track() const { return cameras_; }

  float sample_material_emission(uint32_t mat_id, float frame_f) const;
  // 时间对齐诊断：以 anim.bin 中"轴位移超过阈值 / 可见性翻转"的节点数作运动强度信号，
  // 与 events.json 的音符数在同一时刻做滑动相关，给出 node/light 轨道与相机轨道的时间差
  // （帧）。相机轨道按 Blender scene 帧 1:1 导出（export_realtime_assets.py §7）；
  // 节点轨道按 sample 序号导出（§8），两者若起点不同则有固定偏移。
  // 参数：计算区间 [t0_sec, t1_sec]，搜索偏移 ±max_shift_frames（可为小数，步长 0.25 帧）。
  struct ClockAlignment {
    float best_shift_frames = 0.0f;  // events 对应时刻 = 相机时刻 - best_shift_frames
    float best_score = 0.0f;         // 归一化互相关峰值（1 = 完全一致）
    float score_at_zero = 0.0f;      // 偏移 0 时的互相关
    uint32_t motion_bins = 0;
    uint32_t event_bins = 0;
    float t0_sec = 0.0f;
    float t1_sec = 0.0f;
  };
  ClockAlignment event_correlation(float t0_sec, float t1_sec,
                                   float max_shift_frames = 16.0f) const;
  // 同一滑窗的原始分桶（行=分桶，列=0 运动强度(log1p)、1 事件数），便于脚本复算。
  std::vector<float> correlation_series(float t0_sec, float t1_sec) const;
  // 只统计"远离场景均值"（radius > min_radius）的节点：骨骼局部节点（自身 pos 不动、
  // 只是被绘制在骨骼坐标系里）行程恒为 0，会稀释整体信号。
  std::vector<float> correlation_series_far(float t0_sec, float t1_sec,
                                            float min_radius = 1.0f) const;
  // 单节点在 [t0, t1] 内的累计路径长度（米）：用于确认"节点轨道有没有在动"。
  float node_travel(uint32_t node_index, float t0_sec, float t1_sec) const;
  std::vector<float> node_travel_all(float t0_sec, float t1_sec) const;  // 每节点累计行程（米）
  std::vector<float> node_radius_all(float t0_sec) const;               // 每节点离节点均值的距离
  // 子网格可见性指示（1 = 帧 fi 可见），仅用于诊断动画轨道是否随时间变化。
  std::vector<uint8_t> submesh_visibility(uint32_t frame_index) const;

  float duration_sec() const { return duration_sec_; }
  float fps() const { return anim_.fps(); }
  uint32_t frame_count() const { return anim_.frame_count(); }
  // Closed room interior AABB derived from static shell meshes (floor/walls/ceiling).
  bool compute_room_bounds(Vec3& out_min, Vec3& out_max) const;

 private:
  bool load_textures(std::string* err);
  bool load_materials_json(const std::string& path, std::string* err);
  bool load_lights_json(const std::string& path, std::string* err);
  bool load_events_json(const std::string& path, std::string* err);
  bool load_look_json(const std::string& path, std::string* err);
  bool load_probes(const std::string& path, std::string* err);
  bool load_env_maps(const std::string& path, std::string* err);
  void populate_materials_and_lights(float frame_f, const shared::CameraParams& cam_for_camfill,
                                     shared::SceneData& out_scene) const;

  bool loaded_ = false;
  std::string asset_dir_;
  float duration_sec_ = 204.0686f;

  MmapFile meshes_mmap_;
  MmapFile anim_mmap_;
  MmapFile cameras_mmap_;

  const PdMeshesHeader* meshes_hdr_ = nullptr;
  const PdVertex* vertices_ = nullptr;
  const uint32_t* indices_ = nullptr;
  const PdSubmesh* submeshes_ = nullptr;
  const PdTextureHeader* tex_headers_ = nullptr;

  AnimSampler anim_;
  CameraTrack cameras_;

  std::vector<shared::TextureMipChain> textures_;
  std::vector<PdEnvMap> env_maps_;
  std::vector<PdHdTexture> hd_textures_;
  bool hd_textures_loaded_ = false;
  std::vector<PdMaterialDesc> materials_;
  std::vector<PdLightDesc> lights_;
  std::vector<PdNoteEvent> events_;
  shared::WorldParams world_{};
  shared::SceneData::IrradianceProbe probes_{};
  PdLookDesc look_{};
  shared::CameraParams prev_camera_{};
};

// Resolve asset directory from explicit override, cwd, executable-relative, or compile-time VKPT_SOURCE_ASSETS_DIR.
std::string resolve_pipedream_assets_dir(const std::string& explicit_dir);

// Convert PdCameraFrame (pos + quat_xyzw + fov_y) to shared::CameraParams & engine basis.
shared::CameraParams pd_camera_to_shared(const PdCameraFrame& cf);

// Quaternion helper: build column-major Mat4 from TRS (pos, xyzw quat, scale).
Mat4 mat4_from_trs(const Vec3& pos, const Vec4& quat_xyzw, const Vec3& scale);

}  // namespace vkpt::scene
