// scene.hpp — 康奈尔回廊（Sponza-lite 拱廊中庭）：确定性程序化几何 + GPU-ready 打包布局。
//
// 内置程序化测试场景接口。设计目标：零外部资产依赖，用 C++ 代码在启动时（~几十毫秒）
// 生成一个专门凸显路径追踪 GI / 多次反弹 / 软阴影 / 焦散近似 / 材质反射的室内场景：
//
//   * 两层拱廊中庭：底层 + 二层各一圈柱廊（圆柱 + 柱础 + 柱头 + 拱券楔石/拱腹 + 拱肩墙）；
//   * 棋盘大理石地面（2x2 块/每 4x4 米，贴图读板缝）+ 红/绿漫反射侧墙（Color Bleeding 源）；
//   * 中央回廊顶棚的天窗开口（矩形洞口 + 窗格梁 + 倾斜光柱几何提示），太阳斜射形成
//     「光斑 + 软阴影 + 光柱」；天窗直射光在 CPU 后端用矩形发光面近似（可控方差）；
//   * 4 块高亮 Emissive 灯板（up-facing 与 down-facing 交替），全部三角面进入发光面列表
//     （`SceneData::emissive_triangles`）供 NEE 采样，并进入 TLAS；
//   * 粗糙度 0.04→0.90 的金属/电介质球阵（8+1 球，中央为清漆陶瓷球），验证反射/焦散近似；
//   * 旋转动态雕塑：非均匀缩放 + 自转 + 倾斜 + 绕中庭公转（7,680 个三角面），用于验证
//     TLAS 每帧 update 与 Motion Vectors（上一帧变换与当前帧变换均写入顶点流）。
//
// 三角面规模：31,144 面（15k–40k 区间），确定性（无 <random>，无平台浮点依赖的哈希）。
//
// ============================================================================ 布局
// 顶点流 `SceneData::vertices`：约 32k 顶点 × 40 字节，**无 padding 缝隙的紧密 AoS**，
// 因此可以同时按 `float[10]` 与 `uint2[5]` 精确索引（同一块内存的两种视图）：
//
//   字节   0..11   float3 position   世界位置（动态实例已乘当前帧变换）
//         12..23   float3 normal     世界法线（单位，已乘逆转置的归一化）
//         24..31   float2 uv         纹理坐标；由平面投影生成，可按 uv_scale 缩放为任意平铺
//                                   （地面 0.25 ⇒ 4 米一块的棋盘，墙面 0.5 ⇒ 2 米）
//         32..35   uint32 material    MaterialId（顶点材质；实例可覆盖）
//         36..39   uint32 prev_row    prev_transforms 的行号（= TLAS instanceId）
//
//   别名视图（同一 allocations）：float* f = (float*)vertices; uint32_t* u = (uint32_t*)vertices;
//     pos{f[10i+0..2]}  n{f[10i+3..5]}  uv{f[10i+6..7]}  mat{u[10i+8]}  prev{u[10i+9]}
//
// 切线不在顶点流里（省 8 字节/顶点，且避免与法线 mip 生成耦合），在着色期由 (n, uv) 重建：
//   up  = |cross(n,(0,1,0))| < 1e-3 ? (0,0,1) : (0,1,0)      // 地面用 Z 作参考轴
//   t   = normalize(cross(up, n)); b = cross(n, t)            // 右手切空间，手性恒 +1
// CPU 后端（T4b）实现同名函数 `tangent_basis(n)`，结果逐位一致。
//
// GLSL 读取（T5/T6 的 geometry.glsl）：顶点缓冲以 `layout(std430, binding=...) readonly buffer
// Vert { float data[]; }` 声明，用 `data[10*v+k]` 取（k 见上表）；**不要**用 vec3/vec4 结构体
// 直接映射（std430 的 vec3 步长 16 会错位）。
//
// 其它缓冲：
//   * indices：uint32 三角形列表，3 个/面，**CW 绕序**（frontFace = VK_FRONT_FACE_CLOCKWISE）；
//   * materials：`Material`（40 B：4 个 vec3 步长 16 + 6 个标量），索引 = 顶点材质 ID；
//   * instances：`Instance`（80 B = mat3x4 世界变换 + 3 个 uint4 判据），索引 = TLAS instanceId；
//   * prev_transforms：`Mat3x4`（48 B，std430 mat3x4 对齐），行号 = 顶点 `prev_row`；
//     第 k 行为第 k 个实例的**上一帧**世界变换（无动态则与当前帧相同）；
//   * emissive_triangles：`EmissiveTriangle`（48 B），自发光三角面（NEE 采样清单）；
//   * light_samples：`LightSampleRect`（72 B）—— 4 块灯板 + 3 个天窗格 = 7 个矩形面积光（比例采样用）。
//
// 静态场景与动态实例：`SceneData::static_instance_count` 之后的实例为动态（雕塑）；
// `build()` 以 delta_seconds 推进雕塑时间并**重写**其顶点（当前世界位置 + prev_row 指向上一帧
// 变换），供 TLAS update 使用。
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "scene/math.hpp"

namespace vkpt::scene {

// ============================================================ 格式常量（GPU 契约）
inline constexpr uint32_t kVertexBytes = 40;
inline constexpr uint32_t kVertexFloats = 10;
inline constexpr uint32_t kMaterialBytes = 40;
inline constexpr uint32_t kInstanceBytes = 80;
inline constexpr uint32_t kPrevTransformBytes = 48;
inline constexpr uint32_t kEmissiveTriangleBytes = 64;
inline constexpr uint32_t kLightRectBytes = 72;  // pack(1)：4 个 Vec3（16B 步长）+ 2 float + 2 uint32
inline constexpr uint32_t kMeshRefBytes = 64;

// 顶点属性字节偏移（相对顶点起点，stride = kVertexBytes）。
struct VertexAttributeOffsets {
  uint32_t position;
  uint32_t normal;
  uint32_t uv;
  uint32_t material;
  uint32_t prev_row;
};
inline constexpr VertexAttributeOffsets kVertexAttributeOffsets = {
    /*position=*/0u, /*normal=*/12u, /*uv=*/24u, /*material=*/32u, /*prev_row=*/36u};

// 材质 ID（几何生成与贴图集合的映射契约；见 procedural_textures.hpp 的 TextureMaterialId）。
enum class MaterialId : uint32_t {
  kMarbleFloor = 0,
  kMarbleStep = 1,
  kRedWall = 2,
  kGreenWall = 3,
  kStoneTiles = 4,      // 砖石（拱肩墙/柱身/中庭侧壁）
  kMetalBrushed = 5,
  kEmissiveLamp = 6,
  kCausticEmitter = 7,
  kGlazing = 8,
  kJade = 9,            // 电介质测试球（绿）
  kCeramic = 10,        // 电介质测试球（白）
  kChrome = 11,         // 金属测试球
  kGold = 12,
  kCopper = 13,
  kBrass = 14,
  kStatue = 15,
  kSkylightBar = 16,
  kCount = 17,
};
inline constexpr uint32_t kMaterialCount = static_cast<uint32_t>(MaterialId::kCount);
inline constexpr bool is_metal_material(MaterialId id) {
  return id == MaterialId::kMetalBrushed || id == MaterialId::kChrome || id == MaterialId::kGold ||
         id == MaterialId::kCopper || id == MaterialId::kBrass;
}
inline constexpr bool is_emissive_material(MaterialId id) {
  return id == MaterialId::kEmissiveLamp || id == MaterialId::kCausticEmitter;
}

// ============================================================ 顶点
#pragma pack(push, 1)
// 40 字节；字段偏移见 kVertexAttributeOffsets。
struct Vertex {
  float px, py, pz;        // +0   世界位置（动态实例已乘当前帧变换）
  float nx, ny, nz;        // +12  世界法线（单位长度；动态实例已乘逆转置）
  float u, v;              // +24  纹理坐标（世界尺度：1 UV 单位 = 1 米，玩家按贴图平铺量缩放）
  uint32_t material;       // +32  MaterialId
  uint32_t prev_row;       // +36  prev_transforms 中的行号（实例索引）
};
#pragma pack(pop)
static_assert(sizeof(Vertex) == kVertexBytes, "Vertex must be 40 bytes");
static_assert(offsetof(Vertex, nx) == kVertexAttributeOffsets.normal, "vertex layout drift");
static_assert(offsetof(Vertex, u) == kVertexAttributeOffsets.uv, "vertex layout drift");
static_assert(offsetof(Vertex, material) == kVertexAttributeOffsets.material, "vertex layout drift");
static_assert(offsetof(Vertex, prev_row) == kVertexAttributeOffsets.prev_row, "vertex layout drift");

// ============================================================ 材质（40 字节）
// std430 里 `vec3` 占 16 字节（对齐 4、步长 4），因此结构体按 4 字节紧密打包，GPU 侧用
// 显式 offset 读取即可（GLSL: `layout(std430) buffer Mat { Material m[]; }` + `m[i].albedo`）。
#pragma pack(push, 1)
struct Material {
  Vec3 albedo;              // +0   线性反照率（金属时即 F0）
  float roughness;          // +12  [0.04, 1.0]
  float metallic;           // +16  [0,1]
  float emissive_strength;  // +20  发光强度倍率（相对太阳 irradiance 20.0；0 = 不发光）
  float ior;                // +24  折射率（1.0 = 不使用）
  float transmission;       // +28  透射度 [0,1]（1 = 薄玻璃）
  uint32_t flags;           // +32  MaterialFlags 位或
  uint16_t texture_set;     // +36  TextureMaterialId（procedural_textures 的贴图集合）
  uint16_t pad0;            // +38
};
#pragma pack(pop)
static_assert(sizeof(Material) == kMaterialBytes, "Material must be 40 bytes");

enum MaterialFlags : uint32_t {
  kMatFlagNone = 0u,
  kMatFlagEmissive = 1u << 0,   // 进入发光面列表（NEE）
  kMatFlagMetal = 1u << 1,      // 金属工作流（无漫反射）
  kMatFlagThinGlass = 1u << 2,  // 薄玻璃：反射 + 透射，无折射偏移（天窗）
  kMatFlagAnisotropic = 1u << 3,
  kMatFlagCoat = 1u << 4,       // 清漆层（中央陶瓷球）
};

// ============================================================ 实例（TLAS）
// 80 字节 = mat3x4 (48) + 8 个 uint32 (32)。
#pragma pack(push, 1)
struct Instance {
  float transform[12];  // +0  mat3x4 列主序：col0(4B)+col1(4B)+col2(4B)+col3(4B)
  uint32_t mesh_index;  // +48 SceneData::meshes 索引（动态实例 = 其模板网格）
  uint32_t first_vertex;// +52 顶点段起点（实例内三角形 v → 全局顶点 first_vertex + v）
  uint32_t vertex_count;// +56
  uint32_t first_index; // +60 实例索引段起点（= 模板网格 first_index；发光面遍历用）
  uint32_t index_count; // +64 实例内索引数
  uint32_t material;    // +68 实例级材质覆盖（0xFFFFFFFF = 用顶点材质）
  uint32_t flags;       // +72 InstanceFlags
  uint32_t pad0;        // +76
};
#pragma pack(pop)
static_assert(sizeof(Instance) == kInstanceBytes, "Instance must be 80 bytes");

enum InstanceFlags : uint32_t {
  kInstanceFlagNone = 0u,
  kInstanceFlagDynamic = 1u << 0,   // 每帧变换变化（TLAS 用 UPDATE 模式而非 REBUILD）
  kInstanceFlagEmissive = 1u << 1,
};

#pragma pack(push, 1)
// 64 字节：6 个 uint32（24B）+ 3+3 个 float（24B）= 48B；刻意补 16B 对齐。
struct MeshRef {
  uint32_t first_vertex;
  uint32_t vertex_count;
  uint32_t first_index;
  uint32_t index_count;
  uint32_t material;       // 单材质网格；-1 (0xFFFFFFFF) = 顶点自带材质
  uint32_t flags;
  float bounds_min[3];
  float bounds_max[3];
  uint32_t pad[4];
};
#pragma pack(pop)
static_assert(sizeof(MeshRef) == kMeshRefBytes, "MeshRef must be 64 bytes");

// 上一帧变换（std430 mat3x4：3 个 vec4，每列一个）。
#pragma pack(push, 1)
struct Mat3x4 {
  float m[12];
};
#pragma pack(pop)
static_assert(sizeof(Mat3x4) == kPrevTransformBytes, "Mat3x4 must be 48 bytes");

// ============================================================ 发光面（NEE）
// 64 字节：4 个 vec3（各 16 字节步长，vec3 不跨 16 字节边界）+ 4 个 uint32。
#pragma pack(push, 1)
struct EmissiveTriangle {
  Vec3 v0;              // +0
  Vec3 e1;              // +12  v1 - v0
  Vec3 e2;              // +24  v2 - v0
  Vec3 normal;          // +36  几何法线（朝外 = 发光方向）
  // +48；vec3 步长 16，故 next 字段从 +48 起
  uint32_t instance;    // +48  TLAS instanceId
  uint32_t primitive;   // +52  实例内三角形号（BVH 排序前的原始 primitive id）
  uint32_t material;    // +56
  uint32_t pad;         // +60
};
#pragma pack(pop)
inline constexpr uint32_t kEmissiveTriangleStride = 64;
static_assert(sizeof(EmissiveTriangle) == kEmissiveTriangleStride, "EmissiveTriangle must be 64 bytes");

// 矩形面积光（灯板 / 天窗格）：NEE 采样用。
#pragma pack(push, 1)
struct LightSampleRect {
  // 4 个 vec3（各 16 字节步长 = 64B）+ 2 float + 2 uint32 = 72 字节，无内部 padding。
  Vec3 center;          // +0
  Vec3 axis_u;          // +12  半宽向量（|u| = 半宽）
  Vec3 axis_v;          // +24  半高向量
  Vec3 normal;          // +36  发光方向
  Vec3 radiance;        // +48  发光辐射亮度（linear，未归一；太阳 irradiance 参考值 = 20）
  float area;           // +60  4|u×v|
  uint32_t material;    // +64
  uint32_t pad;         // +68
};
#pragma pack(pop)
inline constexpr uint32_t kLightRectStride = 72;  // pack(1) 下 4*16 + 4*2
static_assert(sizeof(LightSampleRect) == kLightRectStride, "LightSampleRect stride drift");

// ============================================================ 单材质网格清单（IMAGINE 风格）
// 每块静态几何在顶点流里是连续段 + 索引段；TLAS 用 BLAS 复用（同材质同几何一条 BLAS）时按此表。
struct StaticMeshRecord {
  uint32_t first_vertex;
  uint32_t vertex_count;
  uint32_t first_index;
  uint32_t index_count;
  uint32_t material;        // 单材质（0xFFFFFFFF = 混合材质，按顶点材质）
  uint32_t instance_index;  // 对应 instances[] 下标（一个网格可能被多个实例共享）
};
inline constexpr uint32_t kStaticMeshRecordBytes = 24;

// ============================================================ 场景数据
class SceneData {
 public:
  // 由 `build()` 填充，只读。
  std::vector<Vertex> vertices;
  std::vector<uint32_t> indices;
  std::vector<Material> materials;             // 大小 = kMaterialCount
  std::vector<Instance> instances;
  std::vector<Mat3x4> prev_transforms;         // 大小 = instances.size()
  std::vector<MeshRef> meshes;
  std::vector<StaticMeshRecord> static_meshes;  // 静态单材质网格清单（TLAS/BLAS 复用用）
  // 只有单面竖直壁的实例（所有顶点法线都是水平 ±X/±Z，无朝上/朝下法线）：两侧主墙。
  // 这类网格没有「外侧」概念，TLAS 中按双面（cull none）提交。
  std::vector<uint32_t> open_instances;
  // 静态「薄片」实例（地板拼缝、柱脚收边、装饰线脚等 <10cm 厚的单面/双面条带）：几何没有明确
  // 外侧，与 open_instances 一样在绕序统计中跳过，GPU 侧按双面提交。
  std::vector<uint32_t> thin_instances;
  std::vector<EmissiveTriangle> emissive_triangles;
  std::vector<LightSampleRect> light_samples;
  Vec3 bounds_min{}, bounds_max{};

  uint32_t static_instance_count = 0;  // 前 N 个实例是静态（TLAS REBUILD 用）
  uint32_t emissive_triangle_count() const { return static_cast<uint32_t>(emissive_triangles.size()); }
  uint32_t triangle_count() const { return static_cast<uint32_t>(indices.size() / 3); }
  uint32_t light_count() const { return static_cast<uint32_t>(light_samples.size()); }
  // 动态实例（雕塑）的当前世界变换 mat3x4（列主序，12 个 float）。
  const float* dynamic_transform() const {
    return (sculpture_instance_ != 0xFFFFFFFFu) ? instances[sculpture_instance_].transform : nullptr;
  }
  // 雕塑模板几何（局部空间）：渲染器做「动态几何重算」或 CPU 后端取模板时用。
  const std::vector<Vertex>& sculpture_template() const { return sculpture_template_; }
  const std::vector<uint32_t>& sculpture_indices() const { return sculpture_local_indices_; }
  uint32_t sculpture_instance() const { return sculpture_instance_; }

  // 场景光源常量（与材质里的 emissive_strength 同口径：太阳 irradiance = kSunStrength）。
  static constexpr float kSunStrength = 20.0f;

  // 按 ISO 8601 之类的时间推进动态雕塑；delta_seconds > 0 时重写动态实例的顶点与 prev_transforms。
  // 在 build() 之后调用；第 0 帧（delta=0）保证与 build() 结果一致。
  void update(double delta_seconds);

  // 雕塑当前旋转进度（秒），调试/日志用。
  double animation_time() const { return anim_time_; }
  // 雕塑模板（局部空间）绕序与顶点法线的冲突计数；非 0 表示 build 产生了绕序错误。
  uint32_t sculpture_winding_errors() const { return sculpture_winding_errors_; }
  // 构建期检测到的「绕序/法线不一致」三角形数（含接缝上的零面积三角形，按顶点是否共享区分），
  // 以及零面积（退化）三角形数；两者都应远小于总数（--dump-scene 机械校验）。
  uint32_t nonconforming_triangles() const { return nonconforming_triangles_; }

  // 重新生成全部数据（确定性；同一参数再次调用结果逐位相同）。
  bool build();

  size_t vertex_bytes() const { return vertices.size() * sizeof(Vertex); }
  size_t index_bytes() const { return indices.size() * sizeof(uint32_t); }

  // ---------------- 顶点字段原始指针（配合 kVertexAttributeOffsets 与 kVertexBytes 步进）
  const uint8_t* vertex_base() const {
    return vertices.empty() ? nullptr : reinterpret_cast<const uint8_t*>(vertices.data());
  }
  const float* positions() const {
    return vertex_base() ? reinterpret_cast<const float*>(vertex_base() + kVertexAttributeOffsets.position)
                         : nullptr;
  }
  const float* normals() const {
    return vertex_base() ? reinterpret_cast<const float*>(vertex_base() + kVertexAttributeOffsets.normal)
                         : nullptr;
  }
  const float* uvs() const {
    return vertex_base() ? reinterpret_cast<const float*>(vertex_base() + kVertexAttributeOffsets.uv)
                         : nullptr;
  }

 private:
  void build_materials();
  void build_shell();
  void build_columns_and_arches();
  void build_gallery();
  void build_skylight();
  void build_lamps();
  void build_balls();
  void build_sculpture();
  void update_sculpture(bool rebuild_prev);

  // ---- 几何写入工具（所有面写入都经过这里，保证绕序/法线/UV/材质/prev_row 一致）
  // 添加四边形 p0..p3（世界空间，顺序任意），法线 = outward（外表面朝向）+ 平面 UV 投影。
  // uv_scale 缩放、uv_off 平移；函数内部按 (B−A)×(C−A) 与 outward 的符号把绕序统一为 CW。
  void add_quad(const Vec3 p[4], Vec3 outward, uint32_t material, uint32_t instance_id,
                float uv_scale = 1.0f, float uv_off = 0.0f);
  // 添加三角形（世界空间）。自动选择 (a,b,c)/(a,c,b) 使外表面绕序为 CW；
  // 若三点退化（面积 0）则保持原顺序并写零面积三角形（由审计跳过）。
  void add_triangle(Vec3 a, Vec3 b, Vec3 c, Vec3 outward, Vec3 uv_a, Vec3 uv_uvu, Vec3 uv_uvv,
                    float uv_off, uint32_t material, uint32_t instance_id);
  // 写入一个顶点（世界坐标）并返回其相对当前网格起点的局部索引。
  uint32_t emit_vertex(Vec3 pos, Vec3 nrm, Vec2 uv, uint32_t material, uint32_t instance_id);
  // 提交当前网格（一次性几何），返回 MeshRef 索引。包围盒在 `bounds_space` 空间计算
  // （identity = 世界；雕塑用局部空间，免得每帧 TLAS 重建时又被世界位置污染）。
  uint32_t commit_mesh(Mat4 bounds_space = Mat4{});
  void begin_mesh();
  // 构建期审计：平直着色网格（每顶点独占）的三角形几何法线必须与顶点法线同向。
  void audit_winding();
  // 添加轴对齐盒子（中心/半尺寸，世界空间）。
  void add_box(Vec3 center, Vec3 half, uint32_t material, uint32_t instance_id,
               float uv_scale = 1.0f, float uv_off = 0.0f);
  // 按下标添加四边形（CW，从外侧看）：内部按几何判号决定 (i1,i2)/(i3,i2) 的向序。
  void emit_winding_cw(uint32_t i0, uint32_t i1, uint32_t i2, uint32_t i3, Vec3 outward);
  // 带显式逐角 UV 的四边形（球面极区/雕塑等非常规参数化用）。
  void add_quad_uv(const float uv_u[4][2], const Vec3 p[4], Vec3 outward, uint32_t material,
                   uint32_t instance_id);
  // 添加圆柱（沿 Y 轴，底面中心/半径/高度，segments 段；可选端盖）。
  void add_cylinder(Vec3 base_center, float radius, float height, uint32_t segments, uint32_t material,
                    uint32_t instance_id, bool cap_top, bool cap_bottom);
  void finalize();

  double anim_time_ = 0.0;
  uint32_t sculpture_instance_ = 0xFFFFFFFFu;
  uint32_t sculpture_mesh_ = 0xFFFFFFFFu;
  uint32_t sculpture_first_vertex_ = 0;   // 模板顶点在顶点流中的连续段
  uint32_t sculpture_vertex_count_ = 0;
  uint32_t sculpture_first_index_ = 0;
  uint32_t sculpture_index_count_ = 0;
  std::vector<Vertex> sculpture_template_;  // 局部空间模板（未经世界变换）
  std::vector<uint32_t> sculpture_local_indices_;
  uint32_t skylight_light_base_ = 0;        // 天窗格面积光在 light_samples 中的起始下标
  uint32_t sculpture_winding_errors_ = 0;   // 雕塑模板绕序自检（应为 0）
  uint32_t nonconforming_triangles_ = 0;    // 绕序/法线不一致的三角形（见上方注释）
  // 生成过程中的辅助累加
  std::vector<uint32_t> pending_indices_;   // 当前网格的局部索引（相对网格首顶点）
  uint32_t mesh_first_vertex_ = 0;
};

}  // namespace vkpt::scene
