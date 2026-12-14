// procedural_textures.hpp — CPU 程序化 PBR 贴图库（1024x1024 + 完整 mip 链）。
//
// 内置程序化纹理与完整 mip 链生成。目标是在三档预设切换 mip_bias（-0.5/0/+1）与
// maxAnisotropy（2/8/16）时，远景斜视角出现清晰的纹理锐度差异，因此：
//   * 全部贴图 1024x1024、2 的幂、完整 mip 链（1024→1，共 11 级）；
//   * mip 逐级用 2x2 盒式降采样（正确带限 + 各向异性采样在 GPU 侧由 sampler 完成）；
//   * 法线贴图**在高度场上做 mip 降采样后重新求导**（2x2 水平的平方平均，即低通能量守恒），
//     而不是对切空间法线向量做平均 —— 后者在粗糙 mip 上会丢失大尺度凹凸（著名的法线地图 mip 伪影）。
//
// 输出格式（与 `vk::upload_image_mip_staged` / RGBA8_UNORM + SRGB 视图一一对应）：
//   * Albedo：RGBA8_UNORM，RGB 为**线性空间**反照率（CPU 后端直接线性使用；Vulkan 端用
//     *_SRGB 视图采样即得线性值），A=255；
//   * Roughness：RGBA8_UNORM，**R 通道** = 粗糙度（线性），G/B = 1（避免着色器取错通道出现 0），
//     A = 255。描述符层可按需要做 ORM 打包（T5/T6 消费方决定）；
//   * Normal：RGBA8_UNORM，RGB 为切空间法线 [0,255] 映射、B=0 表示由 (x,y) 重建 z，
//     A = 255（即民用 glTF 约定 n = f(x, y, sqrt(1-x²-y²))）。
//
// TextureMaterialId → TextureSet 的映射（PBR 材质 ID → 贴图集合）是 T5/T6/T4b 的共同契约，改动需同步。
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <string_view>
#include <vector>

#include "scene/math.hpp"

namespace vkpt::scene {

// 输出贴图所用的像素格式（也是土星结构体的唯一约定）。
enum class TextureFormat : uint8_t { RGBA8_UNORM = 0 };

// 单个 mip 级：width*height*4 字节；首级 1024x1024 = 4 MiB。
struct TextureMip {
  uint32_t width = 0;
  uint32_t height = 0;
  uint32_t row_bytes = 0;      // = width * 4
  size_t offset = 0;           // 在 TextureSet::data 中的字节偏移
};

// 一张贴图（含完整 mip 链）。像素数据以单块连续缓冲存放（GL_RGBA8 + glGenerateMipmap
// 的 CPU 等价物：data[offset .. offset + row_bytes * height)）。
struct Texture2D {
  std::string_view name;       // "marble_albedo" 等（稳定名，日志/运行时查找用）
  TextureFormat format = TextureFormat::RGBA8_UNORM;
  uint32_t base_width = 0;
  uint32_t base_height = 0;
  uint32_t mip_count = 0;
  std::vector<TextureMip> mips;
  std::vector<uint8_t> data;   // 全部 mip 依次拼接

  const uint8_t* mip_pixels(uint32_t level) const {
    return level < mips.size() ? data.data() + mips[level].offset : nullptr;
  }
  bool valid() const {
    return mip_count > 0 && mips.size() == mip_count && data.size() == bytes();
  }
  size_t bytes() const {
    size_t total = 0;
    for (const auto& m : mips) total += static_cast<size_t>(m.row_bytes) * m.height;
    return total;
  }
};

// 单套 PBR 材质贴图集合。
struct TextureSet {
  std::string_view name;       // "marble" / "brick" / "brushed_metal"
  Texture2D albedo;            // 反照率（线性 RGBA8）
  Texture2D roughness;         // 粗糙度（R 通道有效）
  Texture2D normal;            // 切空间法线（高度场均方导数）
  Texture2D ao;                // 环境光遮蔽（可选；无贴图时 mip_count == 0）
};

// 场景材质 ID（scene.hpp 的 MaterialId 与此一致；贴图选择即由它决定）。
enum class TextureMaterialId : uint8_t {
  kMarble = 0,       // 棋盘大理石：albedo + roughness + normal
  kBrick = 1,        // 砖石：albedo + normal
  kBrushedMetal = 2, // 拉丝金属：roughness + normal
  kPlaster = 3,      // 灰泥（顶棚/拱腹）：albedo + normal（细分砖纹）
  kCount = 4,
};

struct TextureLibraryOptions {
  uint32_t size = 1024;   // 基级边长（2 的幂；默认 1024 ⇒ 11 级 mip）
  uint32_t seed = 0x5EEDu;
  uint32_t thread_count = 0;  // 0 = 由实现选择（当前为 1，生成逻辑保持确定性）
};

// 生成整个库：4 套贴图，全部带完整 mip 链。
//   mips：每张贴图的 mip 级数（size=1024 时为 11）；全部贴图相同。
//   总字节：约 4*(3~4 张) * 5.6 MiB ≈ 65 MiB（CPU 侧，生成耗时数秒数量级；只在启动时做一次）。
class TextureLibrary {
 public:
  bool build(const TextureLibraryOptions& opts, std::string* err);
  void clear();

  bool built() const { return built_; }
  uint32_t mips() const { return mips_; }
  uint32_t size() const { return size_; }
  size_t total_bytes() const { return total_bytes_; }

  const TextureSet& set(size_t index) const { return sets_[index]; }
  size_t set_count() const { return sets_.size(); }
  // 按材质 ID 取贴图集合；超出范围返回灰泥集合。
  const TextureSet& set(TextureMaterialId id) const;

 private:
  std::array<TextureSet, static_cast<size_t>(TextureMaterialId::kCount)> sets_{};
  std::vector<Texture2D*> owned_placeholders_{};  // 保持 TextureSet 中 Texture2D 的稳定地址
  uint32_t mips_ = 0;
  uint32_t size_ = 0;
  size_t total_bytes_ = 0;
  bool built_ = false;
};

// ---------------------------------------------------------------- 单个贴图生成器
// 这些函数独立于 TextureLibrary，便于 CPU 后端（T4b）或调试工具单独复用。
// 高度/标量场用 float（[0,1]），颜色用 Vec3（线性空间）。

// 2D 值噪声（确定性哈希 + 双三次平滑插值），周期 NW x NH 个晶格（保证与整张图无缝平铺）。
float value_noise(float x, float y, int period_x, int period_y, uint32_t seed);
// 分形叠加（fBm）：octaves 层，频率逐层 ×2、幅度 ×0.5。
float fbm(float x, float y, int period, int octaves, uint32_t seed);

// 棋盘大理石：黑金与白灰两色相间的 2x2 棋盘块（每块 512），块内大理石纹。
//   height：返回高度场（供法线 mip 生成）；albedo/roughness 由同一掩码派生，保证一致。
void generate_marble(uint32_t size, uint32_t seed, std::vector<float>* height,
                     std::vector<Vec3>* albedo, std::vector<float>* roughness);

// 砖石：水平皮数（每皮 ~size/16 像素）+ 错缝；albedo 给出砖色/灰缝色，height 给出凸起。
void generate_brick(uint32_t size, uint32_t seed, std::vector<float>* height,
                    std::vector<Vec3>* albedo);

// 拉丝金属：沿 U 方向的各向异性拉丝槽 + 稀疏划痕；roughness 在 [0.05, 0.35] 内变化。
void generate_brushed_metal(uint32_t size, uint32_t seed, std::vector<float>* height,
                            std::vector<float>* roughness);

// 灰泥/顶棚：细腻的凹凸 + 涂料轻微斑驳（albedo 近中性）。
void generate_plaster(uint32_t size, uint32_t seed, std::vector<float>* height,
                      std::vector<Vec3>* albedo);

// 由高度场生成切空间法线贴图数据（stores z = 0 约定），写入 RGBA8 目标。
void height_to_normal_rgba8(const std::vector<float>& height, uint32_t size, float strength,
                            std::vector<uint8_t>* out);
// 标量场 → RGBA8（R = 值，G/B = 值，A = 255）。
void scalar_to_rgba8(const std::vector<float>& values, std::vector<uint8_t>* out);
// 线性颜色 → RGBA8（A = 255）。
void color_to_rgba8(const std::vector<Vec3>& colors, std::vector<uint8_t>* out);

// 高度场 2x2 盒式降采样（周期回绕）。
void downsample_height(const std::vector<float>& src, uint32_t src_size, std::vector<float>* dst);
void downsample_scalar(const std::vector<float>& src, uint32_t src_size, std::vector<float>* dst);
void downsample_color(const std::vector<Vec3>& src, uint32_t src_size, std::vector<Vec3>* dst);

inline constexpr int kTextureCountPerSet = 4;  // albedo / roughness / normal / ao

}  // namespace vkpt::scene
