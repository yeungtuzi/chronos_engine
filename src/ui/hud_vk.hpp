// hud_vk.hpp — T9 HUD 的 Vulkan 绘制后端（shaders/hud.vert + hud.frag）。
//
// 几何与文字布局全部由 ui::HudPass（与 CPU 后端共用）生成；本类只负责：
//   * 字体图集（16x16 个 8x12 字形，R8）→ VkImage + sampler；
//   * 满屏三角形 Vertex Buffer（Solid 段使用，Font 段使用 Atlas U/V）；
//   * 管线：pos@0 + uv@1 + color@2，push constant = viewport/scale/sRGB 标记；
//   * record()：把 Hud stage 时间戳之间的绘制命令写进调用方传进来的 cmd。
// 顶点数量受 kMaxHudVertices 限制（1080p、2x 缩放约 2 万顶点）。
#pragma once

#include "ui/hud_pass.hpp"
#include "vk/buffer_image.hpp"
#include "vk/context.hpp"
#include "vk/swapchain.hpp"

#include <vector>

namespace vkpt::ui {

constexpr uint32_t kMaxHudVertices = 1u << 16;

class HudVk {
 public:
  HudVk() = default;
  ~HudVk();
  HudVk(const HudVk&) = delete;
  HudVk& operator=(const HudVk&) = delete;

  bool init(const Context& ctx, VkFormat color_format, VkExtent2D viewport,
            OutputColorSpace output_cs = OutputColorSpace::SdrUnorm,
            float hdr_paper_white_nits = 203.0f);
  void destroy();
  void resize(uint32_t width, uint32_t height);
  void set_hdr_config(OutputColorSpace cs, float hdr_paper_white_nits) {
    output_cs_ = cs;
    paper_white_nits_ = hdr_paper_white_nits;
  }

  // 上传顶点（目标帧槽对应的缓冲；kMaxFramesInFlight 双缓冲由调用方保证不重叠）。
  bool upload(const HudVertexList& list);

  // 画面尺寸与缩放（供 main 计算布局）。
  VkExtent2D viewport() const { return viewport_; }
  void set_scale(uint32_t scale) { scale_ = scale == 0 ? 1u : scale; }

  // 在 frame.cmd 上记录：颜色混合（线性）、无深度；按 Solid/Atlas 分段 draw。
  // dst_layout 必须为 COLOR_ATTACHMENT_OPTIMAL，调用方负责前后转换。
  // 需在 cmd 处于动态渲染实例（vkCmdBeginRendering）内调用。
  void record(VkCommandBuffer cmd, uint32_t frame_slot) const;

  bool ready() const { return ready_; }

 private:
  const Context* ctx_ = nullptr;
  VkFormat format_ = VK_FORMAT_UNDEFINED;
  OutputColorSpace output_cs_ = OutputColorSpace::SdrUnorm;
  float paper_white_nits_ = 203.0f;
  VkExtent2D viewport_{};
  uint32_t scale_ = 2;

  VkShaderModule vert_ = VK_NULL_HANDLE;
  VkShaderModule frag_ = VK_NULL_HANDLE;
  VkSampler sampler_ = VK_NULL_HANDLE;
  VkImage atlas_image_ = VK_NULL_HANDLE;
  VkDeviceMemory atlas_memory_ = VK_NULL_HANDLE;
  VkImageView atlas_view_ = VK_NULL_HANDLE;
  VkPipelineLayout layout_ = VK_NULL_HANDLE;
  VkPipeline pipeline_ = VK_NULL_HANDLE;
  VkDescriptorSetLayout set_layout_ = VK_NULL_HANDLE;
  VkDescriptorPool pool_ = VK_NULL_HANDLE;
  VkDescriptorSet set_ = VK_NULL_HANDLE;
  bool initialized_ = false;

  std::vector<Buffer> owned_buffers_;
  std::vector<VkBuffer> vbuffers_;
  std::vector<uint32_t> vcounts_;
  std::vector<HudPass::HudDrawCmd> cmds_;
  HudVertexList pending_{};  // 最近一次 upload() 的顶点（record() 拷进目标槽）

  bool ready_ = false;
};

}  // namespace vkpt::ui
