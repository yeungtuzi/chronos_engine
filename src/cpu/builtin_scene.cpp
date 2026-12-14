#include "cpu/builtin_scene.hpp"

#include <cmath>
#include <cstdint>

namespace vkpt::cpu {
namespace {

using shared::Material;
using shared::SceneData;
using shared::TextureMipChain;
using shared::TextureMipLevel;
using shared::Triangle;
using shared::Vec2;
using shared::Vec3;
using shared::Vertex;

uint8_t float_to_u8(float x) {
  const float c = shared::clampf(x, 0.0f, 1.0f);
  return static_cast<uint8_t>(std::lround(c * 255.0f));
}

void build_mip_chain(TextureMipChain& chain) {
  if (chain.mips.empty()) return;
  while (chain.mips.back().width > 1 || chain.mips.back().height > 1) {
    const TextureMipLevel& prev = chain.mips.back();
    const uint32_t nw = std::max(1u, prev.width / 2u);
    const uint32_t nh = std::max(1u, prev.height / 2u);
    TextureMipLevel next{};
    next.width = nw;
    next.height = nh;
    next.rgba8.resize(static_cast<size_t>(nw) * nh * 4u);

    for (uint32_t y = 0; y < nh; ++y) {
      for (uint32_t x = 0; x < nw; ++x) {
        const uint32_t sx0 = std::min(x * 2u, prev.width - 1u);
        const uint32_t sx1 = std::min(x * 2u + 1u, prev.width - 1u);
        const uint32_t sy0 = std::min(y * 2u, prev.height - 1u);
        const uint32_t sy1 = std::min(y * 2u + 1u, prev.height - 1u);
        const uint32_t xs[2] = {sx0, sx1};
        const uint32_t ys[2] = {sy0, sy1};

        float accum[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (int dy = 0; dy < 2; ++dy) {
          for (int dx = 0; dx < 2; ++dx) {
            const size_t off = (static_cast<size_t>(ys[dy]) * prev.width + xs[dx]) * 4u;
            for (int c = 0; c < 3; ++c) {
              const float v = static_cast<float>(prev.rgba8[off + static_cast<size_t>(c)]) / 255.0f;
              accum[c] += chain.is_srgb ? shared::srgb_to_linear(v) : v;
            }
            accum[3] += static_cast<float>(prev.rgba8[off + 3u]) / 255.0f;
          }
        }
        const size_t dst = (static_cast<size_t>(y) * nw + x) * 4u;
        for (int c = 0; c < 3; ++c) {
          const float lin = accum[c] * 0.25f;
          next.rgba8[dst + static_cast<size_t>(c)] =
              float_to_u8(chain.is_srgb ? shared::linear_to_srgb(lin) : lin);
        }
        next.rgba8[dst + 3u] = float_to_u8(accum[3] * 0.25f);
      }
    }
    chain.mips.push_back(std::move(next));
  }
}

TextureMipChain make_marble_checker_albedo(uint32_t size) {
  TextureMipChain chain{};
  chain.is_srgb = true;
  TextureMipLevel base{};
  base.width = size;
  base.height = size;
  base.rgba8.resize(static_cast<size_t>(size) * size * 4u);

  for (uint32_t y = 0; y < size; ++y) {
    for (uint32_t x = 0; x < size; ++x) {
      const float u = static_cast<float>(x) / static_cast<float>(size);
      const float v = static_cast<float>(y) / static_cast<float>(size);
      const int cx = static_cast<int>(std::floor(u * 2.0f));
      const int cy = static_cast<int>(std::floor(v * 2.0f));
      const bool light_tile = ((cx + cy) & 1) == 0;
      const float vein =
          0.5f + 0.5f * std::sin((u * 14.0f + v * 9.0f) + 2.2f * std::sin(u * 19.0f - v * 11.0f));
      const float grout_x = std::abs(std::fmod(u * 2.0f, 1.0f) - 0.5f);
      const float grout_y = std::abs(std::fmod(v * 2.0f, 1.0f) - 0.5f);
      const bool is_grout = (grout_x > 0.485f || grout_y > 0.485f);

      Vec3 col{};
      if (is_grout) {
        col = {0.22f, 0.21f, 0.20f};
      } else if (light_tile) {
        col = shared::mix(Vec3{0.78f, 0.76f, 0.72f}, Vec3{0.58f, 0.56f, 0.53f}, vein * 0.35f);
      } else {
        col = shared::mix(Vec3{0.18f, 0.20f, 0.23f}, Vec3{0.32f, 0.34f, 0.37f}, vein * 0.45f);
      }
      const size_t off = (static_cast<size_t>(y) * size + x) * 4u;
      base.rgba8[off + 0] = float_to_u8(col.x);
      base.rgba8[off + 1] = float_to_u8(col.y);
      base.rgba8[off + 2] = float_to_u8(col.z);
      base.rgba8[off + 3] = 255;
    }
  }
  chain.mips.push_back(std::move(base));
  build_mip_chain(chain);
  return chain;
}

TextureMipChain make_marble_roughness(uint32_t size) {
  TextureMipChain chain{};
  chain.is_srgb = false;
  TextureMipLevel base{};
  base.width = size;
  base.height = size;
  base.rgba8.resize(static_cast<size_t>(size) * size * 4u);

  for (uint32_t y = 0; y < size; ++y) {
    for (uint32_t x = 0; x < size; ++x) {
      const float u = static_cast<float>(x) / static_cast<float>(size);
      const float v = static_cast<float>(y) / static_cast<float>(size);
      const float grout_x = std::abs(std::fmod(u * 2.0f, 1.0f) - 0.5f);
      const float grout_y = std::abs(std::fmod(v * 2.0f, 1.0f) - 0.5f);
      const bool is_grout = (grout_x > 0.485f || grout_y > 0.485f);
      const float n = 0.5f + 0.5f * std::sin(u * 23.0f) * std::cos(v * 29.0f);
      const float r = is_grout ? 0.85f : (0.14f + 0.10f * n);
      const uint8_t ru8 = float_to_u8(r);
      const size_t off = (static_cast<size_t>(y) * size + x) * 4u;
      base.rgba8[off + 0] = ru8;
      base.rgba8[off + 1] = ru8;
      base.rgba8[off + 2] = ru8;
      base.rgba8[off + 3] = 255;
    }
  }
  chain.mips.push_back(std::move(base));
  build_mip_chain(chain);
  return chain;
}

TextureMipChain make_stone_wall_albedo(uint32_t size) {
  TextureMipChain chain{};
  chain.is_srgb = true;
  TextureMipLevel base{};
  base.width = size;
  base.height = size;
  base.rgba8.resize(static_cast<size_t>(size) * size * 4u);

  for (uint32_t y = 0; y < size; ++y) {
    for (uint32_t x = 0; x < size; ++x) {
      const float u = static_cast<float>(x) / static_cast<float>(size);
      const float v = static_cast<float>(y) / static_cast<float>(size);
      const int row = static_cast<int>(std::floor(v * 4.0f));
      const float u_shift = u + ((row & 1) ? 0.25f : 0.0f);
      const float bx = std::abs(std::fmod(u_shift * 2.0f, 1.0f) - 0.5f);
      const float by = std::abs(std::fmod(v * 4.0f, 1.0f) - 0.5f);
      const bool mortar = (bx > 0.47f || by > 0.46f);
      const float grain = 0.5f + 0.5f * std::sin(u * 37.0f + std::cos(v * 31.0f) * 2.0f);
      Vec3 col = mortar ? Vec3{0.44f, 0.41f, 0.37f}
                        : shared::mix(Vec3{0.64f, 0.59f, 0.52f}, Vec3{0.76f, 0.71f, 0.63f}, grain);
      const size_t off = (static_cast<size_t>(y) * size + x) * 4u;
      base.rgba8[off + 0] = float_to_u8(col.x);
      base.rgba8[off + 1] = float_to_u8(col.y);
      base.rgba8[off + 2] = float_to_u8(col.z);
      base.rgba8[off + 3] = 255;
    }
  }
  chain.mips.push_back(std::move(base));
  build_mip_chain(chain);
  return chain;
}

void add_quad(SceneData& scene, const Vec3& p0, const Vec3& p1, const Vec3& p2, const Vec3& p3,
              const Vec2& uv0, const Vec2& uv1, const Vec2& uv2, const Vec2& uv3,
              uint32_t mat_id) {
  const Vec3 n = shared::normalize(shared::cross(p1 - p0, p2 - p0));
  const Vec3 t = shared::normalize(p1 - p0);
  const uint32_t base_v = static_cast<uint32_t>(scene.vertices.size());

  auto push_v = [&](const Vec3& p, const Vec2& uv) {
    Vertex v{};
    v.pos[0] = p.x;
    v.pos[1] = p.y;
    v.pos[2] = p.z;
    v.u = uv.x;
    v.normal[0] = n.x;
    v.normal[1] = n.y;
    v.normal[2] = n.z;
    v.v = uv.y;
    v.tangent[0] = t.x;
    v.tangent[1] = t.y;
    v.tangent[2] = t.z;
    v.tangent[3] = 1.0f;
    scene.vertices.push_back(v);
  };
  push_v(p0, uv0);
  push_v(p1, uv1);
  push_v(p2, uv2);
  push_v(p3, uv3);

  scene.triangles.push_back(Triangle{base_v + 0, base_v + 1, base_v + 2, mat_id});
  scene.triangles.push_back(Triangle{base_v + 0, base_v + 2, base_v + 3, mat_id});
}

void add_box(SceneData& scene, const Vec3& bmin, const Vec3& bmax, uint32_t mat_id,
             float uv_scale = 1.0f) {
  const float dx = (bmax.x - bmin.x) * uv_scale;
  const float dy = (bmax.y - bmin.y) * uv_scale;
  const float dz = (bmax.z - bmin.z) * uv_scale;
  // +Z
  add_quad(scene, {bmin.x, bmin.y, bmax.z}, {bmax.x, bmin.y, bmax.z}, {bmax.x, bmax.y, bmax.z},
           {bmin.x, bmax.y, bmax.z}, {0, 0}, {dx, 0}, {dx, dy}, {0, dy}, mat_id);
  // -Z
  add_quad(scene, {bmax.x, bmin.y, bmin.z}, {bmin.x, bmin.y, bmin.z}, {bmin.x, bmax.y, bmin.z},
           {bmax.x, bmax.y, bmin.z}, {0, 0}, {dx, 0}, {dx, dy}, {0, dy}, mat_id);
  // +X
  add_quad(scene, {bmax.x, bmin.y, bmax.z}, {bmax.x, bmin.y, bmin.z}, {bmax.x, bmax.y, bmin.z},
           {bmax.x, bmax.y, bmax.z}, {0, 0}, {dz, 0}, {dz, dy}, {0, dy}, mat_id);
  // -X
  add_quad(scene, {bmin.x, bmin.y, bmin.z}, {bmin.x, bmin.y, bmax.z}, {bmin.x, bmax.y, bmax.z},
           {bmin.x, bmax.y, bmin.z}, {0, 0}, {dz, 0}, {dz, dy}, {0, dy}, mat_id);
  // +Y
  add_quad(scene, {bmin.x, bmax.y, bmax.z}, {bmax.x, bmax.y, bmax.z}, {bmax.x, bmax.y, bmin.z},
           {bmin.x, bmax.y, bmin.z}, {0, 0}, {dx, 0}, {dx, dz}, {0, dz}, mat_id);
  // -Y
  add_quad(scene, {bmin.x, bmin.y, bmin.z}, {bmax.x, bmin.y, bmin.z}, {bmax.x, bmin.y, bmax.z},
           {bmin.x, bmin.y, bmax.z}, {0, 0}, {dx, 0}, {dx, dz}, {0, dz}, mat_id);
}

void add_sphere(SceneData& scene, const Vec3& center, float radius, uint32_t mat_id,
                uint32_t slices = 28, uint32_t stacks = 18) {
  const uint32_t base_v = static_cast<uint32_t>(scene.vertices.size());
  for (uint32_t st = 0; st <= stacks; ++st) {
    const float v = static_cast<float>(st) / static_cast<float>(stacks);
    const float phi = v * shared::kPi;
    const float sin_phi = std::sin(phi);
    const float cos_phi = std::cos(phi);

    for (uint32_t sl = 0; sl <= slices; ++sl) {
      const float u = static_cast<float>(sl) / static_cast<float>(slices);
      const float theta = u * shared::kTwoPi;
      const float cos_t = std::cos(theta);
      const float sin_t = std::sin(theta);

      const Vec3 n{sin_phi * cos_t, cos_phi, sin_phi * sin_t};
      const Vec3 p = center + n * radius;
      const Vec3 tang{-sin_t, 0.0f, cos_t};

      Vertex vert{};
      vert.pos[0] = p.x;
      vert.pos[1] = p.y;
      vert.pos[2] = p.z;
      vert.u = u * 2.0f;
      vert.normal[0] = n.x;
      vert.normal[1] = n.y;
      vert.normal[2] = n.z;
      vert.v = v;
      vert.tangent[0] = tang.x;
      vert.tangent[1] = tang.y;
      vert.tangent[2] = tang.z;
      vert.tangent[3] = 1.0f;
      scene.vertices.push_back(vert);
    }
  }

  const uint32_t ring = slices + 1u;
  for (uint32_t st = 0; st < stacks; ++st) {
    for (uint32_t sl = 0; sl < slices; ++sl) {
      const uint32_t i0 = base_v + st * ring + sl;
      const uint32_t i1 = i0 + 1u;
      const uint32_t i2 = i0 + ring;
      const uint32_t i3 = i2 + 1u;
      if (st != 0) {
        scene.triangles.push_back(Triangle{i0, i2, i1, mat_id});
      }
      if (st != stacks - 1u) {
        scene.triangles.push_back(Triangle{i1, i2, i3, mat_id});
      }
    }
  }
}

}  // namespace

shared::SceneData build_builtin_room_scene() {
  SceneData scene{};

  // Procedural mip-chained textures:
  //   0: marble checkerboard albedo (sRGB)
  //   1: marble roughness (linear)
  //   2: stone wall albedo (sRGB)
  scene.textures.push_back(make_marble_checker_albedo(256));
  scene.textures.push_back(make_marble_roughness(256));
  scene.textures.push_back(make_stone_wall_albedo(256));

  auto add_mat = [&](Material m) -> uint32_t {
    const uint32_t id = static_cast<uint32_t>(scene.materials.size());
    scene.materials.push_back(m);
    return id;
  };

  // Materials
  Material floor_mat{};
  floor_mat.base_color[0] = 1.0f;
  floor_mat.base_color[1] = 1.0f;
  floor_mat.base_color[2] = 1.0f;
  floor_mat.roughness = 0.8f;
  floor_mat.albedo_tex = 0;
  floor_mat.roughness_tex = 1;
  const uint32_t mat_floor = add_mat(floor_mat);

  Material red_wall{};
  red_wall.base_color[0] = 0.72f;
  red_wall.base_color[1] = 0.16f;
  red_wall.base_color[2] = 0.14f;
  red_wall.roughness = 0.86f;
  const uint32_t mat_red = add_mat(red_wall);

  Material green_wall{};
  green_wall.base_color[0] = 0.16f;
  green_wall.base_color[1] = 0.62f;
  green_wall.base_color[2] = 0.24f;
  green_wall.roughness = 0.86f;
  const uint32_t mat_green = add_mat(green_wall);

  Material stone_wall{};
  stone_wall.base_color[0] = 0.92f;
  stone_wall.base_color[1] = 0.90f;
  stone_wall.base_color[2] = 0.88f;
  stone_wall.roughness = 0.78f;
  stone_wall.albedo_tex = 2;
  const uint32_t mat_stone = add_mat(stone_wall);

  Material ceiling_mat{};
  ceiling_mat.base_color[0] = 0.72f;
  ceiling_mat.base_color[1] = 0.71f;
  ceiling_mat.base_color[2] = 0.69f;
  ceiling_mat.roughness = 0.85f;
  const uint32_t mat_ceil = add_mat(ceiling_mat);

  Material warm_light{};
  warm_light.base_color[0] = 1.0f;
  warm_light.base_color[1] = 0.9f;
  warm_light.base_color[2] = 0.8f;
  warm_light.emissive[0] = 14.0f;
  warm_light.emissive[1] = 11.2f;
  warm_light.emissive[2] = 8.0f;
  warm_light.roughness = 1.0f;
  const uint32_t mat_light_warm = add_mat(warm_light);

  Material cool_light{};
  cool_light.base_color[0] = 0.85f;
  cool_light.base_color[1] = 0.92f;
  cool_light.base_color[2] = 1.0f;
  cool_light.emissive[0] = 10.5f;
  cool_light.emissive[1] = 12.0f;
  cool_light.emissive[2] = 14.5f;
  cool_light.roughness = 1.0f;
  const uint32_t mat_light_cool = add_mat(cool_light);

  Material chrome{};
  chrome.base_color[0] = 0.92f;
  chrome.base_color[1] = 0.93f;
  chrome.base_color[2] = 0.95f;
  chrome.metallic = 1.0f;
  chrome.roughness = 0.05f;
  const uint32_t mat_chrome = add_mat(chrome);

  Material gold{};
  gold.base_color[0] = 0.95f;
  gold.base_color[1] = 0.76f;
  gold.base_color[2] = 0.34f;
  gold.metallic = 1.0f;
  gold.roughness = 0.22f;
  const uint32_t mat_gold = add_mat(gold);

  Material cobalt{};
  cobalt.base_color[0] = 0.14f;
  cobalt.base_color[1] = 0.34f;
  cobalt.base_color[2] = 0.82f;
  cobalt.metallic = 0.0f;
  cobalt.roughness = 0.10f;
  const uint32_t mat_cobalt = add_mat(cobalt);

  Material copper{};
  copper.base_color[0] = 0.85f;
  copper.base_color[1] = 0.48f;
  copper.base_color[2] = 0.28f;
  copper.metallic = 0.80f;
  copper.roughness = 0.44f;
  const uint32_t mat_copper = add_mat(copper);

  Material terracotta{};
  terracotta.base_color[0] = 0.82f;
  terracotta.base_color[1] = 0.74f;
  terracotta.base_color[2] = 0.62f;
  terracotta.metallic = 0.0f;
  terracotta.roughness = 0.85f;
  const uint32_t mat_terracotta = add_mat(terracotta);

  // Room dimensions: X in [-4, 4], Y in [0, 4.5], Z in [-5.5, 5.5]
  // Floor (y = 0)
  add_quad(scene, {-4.0f, 0.0f, 5.5f}, {4.0f, 0.0f, 5.5f}, {4.0f, 0.0f, -5.5f},
           {-4.0f, 0.0f, -5.5f}, {0.0f, 0.0f}, {3.2f, 0.0f}, {3.2f, 4.4f}, {0.0f, 4.4f},
           mat_floor);
  // Left wall (x = -4)
  add_quad(scene, {-4.0f, 0.0f, 5.5f}, {-4.0f, 0.0f, -5.5f}, {-4.0f, 4.5f, -5.5f},
           {-4.0f, 4.5f, 5.5f}, {0.0f, 0.0f}, {4.0f, 0.0f}, {4.0f, 2.0f}, {0.0f, 2.0f},
           mat_red);
  // Right wall (x = +4)
  add_quad(scene, {4.0f, 0.0f, -5.5f}, {4.0f, 0.0f, 5.5f}, {4.0f, 4.5f, 5.5f},
           {4.0f, 4.5f, -5.5f}, {0.0f, 0.0f}, {4.0f, 0.0f}, {4.0f, 2.0f}, {0.0f, 2.0f},
           mat_green);
  // Back wall (z = -5.5)
  add_quad(scene, {-4.0f, 0.0f, -5.5f}, {4.0f, 0.0f, -5.5f}, {4.0f, 4.5f, -5.5f},
           {-4.0f, 4.5f, -5.5f}, {0.0f, 0.0f}, {3.0f, 0.0f}, {3.0f, 1.8f}, {0.0f, 1.8f},
           mat_stone);
  // Front wall behind camera (z = +5.5)
  add_quad(scene, {4.0f, 0.0f, 5.5f}, {-4.0f, 0.0f, 5.5f}, {-4.0f, 4.5f, 5.5f},
           {4.0f, 4.5f, 5.5f}, {0.0f, 0.0f}, {3.0f, 0.0f}, {3.0f, 1.8f}, {0.0f, 1.8f},
           mat_stone);

  // Ceiling (y = 4.5) split around a central skylight opening: x in [-1.2, 1.2], z in [-1.5, 1.0]
  // Back ceiling strip
  add_quad(scene, {-4.0f, 4.5f, -5.5f}, {4.0f, 4.5f, -5.5f}, {4.0f, 4.5f, -1.5f},
           {-4.0f, 4.5f, -1.5f}, {0, 0}, {2, 0}, {2, 1}, {0, 1}, mat_ceil);
  // Front ceiling strip
  add_quad(scene, {-4.0f, 4.5f, 1.0f}, {4.0f, 4.5f, 1.0f}, {4.0f, 4.5f, 5.5f},
           {-4.0f, 4.5f, 5.5f}, {0, 0}, {2, 0}, {2, 1}, {0, 1}, mat_ceil);
  // Left ceiling strip beside skylight
  add_quad(scene, {-4.0f, 4.5f, -1.5f}, {-1.2f, 4.5f, -1.5f}, {-1.2f, 4.5f, 1.0f},
           {-4.0f, 4.5f, 1.0f}, {0, 0}, {1, 0}, {1, 1}, {0, 1}, mat_ceil);
  // Right ceiling strip beside skylight
  add_quad(scene, {1.2f, 4.5f, -1.5f}, {4.0f, 4.5f, -1.5f}, {4.0f, 4.5f, 1.0f},
           {1.2f, 4.5f, 1.0f}, {0, 0}, {1, 0}, {1, 1}, {0, 1}, mat_ceil);

  // Two downward-facing emissive area light panels (normal = (0, -1, 0))
  add_quad(scene, {-2.6f, 4.46f, -3.5f}, {-1.1f, 4.46f, -3.5f}, {-1.1f, 4.46f, -2.1f},
           {-2.6f, 4.46f, -2.1f}, {0, 0}, {1, 0}, {1, 1}, {0, 1}, mat_light_warm);
  add_quad(scene, {1.1f, 4.46f, -3.3f}, {2.6f, 4.46f, -3.3f}, {2.6f, 4.46f, -1.9f},
           {1.1f, 4.46f, -1.9f}, {0, 0}, {1, 0}, {1, 1}, {0, 1}, mat_light_cool);

  // Architectural side pillars & rear plinth
  add_box(scene, {-3.7f, 0.0f, -3.2f}, {-3.2f, 4.5f, -2.7f}, mat_stone, 0.4f);
  add_box(scene, {-3.7f, 0.0f, 0.4f}, {-3.2f, 4.5f, 0.9f}, mat_stone, 0.4f);
  add_box(scene, {3.2f, 0.0f, -3.2f}, {3.7f, 4.5f, -2.7f}, mat_stone, 0.4f);
  add_box(scene, {3.2f, 0.0f, 0.4f}, {3.7f, 4.5f, 0.9f}, mat_stone, 0.4f);
  add_box(scene, {-1.2f, 0.0f, -4.6f}, {1.2f, 0.55f, -3.7f}, mat_stone, 0.5f);

  // Five material spheres
  add_sphere(scene, {-2.15f, 0.75f, -1.75f}, 0.75f, mat_chrome);
  add_sphere(scene, {-0.95f, 0.65f, -2.65f}, 0.65f, mat_gold);
  add_sphere(scene, {0.15f, 0.80f, -1.55f}, 0.80f, mat_cobalt);
  add_sphere(scene, {1.35f, 0.65f, -2.55f}, 0.65f, mat_copper);
  add_sphere(scene, {2.30f, 0.70f, -1.35f}, 0.70f, mat_terracotta);

  // Camera framing all 5 spheres, floor checkerboard, red/green walls, and skylight beam.
  scene.default_camera.position = {0.0f, 1.95f, 4.45f};
  scene.default_camera.look_at = {0.0f, 1.25f, -2.0f};
  scene.default_camera.world_up = {0.0f, 1.0f, 0.0f};
  scene.default_camera.fov_y_deg = 52.0f;
  scene.default_camera.aperture = 0.03f;
  scene.default_camera.focus_dist = 6.0f;

  shared::rebuild_emissive_table(scene);
  return scene;
}

}  // namespace vkpt::cpu
