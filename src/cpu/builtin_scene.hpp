// builtin_scene.hpp — Minimal procedural room + 2 area lights + 5 PBR spheres fallback scene
// used when T4 (src/scene/*) has not landed yet.
#pragma once

#include "shared/material.hpp"

namespace vkpt::cpu {

shared::SceneData build_builtin_room_scene();

}  // namespace vkpt::cpu
