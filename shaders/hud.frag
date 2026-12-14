#version 450
// hud.frag — T9 HUD fragment shader matching extended 24B HudPush.
layout(location = 0) in vec2 v_uv;
layout(location = 1) in vec4 v_color;
layout(location = 0) out vec4 out_color;

layout(binding = 0) uniform sampler2D font_atlas;
layout(push_constant) uniform HudPush {
  vec2  viewport_px;
  float scale;
  float color_mode;
  float paper_white;
  float pad0;
} pc;

void main() {
  float coverage = 1.0;
  if (v_uv.x >= 0.0) {
    coverage = texture(font_atlas, v_uv).r;
  }
  if (coverage <= 0.0) discard;
  out_color = vec4(v_color.rgb, v_color.a * coverage);
}
