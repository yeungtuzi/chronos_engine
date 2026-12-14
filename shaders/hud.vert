#version 450
// hud.vert — HUD 2D primitives with SDR UNORM, SDR sRGB, HDR10 ST.2084 PQ, and scRGB FP16 output support.
layout(location = 0) in vec2 in_pos_px;
layout(location = 1) in vec2 in_uv;     // Font atlas UV; Solid = (-1,-1)
layout(location = 2) in vec4 in_color;

layout(push_constant) uniform HudPush {
  vec2  viewport_px;
  float scale;
  float color_mode;   // 0=SDR_UNORM, 1=SDR_SRGB, 2=HDR10_PQ, 3=HDR_SCRGB
  float paper_white;  // HDR paper white nits (default 203)
  float pad0;
} pc;

layout(location = 0) out vec2 v_uv;
layout(location = 1) out vec4 v_color;

vec3 vkpt_srgb_to_linear(vec3 c) {
  bvec3 lo = lessThanEqual(c, vec3(0.04045));
  vec3 a = c / 12.92;
  vec3 b = pow((c + 0.055) / 1.055, vec3(2.4));
  return mix(b, a, vec3(lo));
}

vec3 vkpt_rec709_to_rec2020(vec3 c) {
  return vec3(
      0.627404 * c.r + 0.329283 * c.g + 0.043313 * c.b,
      0.069097 * c.r + 0.919541 * c.g + 0.011362 * c.b,
      0.016391 * c.r + 0.088013 * c.g + 0.895595 * c.b);
}

vec3 vkpt_pq_encode(vec3 nits) {
  const float m1 = 2610.0 / 16384.0;
  const float m2 = (2523.0 / 4096.0) * 128.0;
  const float c1 = 3424.0 / 4096.0;
  const float c2 = (2413.0 / 4096.0) * 32.0;
  const float c3 = (2392.0 / 4096.0) * 32.0;
  vec3 l = pow(clamp(nits / 10000.0, 0.0, 1.0), vec3(m1));
  return pow((c1 + c2 * l) / (1.0 + c3 * l), vec3(m2));
}

void main() {
  vec2 ndc = in_pos_px / max(pc.viewport_px, vec2(1.0)) * 2.0 - 1.0;
  gl_Position = vec4(ndc.x, ndc.y, 0.0, 1.0);
  v_uv = in_uv;

  int mode = int(pc.color_mode + 0.5);
  vec3 outRgb = in_color.rgb;
  if (mode == 1) {
    outRgb = vkpt_srgb_to_linear(in_color.rgb);
  } else if (mode == 2) {
    vec3 nits = vkpt_srgb_to_linear(in_color.rgb) * max(pc.paper_white, 80.0);
    outRgb = vkpt_pq_encode(max(vkpt_rec709_to_rec2020(nits), vec3(0.0)));
  } else if (mode == 3) {
    vec3 nits = vkpt_srgb_to_linear(in_color.rgb) * max(pc.paper_white, 80.0);
    outRgb = nits / 80.0;
  }
  v_color = vec4(outRgb, in_color.a);
}
