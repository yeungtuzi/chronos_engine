#ifndef VKPT_LOOK_GLSL
#define VKPT_LOOK_GLSL
// look.glsl — shared/look.hpp 的烘焙 AgX 显示变换的 GPU 侧实现。
// 权威来源：assets/look/agx_baked_lut.{bin,json}（grid=96、axis_order=b,g,r,channel、
// vmax=8、float16 存盘后解码为 float）。LUT 输出已是编码后的显示 sRGB：曝光 -2EV 与
// "AgX - Medium High Contrast" look 已烘入。调用方在采样前于线性域乘 linear_gain
// （标定增益，--set look_gain，默认 1.28），采样后乘 encode_gain（成片编码端增益）。
// LUT 以 SSBO 上传（grid^3*3 float，C 序 [b][g][r][channel]），手动三线性插值
// （sqrt 域变形非硬件友好）。CPU 对应：src/shared/look.hpp :: Look::sample_baked / apply。

layout(set = 0, binding = 4, std140) uniform LookUBO {
  vec4 lut_params;   // x = lut_warp, y = grid-1, z = linear_gain, w = output_mode (0=SDR_UNORM,1=SDR_SRGB,2=HDR10_PQ,3=HDR_SCRGB,4=INTERNAL_PQ)
  vec4 encode_gain;  // xyz = encode gain, w = pad
  vec4 post_params;  // x = denoise_enable, y = bloom_strength, z = bloom_threshold, w = ca_strength
  vec4 dof_params;   // x = deferred_dof_coc_px, y = focus_dist_m, z = sharpness, w = upscaler_active
  vec4 hdr_params;   // x = peak_nits, y = paper_white_nits, z = hdr_enable, w = final_output_mode
} uLook;

layout(set = 0, binding = 5, std430) buffer AgXLutBuf {
  float data[];
} uLut;

// 烘焙 AgX LUT 三线性采样。域变形 u = sqrt(max(v,0)) * lut_warp，钳制 [0, grid-1]。
// SSBO 索引 flat = ((z*n + y)*n + x)*3 + c：x=红轴（变化最快）、y=绿、z=蓝。
vec3 look_sample_baked(vec3 lin) {
  const int n = int(uLook.lut_params.y) + 1;
  vec3 u = clamp(sqrt(max(lin, vec3(0.0))) * uLook.lut_params.x,
                 vec3(0.0), vec3(uLook.lut_params.y));
  ivec3 i0 = ivec3(clamp(floor(u), vec3(0.0), vec3(uLook.lut_params.y - 1.0)));
  vec3 f = u - vec3(i0);
#define LUTC(X, Y, Z, C) uLut.data[(((Z) * n + (Y)) * n + (X)) * 3 + (C)]
  vec3 c000 = vec3(LUTC(i0.x, i0.y, i0.z, 0), LUTC(i0.x, i0.y, i0.z, 1), LUTC(i0.x, i0.y, i0.z, 2));
  vec3 c100 = vec3(LUTC(i0.x + 1, i0.y, i0.z, 0), LUTC(i0.x + 1, i0.y, i0.z, 1), LUTC(i0.x + 1, i0.y, i0.z, 2));
  vec3 c010 = vec3(LUTC(i0.x, i0.y + 1, i0.z, 0), LUTC(i0.x, i0.y + 1, i0.z, 1), LUTC(i0.x, i0.y + 1, i0.z, 2));
  vec3 c110 = vec3(LUTC(i0.x + 1, i0.y + 1, i0.z, 0), LUTC(i0.x + 1, i0.y + 1, i0.z, 1), LUTC(i0.x + 1, i0.y + 1, i0.z, 2));
  vec3 c001 = vec3(LUTC(i0.x, i0.y, i0.z + 1, 0), LUTC(i0.x, i0.y, i0.z + 1, 1), LUTC(i0.x, i0.y, i0.z + 1, 2));
  vec3 c101 = vec3(LUTC(i0.x + 1, i0.y, i0.z + 1, 0), LUTC(i0.x + 1, i0.y, i0.z + 1, 1), LUTC(i0.x + 1, i0.y, i0.z + 1, 2));
  vec3 c011 = vec3(LUTC(i0.x, i0.y + 1, i0.z + 1, 0), LUTC(i0.x, i0.y + 1, i0.z + 1, 1), LUTC(i0.x, i0.y + 1, i0.z + 1, 2));
  vec3 c111 = vec3(LUTC(i0.x + 1, i0.y + 1, i0.z + 1, 0), LUTC(i0.x + 1, i0.y + 1, i0.z + 1, 1), LUTC(i0.x + 1, i0.y + 1, i0.z + 1, 2));
#undef LUTC
  vec3 cx00 = mix(c000, c100, f.x);
  vec3 cx10 = mix(c010, c110, f.x);
  vec3 cx01 = mix(c001, c101, f.x);
  vec3 cx11 = mix(c011, c111, f.x);
  vec3 cy0 = mix(cx00, cx10, f.y);
  vec3 cy1 = mix(cx01, cx11, f.y);
  return mix(cy0, cy1, f.z);
}

vec3 vkpt_srgb_decode(vec3 c) {
  c = clamp(c, 0.0, 1.0);
  return mix(c / 12.92, pow((c + 0.055) / 1.055, vec3(2.4)), step(vec3(0.04045), c));
}

vec3 vkpt_srgb_encode(vec3 c) {
  c = clamp(c, 0.0, 1.0);
  return mix(c * 12.92, 1.055 * pow(c, vec3(1.0 / 2.4)) - 0.055, step(vec3(0.0031308), c));
}

vec3 vkpt_rec709_to_rec2020(vec3 c) {
  return vec3(
      0.627404 * c.r + 0.329283 * c.g + 0.043313 * c.b,
      0.069097 * c.r + 0.919541 * c.g + 0.011362 * c.b,
      0.016391 * c.r + 0.088013 * c.g + 0.895595 * c.b);
}

// SMPTE ST.2084 PQ encode (input: nits in [0, 10000]) -> perceptual [0, 1]
vec3 vkpt_pq_encode(vec3 nits) {
  const float m1 = 2610.0 / 16384.0;
  const float m2 = (2523.0 / 4096.0) * 128.0;
  const float c1 = 3424.0 / 4096.0;
  const float c2 = (2413.0 / 4096.0) * 32.0;
  const float c3 = (2392.0 / 4096.0) * 32.0;
  vec3 l = pow(clamp(nits / 10000.0, 0.0, 1.0), vec3(m1));
  return pow((c1 + c2 * l) / (1.0 + c3 * l), vec3(m2));
}

// SMPTE ST.2084 PQ decode (input: perceptual [0, 1]) -> nits in [0, 10000]
vec3 vkpt_pq_decode(vec3 pq) {
  const float m1 = 2610.0 / 16384.0;
  const float m2 = (2523.0 / 4096.0) * 128.0;
  const float c1 = 3424.0 / 4096.0;
  const float c2 = (2413.0 / 4096.0) * 32.0;
  const float c3 = (2392.0 / 4096.0) * 32.0;
  vec3 p = pow(clamp(pq, 0.0, 1.0), vec3(1.0 / m2));
  vec3 num = max(p - c1, vec3(0.0));
  vec3 den = max(c2 - c3 * p, vec3(1e-6));
  return pow(num / den, vec3(1.0 / m1)) * 10000.0;
}

// Preserves AgX artistic contrast & shadow/midtone parity while expanding emissive/specular
// highlights smoothly up to peakNits (returns Rec.709 linear nits).
vec3 vkpt_hdr_tonemap_to_nits(vec3 hdr, float linearGain, vec3 encGain,
                              float peakNits, float paperWhite) {
  vec3 sdrSrgb = look_sample_baked(hdr * linearGain) * encGain;
  vec3 baseLin = vkpt_srgb_decode(sdrSrgb);
  float sceneLum = dot(max(hdr * linearGain, vec3(0.0)), vec3(0.2126, 0.7152, 0.0722));
  float excess = max(sceneLum - 0.55, 0.0);
  float peakRatio = max(peakNits / max(paperWhite, 80.0), 1.0);
  float boost = 1.0 + (peakRatio - 1.0) * (excess / (excess + 2.8));
  vec3 nits = baseLin * (paperWhite * boost);
  float maxCh = max(nits.r, max(nits.g, nits.b));
  if (maxCh > peakNits) {
    nits *= peakNits / maxCh;
  }
  return max(nits, vec3(0.0));
}

#endif  // VKPT_LOOK_GLSL