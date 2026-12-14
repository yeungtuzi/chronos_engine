#version 460
#extension GL_GOOGLE_include_directive : require

// fsr_rcas.frag — Single-pass FXAA 3.11 edge AA + AMD FSR 1.0 RCAS sharpening +
// full-res radial Chromatic Aberration + final SDR / HDR10 PQ / scRGB output encode.

#include "include/common.glsl"
#include "include/look.glsl"

layout(set = 0, binding = 0) uniform sampler2D uUpscaled;
layout(set = 0, binding = 1) uniform sampler2D uBloom;

layout(push_constant) uniform RcasPush {
  uint out_w;
  uint out_h;
  uint out_mode;     // 0 = SDR_UNORM, 1 = SDR_SRGB, 2 = HDR10_PQ, 3 = HDR_SCRGB
  uint is_pq_input;  // 0 = SDR sRGB [0,1], 1 = Rec.709 ST.2084 PQ [0,1]
  float sharpness;   // [0..1]
  float ca_strength;
  float pad0;        // >0.5 enables FXAA 3.11 edge anti-aliasing
  float pad1;        // >1e-4 enables post-FG bloom add with strength = pad1
} pc;

layout(location = 0) in vec2 vUV;
layout(location = 0) out vec4 outColor;

float rcasLuma(vec3 c) {
  return 0.5 * c.g + 0.25 * c.r + 0.25 * c.b;
}

float fxaaLuma(vec3 c) {
  return dot(c, vec3(0.299, 0.587, 0.114));
}

vec3 sampleSrc(vec2 uv) {
  return textureLod(uUpscaled, uv, 0.0).rgb;
}

vec3 evalFxaaSample(vec2 uv, vec3 rgbM, vec2 invRes) {
  vec3 rgbN = sampleSrc(uv + vec2(0.0, -1.0) * invRes);
  vec3 rgbS = sampleSrc(uv + vec2(0.0,  1.0) * invRes);
  vec3 rgbW = sampleSrc(uv + vec2(-1.0, 0.0) * invRes);
  vec3 rgbE = sampleSrc(uv + vec2( 1.0, 0.0) * invRes);

  float lumaM = fxaaLuma(rgbM);
  float lumaN = fxaaLuma(rgbN);
  float lumaS = fxaaLuma(rgbS);
  float lumaW = fxaaLuma(rgbW);
  float lumaE = fxaaLuma(rgbE);

  float rangeMin = min(lumaM, min(min(lumaN, lumaS), min(lumaW, lumaE)));
  float rangeMax = max(lumaM, max(max(lumaN, lumaS), max(lumaW, lumaE)));
  float range = rangeMax - rangeMin;
  if (range < max(0.0416, rangeMax * 0.125)) {
    return rgbM;
  }

  float lumaNW = fxaaLuma(sampleSrc(uv + vec2(-1.0, -1.0) * invRes));
  float lumaNE = fxaaLuma(sampleSrc(uv + vec2( 1.0, -1.0) * invRes));
  float lumaSW = fxaaLuma(sampleSrc(uv + vec2(-1.0,  1.0) * invRes));
  float lumaSE = fxaaLuma(sampleSrc(uv + vec2( 1.0,  1.0) * invRes));

  float lumaNS = lumaN + lumaS;
  float lumaWE = lumaW + lumaE;
  float subpixRcpRange = 1.0 / max(range, 1e-5);
  float subpixNSWE = lumaNS + lumaWE;
  float edgeHorz1 = -2.0 * lumaM + lumaNS;
  float edgeVert1 = -2.0 * lumaM + lumaWE;
  float lumaNESE = lumaNE + lumaSE;
  float lumaNWNE = lumaNW + lumaNE;
  float edgeHorz2 = -2.0 * lumaE + lumaNESE;
  float edgeVert2 = -2.0 * lumaN + lumaNWNE;
  float lumaNWSW = lumaNW + lumaSW;
  float lumaSWSE = lumaSW + lumaSE;
  float edgeHorz4 = abs(edgeHorz1) * 2.0 + abs(edgeHorz2);
  float edgeVert4 = abs(edgeVert1) * 2.0 + abs(edgeVert2);
  float edgeHorz3 = -2.0 * lumaW + lumaNWSW;
  float edgeVert3 = -2.0 * lumaS + lumaSWSE;
  float edgeHorz = abs(edgeHorz3) + edgeHorz4;
  float edgeVert = abs(edgeVert3) + edgeVert4;
  bool horzSpan = edgeHorz >= edgeVert;

  float subpixNWSWNESE = lumaNWSW + lumaNESE;
  float lengthSign = horzSpan ? invRes.y : invRes.x;
  float subpixA = subpixNSWE * 2.0 + subpixNWSWNESE;
  if (!horzSpan) lumaN = lumaW;
  if (!horzSpan) lumaS = lumaE;
  float subpixB = subpixA * (1.0 / 12.0) - lumaM;
  float gradientN = lumaN - lumaM;
  float gradientS = lumaS - lumaM;
  float lumaNN = lumaN + lumaM;
  float lumaSS = lumaS + lumaM;
  bool pairN = abs(gradientN) >= abs(gradientS);
  float gradient = max(abs(gradientN), abs(gradientS));
  if (pairN) lengthSign = -lengthSign;
  float subpixC = clamp(abs(subpixB) * subpixRcpRange, 0.0, 1.0);

  vec2 posB = uv;
  vec2 offNP = horzSpan ? vec2(invRes.x, 0.0) : vec2(0.0, invRes.y);
  if (!horzSpan) posB.x += lengthSign * 0.5;
  if (horzSpan)  posB.y += lengthSign * 0.5;

  float subpixD = (-2.0 * subpixC + 3.0) * (subpixC * subpixC);
  float gradientScaled = gradient * 0.25;
  if (!pairN) lumaNN = lumaSS;
  float lumaMM = lumaM - lumaNN * 0.5;
  bool lumaMLTZero = lumaMM < 0.0;

  vec2 posN = posB - offNP;
  vec2 posP = posB + offNP;
  float lumaEndN = fxaaLuma(textureLod(uUpscaled, posN, 0.0).rgb) - lumaNN * 0.5;
  float lumaEndP = fxaaLuma(textureLod(uUpscaled, posP, 0.0).rgb) - lumaNN * 0.5;
  bool doneN = abs(lumaEndN) >= gradientScaled;
  bool doneP = abs(lumaEndP) >= gradientScaled;

  const float kSteps[4] = float[4](1.5, 2.0, 2.0, 4.0);
  for (int it = 0; it < 4 && (!doneN || !doneP); ++it) {
    if (!doneN) posN -= offNP * kSteps[it];
    if (!doneP) posP += offNP * kSteps[it];
    if (!doneN) {
      lumaEndN = fxaaLuma(textureLod(uUpscaled, posN, 0.0).rgb) - lumaNN * 0.5;
      doneN = abs(lumaEndN) >= gradientScaled;
    }
    if (!doneP) {
      lumaEndP = fxaaLuma(textureLod(uUpscaled, posP, 0.0).rgb) - lumaNN * 0.5;
      doneP = abs(lumaEndP) >= gradientScaled;
    }
  }

  float dstN = horzSpan ? (uv.x - posN.x) : (uv.y - posN.y);
  float dstP = horzSpan ? (posP.x - uv.x) : (posP.y - uv.y);
  bool goodSpan = ((dstN < dstP) ? lumaEndN : lumaEndP) < 0.0 != lumaMLTZero;
  float spanLength = max(dstP + dstN, 1e-6);
  float pixelOffset = -min(dstN, dstP) / spanLength + 0.5;
  float subpixF = clamp(subpixD - 0.25, 0.0, 1.0) * (1.0 / 0.75);
  float subpixG = (subpixF * subpixF) * 0.75;
  float finalOffset = max(goodSpan ? pixelOffset : 0.0, subpixG);

  vec2 uvFinal = uv;
  if (horzSpan) uvFinal.y += finalOffset * lengthSign;
  else          uvFinal.x += finalOffset * lengthSign;
  return textureLod(uUpscaled, uvFinal, 0.0).rgb;
}

void main() {
  vec2 invRes = 1.0 / vec2(max(pc.out_w, 1u), max(pc.out_h, 1u));

  vec3 rawE = sampleSrc(vUV);
  vec3 e = (pc.pad0 > 0.5) ? evalFxaaSample(vUV, rawE, invRes) : rawE;

  if (pc.ca_strength > 1e-5) {
    vec2 centered = vUV - vec2(0.5);
    vec2 caOff = centered * (pc.ca_strength * dot(centered, centered) * 4.0);
    e.r = texture(uUpscaled, clamp(vUV + caOff, vec2(0.0), vec2(1.0))).r;
    e.b = texture(uUpscaled, clamp(vUV - caOff, vec2(0.0), vec2(1.0))).b;
  }

  vec3 sharp = e;
  if (pc.sharpness > 1e-4) {
    vec3 b = sampleSrc(vUV + vec2(0.0, -1.0) * invRes);
    vec3 d = sampleSrc(vUV + vec2(-1.0, 0.0) * invRes);
    vec3 f = sampleSrc(vUV + vec2( 1.0, 0.0) * invRes);
    vec3 h = sampleSrc(vUV + vec2( 0.0, 1.0) * invRes);

    float bL = rcasLuma(b);
    float dL = rcasLuma(d);
    float eL = rcasLuma(e);
    float fL = rcasLuma(f);
    float hL = rcasLuma(h);

    float nz = 0.25 * (bL + dL + fL + hL) - eL;
    float mx4L = max(max(bL, dL), max(fL, hL));
    float mn4L = min(min(bL, dL), min(fL, hL));
    float noise = clamp(abs(nz) / max(mx4L - mn4L, 1e-5), 0.0, 1.0);
    noise = 1.0 - 0.5 * noise;

    vec3 mn4 = min(min(b, d), min(f, h));
    vec3 mx4 = max(max(b, d), max(f, h));
    vec2 hitMin = min(mn4.rg, e.rg) / max(4.0 * mx4.rg, vec2(1e-5));
    float hitMinB = min(mn4.b, e.b) / max(4.0 * mx4.b, 1e-5);
    vec2 hitMax = (1.0 - max(mx4.rg, e.rg)) / max(4.0 * mn4.rg - 4.0, vec2(-1e-5));
    float hitMaxB = (1.0 - max(mx4.b, e.b)) / max(4.0 * mn4.b - 4.0, -1e-5);
    float lobeR = max(-hitMin.x, -hitMax.x);
    float lobeG = max(-hitMin.y, -hitMax.y);
    float lobeB = max(-hitMinB, -hitMaxB);
    float lobe = max(-0.1875, min(max(lobeR, max(lobeG, lobeB)), 0.0));
    float sharpScale = mix(0.15, 1.0, clamp(pc.sharpness, 0.0, 1.0));
    float w = lobe * sharpScale * noise;
    sharp = clamp((b * w + d * w + f * w + h * w + e) / max(1.0 + 4.0 * w, 1e-5), 0.0, 1.0);
  }

  vec3 encoded;
  if (pc.pad1 <= 1e-4) {
    if (pc.is_pq_input != 0u) {
      vec3 nits = vkpt_pq_decode(clamp(sharp, 0.0, 1.0));
      if (pc.out_mode == 2u) {
        encoded = vkpt_pq_encode(max(vkpt_rec709_to_rec2020(nits), vec3(0.0)));
      } else if (pc.out_mode == 3u) {
        encoded = nits / 80.0;
      } else {
        vec3 sdr = vkpt_srgb_encode(clamp(nits / 203.0, 0.0, 1.0));
        encoded = (pc.out_mode == 1u) ? vkpt_srgb_decode(sdr) : sdr;
      }
    } else {
      encoded = (pc.out_mode == 1u) ? vkpt_srgb_decode(sharp) : clamp(sharp, 0.0, 1.0);
    }
  } else {
    vec3 postBloom = max(texture(uBloom, vUV).rgb, vec3(0.0)) * pc.pad1;
    postBloom = mix(postBloom, vec3(0.0), isnan(postBloom));
    if (pc.is_pq_input != 0u) {
      vec3 nits = vkpt_pq_decode(clamp(sharp, 0.0, 1.0)) + postBloom * 203.0;
      if (pc.out_mode == 2u) {
        encoded = vkpt_pq_encode(max(vkpt_rec709_to_rec2020(nits), vec3(0.0)));
      } else if (pc.out_mode == 3u) {
        encoded = nits / 80.0;
      } else {
        vec3 sdr = vkpt_srgb_encode(clamp(nits / 203.0, 0.0, 1.0));
        encoded = (pc.out_mode == 1u) ? vkpt_srgb_decode(sdr) : sdr;
      }
    } else {
      vec3 sdrLin = vkpt_srgb_decode(clamp(sharp, 0.0, 1.0)) + postBloom;
      sdrLin = sdrLin / (vec3(1.0) + max(sdrLin - vec3(0.85), vec3(0.0)) * 0.5);
      encoded = (pc.out_mode == 1u) ? sdrLin : vkpt_srgb_encode(clamp(sdrLin, 0.0, 1.0));
    }
  }
  outColor = vec4(encoded, 1.0);
}
