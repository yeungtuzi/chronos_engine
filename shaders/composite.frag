#version 460
#extension GL_GOOGLE_include_directive : require

// composite.frag — Edge-stopping spatial bilateral denoise + remodulation + depth-aware
// bokeh DOF + optional CA + AgX SDR/HDR display transform.

#include "include/common.glsl"
#include "include/look.glsl"

layout(set = 0, binding = 0) uniform sampler2D uDemodDiffuse;  // rgb = demod diffuse, a = hit_mask
layout(set = 0, binding = 1) uniform sampler2D uAlbedo;        // rgb = safe_albedo, a = metallic
layout(set = 0, binding = 2) uniform sampler2D uSpecular;      // rgb = specular (+ emis when TAA on)
layout(set = 0, binding = 3) uniform sampler2D uEmissive;      // rgb = primary emissive/sky (0 when TAA on)
layout(set = 0, binding = 6) uniform sampler2D uNormalDepth;   // rgb = normal, a = linearDepth
layout(set = 0, binding = 7) uniform sampler2D uBloom;         // rgb = quarter-res FOG_GLOW bloom

layout(location = 0) in vec2 vUV;
layout(location = 0) out vec4 outColor;

vec3 evalPixelRadiance(vec2 uv, out vec3 outAlb, out float outDepth, out float outNLen) {
  vec4 nd = texture(uNormalDepth, uv);
  outNLen = length(nd.xyz);
  outDepth = nd.w;
  outAlb = texture(uAlbedo, uv).rgb;
  return texture(uDemodDiffuse, uv).rgb * outAlb + texture(uSpecular, uv).rgb +
         texture(uEmissive, uv).rgb;
}

void main() {
  const ivec2 res = textureSize(uDemodDiffuse, 0);
  const vec2 invRes = 1.0 / vec2(res);

  const vec3 alb0 = texture(uAlbedo, vUV).rgb;
  const vec3 demod0 = texture(uDemodDiffuse, vUV).rgb;
  const vec3 spec0 = texture(uSpecular, vUV).rgb;
  const vec3 emis0 = texture(uEmissive, vUV).rgb;
  const vec4 nd0 = texture(uNormalDepth, vUV);
  const float n0Len = length(nd0.xyz);
  const vec3 n0 = (n0Len > 1e-4) ? (nd0.xyz / n0Len) : vec3(0.0, 1.0, 0.0);
  const float d0 = nd0.w;

  vec3 demod = demod0;
  vec3 spec = spec0;

  // Normalized strictly-positive edge-stopping bilateral filter (uLook.post_params.x = denoise enable).
  if (uLook.post_params.x > 0.5 && n0Len > 0.1 && d0 < 1e3) {
    const float kSpace[3] = float[3](1.0, 0.82, 0.50);
    vec3 sumD = demod0;
    float wsumD = 1.0;
    vec3 sumS = spec0;
    float wsumS = 1.0;
    const float lumS0 = luminance(spec0);

    for (int dy = -2; dy <= 2; ++dy) {
      for (int dx = -2; dx <= 2; ++dx) {
        if (dx == 0 && dy == 0) continue;
        const vec2 tuv = clamp(vUV + vec2(float(dx), float(dy)) * invRes, vec2(0.0), vec2(1.0));
        const vec4 nd1 = texture(uNormalDepth, tuv);
        const float n1Len = length(nd1.xyz);
        if (n1Len <= 0.1) continue;
        const vec3 n1 = nd1.xyz / n1Len;
        const float d1 = nd1.w;

        const float ndot = max(dot(n0, n1), 0.0);
        const float relD = abs(d1 - d0) / (0.04 * max(d0, 0.05) + 0.005);
        const vec3 da = texture(uAlbedo, tuv).rgb - alb0;
        const float wGeoD = pow(ndot, 32.0) * exp(-relD) * exp(-dot(da, da) * 16.0);
        const float wSpaceD = kSpace[abs(dx)] * kSpace[abs(dy)];
        const float wD = wSpaceD * wGeoD;
        if (wD > 1e-4) {
          sumD += texture(uDemodDiffuse, tuv).rgb * wD;
          wsumD += wD;
        }

        if (abs(dx) <= 1 && abs(dy) <= 1) {
          const vec3 s1 = texture(uSpecular, tuv).rgb;
          const float lumS1 = luminance(s1);
          const float relDS = abs(d1 - d0) / (0.025 * max(d0, 0.05) + 0.003);
          const float relLS = abs(lumS1 - lumS0) / (0.35 * max(lumS0, 0.05) + 0.05);
          const float wS = wSpaceD * pow(ndot, 64.0) * exp(-relDS) * exp(-relLS);
          if (wS > 1e-4) {
            sumS += s1 * wS;
            wsumS += wS;
          }
        }
      }
    }
    demod = sumD / wsumD;
    spec = sumS / wsumS;
  }

  vec3 hdr = demod * alb0 + spec + emis0;

  // Depth-aware 12-tap Vogel-disk Deferred Bokeh DOF when active (uLook.dof_params.x > 0.25)
  if (uLook.dof_params.x > 0.25 && n0Len > 0.1 && d0 < 1e3) {
    const float focusDist = max(uLook.dof_params.y, 0.2);
    const float coc = clamp(abs(d0 - focusDist) / max(d0, 0.15) * uLook.dof_params.x, 0.0, 8.0);
    if (coc > 0.35) {
      vec3 sumBokeh = hdr;
      float wBokeh = 1.0;
      const float kGolden = 2.39996323;
      for (int i = 0; i < 12; ++i) {
        float r = sqrt((float(i) + 0.5) / 12.0) * coc;
        float theta = float(i) * kGolden;
        vec2 duv = vec2(cos(theta), sin(theta)) * r * invRes;
        vec2 suv = clamp(vUV + duv, vec2(0.0), vec2(1.0));
        vec3 sAlb;
        float sDepth, sNLen;
        vec3 sHdr = evalPixelRadiance(suv, sAlb, sDepth, sNLen);
        if (sNLen <= 0.1 || sDepth >= 1e3) continue;
        float sCoc = clamp(abs(sDepth - focusDist) / max(sDepth, 0.15) * uLook.dof_params.x, 0.0, 8.0);
        // Reject sharp background bleeding over foreground
        float fgGuard = (sDepth < d0 - 0.12 && sCoc < coc * 0.5) ? 0.15 : 1.0;
        float w = fgGuard * smoothstep(0.0, 1.5, sCoc + 0.35);
        sumBokeh += sHdr * w;
        wBokeh += w;
      }
      hdr = mix(hdr, sumBokeh / wBokeh, smoothstep(0.35, 1.5, coc));
    }
  }

  // Optional radial Chromatic Aberration in direct composite path (when upscaler is off,
  // upscaled path runs CA at full output resolution inside fsr_rcas.frag instead).
  if (uLook.post_params.w > 1e-5 && uLook.dof_params.w < 0.5) {
    vec2 centered = vUV - vec2(0.5);
    vec2 caOff = centered * (uLook.post_params.w * dot(centered, centered) * 4.0);
    vec3 albDummy;
    float dR, nR, dB, nB;
    vec3 rSample = evalPixelRadiance(clamp(vUV + caOff, vec2(0.0), vec2(1.0)), albDummy, dR, nR);
    vec3 bSample = evalPixelRadiance(clamp(vUV - caOff, vec2(0.0), vec2(1.0)), albDummy, dB, nB);
    hdr.r = mix(hdr.r, rSample.r, 0.75);
    hdr.b = mix(hdr.b, bSample.b, 0.75);
  }

  vec3 bloom = (uLook.post_params.y > 1e-4) ? (texture(uBloom, vUV).rgb * uLook.post_params.y) : vec3(0.0);
  hdr += bloom;

  int outMode = int(uLook.lut_params.w + 0.5);
  vec3 finalRgb;
  if (uLook.hdr_params.z > 0.5) {
    vec3 nits = vkpt_hdr_tonemap_to_nits(hdr, uLook.lut_params.z, uLook.encode_gain.xyz,
                                         uLook.hdr_params.x, uLook.hdr_params.y);
    if (outMode == 2) {
      finalRgb = vkpt_pq_encode(max(vkpt_rec709_to_rec2020(nits), vec3(0.0)));
    } else if (outMode == 3) {
      finalRgb = nits / 80.0;
    } else {
      // outMode == 4: intermediate Rec.709 ST.2084 PQ [0..1] buffer for FSR/TAAU upscaler
      finalRgb = vkpt_pq_encode(nits);
    }
  } else {
    vec3 display = look_sample_baked(hdr * uLook.lut_params.z) * uLook.encode_gain.xyz;
    finalRgb = (outMode == 1) ? vkpt_srgb_decode(display) : clamp(display, 0.0, 1.0);
  }
  outColor = vec4(finalRgb, 1.0);
}
