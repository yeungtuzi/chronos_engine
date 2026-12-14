#version 460
// taa.frag — SVGF-grade temporal accumulation + variance moments (Denoise slot).
// Uses 3x3 closest-depth dilated motion vectors, normal/depth disocclusion rejection,
// soft firefly pre-clamping, 3x3 variance clamping, and temporal + spatial variance tracking.

#extension GL_GOOGLE_include_directive : require
#include "include/common.glsl"

layout(set = 0, binding = 0) uniform sampler2D uDemodDiffuse;  // rgb = demod diffuse, a = hit
layout(set = 0, binding = 1) uniform sampler2D uSpecular;      // rgb = spec, a = roughness
layout(set = 0, binding = 2) uniform sampler2D uEmissive;
layout(set = 0, binding = 3) uniform sampler2D uLinearDepth;   // r = linearDepth
layout(set = 0, binding = 4) uniform sampler2D uOctNormal;
layout(set = 0, binding = 5) uniform sampler2D uMotion;        // curUV - prevUV (rg)
layout(set = 0, binding = 6) uniform sampler2D uHistA;         // rgb = accD, a = hit * nNew
layout(set = 0, binding = 7) uniform sampler2D uHistB;         // rgb = accS, a = primaryRough
layout(set = 0, binding = 8) uniform sampler2D uHistC;         // xyz = normal, w = linearDepth
layout(set = 0, binding = 9) uniform sampler2D uHistD;         // xy = lumD(m1, m2), zw = lumS(m1, m2)

layout(push_constant) uniform TaaPush {
  float maxLen;
  uint reset;
} pc;

layout(location = 0) out vec4 outA;
layout(location = 1) out vec4 outB;
layout(location = 2) out vec4 outC;
layout(location = 3) out vec4 outD;

void main() {
  const ivec2 res = textureSize(uDemodDiffuse, 0);
  const ivec2 resMax = res - ivec2(1);
  const ivec2 gid = ivec2(gl_FragCoord.xy);
  const vec2 uv = (vec2(gid) + 0.5) / vec2(res);

  vec4 curD = texelFetch(uDemodDiffuse, gid, 0);
  vec4 curSpecRaw = texelFetch(uSpecular, gid, 0);
  float primaryRough = clamp(curSpecRaw.a, 0.02, 1.0);
  vec3 curS = curSpecRaw.rgb + texelFetch(uEmissive, gid, 0).rgb;
  vec3 nCur = octDecode(texelFetch(uOctNormal, gid, 0).rg);
  float dCur = texelFetch(uLinearDepth, gid, 0).r;

  // 3x3 closest-depth dilated motion vector lookup (prevents silhouette trails on fast balls)
  float bestD = 1e9;
  ivec2 bestPx = gid;
  vec3 mD = vec3(0.0), m2D = vec3(0.0);
  vec3 mS = vec3(0.0), m2S = vec3(0.0);
  float lumD1 = 0.0, lumD2 = 0.0;
  float lumS1 = 0.0, lumS2 = 0.0;
  for (int dy = -1; dy <= 1; ++dy) {
    for (int dx = -1; dx <= 1; ++dx) {
      const ivec2 tc2 = clamp(gid + ivec2(dx, dy), ivec2(0), resMax);
      const float dNb = texelFetch(uLinearDepth, tc2, 0).r;
      if (dNb < bestD) {
        bestD = dNb;
        bestPx = tc2;
      }
      const vec3 dNbCol = texelFetch(uDemodDiffuse, tc2, 0).rgb;
      const vec3 sNbCol = texelFetch(uSpecular, tc2, 0).rgb + texelFetch(uEmissive, tc2, 0).rgb;
      mD += dNbCol;
      m2D += dNbCol * dNbCol;
      mS += sNbCol;
      m2S += sNbCol * sNbCol;
      const float lD = luminance(dNbCol);
      const float lS = luminance(sNbCol);
      lumD1 += lD;
      lumD2 += lD * lD;
      lumS1 += lS;
      lumS2 += lS * lS;
    }
  }
  const float inv9 = 1.0 / 9.0;
  mD *= inv9;
  mS *= inv9;
  lumD1 *= inv9;
  lumD2 *= inv9;
  lumS1 *= inv9;
  lumS2 *= inv9;
  const vec3 stdD = sqrt(max(m2D * inv9 - mD * mD, vec3(0.0)));
  const vec3 stdS = sqrt(max(m2S * inv9 - mS * mS, vec3(0.0)));
  const float lumStdD = sqrt(max(lumD2 - lumD1 * lumD1, 0.0));
  const float lumStdS = sqrt(max(lumS2 - lumS1 * lumS1, 0.0));

  // Soft 3x3 outlier suppression before temporal accumulation
  const float curLumD = luminance(curD.rgb);
  const float maxLumD = lumD1 + 4.5 * max(lumStdD, 0.15);
  vec3 curDUsed = (curLumD > maxLumD && curLumD > 1e-5) ? (curD.rgb * (maxLumD / curLumD)) : curD.rgb;
  const float curLumS = luminance(curS);
  const float maxLumS = lumS1 + 5.5 * max(lumStdS, 0.25);
  vec3 curSUsed = (curLumS > maxLumS && curLumS > 1e-5) ? (curS * (maxLumS / curLumS)) : curS;

  vec2 motion = texelFetch(uMotion, bestPx, 0).rg;
  vec2 prevUV = uv - motion;

  const bool inBounds = (pc.reset == 0u) &&
                        prevUV.x >= 0.0 && prevUV.x <= 1.0 &&
                        prevUV.y >= 0.0 && prevUV.y <= 1.0;

  // 4-tap bilinear reprojection using 2D base coordinate p0 = (floor(sx), floor(sy)).
  const float fw = float(res.x), fh = float(res.y);
  const float sx = prevUV.x * fw - 0.5;
  const float sy = prevUV.y * fh - 0.5;
  const ivec2 p0 = ivec2(int(floor(sx)), int(floor(sy)));
  const float tx = sx - float(p0.x);
  const float ty = sy - float(p0.y);
  const ivec2 off[4] = ivec2[4](ivec2(0, 0), ivec2(1, 0), ivec2(0, 1), ivec2(1, 1));
  const float wgt[4] = float[4]((1.0 - tx) * (1.0 - ty), tx * (1.0 - ty),
                                (1.0 - tx) * ty, tx * ty);

  vec3 oldD = vec3(0.0);
  vec3 oldS = vec3(0.0);
  vec3 oldN = vec3(0.0);
  vec4 oldMom = vec4(0.0);
  float oldLen = 0.0;
  float oldDepth = 0.0;
  float wsum = 0.0;

  if (inBounds) {
    for (int k = 0; k < 4; ++k) {
      const ivec2 tc = clamp(p0 + off[k], ivec2(0), resMax);
      const vec4 ha = texelFetch(uHistA, tc, 0);
      if (ha.a <= 0.5) continue;
      const vec4 hc = texelFetch(uHistC, tc, 0);
      if (curD.a > 0.5) {
        if (dot(normalize(hc.xyz), nCur) < 0.80) continue;
        if (abs(hc.w - dCur) > max(0.06 * dCur, 0.03)) continue;
      }
      const float w = wgt[k];
      oldD += ha.rgb * w;
      oldS += texelFetch(uHistB, tc, 0).rgb * w;
      oldN += hc.xyz * w;
      oldDepth += hc.w * w;
      oldLen += ha.a * w;
      oldMom += texelFetch(uHistD, tc, 0) * w;
      wsum += w;
    }
  }

  const bool tapsOk = inBounds && (wsum > 1e-3);
  if (tapsOk) {
    const float invW = 1.0 / wsum;
    oldD *= invW;
    oldS *= invW;
    oldN = normalize(oldN);
    oldDepth *= invW;
    oldLen *= invW;
    oldMom *= invW;
  }

  const bool normalOk = (curD.a < 0.5) || (dot(oldN, nCur) > 0.85);
  const bool depthOk = (curD.a < 0.5) || (abs(oldDepth - dCur) <= max(0.05 * dCur, 0.02));
  const bool valid = tapsOk && (oldLen > 0.5) && normalOk && depthOk;

  vec3 clampedD = clamp(oldD, max(vec3(0.0), mD - 2.25 * stdD), mD + 2.25 * stdD);
  vec3 clampedS = clamp(oldS, max(vec3(0.0), mS - 1.75 * stdS), mS + 1.75 * stdS);

  const float nNew = valid ? min(oldLen + 1.0, max(pc.maxLen, 1.0)) : 1.0;
  const float alpha = valid ? max(1.0 / nNew, 0.06) : 1.0;
  const float alphaM = valid ? max(1.0 / nNew, 0.12) : 1.0;

  vec3 accD = mix(clampedD, curDUsed, alpha);
  vec3 accS = mix(clampedS, curSUsed, alpha);

  const float cLumD = luminance(curDUsed);
  const float cLumS = luminance(curSUsed);
  vec2 momDNew = valid ? mix(oldMom.xy, vec2(cLumD, cLumD * cLumD), alphaM)
                       : vec2(cLumD, cLumD * cLumD);
  vec2 momSNew = valid ? mix(oldMom.zw, vec2(cLumS, cLumS * cLumS), alphaM)
                       : vec2(cLumS, cLumS * cLumS);

  // Boost variance on newly disoccluded / low-history pixels so 1-frame disocclusions denoise cleanly
  if (nNew < 4.0) {
    const float spatW = clamp((4.0 - nNew) / 3.0, 0.0, 1.0);
    const float varSpatialD = max(lumD2 - lumD1 * lumD1, 0.0);
    const float varSpatialS = max(lumS2 - lumS1 * lumS1, 0.0);
    momDNew.y = mix(momDNew.y, max(momDNew.y, momDNew.x * momDNew.x + varSpatialD * 2.5), spatW);
    momSNew.y = mix(momSNew.y, max(momSNew.y, momSNew.x * momSNew.x + varSpatialS * 2.5), spatW);
  }

  outA = vec4(accD, curD.a * nNew);
  outB = vec4(accS, primaryRough);
  outC = vec4(nCur, dCur);
  outD = vec4(momDNew, momSNew);
}
