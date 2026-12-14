#ifndef VKPT_LIGHT_GLSL
#define VKPT_LIGHT_GLSL

// light.glsl — Analytic light NEE3 + local importance-weighted sampling.
// SSBO layout (accel_struct.cpp):
//   uvec4 header (x = active count) | float cdf[64] | AnalyticLight[64B] * N (std430).

struct LightEnt {
  vec3 pos;
  uint type;            // 0=Point 1=Spot 2=Sun 3=AreaDisk
  vec3 dir;
  float spotCosOuter;
  vec3 color;
  float energy;
  float radius;
  float spotCosInner;
  float area;
  uint flags;
};

layout(set = 0, binding = 10, std430) buffer LightBlock {
  uvec4 lightHeader;     // x = active light count
  float lightCdf[64];    // cumulative CDF, last = 1
  LightEnt lights[];     // offset 272 (16-aligned)
} uLight;

struct LightSample {
  vec3 wi;
  vec3 radianceOverPdf;
  float dist;
  float pdfSa;
  uint lightType;
  bool valid;
};

LightSample evalAnalyticLightEntry(uint idx, float prob, vec2 uPt, vec3 refPos) {
  LightSample res;
  res.wi = vec3(0.0);
  res.radianceOverPdf = vec3(0.0);
  res.dist = 1e20;
  res.pdfSa = 0.0;
  res.lightType = 0u;
  res.valid = false;
  if (prob <= 1e-8) return res;

  const LightEnt l = uLight.lights[idx];
  if (l.energy <= 1e-5) return res;
  res.lightType = l.type;
  const vec3 lcol = l.color;

  if (l.type == 2u) {  // Sun
    res.wi = -normalize(l.dir);
    res.dist = 1e20;
    res.radianceOverPdf = lcol * (l.energy / prob);
    res.valid = true;
    return res;
  }

  const vec3 ldir = normalize(l.dir);

  if (l.type == 3u) {  // AreaDisk
    const float rDisk = max(l.radius, 0.02);
    const vec2 disk = sampleConcentricDisk(uPt.x, uPt.y) * rDisk;
    vec3 t, b;
    makeONB(ldir, t, b);
    const vec3 samplePos = l.pos + t * disk.x + b * disk.y;
    const vec3 toL = samplePos - refPos;
    const float dist2 = dot(toL, toL);
    if (dist2 <= 1e-6) return res;
    const float dist = sqrt(dist2);
    const vec3 wi = toL / dist;
    const float cosL = dot(ldir, -wi);
    if (cosL <= 1e-4) return res;
    const float area = max(l.area, PI * rDisk * rDisk);
    const vec3 L = lcol * (l.energy / (PI * area));
    const float pdfSa = prob * dist2 / (area * cosL);
    if (pdfSa <= 1e-10) return res;
    res.wi = wi;
    res.dist = dist;
    res.radianceOverPdf = L / pdfSa;
    res.pdfSa = pdfSa;
    res.valid = true;
    return res;
  }

  // Point / Spot
  vec3 samplePos = l.pos;
  if (l.radius > 1e-4) {
    const float z = 1.0 - 2.0 * uPt.x;
    const float rr = sqrt(max(0.0, 1.0 - z * z));
    const float phi = 2.0 * PI * uPt.y;
    samplePos = l.pos + vec3(rr * cos(phi), rr * sin(phi), z) * (l.radius * 0.5);
  }
  const vec3 toL2 = samplePos - refPos;
  const float dist2b = dot(toL2, toL2);
  if (dist2b <= 1e-6) return res;
  const float dist = sqrt(dist2b);
  const vec3 wi = toL2 / dist;

  float atten = 1.0;
  if (l.type == 1u) {
    const float cosTheta = dot(ldir, -wi);
    if (cosTheta <= l.spotCosOuter) return res;
    atten = smoothstep(l.spotCosOuter, l.spotCosInner, cosTheta);
    if (atten <= 1e-5) return res;
  }

  res.wi = wi;
  res.dist = dist;
  res.radianceOverPdf = lcol * (l.energy * atten / (4.0 * PI * dist2b * prob));
  res.valid = true;
  return res;
}

LightSample sampleAnalyticLight(float uSel, vec2 uPt, vec3 refPos) {
  LightSample res;
  res.wi = vec3(0.0);
  res.radianceOverPdf = vec3(0.0);
  res.dist = 1e20;
  res.pdfSa = 0.0;
  res.lightType = 0u;
  res.valid = false;
  const uint n = min(uLight.lightHeader.x, 64u);
  if (n == 0u) return res;

  uint lo = 0u, hi = n;
  while (lo < hi) {
    const uint mid = (lo + hi) / 2u;
    if (uLight.lightCdf[mid] < uSel) lo = mid + 1u; else hi = mid;
  }
  const uint idx = min(lo, n - 1u);
  const float prob = uLight.lightCdf[idx] - (idx > 0u ? uLight.lightCdf[idx - 1u] : 0.0);
  return evalAnalyticLightEntry(idx, prob, uPt, refPos);
}

float analyticLightWeight(LightEnt l, vec3 refPos, vec3 surfNormal, bool useNormal) {
  if (l.energy <= 1e-5) return 0.0;
  const float colLum = max(0.05, luminance(l.color));
  if (l.type == 2u) {
    const vec3 wi = -normalize(l.dir);
    const float ndotl = useNormal ? max(dot(surfNormal, wi), 0.0) : 1.0;
    return l.energy * colLum * ndotl;
  }
  const vec3 toL = l.pos - refPos;
  const float d2raw = dot(toL, toL);
  const float minD2 = (l.type == 3u) ? max(l.radius * l.radius, 0.16)
                                     : max(l.radius * l.radius, 0.04);
  const float d2 = max(d2raw, minD2);
  const vec3 wi = (d2raw > 1e-6) ? (toL * inversesqrt(d2raw)) : vec3(0.0, 1.0, 0.0);
  const float sinAng = clamp(l.radius * inversesqrt(max(d2raw, 1e-4)), 0.0, 1.0);
  const float ndotl = useNormal ? max(dot(surfNormal, wi) + sinAng + 0.05, 0.0) : 1.0;
  if (useNormal && ndotl <= 0.0) return 0.0;
  const vec3 ldir = normalize(l.dir);
  if (l.type == 3u) {
    const float cosL = max(dot(ldir, -wi) + sinAng + 0.10, 0.0);
    return l.energy * colLum * cosL * ndotl / (PI * d2);
  }
  float atten = 1.0;
  if (l.type == 1u) {
    const float cosTheta = dot(ldir, -wi);
    atten = smoothstep(l.spotCosOuter - sinAng, l.spotCosInner, cosTheta);
  }
  return l.energy * colLum * atten * ndotl / (4.0 * PI * d2);
}

// Local importance-weighted analytic light sampling at (refPos, surfNormal)
// using zero-array single-pass streaming Weighted Reservoir Sampling (WRS).
// When useNormal == false (e.g. volumetric fog sample), skips surface cosine check.
LightSample sampleAnalyticLightLocal(vec3 refPos, vec3 surfNormal, bool useNormal,
                                     inout SamplerState rng, vec2 uPt) {
  LightSample res;
  res.wi = vec3(0.0);
  res.radianceOverPdf = vec3(0.0);
  res.dist = 1e20;
  res.pdfSa = 0.0;
  res.lightType = 0u;
  res.valid = false;
  const uint n = min(uLight.lightHeader.x, 64u);
  if (n == 0u) return res;

  float totalW = 0.0;
  float selW = 0.0;
  uint selIdx = 0u;
  bool hasAny = false;
  for (uint i = 0u; i < n; ++i) {
    const float w = analyticLightWeight(uLight.lights[i], refPos, surfNormal, useNormal);
    if (w > 0.0) {
      totalW += w;
      if (!hasAny || next1D(rng) * totalW < w) {
        selIdx = i;
        selW = w;
        hasAny = true;
      }
    }
  }

  if (!hasAny || totalW <= 1e-9) return res;
  return evalAnalyticLightEntry(selIdx, selW / totalW, uPt, refPos);
}

// Single-pass 4-reservoir WRS: draws up to 4 independent importance samples in ONE loop over active lights.
float sampleLocalLightBatch4(vec3 refPos, vec3 surfNormal, bool useNormal, uint count,
                             inout SamplerState rng, out uvec4 outIdx, out vec4 outProb) {
  outIdx = uvec4(0u);
  outProb = vec4(0.0);
  const uint n = min(uLight.lightHeader.x, 64u);
  if (n == 0u || count == 0u) return 0.0;

  float totalW = 0.0;
  uvec4 selIdx = uvec4(0u);
  vec4 selW = vec4(0.0);
  bool hasAny = false;
  for (uint i = 0u; i < n; ++i) {
    const float w = analyticLightWeight(uLight.lights[i], refPos, surfNormal, useNormal);
    if (w > 0.0) {
      totalW += w;
      if (!hasAny) {
        selIdx = uvec4(i);
        selW = vec4(w);
        hasAny = true;
      } else {
        const float pAccept = w / totalW;
        if (next1D(rng) < pAccept) { selIdx.x = i; selW.x = w; }
        if (count > 1u && next1D(rng) < pAccept) { selIdx.y = i; selW.y = w; }
        if (count > 2u && next1D(rng) < pAccept) { selIdx.z = i; selW.z = w; }
        if (count > 3u && next1D(rng) < pAccept) { selIdx.w = i; selW.w = w; }
      }
    }
  }
  if (!hasAny || totalW <= 1e-9) return 0.0;
  outIdx = selIdx;
  outProb = selW / totalW;
  return totalW;
}

float analyticLightLocalProb(vec3 refPos, vec3 surfNormal, uint targetIdx) {
  const uint n = min(uLight.lightHeader.x, 64u);
  if (targetIdx >= n) return 0.0;
  float totalW = 0.0;
  float targetW = 0.0;
  for (uint i = 0u; i < n; ++i) {
    const float w = analyticLightWeight(uLight.lights[i], refPos, surfNormal, true);
    if (i == targetIdx) targetW = w;
    totalW += w;
  }
  return (totalW > 1e-9) ? (targetW / totalW) : 0.0;
}

float analyticLightCdfProb(uint targetIdx) {
  const uint n = min(uLight.lightHeader.x, 64u);
  if (targetIdx >= n) return 0.0;
  return uLight.lightCdf[targetIdx] - (targetIdx > 0u ? uLight.lightCdf[targetIdx - 1u] : 0.0);
}

struct AreaDiskHit {
  bool hit;
  float t;
  uint lightIdx;
  vec3 radiance;
  float pdfSaUnitProb;
};

AreaDiskHit intersectAnalyticAreaDisks(vec3 origin, vec3 dir, float tmin, float tmax) {
  AreaDiskHit res;
  res.hit = false;
  res.t = tmax;
  res.lightIdx = 0u;
  res.radiance = vec3(0.0);
  res.pdfSaUnitProb = 0.0;

  const uint n = min(uLight.lightHeader.y, 64u);
  float bestT = tmax;
  for (uint i = 0u; i < n; ++i) {
    const LightEnt l = uLight.lights[i];
    if (l.type != 3u || l.energy <= 1e-5) continue;
    const vec3 ldir = normalize(l.dir);
    const float denom = dot(ldir, dir);
    if (denom >= -1e-4) continue;  // backfacing or parallel to disk normal
    const float t = dot(l.pos - origin, ldir) / denom;
    if (t <= tmin || t >= bestT) continue;
    const vec3 p = origin + dir * t;
    const vec3 off = p - l.pos;
    const float rDisk = max(l.radius, 0.02);
    if (dot(off, off) <= rDisk * rDisk) {
      const float area = max(l.area, PI * rDisk * rDisk);
      const float cosL = -denom;
      bestT = t;
      res.hit = true;
      res.t = t;
      res.lightIdx = i;
      res.radiance = l.color * (l.energy / (PI * area));
      res.pdfSaUnitProb = (t * t) / max(area * cosL, 1e-8);
    }
  }
  return res;
}

#endif  // VKPT_LIGHT_GLSL
