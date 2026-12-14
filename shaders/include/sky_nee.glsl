#ifndef VKPT_SKY_NEE_GLSL
#define VKPT_SKY_NEE_GLSL

#include "include/common.glsl"
#include "include/frame_ubo.glsl"
#include "include/material.glsl"
#include "include/sampling.glsl"

const float SKY_SUN_SAMPLE_PROB = 0.65;

struct SkyParams {
  vec3 sunDir;
  vec3 sunRadiance;
  float sunCosAngle;
  vec3 zenithColor;
  vec3 horizonColor;
  vec3 groundColor;
  float skyIntensity;
};

SkyParams getSkyParams() {
  SkyParams sky;
  sky.sunDir = normalize(uFrame.sunDirCos.xyz);
  sky.sunCosAngle = uFrame.sunDirCos.w;
  sky.sunRadiance = uFrame.sunRadSkyInt.xyz;
  sky.skyIntensity = uFrame.sunRadSkyInt.w;
  sky.zenithColor = uFrame.zenithColorPow.xyz;
  sky.horizonColor = uFrame.horizonColorPad.xyz;
  sky.groundColor = uFrame.groundColorPad.xyz;
  return sky;
}

float preethamPerezFactor(float cosTheta, float cosGamma) {
  float ct = max(cosTheta, 0.02);
  float gamma = acos(clamp(cosGamma, -1.0, 1.0));
  float fHorizon = 1.0 - 0.85 * exp(-0.32 / ct);
  float fSun = 1.0 + 1.8 * exp(-3.0 * gamma) + 0.35 * cosGamma * cosGamma;
  float norm = (1.0 - 0.85 * exp(-0.32)) * (1.0 + 1.8 * exp(-3.0 * 0.68) + 0.35 * 0.60);
  return clamp((fHorizon * fSun) / max(norm, 0.1), 0.35, 3.2);
}

vec3 evalSky(vec3 dir, SkyParams sky, bool includeSunDisk) {
  vec3 d = normalize(dir);
  vec3 col;
  if (d.y >= 0.0) {
    float t = pow(1.0 - saturate(d.y), 2.5);
    float sunCos = max(0.0, dot(d, sky.sunDir));
    float perez = mix(1.0, preethamPerezFactor(d.y, dot(d, sky.sunDir)), 0.55);
    col = mix(sky.zenithColor, sky.horizonColor, t) * (sky.skyIntensity * perez);
    col += vec3(0.35, 0.28, 0.18) * pow(sunCos, 12.0) * sky.skyIntensity;
  } else {
    float t = saturate(-d.y * 3.0);
    col = mix(sky.horizonColor * 0.45, sky.groundColor, t);
  }
  if (includeSunDisk && dot(d, sky.sunDir) >= sky.sunCosAngle) {
    col += sky.sunRadiance;
  }
  return col;
}

float sunPdf(vec3 dir, SkyParams sky) {
  if (dot(dir, sky.sunDir) < sky.sunCosAngle) return 0.0;
  float solidAngle = TWO_PI * (1.0 - sky.sunCosAngle);
  return 1.0 / max(solidAngle, 1e-8);
}

bool sampleSun(SkyParams sky, float u1, float u2, out vec3 outDir, out vec3 outRad, out float outPdf) {
  float cosTheta = mix(sky.sunCosAngle, 1.0, saturate(u1));
  float sinTheta = sqrt(max(0.0, 1.0 - cosTheta * cosTheta));
  float phi = TWO_PI * u2;

  vec3 T, B;
  makeONB(sky.sunDir, T, B);
  outDir = normalize(T * (sinTheta * cos(phi)) +
                     B * (sinTheta * sin(phi)) +
                     sky.sunDir * cosTheta);

  float solidAngle = TWO_PI * (1.0 - sky.sunCosAngle);
  outPdf = 1.0 / max(solidAngle, 1e-8);
  outRad = sky.sunRadiance;
  return true;
}

float skyLightPdf(vec3 dir, SkyParams sky) {
  float pSun = (sky.sunDir.y > -0.05) ? SKY_SUN_SAMPLE_PROB : 0.0;
  float pdfSun = sunPdf(dir, sky);
  float pdfDome = (dir.y >= 0.0) ? (1.0 / TWO_PI) : 0.0;
  return pSun * pdfSun + (1.0 - pSun) * pdfDome;
}

bool sampleSkyLight(SkyParams sky, float uSelect, float u1, float u2,
                    out vec3 outDir, out vec3 outRad, out float outPdf) {
  float pSun = (sky.sunDir.y > -0.05) ? SKY_SUN_SAMPLE_PROB : 0.0;
  if (uSelect < pSun) {
    vec3 dummyRad;
    float dummyPdf;
    sampleSun(sky, u1, u2, outDir, dummyRad, dummyPdf);
  } else {
    float cosTheta = saturate(u1);
    float sinTheta = sqrt(max(0.0, 1.0 - cosTheta * cosTheta));
    float phi = TWO_PI * u2;
    outDir = vec3(sinTheta * cos(phi), cosTheta, sinTheta * sin(phi));
  }
  outRad = evalSky(outDir, sky, true);
  outPdf = skyLightPdf(outDir, sky);
  return outPdf > 1e-8;
}

struct AreaLightSample {
  vec3 position;
  vec3 normal;
  vec3 radiance;
  float pdfSolidAngle;
  float distance;
  uint triIndex;
  bool valid;
};

// Expects `uEmissiveTriangles`, `uTriangles`, `uVertices`, `uMaterials` to be declared in shader.
AreaLightSample sampleEmissiveLight(vec3 refPos, uint emissiveCount, float uSelect, float u1, float u2) {
  AreaLightSample outLight;
  outLight.position = vec3(0.0);
  outLight.normal = vec3(0.0, 1.0, 0.0);
  outLight.radiance = vec3(0.0);
  outLight.pdfSolidAngle = 0.0;
  outLight.distance = 0.0;
  outLight.triIndex = 0u;
  outLight.valid = false;

  if (emissiveCount == 0u) return outLight;

  uint lo = 0u;
  uint hi = emissiveCount - 1u;
  while (lo < hi) {
    uint mid = (lo + hi) >> 1u;
    float cdfMid = uintBitsToFloat(uEmissiveTriangles[mid].tri_and_area.z);
    if (cdfMid < uSelect) {
      lo = mid + 1u;
    } else {
      hi = mid;
    }
  }

  GpuEmissiveTriangle et = uEmissiveTriangles[lo];
  uint triIdx = et.tri_and_area.x;
  float area = uintBitsToFloat(et.tri_and_area.y);
  float pdf = uintBitsToFloat(et.tri_and_area.w);

  uvec4 tri = uTriangles[triIdx].data;
  GpuVertex v0 = uVertices[tri.x];
  GpuVertex v1 = uVertices[tri.y];
  GpuVertex v2 = uVertices[tri.z];
  vec3 p0 = v0.pos_u.xyz;
  vec3 p1 = v1.pos_u.xyz;
  vec3 p2 = v2.pos_u.xyz;

  vec2 bary = sampleTriangleBarycentric(u1, u2);
  float b1 = bary.x;
  float b2 = bary.y;
  float b0 = 1.0 - b1 - b2;

  vec3 lightPos = b0 * p0 + b1 * p1 + b2 * p2;
  vec3 lightN = cross(p1 - p0, p2 - p0);
  float nlen = length(lightN);
  if (nlen <= 1e-10) return outLight;
  lightN /= nlen;

  // Align geometric normal with vertex normal (supports both CW and CCW emitter meshes).
  vec3 vN = v0.norm_v.xyz + v1.norm_v.xyz + v2.norm_v.xyz;
  if (dot(vN, vN) > 1e-10 && dot(lightN, vN) < 0.0) {
    lightN = -lightN;
  }

  vec3 toLight = lightPos - refPos;
  float dist2 = dot(toLight, toLight);
  if (dist2 <= 1e-8) return outLight;
  float dist = sqrt(dist2);
  vec3 wi = toLight / dist;

  float cosLight = dot(lightN, -wi);
  if (cosLight <= 1e-5) return outLight;

  float areaPdf = pdf / max(area, 1e-10);
  float solidAnglePdf = areaPdf * dist2 / cosLight;
  if (solidAnglePdf <= 1e-10) return outLight;

  outLight.position = lightPos;
  outLight.normal = lightN;
  outLight.radiance = et.emission_pow.xyz;
  outLight.pdfSolidAngle = solidAnglePdf;
  outLight.distance = dist;
  outLight.triIndex = triIdx;
  outLight.valid = true;
  return outLight;
}

float emissiveLightPdfSolidAngle(uint triIndex, vec3 refPos, vec3 hitPos, vec3 lightN,
                                 uint emissiveCount, float totalEmissivePower) {
  if (emissiveCount == 0u || totalEmissivePower <= 0.0) return 0.0;
  vec3 toLight = hitPos - refPos;
  float dist2 = dot(toLight, toLight);
  if (dist2 <= 1e-8) return 0.0;
  float dist = sqrt(dist2);
  vec3 wi = toLight / dist;
  float cosLight = dot(lightN, -wi);
  if (cosLight <= 1e-5) return 0.0;

  uint matId = uTriangles[triIndex].data.w;
  vec3 em = uMaterials[matId].emissive_roughness.xyz;
  float lum = luminance(em);
  if (lum <= 1e-6) return 0.0;

  float pdfArea = lum / totalEmissivePower;
  return pdfArea * dist2 / cosLight;
}

float computeFireflyLimit(uint bounce, float pathRoughness) {
  if (bounce == 0u) return 40.0;
  float baseLimit = (bounce == 1u) ? 10.0 : 6.0;
  float roughFactor = mix(1.0, 0.35, saturate(pathRoughness));
  return max(baseLimit * roughFactor, 3.0);
}

vec3 fireflyClamp(vec3 radiance, uint bounce, float pathRoughness) {
  return safeClampRadiance(radiance, computeFireflyLimit(bounce, pathRoughness));
}

bool applyRussianRoulette(uint bounce, inout vec3 throughput, float uRand) {
  if (bounce == 0u) return false;
  float maxC = max(throughput.x, max(throughput.y, throughput.z));
  if (bounce == 1u && maxC >= 0.25) return false;
  float pSurvive = clamp(maxC, 0.05, 0.95);
  if (uRand > pSurvive) return true;
  throughput /= pSurvive;
  return false;
}

#endif  // VKPT_SKY_NEE_GLSL
