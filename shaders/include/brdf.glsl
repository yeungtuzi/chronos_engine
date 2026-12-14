#ifndef VKPT_BRDF_GLSL
#define VKPT_BRDF_GLSL

#include "include/common.glsl"
#include "include/material.glsl"
#include "include/sampling.glsl"

vec3 fresnelSchlick(float cosTheta, vec3 F0) {
  float m = saturate(1.0 - cosTheta);
  float m2 = m * m;
  float m5 = m2 * m2 * m;
  return F0 + (vec3(1.0) - F0) * m5;
}

float D_GGX(float NdotH, float alpha) {
  float a2 = alpha * alpha;
  float d = (NdotH * NdotH) * (a2 - 1.0) + 1.0;
  return a2 / max(PI * d * d, 1e-12);
}

float G1_SmithGGX(float NdotV, float alpha) {
  float a2 = alpha * alpha;
  float denom = NdotV + sqrt(a2 + (1.0 - a2) * NdotV * NdotV);
  return (2.0 * NdotV) / max(denom, 1e-12);
}

float G2_SmithGGX(float NdotV, float NdotL, float alpha) {
  float a2 = alpha * alpha;
  float ggxv = NdotL * sqrt(a2 + (1.0 - a2) * NdotV * NdotV);
  float ggxl = NdotV * sqrt(a2 + (1.0 - a2) * NdotL * NdotL);
  return (2.0 * NdotV * NdotL) / max(ggxv + ggxl, 1e-12);
}

vec3 sampleGGXVNDF(vec3 Ve, float alpha, float u1, float u2) {
  vec3 vh = normalize(vec3(alpha * Ve.x, alpha * Ve.y, max(Ve.z, 1e-5)));
  float lensq = vh.x * vh.x + vh.y * vh.y;
  vec3 t1 = (lensq > 1e-8) ? vec3(-vh.y, vh.x, 0.0) * inversesqrt(lensq)
                           : vec3(1.0, 0.0, 0.0);
  vec3 t2 = cross(vh, t1);

  float r = sqrt(saturate(u1));
  float phi = TWO_PI * u2;
  float t_1 = r * cos(phi);
  float t_2 = r * sin(phi);
  float s = 0.5 * (1.0 + vh.z);
  t_2 = (1.0 - s) * sqrt(max(0.0, 1.0 - t_1 * t_1)) + s * t_2;

  vec3 nh = t_1 * t1 + t_2 * t2 + sqrt(max(0.0, 1.0 - t_1 * t_1 - t_2 * t_2)) * vh;
  return normalize(vec3(alpha * nh.x, alpha * nh.y, max(0.0, nh.z)));
}

float ggxDirectionalAlbedo(float NdotV, float roughness) {
  float r = saturate(roughness);
  float r2 = r * r;
  float r3 = r2 * r;
  float nv = saturate(NdotV);
  float snv = sqrt(nv);
  float e = 1.0
          + (-1.2047 * r + 3.4738 * r2 - 2.1978 * r3)
          + ( 3.0141 * r - 11.4043 * r2 + 7.3130 * r3) * snv
          + (-1.4696 * r + 6.7583 * r2 - 5.0020 * r3) * nv;
  return clamp(e, 0.25, 1.0);
}

vec3 ggxEnergyCompensation(vec3 F0, float NdotV, float roughness) {
  float E = ggxDirectionalAlbedo(NdotV, roughness);
  return vec3(1.0) + F0 * (1.0 / E - 1.0);
}

float specularLobeProbability(EvaluatedMaterial mat, vec3 F0, float NdotV) {
  if (mat.metallic >= 0.999) return 1.0;
  vec3 Fv = fresnelSchlick(NdotV, F0);
  float specW = luminance(Fv);
  float diffW = luminance((vec3(1.0) - Fv) * mat.base_color) * (1.0 - mat.metallic);
  float total = specW + diffW;
  if (total <= 1e-6) return clamp(mix(luminance(F0), 1.0, mat.metallic), 0.10, 0.95);
  return clamp(specW / total, 0.10, 0.95);
}

float clearcoatLobeProbability(EvaluatedMaterial mat, float NdotV) {
  if (mat.clearcoat <= 1e-4) return 0.0;
  float fc = fresnelSchlick(NdotV, vec3(0.04)).x;
  return clamp(saturate(mat.clearcoat) * fc * 2.5, 0.0, 0.45);
}

struct BrdfEval {
  vec3 diffuse;
  vec3 specular;
  float pdf;
};

BrdfEval evalBRDF(EvaluatedMaterial mat, vec3 N, vec3 V, vec3 L) {
  BrdfEval res;
  res.diffuse = vec3(0.0);
  res.specular = vec3(0.0);
  res.pdf = 0.0;

  float ndotv = dot(N, V);
  float ndotl = dot(N, L);
  if (ndotv <= 1e-5 || ndotl <= 1e-5) return res;

  vec3 hRaw = V + L;
  if (dot(hRaw, hRaw) <= 1e-12) return res;
  vec3 H = normalize(hRaw);
  float ndoth = max(dot(N, H), 0.0);
  float vdoth = max(dot(V, H), 0.0);

  float alpha = max(mat.roughness * mat.roughness, 0.0025);
  vec3 F0 = mix(vec3(0.04), mat.base_color, mat.metallic);
  vec3 F = fresnelSchlick(vdoth, F0);

  float D = D_GGX(ndoth, alpha);
  float G2 = G2_SmithGGX(ndotv, ndotl, alpha);
  float G1v = G1_SmithGGX(ndotv, alpha);

  vec3 energyComp = ggxEnergyCompensation(F0, ndotv, mat.roughness);
  res.specular = F * (D * G2 / max(4.0 * ndotv * ndotl, 1e-8)) * energyComp;
  vec3 kd = (vec3(1.0) - F) * (1.0 - mat.metallic);
  res.diffuse = kd * mat.base_color * INV_PI;

  float pSpec = specularLobeProbability(mat, F0, ndotv);
  float pdfSpec = (G1v * D) / max(4.0 * ndotv, 1e-8);
  float pdfDiff = ndotl * INV_PI;
  float basePdf = pSpec * pdfSpec + (1.0 - pSpec) * pdfDiff;

  float coat = (mat.clearcoat > 1e-4) ? saturate(mat.clearcoat) : 0.0;
  if (coat > 1e-4) {
    float alphaC = max(mat.clearcoat_roughness * mat.clearcoat_roughness, 0.0025);
    float Fc = fresnelSchlick(vdoth, vec3(0.04)).x;
    float Dc = D_GGX(ndoth, alphaC);
    float G2c = G2_SmithGGX(ndotv, ndotl, alphaC);
    float G1vc = G1_SmithGGX(ndotv, alphaC);
    vec3 coatSpec = vec3(coat * Fc * (Dc * G2c / max(4.0 * ndotv * ndotl, 1e-8)));
    float atten = 1.0 - coat * Fc;
    res.diffuse *= atten;
    res.specular = res.specular * atten + coatSpec;
    float pCoat = clearcoatLobeProbability(mat, ndotv);
    float pdfCoat = (G1vc * Dc) / max(4.0 * ndotv, 1e-8);
    res.pdf = pCoat * pdfCoat + (1.0 - pCoat) * basePdf;
  } else {
    res.pdf = basePdf;
  }
  return res;
}

struct BrdfSample {
  vec3 wi;
  vec3 diffuse;
  vec3 specular;
  float pdf;
  bool isSpecular;
  bool valid;
};

BrdfSample sampleBRDF(EvaluatedMaterial mat, vec3 N, vec3 V, float uLobe, float u1, float u2) {
  BrdfSample outSample;
  outSample.wi = vec3(0.0);
  outSample.diffuse = vec3(0.0);
  outSample.specular = vec3(0.0);
  outSample.pdf = 0.0;
  outSample.isSpecular = false;
  outSample.valid = false;

  float ndotv = dot(N, V);
  if (ndotv <= 1e-5) return outSample;

  vec3 T, B;
  makeONB(N, T, B);

  float alpha = max(mat.roughness * mat.roughness, 0.0025);
  vec3 F0 = mix(vec3(0.04), mat.base_color, mat.metallic);
  float pSpec = specularLobeProbability(mat, F0, ndotv);
  float pCoat = clearcoatLobeProbability(mat, ndotv);

  vec3 wi;
  if (uLobe < pCoat) {
    outSample.isSpecular = true;
    float alphaC = max(mat.clearcoat_roughness * mat.clearcoat_roughness, 0.0025);
    vec3 veLocal = vec3(dot(V, T), dot(V, B), ndotv);
    vec3 hLocal = sampleGGXVNDF(veLocal, alphaC, u1, u2);
    vec3 H = normalize(hLocal.x * T + hLocal.y * B + hLocal.z * N);
    wi = reflect(-V, H);
  } else {
    float uBase = (uLobe - pCoat) / max(1.0 - pCoat, 1e-5);
    if (uBase < pSpec) {
      outSample.isSpecular = true;
      vec3 veLocal = vec3(dot(V, T), dot(V, B), ndotv);
      vec3 hLocal = sampleGGXVNDF(veLocal, alpha, u1, u2);
      vec3 H = normalize(hLocal.x * T + hLocal.y * B + hLocal.z * N);
      wi = reflect(-V, H);
    } else {
      outSample.isSpecular = false;
      float dummyPdf = 0.0;
      vec3 lLocal = sampleCosineHemisphere(u1, u2, dummyPdf);
      wi = normalize(lLocal.x * T + lLocal.y * B + lLocal.z * N);
    }
  }

  float ndotl = dot(N, wi);
  if (ndotl <= 1e-5) return outSample;

  BrdfEval ev = evalBRDF(mat, N, V, wi);
  if (ev.pdf <= 1e-10) return outSample;

  outSample.wi = wi;
  outSample.diffuse = ev.diffuse;
  outSample.specular = ev.specular;
  outSample.pdf = ev.pdf;
  outSample.valid = true;
  return outSample;
}

#endif  // VKPT_BRDF_GLSL
