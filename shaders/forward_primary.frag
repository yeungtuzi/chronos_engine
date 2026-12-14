#version 460
#extension GL_GOOGLE_include_directive : require

#include "include/common.glsl"
#include "include/frame_ubo.glsl"

layout(set = 0, binding = 0) uniform FrameUBO {
  FrameUniforms uFrame;
};

layout(set = 0, binding = 3) uniform sampler2D uTextures[32];

#include "include/material.glsl"
#include "include/brdf.glsl"

layout(std430, set = 0, binding = 2) readonly buffer Materials {
  GpuMaterial uMaterials[];
};

layout(location = 0) in vec3 vWorldPos;
layout(location = 1) in vec3 vWorldNormal;
layout(location = 2) in vec2 vUV;
layout(location = 3) in vec4 vCurClip;
layout(location = 4) in vec4 vPrevClip;
layout(location = 5) flat in uint vMatId;
layout(location = 6) in vec3 vWorldTangent;

layout(location = 0) out vec4 outDirectBase;
layout(location = 1) out vec2 outMotionVector;

void main() {
  vec3 V = normalize(uFrame.cameraPosNear.xyz - vWorldPos);
  vec3 N = normalize(vWorldNormal);
  if (dot(N, V) < 0.0) {
    N = -N;
  }

  GpuMaterial rawMat = uMaterials[vMatId];
  EvaluatedMaterial mat = evalMaterialFrag(rawMat, vUV);
  float linearDepth = length(vWorldPos - uFrame.cameraPosNear.xyz);
  if ((uFrame.qualityParams.z & 4u) != 0u && rawMat.tex_indices.y >= 0) {
    N = perturbNormalTangent(N, vWorldTangent, rawMat.tex_indices.y, vUV, 0.0, true);
  }
  bool doDetail = ((uFrame.qualityParams.z & 2u) != 0u) && luminance(mat.emissive) < 1e-4 &&
                  (((uFrame.qualityParams.z & 8u) == 0u) || linearDepth <= 3.2);
  if (doDetail) {
    applyProceduralDetail(vWorldPos, N, mat.roughness, uFrame.effectParams.z);
  }
  if ((uFrame.qualityParams.z & 1u) != 0u) {
    mat.clearcoat = clamp(mat.clearcoat * uFrame.effectParams.w, 0.0, 1.0);
  } else {
    mat.clearcoat = 0.0;
  }

  // Forward raster base: direct sun + hemisphere sky ambient + surface emission
  vec3 sunDir = normalize(uFrame.sunDirCos.xyz);
  float ndotl = max(dot(N, sunDir), 0.0);
  BrdfEval brdf = evalBRDF(mat, N, V, sunDir);
  vec3 sunDirect = (brdf.diffuse + brdf.specular) * uFrame.sunRadSkyInt.xyz * ndotl;
  vec3 skyAmbient = mat.base_color * (1.0 - mat.metallic) *
                    mix(uFrame.groundColorPad.xyz, uFrame.horizonColorPad.xyz, 0.5 + 0.5 * N.y) *
                    0.35;

  vec3 directColor = safeClampRadiance(sunDirect + skyAmbient + mat.emissive, 40.0);

  vec2 curUV = (vCurClip.xy / max(abs(vCurClip.w), 1e-6)) * 0.5 + 0.5;
  vec2 prevUV = (vPrevClip.xy / max(abs(vPrevClip.w), 1e-6)) * 0.5 + 0.5;

  outDirectBase = vec4(directColor, linearDepth);
  outMotionVector = curUV - prevUV;
}
