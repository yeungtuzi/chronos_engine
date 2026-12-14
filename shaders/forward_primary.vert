#version 460
#extension GL_GOOGLE_include_directive : require

#include "include/frame_ubo.glsl"

layout(location = 0) in vec4 inPosU;
layout(location = 1) in vec4 inNormV;
layout(location = 2) in vec4 inTangentMat;

layout(set = 0, binding = 0) uniform FrameUBO {
  FrameUniforms uFrame;
};

struct PrimaryInstance {
  mat4 model;
  mat4 prev_model;
  mat4 normal_mat;
  mat4 prev_from_world;
  uvec4 meta;
};

layout(std430, set = 0, binding = 1) readonly buffer Instances {
  PrimaryInstance uInstances[];
};

layout(push_constant) uniform PrimaryPush {
  uint instanceId;
  uint matOverride;
  uint pad0;
  uint pad1;
} pc;

layout(location = 0) out vec3 vWorldPos;
layout(location = 1) out vec3 vWorldNormal;
layout(location = 2) out vec2 vUV;
layout(location = 3) out vec4 vCurClip;
layout(location = 4) out vec4 vPrevClip;
layout(location = 5) flat out uint vMatId;
layout(location = 6) out vec3 vWorldTangent;

void main() {
  PrimaryInstance inst = uInstances[pc.instanceId];
  vec4 worldPos = inst.model * vec4(inPosU.xyz, 1.0);
  vec4 prevWorldPos = inst.prev_model * vec4(inPosU.xyz, 1.0);

  vWorldPos = worldPos.xyz;
  vWorldNormal = normalize(mat3(inst.normal_mat) * inNormV.xyz);
  vWorldTangent = mat3(inst.normal_mat) * inTangentMat.xyz;
  vUV = vec2(inPosU.w, inNormV.w);

  vec4 curClip = uFrame.viewProj * worldPos;
  vCurClip = curClip;
  vPrevClip = uFrame.prevViewProj * prevWorldPos;

  vec4 jitteredClip = curClip;
  if ((uFrame.traceParams.z & 2u) != 0u) {
    jitteredClip.xy += uFrame.jitterNdcScale.xy * curClip.w;
  }
  gl_Position = jitteredClip;

  uint vertMat = floatBitsToUint(inTangentMat.w);
  uint instMat = inst.meta.z;
  uint matId = (pc.matOverride != 0xFFFFFFFFu) ? pc.matOverride
               : ((instMat != 0xFFFFFFFFu) ? instMat : vertMat);
  vMatId = matId;
}
