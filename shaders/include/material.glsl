#ifndef VKPT_MATERIAL_GLSL
#define VKPT_MATERIAL_GLSL

struct GpuVertex {
  vec4 pos_u;        // xyz = pos, w = u
  vec4 norm_v;       // xyz = normal, w = v
  vec4 tangent_mat;  // xyz = tangent, uintBitsToFloat(mat_id) = w
};

struct GpuTriangle {
  uvec4 data;        // x = i0, y = i1, z = i2, w = mat_id
};

struct GpuMaterial {
  vec4 base_color_metallic;  // xyz = base_color, w = metallic
  vec4 emissive_roughness;   // xyz = emissive,   w = roughness
  vec4 ior_coat_flags;       // x = ior, y = clearcoat, z = clearcoat_roughness, floatBitsToUint(w) = flags
  ivec4 tex_indices;         // x = albedo_tex, y = normal_tex, z = roughness_tex, w = emissive_tex
};

struct GpuEmissiveTriangle {
  uvec4 tri_and_area;  // x = tri_index, floatBitsToUint(area), floatBitsToUint(cdf), floatBitsToUint(pdf)
  vec4 emission_pow;   // xyz = emission, w = power
};

struct GpuInstance {
  mat4 model;
  mat4 prev_model;
  mat4 normal_mat;
  mat4 prev_from_world;
  uvec4 meta;  // x = first_triangle, y = first_vertex, z = mat_override, w = flags
};

struct EvaluatedMaterial {
  vec3 base_color;
  vec3 emissive;
  float metallic;
  float roughness;
  float ior;
  float clearcoat;
  float clearcoat_roughness;
  uint flags;
};

// Expects `uTextures[32]` to be declared in the shader before including or calling evalMaterial.
vec4 sampleSceneTexture(int idx, vec2 uv, float lod) {
  switch (idx) {
    case 0: return textureLod(uTextures[0], uv, lod);
    case 1: return textureLod(uTextures[1], uv, lod);
    case 2: return textureLod(uTextures[2], uv, lod);
    case 3: return textureLod(uTextures[3], uv, lod);
    case 4: return textureLod(uTextures[4], uv, lod);
    case 5: return textureLod(uTextures[5], uv, lod);
    case 6: return textureLod(uTextures[6], uv, lod);
    case 7: return textureLod(uTextures[7], uv, lod);
    case 8: return textureLod(uTextures[8], uv, lod);
    case 9: return textureLod(uTextures[9], uv, lod);
    case 10: return textureLod(uTextures[10], uv, lod);
    case 11: return textureLod(uTextures[11], uv, lod);
    case 12: return textureLod(uTextures[12], uv, lod);
    case 13: return textureLod(uTextures[13], uv, lod);
    case 14: return textureLod(uTextures[14], uv, lod);
    case 15: return textureLod(uTextures[15], uv, lod);
    case 16: return textureLod(uTextures[16], uv, lod);
    case 17: return textureLod(uTextures[17], uv, lod);
    case 18: return textureLod(uTextures[18], uv, lod);
    case 19: return textureLod(uTextures[19], uv, lod);
    case 20: return textureLod(uTextures[20], uv, lod);
    case 21: return textureLod(uTextures[21], uv, lod);
    case 22: return textureLod(uTextures[22], uv, lod);
    case 23: return textureLod(uTextures[23], uv, lod);
    case 24: return textureLod(uTextures[24], uv, lod);
    case 25: return textureLod(uTextures[25], uv, lod);
    case 26: return textureLod(uTextures[26], uv, lod);
    case 27: return textureLod(uTextures[27], uv, lod);
    case 28: return textureLod(uTextures[28], uv, lod);
    case 29: return textureLod(uTextures[29], uv, lod);
    case 30: return textureLod(uTextures[30], uv, lod);
    case 31: return textureLod(uTextures[31], uv, lod);
    default: return vec4(1.0);
  }
}

EvaluatedMaterial initEvaluatedMaterial(GpuMaterial mat) {
  EvaluatedMaterial outMat;
  outMat.base_color = mat.base_color_metallic.xyz;
  outMat.emissive = mat.emissive_roughness.xyz;
  outMat.metallic = clamp(mat.base_color_metallic.w, 0.0, 1.0);
  outMat.roughness = clamp(mat.emissive_roughness.w, 0.02, 1.0);
  outMat.ior = mat.ior_coat_flags.x;
  outMat.clearcoat = clamp(mat.ior_coat_flags.y, 0.0, 1.0);
  outMat.clearcoat_roughness = clamp(mat.ior_coat_flags.z, 0.04, 1.0);
  outMat.flags = floatBitsToUint(mat.ior_coat_flags.w);
  return outMat;
}

EvaluatedMaterial evalMaterial(GpuMaterial mat, vec2 uv, float lod) {
  EvaluatedMaterial outMat = initEvaluatedMaterial(mat);
  if (mat.tex_indices.x >= 0) {
    outMat.base_color *= sampleSceneTexture(mat.tex_indices.x, uv, lod).rgb;
  }
  if (mat.tex_indices.z >= 0) {
    outMat.roughness = clamp(outMat.roughness * sampleSceneTexture(mat.tex_indices.z, uv, lod).g, 0.02, 1.0);
  }
  if (mat.tex_indices.w >= 0 && (outMat.flags & 128u) == 0u) {
    outMat.emissive *= sampleSceneTexture(mat.tex_indices.w, uv, lod).rgb;
  }
  return outMat;
}

#ifndef VKPT_NO_FRAGMENT_TEXTURE_GRAD
// Hardware anisotropic filtering & mipLodBias path for fragment shaders (gbuffer / forward_primary)
vec4 sampleSceneTextureAuto(int idx, vec2 uv) {
  switch (idx) {
    case 0: return texture(uTextures[0], uv);
    case 1: return texture(uTextures[1], uv);
    case 2: return texture(uTextures[2], uv);
    case 3: return texture(uTextures[3], uv);
    case 4: return texture(uTextures[4], uv);
    case 5: return texture(uTextures[5], uv);
    case 6: return texture(uTextures[6], uv);
    case 7: return texture(uTextures[7], uv);
    case 8: return texture(uTextures[8], uv);
    case 9: return texture(uTextures[9], uv);
    case 10: return texture(uTextures[10], uv);
    case 11: return texture(uTextures[11], uv);
    case 12: return texture(uTextures[12], uv);
    case 13: return texture(uTextures[13], uv);
    case 14: return texture(uTextures[14], uv);
    case 15: return texture(uTextures[15], uv);
    case 16: return texture(uTextures[16], uv);
    case 17: return texture(uTextures[17], uv);
    case 18: return texture(uTextures[18], uv);
    case 19: return texture(uTextures[19], uv);
    case 20: return texture(uTextures[20], uv);
    case 21: return texture(uTextures[21], uv);
    case 22: return texture(uTextures[22], uv);
    case 23: return texture(uTextures[23], uv);
    case 24: return texture(uTextures[24], uv);
    case 25: return texture(uTextures[25], uv);
    case 26: return texture(uTextures[26], uv);
    case 27: return texture(uTextures[27], uv);
    case 28: return texture(uTextures[28], uv);
    case 29: return texture(uTextures[29], uv);
    case 30: return texture(uTextures[30], uv);
    case 31: return texture(uTextures[31], uv);
    default: return vec4(1.0);
  }
}

EvaluatedMaterial evalMaterialFrag(GpuMaterial mat, vec2 uv) {
  EvaluatedMaterial outMat = initEvaluatedMaterial(mat);
  if (mat.tex_indices.x >= 0) {
    outMat.base_color *= sampleSceneTextureAuto(mat.tex_indices.x, uv).rgb;
  }
  if (mat.tex_indices.z >= 0) {
    outMat.roughness = clamp(outMat.roughness * sampleSceneTextureAuto(mat.tex_indices.z, uv).g, 0.02, 1.0);
  }
  if (mat.tex_indices.w >= 0 && (outMat.flags & 128u) == 0u) {
    outMat.emissive *= sampleSceneTextureAuto(mat.tex_indices.w, uv).rgb;
  }
  return outMat;
}
#endif

vec3 perturbNormalTangent(vec3 N, vec3 T_in, int normalTex, vec2 uv, float lod, bool useAutoGrad) {
  if (normalTex < 0) return N;
  float tLen = length(T_in);
  if (tLen < 1e-4) return N;
  vec3 T = T_in / tLen;
  T = T - dot(T, N) * N;
  float oLen = length(T);
  if (oLen < 1e-4) return N;
  T /= oLen;
  vec3 B = cross(N, T);
#ifndef VKPT_NO_FRAGMENT_TEXTURE_GRAD
  vec3 tn = (useAutoGrad ? sampleSceneTextureAuto(normalTex, uv).xyz
                         : sampleSceneTexture(normalTex, uv, lod).xyz) * 2.0 - 1.0;
#else
  vec3 tn = sampleSceneTexture(normalTex, uv, lod).xyz * 2.0 - 1.0;
#endif
  return normalize(T * (tn.x * 0.85) + B * (tn.y * 0.85) + N * max(tn.z, 0.25));
}

float detailHash31(vec3 p) {
  p = fract(p * 0.1031);
  p += dot(p, p.yzx + 33.33);
  return fract((p.x + p.y) * p.z);
}

float detailNoise3D(vec3 x) {
  vec3 i = floor(x);
  vec3 f = fract(x);
  f = f * f * (3.0 - 2.0 * f);
  float n000 = detailHash31(i + vec3(0.0, 0.0, 0.0));
  float n100 = detailHash31(i + vec3(1.0, 0.0, 0.0));
  float n010 = detailHash31(i + vec3(0.0, 1.0, 0.0));
  float n110 = detailHash31(i + vec3(1.0, 1.0, 0.0));
  float n001 = detailHash31(i + vec3(0.0, 0.0, 1.0));
  float n101 = detailHash31(i + vec3(1.0, 0.0, 1.0));
  float n011 = detailHash31(i + vec3(0.0, 1.0, 1.0));
  float n111 = detailHash31(i + vec3(1.0, 1.0, 1.0));
  return mix(
      mix(mix(n000, n100, f.x), mix(n010, n110, f.x), f.y),
      mix(mix(n001, n101, f.x), mix(n011, n111, f.x), f.y),
      f.z);
}

float detailFbm(vec3 p) {
  return detailNoise3D(p) * 0.65 + detailNoise3D(p * 2.35 + vec3(17.1, 31.7, 11.3)) * 0.35;
}

void applyProceduralDetail(vec3 worldPos, inout vec3 N, inout float roughness, float strength) {
  if (strength <= 1e-4) return;
  vec3 p = worldPos * 14.0;
  float h0 = detailFbm(p);
  const float eps = 0.04;
  vec3 grad = vec3(
      detailFbm(p + vec3(eps, 0.0, 0.0)) - h0,
      detailFbm(p + vec3(0.0, eps, 0.0)) - h0,
      detailFbm(p + vec3(0.0, 0.0, eps)) - h0) / eps;
  vec3 tangGrad = grad - N * dot(grad, N);
  N = normalize(N - tangGrad * (0.018 * strength));
  roughness = clamp(roughness + (h0 - 0.5) * 0.08 * strength, 0.04, 1.0);
}

vec3 sampleEnvReflect(int texIdx, vec3 normal, vec3 viewDir) {
  vec3 R = reflect(-viewDir, normal);
  // Matches make_env_equirect.py (Y-up row 0=+Y zenith, u=0.5+atan(-z,x)/(2*PI)).
  float u = fract(0.5 + atan(-R.z, R.x) * (0.5 / PI));
  float v = clamp(acos(clamp(R.y, -1.0, 1.0)) * INV_PI, 0.002, 0.998);
  return sampleSceneTexture(texIdx, vec2(u, v), 0.0).rgb;
}

#endif  // VKPT_MATERIAL_GLSL
