#ifndef VKPT_PROBE_GLSL
#define VKPT_PROBE_GLSL

// Pre-baked indirect irradiance probe grid (assets/pipedream/probes.bin).
// Header is stored in Blender Z-up coordinates:
//   bbox_min/max = (-3.05, -2.20, 0.15) .. (0.75, 0.45, 2.60)
// Engine world is Y-up via bl_vec_to_eng(x_bl, y_bl, z_bl) = (x_bl, z_bl, -y_bl),
// so the inverse mapping is p_bl = (x.x, -x.z, x.y).

layout(set = 0, binding = 9) readonly buffer ProbeBlock {
  uvec4 probe_grid_valid;  // xyz = grid dims, w = valid flag (0/1)
  vec4 probe_bbox_min;     // xyz = bbox min (Blender coords)
  vec4 probe_bbox_max;     // xyz = bbox max (Blender coords)
  float probe_rgb[];
} uProbe;

void probeAxis(float v, float lo, float hi, uint n, out uint i0, out float f) {
  float t = (hi > lo) ? (v - lo) / (hi - lo) : 0.0;
  float c = clamp(t, 0.0, 1.0) * float(n - 1u);
  i0 = min(uint(c), n - 2u);
  f = clamp(c - float(i0), 0.0, 1.0);
}

vec3 probeFetch(uint ix, uint iy, uint iz) {
  uint gx = uProbe.probe_grid_valid.x;
  uint gy = uProbe.probe_grid_valid.y;
  uint base = ((iz * gy + iy) * gx + ix) * 3u;
  return vec3(uProbe.probe_rgb[base], uProbe.probe_rgb[base + 1u],
              uProbe.probe_rgb[base + 2u]);
}

vec3 sampleProbeIrradiance(vec3 x) {
  if (uProbe.probe_grid_valid.w == 0u) return vec3(0.0);
  vec3 p = vec3(x.x, -x.z, x.y);
  uint i0x, i0y, i0z;
  float fx, fy, fz;
  probeAxis(p.x, uProbe.probe_bbox_min.x, uProbe.probe_bbox_max.x,
            uProbe.probe_grid_valid.x, i0x, fx);
  probeAxis(p.y, uProbe.probe_bbox_min.y, uProbe.probe_bbox_max.y,
            uProbe.probe_grid_valid.y, i0y, fy);
  probeAxis(p.z, uProbe.probe_bbox_min.z, uProbe.probe_bbox_max.z,
            uProbe.probe_grid_valid.z, i0z, fz);
  vec3 c000 = probeFetch(i0x, i0y, i0z);
  vec3 c100 = probeFetch(i0x + 1u, i0y, i0z);
  vec3 c010 = probeFetch(i0x, i0y + 1u, i0z);
  vec3 c110 = probeFetch(i0x + 1u, i0y + 1u, i0z);
  vec3 c001 = probeFetch(i0x, i0y, i0z + 1u);
  vec3 c101 = probeFetch(i0x + 1u, i0y, i0z + 1u);
  vec3 c011 = probeFetch(i0x, i0y + 1u, i0z + 1u);
  vec3 c111 = probeFetch(i0x + 1u, i0y + 1u, i0z + 1u);
  vec3 c00 = mix(c000, c100, fx);
  vec3 c10 = mix(c010, c110, fx);
  vec3 c01 = mix(c001, c101, fx);
  vec3 c11 = mix(c011, c111, fx);
  vec3 c0 = mix(c00, c10, fy);
  vec3 c1 = mix(c01, c11, fy);
  return mix(c0, c1, fz);
}

#endif  // VKPT_PROBE_GLSL
