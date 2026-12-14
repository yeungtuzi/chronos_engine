#ifndef VKPT_FRAME_UBO_GLSL
#define VKPT_FRAME_UBO_GLSL

struct FrameUniforms {
  mat4 view;
  mat4 proj;
  mat4 viewProj;
  mat4 viewProjInv;
  mat4 prevViewProj;
  vec4 cameraPosNear;     // xyz = pos, w = near
  vec4 cameraFwdFar;      // xyz = fwd, w = far
  vec4 cameraRightTanX;   // xyz = right, w = half_w
  vec4 cameraUpTanY;      // xyz = up, w = half_h
  vec4 jitterLens;        // xy = jitter_px, z = lens_radius_m, w = focus_dist_m
  vec4 jitterNdcScale;    // xy = jitter_ndc, z = render_scale, w = mip_bias
  vec4 sunDirCos;         // xyz = sun_dir, w = sun_cos_angle
  vec4 sunRadSkyInt;      // xyz = sun_radiance, w = sky_intensity
  vec4 zenithColorPow;    // xyz = zenith_color, w = total_emissive_power
  vec4 horizonColorPad;   // xyz = horizon_color, w = probe_weight
  vec4 groundColorPad;    // xyz = ground/bg_color, w = volume_density
  uvec4 renderParams;     // x = internal_w, y = internal_h, z = frame_index, w = spp
  uvec4 traceParams;      // x = max_bounces, y = pipeline_mode (0=deferred,1=forward), z = flags (bit0=dof, bit1=taa_jitter, bit2=use_preetham_sky), w = emissive_count
  uvec4 bvhParams;        // x = bvh_node_count, y = dynamic_first_tri, z = dynamic_tri_count, w = dynamic_instance_id
  uvec4 qualityParams;    // x = nee_samples, y = vol_steps, z = extra_flags (bit0=clearcoat, bit1=detail_bump, bit2=hd_normals), w = 0
  vec4  effectParams;     // x = dof_fstop_override, y = dof_focus_override, z = detail_strength, w = clearcoat_scale
  vec4  volumeColorAniso; // xyz = volume_color, w = volume_anisotropy
};

#endif  // VKPT_FRAME_UBO_GLSL