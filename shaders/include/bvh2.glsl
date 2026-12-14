#ifndef VKPT_BVH2_GLSL
#define VKPT_BVH2_GLSL

struct Bvh2Node {
  vec4 bmin_left;   // xyz = min, floatBitsToUint(w) = left_first
  vec4 bmax_count;  // xyz = max, floatBitsToUint(w) = tri_count
};

#ifndef VKPT_BVH_SET
#define VKPT_BVH_SET 0
#endif

layout(std430, set = VKPT_BVH_SET, binding = 7) readonly buffer BvhNodes {
  Bvh2Node uBvhNodes[];
};
layout(std430, set = VKPT_BVH_SET, binding = 8) readonly buffer BvhTriIndices {
  uint uBvhTriIndices[];
};

struct BvhHit {
  float t;
  float u;
  float v;
  uint triIndex;
  bool hit;
};

vec3 safeInvDir(vec3 d) {
  return vec3(
      abs(d.x) > 1e-12 ? (1.0 / d.x) : (d.x >= 0.0 ? 1e30 : -1e30),
      abs(d.y) > 1e-12 ? (1.0 / d.y) : (d.y >= 0.0 ? 1e30 : -1e30),
      abs(d.z) > 1e-12 ? (1.0 / d.z) : (d.z >= 0.0 ? 1e30 : -1e30));
}

bool intersectAabb(Bvh2Node node, vec3 origin, vec3 invDir, float tmin, float tmax, out float outTnear) {
  vec3 t0s = (node.bmin_left.xyz - origin) * invDir;
  vec3 t1s = (node.bmax_count.xyz - origin) * invDir;
  vec3 tSmalls = min(t0s, t1s);
  vec3 tBigs = max(t0s, t1s);
  float t0 = max(tSmalls.x, max(tSmalls.y, tSmalls.z));
  float t1 = min(tBigs.x, min(tBigs.y, tBigs.z));
  outTnear = max(t0, tmin);
  return (t1 >= outTnear) && (t0 <= tmax);
}

bool intersectTriangleMT(vec3 origin, vec3 dir, float tmin, float tmax,
                         vec3 p0, vec3 p1, vec3 p2,
                         out float outT, out float outU, out float outV) {
  vec3 e1 = p1 - p0;
  vec3 e2 = p2 - p0;
  vec3 h = cross(dir, e2);
  float a = dot(e1, h);
  if (abs(a) < 1e-9) return false;
  float f = 1.0 / a;
  vec3 s = origin - p0;
  float u = f * dot(s, h);
  if (u < 0.0 || u > 1.0) return false;
  vec3 q = cross(s, e1);
  float v = f * dot(dir, q);
  if (v < 0.0 || u + v > 1.0) return false;
  float t = f * dot(e2, q);
  if (t < tmin || t >= tmax) return false;
  outT = t;
  outU = u;
  outV = v;
  return true;
}

// Expects `uBvhNodes`, `uBvhTriIndices`, `uTriangles`, `uVertices` to be declared in shader.
BvhHit bvhIntersect(vec3 origin, vec3 dir, float tmin, float tmax, uint nodeCount) {
  BvhHit outHit;
  outHit.t = tmax;
  outHit.u = 0.0;
  outHit.v = 0.0;
  outHit.triIndex = 0u;
  outHit.hit = false;

  if (nodeCount == 0u) return outHit;

  vec3 invDir = safeInvDir(dir);
  float rootT;
  float closestT = tmax;
  if (!intersectAabb(uBvhNodes[0], origin, invDir, tmin, closestT, rootT)) {
    return outHit;
  }

  uint stack[64];
  int sp = 0;
  stack[sp++] = 0u;

  while (sp > 0) {
    uint idx = stack[--sp];
    Bvh2Node node = uBvhNodes[idx];
    uint leftFirst = floatBitsToUint(node.bmin_left.w);
    uint triCount = floatBitsToUint(node.bmax_count.w);

    if (triCount > 0u) {
      for (uint i = 0u; i < triCount; ++i) {
        uint triIdx = uBvhTriIndices[leftFirst + i];
        uvec4 tri = uTriangles[triIdx].data;
        vec3 p0 = uVertices[tri.x].pos_u.xyz;
        vec3 p1 = uVertices[tri.y].pos_u.xyz;
        vec3 p2 = uVertices[tri.z].pos_u.xyz;
        float t, u, v;
        if (intersectTriangleMT(origin, dir, tmin, closestT, p0, p1, p2, t, u, v)) {
          closestT = t;
          outHit.t = t;
          outHit.u = u;
          outHit.v = v;
          outHit.triIndex = triIdx;
          outHit.hit = true;
        }
      }
      continue;
    }

    uint left = leftFirst;
    uint right = left + 1u;
    float tl, tr;
    bool hitL = intersectAabb(uBvhNodes[left], origin, invDir, tmin, closestT, tl);
    bool hitR = intersectAabb(uBvhNodes[right], origin, invDir, tmin, closestT, tr);

    if (hitL && hitR) {
      if (tl < tr) {
        if (sp < 62) {
          stack[sp++] = right;
          stack[sp++] = left;
        }
      } else {
        if (sp < 62) {
          stack[sp++] = left;
          stack[sp++] = right;
        }
      }
    } else if (hitL) {
      if (sp < 63) stack[sp++] = left;
    } else if (hitR) {
      if (sp < 63) stack[sp++] = right;
    }
  }
  return outHit;
}

bool bvhIntersectAny(vec3 origin, vec3 dir, float tmin, float tmax, uint nodeCount) {
  if (nodeCount == 0u) return false;

  vec3 invDir = safeInvDir(dir);
  float rootT;
  if (!intersectAabb(uBvhNodes[0], origin, invDir, tmin, tmax, rootT)) {
    return false;
  }

  uint stack[64];
  int sp = 0;
  stack[sp++] = 0u;

  while (sp > 0) {
    uint idx = stack[--sp];
    Bvh2Node node = uBvhNodes[idx];
    uint leftFirst = floatBitsToUint(node.bmin_left.w);
    uint triCount = floatBitsToUint(node.bmax_count.w);

    if (triCount > 0u) {
      for (uint i = 0u; i < triCount; ++i) {
        uint triIdx = uBvhTriIndices[leftFirst + i];
        uvec4 tri = uTriangles[triIdx].data;
        vec3 p0 = uVertices[tri.x].pos_u.xyz;
        vec3 p1 = uVertices[tri.y].pos_u.xyz;
        vec3 p2 = uVertices[tri.z].pos_u.xyz;
        float t, u, v;
        if (intersectTriangleMT(origin, dir, tmin, tmax, p0, p1, p2, t, u, v)) {
          return true;
        }
      }
      continue;
    }

    uint left = leftFirst;
    uint right = left + 1u;
    float tl, tr;
    if (intersectAabb(uBvhNodes[left], origin, invDir, tmin, tmax, tl)) {
      if (sp < 63) stack[sp++] = left;
    }
    if (intersectAabb(uBvhNodes[right], origin, invDir, tmin, tmax, tr)) {
      if (sp < 63) stack[sp++] = right;
    }
  }
  return false;
}

#endif  // VKPT_BVH2_GLSL
