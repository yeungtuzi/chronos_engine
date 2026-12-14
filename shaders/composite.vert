#version 460
// composite.vert — 全屏三角形（无顶点缓冲）：gl_VertexIndex 生成 3 个顶点覆盖裁剪空间，
// vUV = pos*0.5+0.5 在可见区域 [0,1]^2 内插值。供 composite.frag 使用。
layout(location = 0) out vec2 vUV;

void main() {
  vec2 pos;
  if (gl_VertexIndex == 0) {
    pos = vec2(-1.0, -1.0);
  } else if (gl_VertexIndex == 1) {
    pos = vec2(3.0, -1.0);
  } else {
    pos = vec2(-1.0, 3.0);
  }
  gl_Position = vec4(pos, 0.0, 1.0);
  vUV = pos * 0.5 + 0.5;
}