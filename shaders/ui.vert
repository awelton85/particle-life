#version 460
#extension GL_EXT_buffer_reference : require
#extension GL_EXT_scalar_block_layout : require
struct V { vec2 p; vec2 uv; uint c; };
layout(buffer_reference, scalar) readonly buffer Vb { V v[]; };
layout(push_constant, scalar) uniform PC { Vb vb; vec2 size; };
layout(location = 0) out vec2 uv;
layout(location = 1) out vec4 col;
void main() {
    V v = vb.v[gl_VertexIndex];
    uv = v.uv; col = unpackUnorm4x8(v.c);
    gl_Position = vec4(v.p / size * 2.0 - 1.0, 0, 1);
}
