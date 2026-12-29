#version 460
#extension GL_GOOGLE_include_directive : require
#include "common.glsl"
layout(location = 0) out vec2 uv;
layout(location = 1) out flat vec4 col;
layout(location = 2) out flat float rpx;
void main() {
    uint i = RU(G.visible).v[gl_VertexIndex / 6];
    uint k = gl_VertexIndex % 6;
    vec2 cr = vec2((k == 1 || k == 4 || k == 5) ? 1.0 : -1.0, (k == 2 || k == 3 || k == 5) ? 1.0 : -1.0);
    PT p = RPos(G.posA).v[i];
    uint t = p.x & 31u;
    bool food = t >= G.firstE;
    float r = G.psize * (food ? 3.0 : 1.0);
#ifdef D3
    vec4 h = G.vp * vec4(vec3(p) * INV32 * G.L, 1.0);
    rpx = r * G.pxPerUnit / h.w;
#else
    vec4 h = vec4(viewRel(p) * G.scale, 0, 1);
    rpx = r * G.pxPerUnit;
#endif
    if (food) rpx = max(rpx, G.minPx);
    float ext = (rpx + 1.0) / rpx;                         // one pixel of room for antialiasing
    uv = cr * ext;
    h.xy += cr * (rpx + 1.0) * 2.0 / vec2(G.res) * h.w;
    float iso = (G.flags & 8u) != 0u && !food ? float(p.y & 31u) / 31.0 : 1.0;
    col = vec4(RV4(G.colors).v[t].rgb, iso);
    if (food) col.a = 2.0;
#ifdef D3
    if (G.blend == 0u) col.rgb = mix(G.bg.rgb, col.rgb, exp(-max(h.w - G.worldPx.y, 0.0) * G.areaMul));
#endif
    gl_Position = h;
}
