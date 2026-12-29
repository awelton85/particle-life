#version 460
#extension GL_GOOGLE_include_directive : require
#include "common.glsl"
// c=0: walls as thick quads (2D). c=1: world outline as lines. c=2: energy transfer lines.
layout(location = 0) out vec4 col;
vec4 proj(vec3 w) {
#ifdef D3
    return G.vp * vec4(w, 1);
#else
    return vec4((w.xy - G.cam) * G.scale, 0, 1);
#endif
}
void main() {
    if (c == 1u) {
        uint e = gl_VertexIndex / 2, s = gl_VertexIndex % 2, ax = e / 4;
        vec3 k; k[ax] = float(s); k[(ax + 1) % 3] = float(e & 1u); k[(ax + 2) % 3] = float((e >> 1) & 1u);
        col = vec4(0.45, 0.45, 0.55, 0.35);
#ifndef D3
        if ((G.flags & 32u) != 0u) k += vec3(G.cam / G.L.xy - 0.5, 0);
#endif
        gl_Position = proj(k * G.L);
        return;
    }
    if (c == 2u) {
        vec4 t = RV4(G.transfers).v[gl_VertexIndex / 2];
        col = vec4(1.0, 0.85, 0.4, (gl_VertexIndex % 2 == 0 ? 0.5 : 0.04) * clamp((sqrt(G.eTr2) * G.pxPerUnit - 15.0) / 90.0, 0.0, 1.0));
#ifndef D3
        if ((G.flags & 32u) != 0u) { vec2 q = t.zw - G.cam; q -= G.L.xy * round(q / G.L.xy); t += (q + G.cam - t.zw).xyxy; }
#endif
        gl_Position = proj(vec3(gl_VertexIndex % 2 == 0 ? t.xy : t.zw, 0));
        return;
    }
    vec4 w0 = RV4(G.walls).v[gl_InstanceIndex * 2], w1 = RV4(G.walls).v[gl_InstanceIndex * 2 + 1];
    uint k = gl_VertexIndex % 6, seg = gl_VertexIndex / 6;
    vec2 s, e;
    if (w1.w < 0.5) {
        s = w0.xy; e = w0.zw;
        if (seg > 0) { gl_Position = vec4(0, 0, 0, 1); col = vec4(0); return; }
    } else {
        float a0 = mix(w1.x, w1.y, float(seg) / 16.0), a1 = mix(w1.x, w1.y, float(seg + 1) / 16.0);
        s = w0.xy + w0.z * vec2(cos(a0), sin(a0)); e = w0.xy + w0.z * vec2(cos(a1), sin(a1));
    }
    s *= G.U; e *= G.U;
    vec2 dir = e - s; float len = length(dir);
    float th = max(G.wallTol * 0.5, 0.75 / G.pxPerUnit);
    vec2 nn = len > 1e-10 ? vec2(-dir.y, dir.x) / len * th : vec2(0);
    vec2 p = (k == 0 || k == 1 || k == 3) ? s : e;
    p += (k == 0 || k == 2 || k == 5) ? nn : -nn;
    col = vec4(0.55, 0.55, 0.62, 0.85);
    gl_Position = proj(vec3(p, 0));
}
