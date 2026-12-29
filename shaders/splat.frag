#version 460
#extension GL_GOOGLE_include_directive : require
#include "common.glsl"
// Unpacks the splat buffer into the HDR image (premultiplied RGBA).
layout(constant_id = 1) const bool DEPTH = false;
layout(location = 0) in vec2 uv;
layout(location = 0) out vec4 o;
#ifdef D3
layout(depth_any) out float gl_FragDepth;
#endif
void main() {
    uvec2 q = uvec2(gl_FragCoord.xy);
    uint64_t v = AU64(G.splat).v[q.y * G.res.x + q.x];
#ifdef D3
    gl_FragDepth = 1.0;
    if (DEPTH) {
        if (v == ~0ul) discard;
        o = vec4(unpackUnorm4x8(uint(v)).rgb, 1.0);
        gl_FragDepth = uintBitsToFloat(uint(v >> 32));
        return;
    }
#endif
    if (v == 0ul) discard;
    vec3 s = vec3(uint(v) & 0x1FFFFFu, uint(v >> 21) & 0x1FFFFFu, uint(v >> 42) & 0x1FFFFFu) * (G.areaMul / G.Q);
    float m = max(s.r, max(s.g, s.b));
    if (G.blend == 0u) {
        float al = 1.0 - exp(-m);
        o = vec4(s / max(m, 1e-9) * al, al) * G.opacity;
    } else o = vec4(s * G.opacity, 0.0);
}
