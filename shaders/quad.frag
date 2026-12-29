#version 460
#extension GL_GOOGLE_include_directive : require
#include "common.glsl"
layout(constant_id = 1) const bool DEPTH = false;
layout(location = 0) in vec2 uv;
layout(location = 1) in flat vec4 col;
layout(location = 2) in flat float rpx;
layout(location = 0) out vec4 o;
void main() {
    float aa = 1.0 / rpx, al;
    vec3 c = col.rgb;
    float iso = col.a;
    if (col.a > 1.5) {
        float d = length(uv);
        float core = 1.0 - smoothstep(0.0, 0.3, d);
        al = core + exp(-d * d * 3.0) * 0.6;
        c = mix(c, vec3(1.0, 0.95, 0.7), core * 0.7);
        iso = 1.0;
        if (d > 1.0 + aa) discard;
    } else {
        float d = G.shape == 0u ? length(uv) : G.shape == 2u ? abs(uv.x) + abs(uv.y) : max(abs(uv.x), abs(uv.y));
        float soft = G.shape == 3u ? aa : max(G.soft * (G.shape == 0u ? 0.5 : 0.3), aa);
        al = 1.0 - smoothstep(1.0 - soft, 1.0 + min(aa, soft) * 0.5, d);
    }
    if (DEPTH) {
        if (al < 0.5) discard;
        float sh = col.a > 1.5 ? 1.0 : mix(1.0, 0.45, dot(uv, uv));   // simple sphere shading
        o = vec4(c * sh * mix(0.35, 1.0, iso), 1.0);
        return;
    }
    al = clamp(al, 0.0, 1.0) * G.opacity * iso;
    if (al < 0.004) discard;
    o = vec4(c * al, G.blend == 0u ? al : 0.0);
}
