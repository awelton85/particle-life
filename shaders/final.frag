#version 460
#extension GL_GOOGLE_include_directive : require
#include "common.glsl"
// Background, energy zones, glow and tone mapping.
layout(location = 0) in vec2 uv;
layout(location = 0) out vec4 o;
layout(set = 0, binding = 0) uniform sampler2D hdr;

vec4 zone(vec2 p, vec2 L) {
    if (any(lessThan(p, vec2(0))) || any(greaterThan(p, L))) return vec4(0);
    const vec3 good = vec3(0.15, 0.5, 0.2), bad = vec3(0.5, 0.12, 0.12), food = vec3(0.12, 0.35, 0.5);
    vec4 e = G.env0;
    uint env = uint(G.env1.w);
    if (env == 1u) { float r = mix(e.x, e.y, p.x / L.x) * G.worldPx.y; return r > 0 ? vec4(good, min(r * 0.5, 0.3)) : vec4(bad, min(-r * 0.5, 0.3)); }
    if (env == 2u) return e.y > 0 && p.x >= L.x * (1 - e.y) && p.y > 0.5 * L.y ? vec4(good, 0.2) : vec4(0);
    if (env == 3u) {
        float d = distance(p, 0.5 * L);
        if (d <= e.z) return vec4(0);
        int ring = int((-1.0 + sqrt(1.0 + 8.0 * (d - e.z) / e.w)) * 0.5);
        if (ring >= int(G.env1.x)) return vec4(good, 0.2);
        float s = min(float(ring / 2 + 1) * 0.12, 0.35);
        return (ring & 1) == 0 ? vec4(bad, s) : vec4(good, s);
    }
    if (env == 4u) return p.x >= e.y ? vec4(good, 0.2) : vec4(0);
    if (env == 5u) return distance(p, 0.5 * L) >= e.y ? vec4(good, 0.2) : vec4(0);
    if (env == 6u) return p.x < 0.5 * L.x ? vec4(bad, 0.15) : vec4(food, 0.15);
    if (env == 7u) {
        float nx = abs(p.x / L.x - 0.5);
        bool lowr = nx > 0.02 + 0.48 * pow(0.2, 2.5) ? p.y < (2.0 / 3.0) * L.y * pow((nx - 0.02) / 0.48, 0.25) : p.y < 0.2 * L.y;
        return lowr ? vec4(bad, 0.2) : vec4(0);
    }
    return vec4(0);
}

// Smooth (cubic B-spline) upsampling of one mip level with four bilinear taps.
vec4 bspline(int l) {
    vec2 sz = vec2(textureSize(hdr, l)), p = uv * sz - 0.5, i = floor(p), f = p - i, g = 1.0 - f;
    vec2 w0 = g * g * g / 6.0, w1 = 2.0 / 3.0 - 0.5 * f * f * (2.0 - f), w3 = f * f * f / 6.0, w2 = 1.0 - w0 - w1 - w3;
    vec2 s0 = w0 + w1, s1 = w2 + w3, a = (i - 0.5 + w1 / s0) / sz, b = (i + 1.5 + w3 / s1) / sz;
    return (textureLod(hdr, a, l) * s0.x + textureLod(hdr, vec2(b.x, a.y), l) * s1.x) * s0.y
         + (textureLod(hdr, vec2(a.x, b.y), l) * s0.x + textureLod(hdr, b, l) * s1.x) * s1.y;
}

void main() {
    vec3 bg = G.bg.rgb;
    if ((G.flags & 16u) != 0u) {
        vec4 z = zone(((uv * 2.0 - 1.0) / G.scale + G.cam) / G.U, G.L.xy / G.U);
        bg = mix(bg, z.rgb, z.a);
    }
    vec4 h = textureLod(hdr, uv, 0);
    if (G.bloom > 0.0) {
        vec4 s = vec4(0);
        for (int l = 1; l <= 5; l++) s += bspline(l);
        h += s * (0.2 * G.bloom);
    }
    vec3 c;
    if (G.blend == 0u) {
        c = min(h.rgb, vec3(1)) + bg * (1.0 - min(h.a, 1.0));
    } else {
        // Compress brightness, not each channel, so overlapping particles keep their hue.
        vec3 x = max(mix(vec3(dot(h.rgb, vec3(0.3333))), h.rgb, G.worldPx.x), vec3(0)) * G.exposure;
        float m = max(x.r, max(x.g, x.b)), t = pow(1.0 - exp(-m), 0.7);
        vec3 tm = x / max(m, 1e-6) * t;
        tm = mix(tm, vec3(t), 0.5 * smoothstep(3.0, 40.0, m));
        c = tm + bg * (1.0 - max(tm.r, max(tm.g, tm.b)));
    }
    float n = fract(52.9829189 * fract(dot(gl_FragCoord.xy, vec2(0.06711056, 0.00583715))));
    o = vec4(c + (n - 0.5) / 255.0, 1.0);
}
