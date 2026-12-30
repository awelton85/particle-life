#extension GL_EXT_buffer_reference : require
#extension GL_EXT_scalar_block_layout : require
#extension GL_EXT_shader_explicit_arithmetic_types_int64 : require
#extension GL_EXT_control_flow_attributes : require

// ---- Dimension-specific types. Positions are 32-bit fixed point fractions of the
// world, so wrap-around is free integer overflow and precision is uniform.
//   x[4:0] = particle type (31 = dead)      y[4:0] = quantised neighbour count
#ifdef D3
#define PT uvec3
#define VT vec3
#define IT ivec3
#else
#define PT uvec2
#define VT vec2
#define IT ivec2
#endif
#define DEAD 31u
const float INV32 = 1.0 / 4294967296.0;

layout(buffer_reference, scalar) readonly restrict buffer RPos { PT v[]; };
layout(buffer_reference, scalar) writeonly restrict buffer WPos { PT v[]; };
layout(buffer_reference, scalar) readonly restrict buffer RVel { VT v[]; };
layout(buffer_reference, scalar) writeonly restrict buffer WVel { VT v[]; };
layout(buffer_reference, scalar) readonly restrict buffer RF { float v[]; };
layout(buffer_reference, scalar) writeonly restrict buffer WF { float v[]; };
layout(buffer_reference, scalar) readonly restrict buffer RU { uint v[]; };
layout(buffer_reference, scalar) buffer AU { uint v[]; };
layout(buffer_reference, scalar) buffer AU64 { uint64_t v[]; };
layout(buffer_reference, scalar) readonly restrict buffer RV4 { vec4 v[]; };
layout(buffer_reference, scalar) writeonly restrict buffer WV4 { vec4 v[]; };

struct Grid { uint w, h, d, m; };

layout(buffer_reference, scalar) readonly restrict buffer Globals {
    uint64_t posA, posB, velA, velB, enA, enB;
    uint64_t counts, offsets, scan, matrix, colors, state;
    uint64_t work, visible, walls, wallOff, wallIdx, splat;
    uint64_t initData, drawArgs, transfers, _p0;
    Grid cur, nxt;
    vec3 L; float U;             // world size of the state being read
    float rmax, beta, dt, fscale;
    vec3 grav; float fric;
    vec2 mouse; vec2 mouseV;
    float mouseF, mouseR, noise, isoInv;
    uint n, seed, ntypes, firstE;
    uint killMod, killPhase, killCount, bucket;
    float eRate, eThr, eInit, eTr;
    float eTr2, wallTol, eFrac, wallReach;
    uint wallG, wallCount, initMode, initK;
    vec4 env0, env1;
    vec4 init0;
    // rendering
    mat4 vp;
    vec2 cam; vec2 scale;        // 2D: clip = (p - cam) * scale
    vec3 eye; float psize;
    uvec2 res; float pxPerUnit; float soft;
    float opacity, exposure, Q, bloom;
    uint shape, blend, background, flags;
    vec4 bg;
    vec2 worldPx; float areaMul; float minPx;
} ;

layout(push_constant, scalar) uniform PC {
    Globals G;
    uint64_t p0, p1, p2;
    uint a, b, c, d;
};

uint mulhi(uint x, uint y) { uint hi, lo; umulExtended(x, y, hi, lo); return hi; }

uint cellOf(PT p, Grid g) {
#ifdef D3
    return (mulhi(p.z, g.d) * g.h + mulhi(p.y, g.h)) * g.w + mulhi(p.x, g.w);
#else
    return mulhi(p.y, g.h) * g.w + mulhi(p.x, g.w);
#endif
}

uint pcg(uint v) {
    uint s = v * 747796405u + 2891336453u;
    uint w = ((s >> ((s >> 28u) + 4u)) ^ s) * 277803737u;
    return (w >> 22u) ^ w;
}
#ifndef D3
// Offset from the camera. In an open wrapping world the view is centred on the camera, so panning never meets an edge.
vec2 viewRel(uvec2 p) {
    if ((G.flags & 32u) != 0u) return vec2(ivec2(p - uvec2(min(fract(G.cam / G.L.xy), vec2(0.99999994)) * 4294967296.0))) * INV32 * G.L.xy;
    return vec2(p) * INV32 * G.L.xy - G.cam;
}
#endif
uint rngState;
float rnd() { rngState = pcg(rngState); return float(rngState >> 8) * (1.0 / 16777216.0); }
vec2 gauss2() {
    float r = sqrt(-2.0 * log(max(rnd(), 1e-9)));
    float t = 6.28318530718 * rnd();
    return vec2(r * cos(t), r * sin(t));
}
