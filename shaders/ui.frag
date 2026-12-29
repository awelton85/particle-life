#version 460
layout(location = 0) in vec2 uv;
layout(location = 1) in vec4 col;
layout(location = 0) out vec4 o;
layout(set = 0, binding = 0) uniform sampler2D t;
void main() { o = col * texture(t, uv); }
