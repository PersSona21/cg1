#version 450

layout(location = 0) in vec3 v_color;

layout(push_constant) uniform PushConstants {
	mat4 mvp;
	vec4 tint;
} pc;

layout(location = 0) out vec4 out_color;

void main() {
	// цвет вершины умножается на цвет из интерфейса
	out_color = vec4(v_color * pc.tint.rgb, 1.0);
}
