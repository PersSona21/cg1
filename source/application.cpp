#include "application.hpp"

#include <cmath>
#include <cstring>
#include <fstream>
#include <iostream>
#include <vector>

#include <imgui.h>

#include "mat4.hpp"

namespace application {

namespace {

using graphics::internal::context;

struct Vertex {
	float pos[3];
	float color[3];
};

constexpr uint32_t N = 50; // вершин в каждом основании

VkBuffer vertex_buffer = VK_NULL_HANDLE;
VmaAllocation vertex_allocation = nullptr;
VkBuffer index_buffer = VK_NULL_HANDLE;
VmaAllocation index_allocation = nullptr;
uint32_t index_count = 0;

VkPipelineLayout pipeline_layout = VK_NULL_HANDLE;
VkPipeline pipeline = VK_NULL_HANDLE;

// Данные, передаваемые в шейдеры через push constants
struct PushConstants {
	m3d::Mat4 mvp;
	float tint[4];
};

// ---- Состояние, которым управляет интерфейс ----

// Задание 1: тип проекции
int projection_type = 0;     // 0 - перспективная, 1 - ортографическая
float fov_deg = 60.0f;       // угол обзора (перспектива)
float ortho_height = 3.0f;   // половина высоты области видимости (ортографика)
float camera_distance = 6.0f;

// Задание 2: аффинные преобразования фигуры
const float default_position[3] = { 0.0f, 0.0f, 0.0f };
const float default_rotation[3] = { 20.0f, 30.0f, 0.0f };
const float default_scale[3] = { 1.0f, 1.0f, 1.0f };

float position[3] = { 0.0f, 0.0f, 0.0f };
float rotation_deg[3] = { 20.0f, 30.0f, 0.0f };
float scale_xyz[3] = { 1.0f, 1.0f, 1.0f };

// Задание 4: цвет фигуры (умножается на цвет вершин)
float tint[4] = { 0.25f, 0.55f, 0.85f, 1.0f };

// Цилиндр: ось вдоль Y, радиус 1, высота 2.
// Боковая стенка темнее крышек, чтобы форма читалась; итоговый цвет
// получается умножением на tint. Вершины колец дублируются: одни для
// боковой стенки, другие для крышек.
//   [0, N)      верхнее кольцо боковой стенки
//   [N, 2N)     нижнее кольцо боковой стенки
//   [2N, 3N)    верхнее кольцо крышки, 3N - центр верхней крышки
//   [3N+1, 4N+1) нижнее кольцо крышки, 4N+1 - центр нижней крышки
void buildCylinder(std::vector<Vertex>& vertices, std::vector<uint32_t>& indices) {
	const float side[3] = { 0.70f, 0.70f, 0.70f };
	const float cap[3] = { 1.0f, 1.0f, 1.0f };

	auto ring = [&](float y, const float* color) {
		for (uint32_t i = 0; i < N; ++i) {
			const float a = 2.0f * m3d::pi * float(i) / float(N);
			vertices.push_back({ { std::cos(a), y, std::sin(a) },
			                     { color[0], color[1], color[2] } });
		}
	};

	ring(1.0f, side);  // [0, N)
	ring(-1.0f, side); // [N, 2N)

	ring(1.0f, cap); // [2N, 3N)
	vertices.push_back({ { 0.0f, 1.0f, 0.0f }, { cap[0], cap[1], cap[2] } }); // 3N

	ring(-1.0f, cap); // [3N+1, 4N+1)
	vertices.push_back({ { 0.0f, -1.0f, 0.0f }, { cap[0], cap[1], cap[2] } }); // 4N+1

	const uint32_t top_center = 3 * N;
	const uint32_t bottom_center = 4 * N + 1;

	for (uint32_t i = 0; i < N; ++i) {
		const uint32_t j = (i + 1) % N;

		// боковая грань
		indices.insert(indices.end(), { i, j, N + j, i, N + j, N + i });
		// верхняя крышка
		indices.insert(indices.end(), { top_center, 2 * N + j, 2 * N + i });
		// нижняя крышка
		indices.insert(indices.end(), { bottom_center, 3 * N + 1 + i, 3 * N + 1 + j });
	}
}

bool createBuffer(const void* data, VkDeviceSize size, VkBufferUsageFlags usage,
                  VkBuffer& buffer, VmaAllocation& allocation) {
	const VkBufferCreateInfo buffer_info = {
		.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
		.size = size,
		.usage = usage,
		.sharingMode = VK_SHARING_MODE_EXCLUSIVE,
	};

	const VmaAllocationCreateInfo allocation_info = {
		.flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT |
		         VMA_ALLOCATION_CREATE_MAPPED_BIT,
		.usage = VMA_MEMORY_USAGE_AUTO,
	};

	VmaAllocationInfo info{};
	if (vmaCreateBuffer(context.allocator, &buffer_info, &allocation_info,
	                    &buffer, &allocation, &info) != VK_SUCCESS) {
		return false;
	}

	std::memcpy(info.pMappedData, data, size_t(size));
	vmaFlushAllocation(context.allocator, allocation, 0, VK_WHOLE_SIZE);
	return true;
}

VkShaderModule loadShader(const char* path) {
	std::ifstream file(path, std::ios::binary | std::ios::ate);
	if (!file) {
		std::cerr << "Failed to open shader '" << path
		          << "'. Run the app from the project root and compile shaders first\n";
		return VK_NULL_HANDLE;
	}

	const size_t size = size_t(file.tellg());
	std::vector<uint32_t> code(size / sizeof(uint32_t));
	file.seekg(0);
	file.read(reinterpret_cast<char*>(code.data()), std::streamsize(size));

	const VkShaderModuleCreateInfo info = {
		.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
		.codeSize = size,
		.pCode = code.data(),
	};

	VkShaderModule module = VK_NULL_HANDLE;
	if (vkCreateShaderModule(context.device, &info, nullptr, &module) != VK_SUCCESS) {
		std::cerr << "Failed to create shader module for '" << path << "'\n";
		return VK_NULL_HANDLE;
	}
	return module;
}

bool createPipeline() {
	VkShaderModule vert = loadShader("shaders/cylinder.vert.spv");
	VkShaderModule frag = loadShader("shaders/cylinder.frag.spv");
	if (vert == VK_NULL_HANDLE || frag == VK_NULL_HANDLE) {
		if (vert != VK_NULL_HANDLE) vkDestroyShaderModule(context.device, vert, nullptr);
		if (frag != VK_NULL_HANDLE) vkDestroyShaderModule(context.device, frag, nullptr);
		return false;
	}

	const VkPipelineShaderStageCreateInfo stages[] = {
		{
			.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
			.stage = VK_SHADER_STAGE_VERTEX_BIT,
			.module = vert,
			.pName = "main",
		},
		{
			.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
			.stage = VK_SHADER_STAGE_FRAGMENT_BIT,
			.module = frag,
			.pName = "main",
		},
	};

	const VkVertexInputBindingDescription binding = {
		.binding = 0,
		.stride = sizeof(Vertex),
		.inputRate = VK_VERTEX_INPUT_RATE_VERTEX,
	};

	const VkVertexInputAttributeDescription attributes[] = {
		{ .location = 0, .binding = 0, .format = VK_FORMAT_R32G32B32_SFLOAT,
		  .offset = offsetof(Vertex, pos) },
		{ .location = 1, .binding = 0, .format = VK_FORMAT_R32G32B32_SFLOAT,
		  .offset = offsetof(Vertex, color) },
	};

	const VkPipelineVertexInputStateCreateInfo vertex_input = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO,
		.vertexBindingDescriptionCount = 1,
		.pVertexBindingDescriptions = &binding,
		.vertexAttributeDescriptionCount = 2,
		.pVertexAttributeDescriptions = attributes,
	};

	const VkPipelineInputAssemblyStateCreateInfo input_assembly = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO,
		.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST,
	};

	// Viewport и scissor задаются при записи команд, чтобы работал ресайз окна
	const VkPipelineViewportStateCreateInfo viewport_state = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO,
		.viewportCount = 1,
		.scissorCount = 1,
	};

	// Отсечение граней выключено: из-за перевёрнутой оси Y порядок обхода меняется,
	// а скрытые грани всё равно убирает тест глубины.
	const VkPipelineRasterizationStateCreateInfo rasterization = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO,
		.polygonMode = VK_POLYGON_MODE_FILL,
		.cullMode = VK_CULL_MODE_NONE,
		.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE,
		.lineWidth = 1.0f,
	};

	const VkPipelineMultisampleStateCreateInfo multisample = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO,
		.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT,
	};

	const VkPipelineDepthStencilStateCreateInfo depth_stencil = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO,
		.depthTestEnable = VK_TRUE,
		.depthWriteEnable = VK_TRUE,
		.depthCompareOp = VK_COMPARE_OP_LESS,
	};

	const VkPipelineColorBlendAttachmentState blend_attachment = {
		.blendEnable = VK_FALSE,
		.colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT |
		                  VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT,
	};

	const VkPipelineColorBlendStateCreateInfo color_blend = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO,
		.attachmentCount = 1,
		.pAttachments = &blend_attachment,
	};

	const VkDynamicState dynamic_states[] = {
		VK_DYNAMIC_STATE_VIEWPORT,
		VK_DYNAMIC_STATE_SCISSOR,
	};

	const VkPipelineDynamicStateCreateInfo dynamic = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO,
		.dynamicStateCount = 2,
		.pDynamicStates = dynamic_states,
	};

	// Матрица MVP и цвет (80 байт) передаются через push constants
	const VkPushConstantRange push_range = {
		.stageFlags = VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT,
		.offset = 0,
		.size = sizeof(PushConstants),
	};

	const VkPipelineLayoutCreateInfo layout_info = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
		.pushConstantRangeCount = 1,
		.pPushConstantRanges = &push_range,
	};

	bool ok = vkCreatePipelineLayout(context.device, &layout_info, nullptr,
	                                 &pipeline_layout) == VK_SUCCESS;

	if (ok) {
		const VkGraphicsPipelineCreateInfo pipeline_info = {
			.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
			.stageCount = 2,
			.pStages = stages,
			.pVertexInputState = &vertex_input,
			.pInputAssemblyState = &input_assembly,
			.pViewportState = &viewport_state,
			.pRasterizationState = &rasterization,
			.pMultisampleState = &multisample,
			.pDepthStencilState = &depth_stencil,
			.pColorBlendState = &color_blend,
			.pDynamicState = &dynamic,
			.layout = pipeline_layout,
			.renderPass = context.render_pass,
			.subpass = 0,
		};

		ok = vkCreateGraphicsPipelines(context.device, VK_NULL_HANDLE, 1, &pipeline_info,
		                               nullptr, &pipeline) == VK_SUCCESS;
	}

	vkDestroyShaderModule(context.device, vert, nullptr);
	vkDestroyShaderModule(context.device, frag, nullptr);

	if (!ok) {
		std::cerr << "Failed to create Vulkan graphics pipeline\n";
	}
	return ok;
}

// MVP = Projection * View * Model
//   Model: M = T * Rz * Ry * Rx * S (сначала масштаб, затем повороты, затем перенос)
//   View:  камера отодвинута назад на camera_distance
//   Projection: перспективная или ортографическая (выбирается в интерфейсе)
m3d::Mat4 computeMvp() {
	using namespace m3d;

	const float aspect = float(context.swapchain_extent.width) /
	                     float(context.swapchain_extent.height);

	Mat4 model = scale(scale_xyz[0], scale_xyz[1], scale_xyz[2]);
	model = mul(rotateX(radians(rotation_deg[0])), model);
	model = mul(rotateY(radians(rotation_deg[1])), model);
	model = mul(rotateZ(radians(rotation_deg[2])), model);
	model = mul(translate(position[0], position[1], position[2]), model);

	const Mat4 view = translate(0.0f, 0.0f, -camera_distance);

	const Mat4 proj = (projection_type == 0)
		? perspective(radians(fov_deg), aspect, 0.1f, 100.0f)
		: ortho(ortho_height, aspect, 0.1f, 100.0f);

	return mul(proj, mul(view, model));
}

} // namespace

bool initialize() {
	std::vector<Vertex> vertices;
	std::vector<uint32_t> indices;
	buildCylinder(vertices, indices);
	index_count = uint32_t(indices.size());

	if (!createBuffer(vertices.data(), vertices.size() * sizeof(Vertex),
	                  VK_BUFFER_USAGE_VERTEX_BUFFER_BIT, vertex_buffer, vertex_allocation)) {
		std::cerr << "Failed to create vertex buffer\n";
		return false;
	}

	if (!createBuffer(indices.data(), indices.size() * sizeof(uint32_t),
	                  VK_BUFFER_USAGE_INDEX_BUFFER_BIT, index_buffer, index_allocation)) {
		std::cerr << "Failed to create index buffer\n";
		return false;
	}

	return createPipeline();
}

void shutdown() {
	vkQueueWaitIdle(context.graphics_queue);

	if (pipeline != VK_NULL_HANDLE) vkDestroyPipeline(context.device, pipeline, nullptr);
	if (pipeline_layout != VK_NULL_HANDLE)
		vkDestroyPipelineLayout(context.device, pipeline_layout, nullptr);
	if (index_buffer != VK_NULL_HANDLE)
		vmaDestroyBuffer(context.allocator, index_buffer, index_allocation);
	if (vertex_buffer != VK_NULL_HANDLE)
		vmaDestroyBuffer(context.allocator, vertex_buffer, vertex_allocation);
}

void update([[maybe_unused]] double time) {
	ImGui::Begin("Cylinder");

	// Задание 1: переключение проекции
	ImGui::SeparatorText("Projection");
	ImGui::RadioButton("Perspective", &projection_type, 0);
	ImGui::SameLine();
	ImGui::RadioButton("Orthographic", &projection_type, 1);
	if (projection_type == 0) {
		ImGui::SliderFloat("FOV", &fov_deg, 20.0f, 120.0f, "%.0f deg");
	} else {
		ImGui::SliderFloat("Ortho height", &ortho_height, 1.0f, 10.0f);
	}
	ImGui::SliderFloat("Camera distance", &camera_distance, 2.0f, 20.0f);

	// Задание 2: позиция, поворот, растяжение
	ImGui::SeparatorText("Transform");
	ImGui::SliderFloat3("Position", position, -3.0f, 3.0f);
	ImGui::SliderFloat3("Rotation", rotation_deg, -180.0f, 180.0f, "%.0f deg");
	ImGui::SliderFloat3("Scale", scale_xyz, 0.1f, 3.0f);
	if (ImGui::Button("Reset transform")) {
		for (int i = 0; i < 3; ++i) {
			position[i] = default_position[i];
			rotation_deg[i] = default_rotation[i];
			scale_xyz[i] = default_scale[i];
		}
	}

	// Задание 4: цвет фигуры
	ImGui::SeparatorText("Color");
	ImGui::ColorEdit3("Color", tint);

	ImGui::End();
}

void render(const graphics::internal::FrameData& fd) {
	VkCommandBuffer cb = fd.command_buffer;
	if (cb == VK_NULL_HANDLE) {
		return;
	}

	vkResetCommandBuffer(cb, 0);

	const VkCommandBufferBeginInfo begin = {
		.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
		.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
	};
	vkBeginCommandBuffer(cb, &begin);

	// Render pass имеет два вложения: цвет (0) и глубина (1), оба очищаются
	VkClearValue clear_values[2]{};
	clear_values[0].color = { { 0.08f, 0.08f, 0.10f, 1.0f } };
	clear_values[1].depthStencil = { 1.0f, 0 };

	const VkRenderPassBeginInfo render_pass_begin = {
		.sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO,
		.renderPass = context.render_pass,
		.framebuffer = fd.framebuffer,
		.renderArea = { .extent = context.swapchain_extent },
		.clearValueCount = 2,
		.pClearValues = clear_values,
	};
	vkCmdBeginRenderPass(cb, &render_pass_begin, VK_SUBPASS_CONTENTS_INLINE);

	vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline);

	const VkViewport viewport = {
		.x = 0.0f,
		.y = 0.0f,
		.width = float(context.swapchain_extent.width),
		.height = float(context.swapchain_extent.height),
		.minDepth = 0.0f,
		.maxDepth = 1.0f,
	};
	vkCmdSetViewport(cb, 0, 1, &viewport);

	const VkRect2D scissor = { .offset = { 0, 0 }, .extent = context.swapchain_extent };
	vkCmdSetScissor(cb, 0, 1, &scissor);

	const VkDeviceSize offset = 0;
	vkCmdBindVertexBuffers(cb, 0, 1, &vertex_buffer, &offset);
	vkCmdBindIndexBuffer(cb, index_buffer, 0, VK_INDEX_TYPE_UINT32);

	PushConstants pc{};
	pc.mvp = computeMvp();
	std::memcpy(pc.tint, tint, sizeof(pc.tint));
	vkCmdPushConstants(cb, pipeline_layout,
	                   VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT,
	                   0, sizeof(pc), &pc);

	vkCmdDrawIndexed(cb, index_count, 1, 0, 0, 0);

	vkCmdEndRenderPass(cb);
	vkEndCommandBuffer(cb);
}

} // namespace application