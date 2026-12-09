// C interface to the vendored xatlas (vendor/, upstream f700c77, MIT) for addons/xatlas.rs (lane M4b-B).
#include "vendor/xatlas.h"
#include <cstdlib>
#include <cstring>
#include <cstdint>

extern "C" {

struct HcsXatlasOut {
	uint32_t vertex_count;
	uint32_t index_count;
	uint32_t chart_count;
	uint32_t width;
	uint32_t height;
	uint32_t *xref;
	float *uv;
	int32_t *chart;
	uint32_t *index;
};

struct HcsChartOptions {
	float max_cost;
	uint32_t max_iterations;
	float normal_deviation_weight;
	float roundness_weight;
	float straightness_weight;
	float normal_seam_weight;
};

// Charts with ComputeCharts (the given ChartOptions fields, the others default), then UVs with PackCharts
// (default options). Returns 0, or 100 + AddMeshError, or 1 when the memory allocation fails.
// Each call has its own Atlas, so calls can run at the same time on other threads.
int hcs_xatlas_unwrap(const float *pos, uint32_t vertex_count, const uint32_t *index, uint32_t index_count,
		const HcsChartOptions *opt, HcsXatlasOut *out) {
	std::memset(out, 0, sizeof(*out));
	xatlas::Atlas *atlas = xatlas::Create();
	xatlas::MeshDecl decl;
	decl.vertexPositionData = pos;
	decl.vertexCount = vertex_count;
	decl.vertexPositionStride = sizeof(float) * 3;
	decl.indexData = index;
	decl.indexCount = index_count;
	decl.indexFormat = xatlas::IndexFormat::UInt32;
	xatlas::AddMeshError err = xatlas::AddMesh(atlas, decl, 1);
	if (err != xatlas::AddMeshError::Success) {
		xatlas::Destroy(atlas);
		return 100 + (int)err;
	}
	xatlas::ChartOptions chart_options;
	chart_options.maxCost = opt->max_cost;
	chart_options.maxIterations = opt->max_iterations;
	chart_options.normalDeviationWeight = opt->normal_deviation_weight;
	chart_options.roundnessWeight = opt->roundness_weight;
	chart_options.straightnessWeight = opt->straightness_weight;
	chart_options.normalSeamWeight = opt->normal_seam_weight;
	xatlas::ComputeCharts(atlas, chart_options);
	xatlas::PackOptions pack_options;
	xatlas::PackCharts(atlas, pack_options);
	const xatlas::Mesh &m = atlas->meshes[0];
	out->vertex_count = m.vertexCount;
	out->index_count = m.indexCount;
	out->chart_count = m.chartCount;
	out->width = atlas->width;
	out->height = atlas->height;
	out->xref = (uint32_t *)std::malloc(sizeof(uint32_t) * (m.vertexCount + 1));
	out->uv = (float *)std::malloc(sizeof(float) * 2 * (m.vertexCount + 1));
	out->chart = (int32_t *)std::malloc(sizeof(int32_t) * (m.vertexCount + 1));
	out->index = (uint32_t *)std::malloc(sizeof(uint32_t) * (m.indexCount + 1));
	if (!out->xref || !out->uv || !out->chart || !out->index) {
		xatlas::Destroy(atlas);
		return 1;
	}
	for (uint32_t i = 0; i < m.vertexCount; i++) {
		const xatlas::Vertex &v = m.vertexArray[i];
		out->xref[i] = v.xref;
		out->uv[2 * i] = v.uv[0];
		out->uv[2 * i + 1] = v.uv[1];
		out->chart[i] = v.chartIndex;
	}
	std::memcpy(out->index, m.indexArray, sizeof(uint32_t) * m.indexCount);
	xatlas::Destroy(atlas);
	return 0;
}

void hcs_xatlas_free(HcsXatlasOut *out) {
	std::free(out->xref);
	std::free(out->uv);
	std::free(out->chart);
	std::free(out->index);
	std::memset(out, 0, sizeof(*out));
}
}
