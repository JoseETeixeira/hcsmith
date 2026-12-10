// hcsmith-manifold: a small C interface to the Manifold library v3.5.2 (the version that Blender 5.2
// links). Only the calls of Blender's mesh_boolean_manifold.cc: Manifold(MeshGL), Status, BatchBoolean,
// TrimByPlane, GetMeshGL. Each call catches C++ exceptions and returns a null pointer instead.
#include <cstdint>
#include <cstring>
#include <vector>

#include "manifold/manifold.h"

using manifold::Manifold;
using manifold::MeshGL;

extern "C" {

// Blender get_manifold: numProp 3, positions, triVerts, faceID, one run with runOriginalID = mesh_index.
Manifold *hm_manifold_new(const float *pos, size_t nvert, const uint32_t *tri, size_t ntri,
                          const uint32_t *face_id, uint32_t mesh_index) {
  try {
    MeshGL m;
    m.numProp = 3;
    m.vertProperties.assign(pos, pos + 3 * nvert);
    m.triVerts.assign(tri, tri + 3 * ntri);
    m.faceID.assign(face_id, face_id + ntri);
    m.runIndex = {0, uint32_t(3 * ntri)};
    m.runOriginalID = {mesh_index};
    return new Manifold(m);
  } catch (...) {
    return nullptr;
  }
}

void hm_manifold_free(Manifold *m) { delete m; }

int hm_manifold_status(const Manifold *m) {
  try {
    return int(m->Status());
  } catch (...) {
    return -1;
  }
}

// op: 0 Add (union), 1 Subtract (difference), 2 Intersect (manifold::OpType order).
Manifold *hm_batch_boolean(Manifold *const *ms, size_t n, int op) {
  try {
    std::vector<Manifold> v;
    v.reserve(n);
    for (size_t i = 0; i < n; i++) v.push_back(*ms[i]);
    return new Manifold(Manifold::BatchBoolean(v, manifold::OpType(op)));
  } catch (...) {
    return nullptr;
  }
}

Manifold *hm_trim_by_plane(const Manifold *m, double nx, double ny, double nz, double offset) {
  try {
    return new Manifold(m->TrimByPlane(manifold::vec3(nx, ny, nz), offset));
  } catch (...) {
    return nullptr;
  }
}

MeshGL *hm_get_meshgl(const Manifold *m) {
  try {
    return new MeshGL(m->GetMeshGL());
  } catch (...) {
    return nullptr;
  }
}

void hm_meshgl_free(MeshGL *g) { delete g; }

// Sizes: [numProp, vertProperties, triVerts, faceID, runIndex, runOriginalID, mergeFromVert].
void hm_meshgl_sizes(const MeshGL *g, size_t *out7) {
  out7[0] = g->numProp;
  out7[1] = g->vertProperties.size();
  out7[2] = g->triVerts.size();
  out7[3] = g->faceID.size();
  out7[4] = g->runIndex.size();
  out7[5] = g->runOriginalID.size();
  out7[6] = g->mergeFromVert.size();
}

void hm_meshgl_copy(const MeshGL *g, float *vert, uint32_t *tri, uint32_t *face_id, uint32_t *run_index,
                    uint32_t *run_original_id) {
  if (!g->vertProperties.empty()) std::memcpy(vert, g->vertProperties.data(), g->vertProperties.size() * 4);
  if (!g->triVerts.empty()) std::memcpy(tri, g->triVerts.data(), g->triVerts.size() * 4);
  if (!g->faceID.empty()) std::memcpy(face_id, g->faceID.data(), g->faceID.size() * 4);
  if (!g->runIndex.empty()) std::memcpy(run_index, g->runIndex.data(), g->runIndex.size() * 4);
  if (!g->runOriginalID.empty())
    std::memcpy(run_original_id, g->runOriginalID.data(), g->runOriginalID.size() * 4);
}

}  // extern "C"
