/**
 * @file surface_scene.cu
 * @brief Host implementation of SurfaceSceneHost (OBJ parser + binned-SAH BVH
 *        + GPU upload). Compiled in the viewer / offline_viewer targets.
 */

#include "surface/surface_scene.h"
#include "surface/surface_bvh.cuh"

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <sstream>

#define SURF_CHECK_CUDA(call) do {                                              \
    cudaError_t e = (call);                                                     \
    if (e != cudaSuccess) {                                                     \
        std::cerr << "[surface] CUDA error at " << __FILE__ << ":" << __LINE__  \
                  << " : " << cudaGetErrorString(e) << std::endl;               \
        return false;                                                           \
    }                                                                           \
} while (0)

// ─────────────────────────────────────────────────────────────────────────────
//                            OBJ parser (positions + faces)
// ─────────────────────────────────────────────────────────────────────────────
namespace {

struct Vec3 {
    float x, y, z;
};

// Parse a face vertex token of the form  "v"  or  "v/vt"  or  "v//vn"  or
// "v/vt/vn".  Only the position index (the leading number) is consumed; vt/vn
// are intentionally ignored — we recompute face normals.
int parseFaceVertex(const std::string& tok, int num_pos) {
    int idx = 0;
    size_t i = 0;
    int sign = 1;
    if (i < tok.size() && tok[i] == '-') { sign = -1; ++i; }
    while (i < tok.size() && tok[i] >= '0' && tok[i] <= '9') {
        idx = idx * 10 + (tok[i] - '0');
        ++i;
    }
    idx *= sign;
    // OBJ is 1-based; negative indices count from the end.
    if (idx < 0) idx = num_pos + idx + 1;
    return idx - 1;   // → 0-based
}

bool loadObjFile(const std::string& path,
                 std::vector<Vec3>& positions,
                 std::vector<int>&  face_idx)
{
    std::ifstream f(path);
    if (!f) {
        std::cerr << "[surface] Cannot open OBJ: " << path << std::endl;
        return false;
    }
    std::string line;
    while (std::getline(f, line)) {
        if (line.empty()) continue;
        std::istringstream iss(line);
        std::string tag;
        iss >> tag;
        if (tag == "v") {
            Vec3 p;
            iss >> p.x >> p.y >> p.z;
            positions.push_back(p);
        } else if (tag == "f") {
            std::vector<std::string> verts;
            std::string t;
            while (iss >> t) verts.push_back(t);
            if (verts.size() < 3) continue;
            // Fan triangulation for polygons with > 3 vertices.
            int i0 = parseFaceVertex(verts[0], (int)positions.size());
            for (size_t k = 1; k + 1 < verts.size(); ++k) {
                int i1 = parseFaceVertex(verts[k],     (int)positions.size());
                int i2 = parseFaceVertex(verts[k + 1], (int)positions.size());
                face_idx.push_back(i0);
                face_idx.push_back(i1);
                face_idx.push_back(i2);
            }
        }
        // v/vt/vn/comments/groups/usemtl/etc. silently ignored.
    }
    return true;
}

inline float3 sub_f3(const Vec3& a, const Vec3& b) {
    return make_float3(a.x - b.x, a.y - b.y, a.z - b.z);
}
inline float3 cross_f3(float3 a, float3 b) {
    return make_float3(a.y * b.z - a.z * b.y,
                       a.z * b.x - a.x * b.z,
                       a.x * b.y - a.y * b.x);
}
inline float dot_f3(float3 a, float3 b) { return a.x*b.x + a.y*b.y + a.z*b.z; }
inline float3 norm_f3(float3 a) {
    float n = sqrtf(dot_f3(a, a));
    if (n < 1e-30f) return make_float3(0, 0, 1);
    return make_float3(a.x / n, a.y / n, a.z / n);
}
inline float3 tri_centroid(const Vec3& a, const Vec3& b, const Vec3& c) {
    return make_float3((a.x + b.x + c.x) / 3.0f,
                       (a.y + b.y + c.y) / 3.0f,
                       (a.z + b.z + c.z) / 3.0f);
}

void tri_aabb(const Vec3& a, const Vec3& b, const Vec3& c, float3& mn, float3& mx) {
    mn.x = std::fminf(std::fminf(a.x, b.x), c.x);
    mn.y = std::fminf(std::fminf(a.y, b.y), c.y);
    mn.z = std::fminf(std::fminf(a.z, b.z), c.z);
    mx.x = std::fmaxf(std::fmaxf(a.x, b.x), c.x);
    mx.y = std::fmaxf(std::fmaxf(a.y, b.y), c.y);
    mx.z = std::fmaxf(std::fmaxf(a.z, b.z), c.z);
}

inline float box_surface_area(float3 mn, float3 mx) {
    float3 d = make_float3(mx.x - mn.x, mx.y - mn.y, mx.z - mn.z);
    if (d.x < 0 || d.y < 0 || d.z < 0) return 0.0f;
    return 2.0f * (d.x * d.y + d.y * d.z + d.z * d.x);
}

} // namespace (anonymous)


// ─────────────────────────────────────────────────────────────────────────────
//                          SurfaceSceneHost implementation
// ─────────────────────────────────────────────────────────────────────────────

SurfaceSceneHost::SurfaceSceneHost() = default;

SurfaceSceneHost::~SurfaceSceneHost() { cleanup(); }

void SurfaceSceneHost::setDiffuseColor(float r, float g, float b) {
    diffuse_r_ = r; diffuse_g_ = g; diffuse_b_ = b;
}

size_t SurfaceSceneHost::numTris() const {
    return host_tris_.size();
}

size_t SurfaceSceneHost::numNodes() const {
    return host_nodes_.size();
}

bool SurfaceSceneHost::loadFromObj(const std::string& path) {
    std::vector<Vec3> positions;
    std::vector<int>  face_idx;
    if (!loadObjFile(path, positions, face_idx)) return false;

    size_t num_tris = face_idx.size() / 3;
    if (num_tris == 0) {
        std::cerr << "[surface] OBJ contained no triangles: " << path << std::endl;
        return false;
    }

    host_tris_.clear();
    host_tris_.reserve(num_tris);
    for (size_t i = 0; i < num_tris; ++i) {
        int i0 = face_idx[i * 3 + 0];
        int i1 = face_idx[i * 3 + 1];
        int i2 = face_idx[i * 3 + 2];
        if (i0 < 0 || i1 < 0 || i2 < 0 ||
            i0 >= (int)positions.size() ||
            i1 >= (int)positions.size() ||
            i2 >= (int)positions.size()) {
            std::cerr << "[surface] WARNING: triangle " << i
                      << " has out-of-range vertex index; skipping." << std::endl;
            continue;
        }
        const Vec3& v0 = positions[i0];
        const Vec3& v1 = positions[i1];
        const Vec3& v2 = positions[i2];

        surface::SurfaceTri t;
        t.v0 = make_float3(v0.x, v0.y, v0.z);
        t.v1 = make_float3(v1.x, v1.y, v1.z);
        t.v2 = make_float3(v2.x, v2.y, v2.z);
        // Face normal (CCW); ray traversal flips it against the incoming ray
        // direction so winding doesn't matter for shading.
        float3 e1 = sub_f3(v1, v0);
        float3 e2 = sub_f3(v2, v0);
        t.n = norm_f3(cross_f3(e1, e2));
        host_tris_.push_back(t);
    }

    std::cout << "[surface] loaded OBJ '" << path << "' : "
              << host_tris_.size() << " tris, " << positions.size() << " verts"
              << std::endl;

    buildBVH();
    return true;
}

// ─────────────────────────────────────────────────────────────────────────────
//                                    BVH
// ─────────────────────────────────────────────────────────────────────────────
//
// Simple binned-SAH BVH.  16 bins along the longest axis of the centroid box,
// at most ~64 prims per leaf, depth cap 48.  Sufficient for static surface
// meshes of the size users typically drop into a volume renderer.  Built
// in-place: a sibling reorder array is materialised at the end so triangles
// referenced by a leaf are contiguous in d_tris.
// ─────────────────────────────────────────────────────────────────────────────

namespace {
constexpr int   BVH_MAX_LEAF = 8;
constexpr int   BVH_NUM_BINS = 16;
constexpr int   BVH_MAX_DEPTH = 48;

struct BinInfo {
    int count = 0;
    float3 mn = make_float3(FLT_MAX, FLT_MAX, FLT_MAX);
    float3 mx = make_float3(-FLT_MAX, -FLT_MAX, -FLT_MAX);
};

inline void expand(float3& mn, float3& mx, float3 p) {
    mn.x = std::fminf(mn.x, p.x); mn.y = std::fminf(mn.y, p.y); mn.z = std::fminf(mn.z, p.z);
    mx.x = std::fmaxf(mx.x, p.x); mx.y = std::fmaxf(mx.y, p.y); mx.z = std::fmaxf(mx.z, p.z);
}
inline void expand_box(float3& mn, float3& mx, float3 amn, float3 amx) {
    mn.x = std::fminf(mn.x, amn.x); mn.y = std::fminf(mn.y, amn.y); mn.z = std::fminf(mn.z, amn.z);
    mx.x = std::fmaxf(mx.x, amx.x); mx.y = std::fmaxf(mx.y, amx.y); mx.z = std::fmaxf(mx.z, amx.z);
}
} // anonymous

void SurfaceSceneHost::buildBVH() {
    host_nodes_.clear();
    if (host_tris_.empty()) return;

    // Precompute per-tri AABB + centroid.
    int N = (int)host_tris_.size();
    std::vector<float3> tri_min(N), tri_max(N), tri_cent(N);
    for (int i = 0; i < N; ++i) {
        const auto& t = host_tris_[i];
        float3 mn = make_float3(
            std::fminf(std::fminf(t.v0.x, t.v1.x), t.v2.x),
            std::fminf(std::fminf(t.v0.y, t.v1.y), t.v2.y),
            std::fminf(std::fminf(t.v0.z, t.v1.z), t.v2.z));
        float3 mx = make_float3(
            std::fmaxf(std::fmaxf(t.v0.x, t.v1.x), t.v2.x),
            std::fmaxf(std::fmaxf(t.v0.y, t.v1.y), t.v2.y),
            std::fmaxf(std::fmaxf(t.v0.z, t.v1.z), t.v2.z));
        tri_min[i] = mn;
        tri_max[i] = mx;
        tri_cent[i] = make_float3((mn.x + mx.x) * 0.5f,
                                  (mn.y + mx.y) * 0.5f,
                                  (mn.z + mx.z) * 0.5f);
    }

    std::vector<int> indices(N);
    for (int i = 0; i < N; ++i) indices[i] = i;

    // Reserve a generous node pool (≤ 2N for a binary BVH).
    host_nodes_.reserve((size_t)N * 2u);
    host_nodes_.resize(1);   // root at index 0

    // Tri reorder buffer: leaf triangles are placed contiguously here.
    std::vector<int> reorder;
    reorder.reserve(N);

    struct Task { int begin, end, node_idx, depth; };
    std::vector<Task> stack;
    stack.push_back({0, N, 0, 0});

    while (!stack.empty()) {
        Task t = stack.back(); stack.pop_back();
        int b = t.begin, e = t.end;
        int count = e - b;

        // Node bounds.
        float3 nmn = make_float3(FLT_MAX, FLT_MAX, FLT_MAX);
        float3 nmx = make_float3(-FLT_MAX, -FLT_MAX, -FLT_MAX);
        float3 cmn = nmn;
        float3 cmx = nmx;
        for (int i = b; i < e; ++i) {
            int ti = indices[i];
            expand_box(nmn, nmx, tri_min[ti], tri_max[ti]);
            expand(cmn, cmx, tri_cent[ti]);
        }

        // Leaf decision.
        if (count <= BVH_MAX_LEAF || t.depth >= BVH_MAX_DEPTH) {
            surface::SurfaceBVHNode& n = host_nodes_[t.node_idx];
            n.bmin = nmn;
            n.bmax = nmx;
            n.left = -1;
            n.first_tri = (int)reorder.size();
            n.tri_count = count;
            n._pad = 0;
            for (int i = b; i < e; ++i) reorder.push_back(indices[i]);
            continue;
        }

        // Choose split axis = longest centroid extent.
        float3 cext = make_float3(cmx.x - cmn.x, cmx.y - cmn.y, cmx.z - cmn.z);
        int axis = 0;
        if (cext.y > cext.x && cext.y >= cext.z) axis = 1;
        else if (cext.z > cext.x && cext.z > cext.y) axis = 2;

        float axis_lo = (axis == 0 ? cmn.x : axis == 1 ? cmn.y : cmn.z);
        float axis_hi = (axis == 0 ? cmx.x : axis == 1 ? cmx.y : cmx.z);
        if (axis_hi - axis_lo < 1e-20f) {
            // Degenerate — fall back to leaf.
            surface::SurfaceBVHNode& n = host_nodes_[t.node_idx];
            n.bmin = nmn;
            n.bmax = nmx;
            n.left = -1;
            n.first_tri = (int)reorder.size();
            n.tri_count = count;
            n._pad = 0;
            for (int i = b; i < e; ++i) reorder.push_back(indices[i]);
            continue;
        }

        // Bin triangles by centroid along axis.
        BinInfo bins[BVH_NUM_BINS];
        float inv_extent = (float)BVH_NUM_BINS / (axis_hi - axis_lo);
        for (int i = b; i < e; ++i) {
            int ti = indices[i];
            float c = (axis == 0 ? tri_cent[ti].x : axis == 1 ? tri_cent[ti].y : tri_cent[ti].z);
            int bidx = (int)((c - axis_lo) * inv_extent);
            if (bidx < 0) bidx = 0;
            if (bidx >= BVH_NUM_BINS) bidx = BVH_NUM_BINS - 1;
            bins[bidx].count++;
            expand_box(bins[bidx].mn, bins[bidx].mx, tri_min[ti], tri_max[ti]);
        }

        // SAH sweep over the bin boundaries.
        float total_sa = box_surface_area(nmn, nmx);
        float best_cost = FLT_MAX;
        int   best_bin  = -1;

        BinInfo left_acc, right_acc;
        int    left_counts [BVH_NUM_BINS - 1];
        int    right_counts[BVH_NUM_BINS - 1];
        float  left_areas  [BVH_NUM_BINS - 1];
        float  right_areas [BVH_NUM_BINS - 1];

        {
            BinInfo acc;
            for (int i = 0; i < BVH_NUM_BINS - 1; ++i) {
                acc.count += bins[i].count;
                expand_box(acc.mn, acc.mx, bins[i].mn, bins[i].mx);
                left_counts[i] = acc.count;
                left_areas[i]  = box_surface_area(acc.mn, acc.mx);
            }
        }
        {
            BinInfo acc;
            for (int i = BVH_NUM_BINS - 1; i > 0; --i) {
                acc.count += bins[i].count;
                expand_box(acc.mn, acc.mx, bins[i].mn, bins[i].mx);
                right_counts[i - 1] = acc.count;
                right_areas[i - 1]  = box_surface_area(acc.mn, acc.mx);
            }
        }

        for (int i = 0; i < BVH_NUM_BINS - 1; ++i) {
            if (left_counts[i] == 0 || right_counts[i] == 0) continue;
            float cost = (left_counts[i]  * left_areas[i] +
                          right_counts[i] * right_areas[i]) / std::fmaxf(total_sa, 1e-30f);
            if (cost < best_cost) {
                best_cost = cost;
                best_bin  = i;
            }
        }

        // Leaf-cost comparison.
        float leaf_cost = (float)count;
        if (best_bin < 0 || best_cost >= leaf_cost) {
            surface::SurfaceBVHNode& n = host_nodes_[t.node_idx];
            n.bmin = nmn;
            n.bmax = nmx;
            n.left = -1;
            n.first_tri = (int)reorder.size();
            n.tri_count = count;
            n._pad = 0;
            for (int i = b; i < e; ++i) reorder.push_back(indices[i]);
            continue;
        }

        // Partition `indices` in place: left side goes first.
        float split = axis_lo + (axis_hi - axis_lo) * (float)(best_bin + 1) / (float)BVH_NUM_BINS;
        auto on_left = [&](int ti) -> bool {
            float c = (axis == 0 ? tri_cent[ti].x : axis == 1 ? tri_cent[ti].y : tri_cent[ti].z);
            return c < split;
        };
        int mid = std::partition(indices.begin() + b,
                                  indices.begin() + e,
                                  on_left) - indices.begin();
        if (mid == b || mid == e) {
            // Pathological: fall back to median.
            mid = b + count / 2;
        }

        // Allocate children, fill current node as internal.
        int left_idx  = (int)host_nodes_.size();
        host_nodes_.resize(host_nodes_.size() + 2);
        surface::SurfaceBVHNode& cur = host_nodes_[t.node_idx];
        cur.bmin = nmn;
        cur.bmax = nmx;
        cur.left = left_idx;
        cur.first_tri = 0;
        cur.tri_count = 0;
        cur._pad = 0;

        stack.push_back({mid, e, left_idx + 1, t.depth + 1});
        stack.push_back({b,   mid, left_idx,     t.depth + 1});
    }

    // Reorder triangles so leaves point at contiguous spans.
    {
        std::vector<surface::SurfaceTri> new_tris(host_tris_.size());
        for (size_t i = 0; i < reorder.size(); ++i)
            new_tris[i] = host_tris_[reorder[i]];
        host_tris_ = std::move(new_tris);
    }

    std::cout << "[surface] BVH built: " << host_nodes_.size() << " nodes, "
              << host_tris_.size() << " tris" << std::endl;
}

bool SurfaceSceneHost::uploadToDevice() {
    if (host_tris_.empty() || host_nodes_.empty()) {
        std::cerr << "[surface] uploadToDevice called with empty CPU buffers" << std::endl;
        return false;
    }

    cleanup();  // idempotent

    size_t tri_bytes  = host_tris_.size()  * sizeof(surface::SurfaceTri);
    size_t node_bytes = host_nodes_.size() * sizeof(surface::SurfaceBVHNode);

    SURF_CHECK_CUDA(cudaMalloc(&d_tris_,  tri_bytes));
    SURF_CHECK_CUDA(cudaMalloc(&d_nodes_, node_bytes));
    SURF_CHECK_CUDA(cudaMemcpy(d_tris_,  host_tris_.data(),  tri_bytes,  cudaMemcpyHostToDevice));
    SURF_CHECK_CUDA(cudaMemcpy(d_nodes_, host_nodes_.data(), node_bytes, cudaMemcpyHostToDevice));

    // Host shadow of the device descriptor, then a single H2D copy.
    surface::SurfaceScene h{};
    h.d_tris        = d_tris_;
    h.d_nodes       = d_nodes_;
    h.num_tris      = (int)host_tris_.size();
    h.num_nodes     = (int)host_nodes_.size();
    h.diffuse_color = make_float3(diffuse_r_, diffuse_g_, diffuse_b_);

    SURF_CHECK_CUDA(cudaMalloc(&d_scene_, sizeof(surface::SurfaceScene)));
    SURF_CHECK_CUDA(cudaMemcpy(d_scene_, &h, sizeof(surface::SurfaceScene),
                                cudaMemcpyHostToDevice));

    std::cout << "[surface] uploaded to GPU: "
              << host_tris_.size() << " tris, "
              << host_nodes_.size() << " nodes ("
              << (tri_bytes + node_bytes + sizeof(surface::SurfaceScene)) / 1024
              << " KiB)" << std::endl;
    return true;
}

void SurfaceSceneHost::cleanup() {
    if (d_tris_)  { cudaFree(d_tris_);  d_tris_  = nullptr; }
    if (d_nodes_) { cudaFree(d_nodes_); d_nodes_ = nullptr; }
    if (d_scene_) { cudaFree(d_scene_); d_scene_ = nullptr; }
}
