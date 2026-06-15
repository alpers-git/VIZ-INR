#pragma once

#include <cuda_runtime.h>
#include <float.h>
#include "mathHelpers.h"

/**
 * @file surface_bvh.cuh
 * @brief Device-side surface mesh + BVH used by the wavefront pipeline.
 *
 * Lightweight, OptiX-free flat BVH so that the existing rt-wavefront / wavefront
 * traversal paths don't need any new OptiX program or AS rebuild.  Built once,
 * traversed per ray on the CUDA side via a small stack.
 *
 * Layout is intentionally simple:
 *   - SurfaceTri: 3 vertices + 1 precomputed face normal (12 floats).
 *   - SurfaceBVHNode: 8 floats AABB + child / leaf indices (32 bytes).
 *   - Internal node:   tri_count == 0,  left = first child idx,  right = left+1
 *   - Leaf node:       tri_count >  0,  first_tri = index into the tri array
 *
 * Triangle intersection: Moller-Trumbore. Stack depth 64 covers the host
 * builder's depth cap.
 */

namespace surface {

struct SurfaceTri {
    float3 v0;
    float3 v1;
    float3 v2;
    float3 n;   // pre-computed face normal (unit length, ccw winding)
};

struct SurfaceBVHNode {
    float3 bmin;
    float3 bmax;
    int    left;        // internal: idx of left child; leaf: unused
    int    first_tri;   // leaf: first triangle index in d_tris
    int    tri_count;   // > 0  iff leaf
    int    _pad;
};

/**
 * @brief Device-side descriptor for a static surface mesh.
 *
 * Lives in device memory; a single device-side pointer to this struct is
 * stashed on launchParams.surfaceScene.  When the user does NOT pass --obj
 * the pointer is null and every fast-path check in the renderer becomes a
 * single uniform branch (no register / cache footprint cost).
 */
struct SurfaceScene {
    const SurfaceTri*     d_tris;
    const SurfaceBVHNode* d_nodes;
    int                   num_tris;
    int                   num_nodes;
    float3                diffuse_color;  // simple Lambertian albedo (grey by default)
};

// ---------------------------------------------------------------------------
//                          Ray / AABB intersection
// ---------------------------------------------------------------------------
static __device__ __forceinline__
bool ray_aabb(float3 ro, float3 inv_d,
              float3 bmin, float3 bmax,
              float tmin, float tmax,
              float& t_enter)
{
    float3 t0 = make_float3((bmin.x - ro.x) * inv_d.x,
                            (bmin.y - ro.y) * inv_d.y,
                            (bmin.z - ro.z) * inv_d.z);
    float3 t1 = make_float3((bmax.x - ro.x) * inv_d.x,
                            (bmax.y - ro.y) * inv_d.y,
                            (bmax.z - ro.z) * inv_d.z);
    float3 mn = make_float3(fminf(t0.x, t1.x), fminf(t0.y, t1.y), fminf(t0.z, t1.z));
    float3 mx = make_float3(fmaxf(t0.x, t1.x), fmaxf(t0.y, t1.y), fmaxf(t0.z, t1.z));
    float te = fmaxf(fmaxf(mn.x, mn.y), fmaxf(mn.z, tmin));
    float tx = fminf(fminf(mx.x, mx.y), fminf(mx.z, tmax));
    t_enter = te;
    return te <= tx;
}

// ---------------------------------------------------------------------------
//                       Möller–Trumbore triangle intersect
// ---------------------------------------------------------------------------
static __device__ __forceinline__
bool ray_tri(float3 ro, float3 rd,
             float3 v0, float3 v1, float3 v2,
             float tmin, float tmax,
             float& t_out)
{
    const float EPS = 1e-7f;
    float3 e1 = v1 - v0;
    float3 e2 = v2 - v0;
    float3 p  = cross(rd, e2);
    float det = dot(e1, p);
    if (fabsf(det) < EPS) return false;
    float inv_det = 1.0f / det;
    float3 s = ro - v0;
    float u = dot(s, p) * inv_det;
    if (u < 0.0f || u > 1.0f) return false;
    float3 q = cross(s, e1);
    float v = dot(rd, q) * inv_det;
    if (v < 0.0f || u + v > 1.0f) return false;
    float t = dot(e2, q) * inv_det;
    if (t < tmin || t > tmax) return false;
    t_out = t;
    return true;
}

// ---------------------------------------------------------------------------
//                          BVH traversal — closest hit
// ---------------------------------------------------------------------------
static __device__ __forceinline__
bool surface_closest_hit(const SurfaceScene* scene,
                         float3 ro, float3 rd,
                         float tmin, float tmax,
                         float& out_t, float3& out_n)
{
    if (scene == nullptr || scene->num_nodes <= 0) return false;

    float3 inv_d = make_float3(
        1.0f / (fabsf(rd.x) > 1e-30f ? rd.x : copysignf(1e-30f, rd.x)),
        1.0f / (fabsf(rd.y) > 1e-30f ? rd.y : copysignf(1e-30f, rd.y)),
        1.0f / (fabsf(rd.z) > 1e-30f ? rd.z : copysignf(1e-30f, rd.z)));

    int   stack[64];
    int   sp = 0;
    stack[sp++] = 0;   // root

    float best_t = tmax;
    int   best_tri = -1;
    bool  hit = false;

    while (sp > 0) {
        int node_idx = stack[--sp];
        const SurfaceBVHNode& n = scene->d_nodes[node_idx];

        float t_enter;
        if (!ray_aabb(ro, inv_d, n.bmin, n.bmax, tmin, best_t, t_enter)) continue;

        if (n.tri_count > 0) {
            // Leaf: test every triangle.
            int t0 = n.first_tri;
            int t1 = t0 + n.tri_count;
            for (int i = t0; i < t1; ++i) {
                const SurfaceTri& tri = scene->d_tris[i];
                float t;
                if (ray_tri(ro, rd, tri.v0, tri.v1, tri.v2, tmin, best_t, t)) {
                    best_t   = t;
                    best_tri = i;
                    hit      = true;
                }
            }
        } else {
            // Internal: push both children; cheap front-back ordering by
            // box entry t reduces traversal cost in the common case.
            int l = n.left;
            int r = l + 1;
            const SurfaceBVHNode& nl = scene->d_nodes[l];
            const SurfaceBVHNode& nr = scene->d_nodes[r];
            float tl, tr;
            bool hl = ray_aabb(ro, inv_d, nl.bmin, nl.bmax, tmin, best_t, tl);
            bool hr = ray_aabb(ro, inv_d, nr.bmin, nr.bmax, tmin, best_t, tr);
            if (hl && hr) {
                if (tl < tr) { if (sp < 64) stack[sp++] = r;
                               if (sp < 64) stack[sp++] = l; }
                else         { if (sp < 64) stack[sp++] = l;
                               if (sp < 64) stack[sp++] = r; }
            } else if (hl) {
                if (sp < 64) stack[sp++] = l;
            } else if (hr) {
                if (sp < 64) stack[sp++] = r;
            }
        }
    }

    if (hit) {
        out_t = best_t;
        // Flip the face normal to point against the ray; gives Lambertian
        // shading the right sign regardless of OBJ winding.
        float3 n = scene->d_tris[best_tri].n;
        if (dot(n, rd) > 0.0f) n = make_float3(-n.x, -n.y, -n.z);
        out_n = n;
    }
    return hit;
}

// ---------------------------------------------------------------------------
//                          BVH traversal — any hit
// ---------------------------------------------------------------------------
static __device__ __forceinline__
bool surface_any_hit(const SurfaceScene* scene,
                     float3 ro, float3 rd,
                     float tmin, float tmax)
{
    if (scene == nullptr || scene->num_nodes <= 0) return false;

    float3 inv_d = make_float3(
        1.0f / (fabsf(rd.x) > 1e-30f ? rd.x : copysignf(1e-30f, rd.x)),
        1.0f / (fabsf(rd.y) > 1e-30f ? rd.y : copysignf(1e-30f, rd.y)),
        1.0f / (fabsf(rd.z) > 1e-30f ? rd.z : copysignf(1e-30f, rd.z)));

    int stack[64];
    int sp = 0;
    stack[sp++] = 0;

    while (sp > 0) {
        int node_idx = stack[--sp];
        const SurfaceBVHNode& n = scene->d_nodes[node_idx];

        float t_enter;
        if (!ray_aabb(ro, inv_d, n.bmin, n.bmax, tmin, tmax, t_enter)) continue;

        if (n.tri_count > 0) {
            int t0 = n.first_tri;
            int t1 = t0 + n.tri_count;
            for (int i = t0; i < t1; ++i) {
                const SurfaceTri& tri = scene->d_tris[i];
                float t;
                if (ray_tri(ro, rd, tri.v0, tri.v1, tri.v2, tmin, tmax, t))
                    return true;
            }
        } else {
            if (sp < 64) stack[sp++] = n.left;
            if (sp < 64) stack[sp++] = n.left + 1;
        }
    }
    return false;
}

} // namespace surface
