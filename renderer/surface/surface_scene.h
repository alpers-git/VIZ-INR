#pragma once

#include <cuda_runtime.h>
#include <string>
#include <vector>

/**
 * @file surface_scene.h
 * @brief Host-side loader for a static surface mesh (.obj) used by the
 *        wavefront renderer to clamp volume rays and cast surface shadows.
 *
 * Lifecycle:
 *   SurfaceSceneHost s;
 *   s.loadFromObj("path/to/mesh.obj");   // parse + build CPU BVH
 *   s.uploadToDevice();                  // allocate/copy GPU buffers
 *   ...                                  // s.deviceScene() is a device ptr
 *                                        // to a surface::SurfaceScene struct
 *   // on shutdown:
 *   s.cleanup();
 *
 * Once uploaded, the renderer hands `s.deviceScene()` to launchParams; the
 * device-side traversal in `surface_bvh.cuh` reads from it.
 */

namespace surface {
struct SurfaceTri;
struct SurfaceBVHNode;
struct SurfaceScene;
} // namespace surface

class SurfaceSceneHost {
public:
    SurfaceSceneHost();
    ~SurfaceSceneHost();

    SurfaceSceneHost(const SurfaceSceneHost&) = delete;
    SurfaceSceneHost& operator=(const SurfaceSceneHost&) = delete;

    /** Parse an OBJ file (positions + faces; vertex normals optional and
     *  ignored — face normals are recomputed for consistency). Triangulates
     *  fan-style polygons.  Returns true on success. */
    bool loadFromObj(const std::string& path);

    /** Build a binned-SAH BVH over the triangles (CPU). */
    void buildBVH();

    /** Allocate device buffers and copy host data over. Safe to call once. */
    bool uploadToDevice();

    /** Set the diffuse albedo used by the wavefront shader (default grey). */
    void setDiffuseColor(float r, float g, float b);

    /** Free all GPU memory. */
    void cleanup();

    /** Device pointer to a `surface::SurfaceScene` struct usable from kernels.
     *  Nullptr if not yet uploaded. */
    void* deviceScene() const { return d_scene_; }

    bool   isReady()  const { return d_scene_ != nullptr; }
    size_t numTris()  const;
    size_t numNodes() const;

private:
    // Host-side buffers (kept alive for rebuild / re-upload).
    std::vector<surface::SurfaceTri>     host_tris_;
    std::vector<surface::SurfaceBVHNode> host_nodes_;

    // Device-side buffers.
    surface::SurfaceTri*     d_tris_  = nullptr;
    surface::SurfaceBVHNode* d_nodes_ = nullptr;
    surface::SurfaceScene*   d_scene_ = nullptr;   // device-side scene descriptor

    float diffuse_r_ = 0.70f;
    float diffuse_g_ = 0.70f;
    float diffuse_b_ = 0.70f;

    // Build helpers.
    void buildBVHRecursive(int* tri_indices,
                           std::vector<int>& reorder,
                           int begin, int end,
                           int node_index_out,
                           int depth);
};
