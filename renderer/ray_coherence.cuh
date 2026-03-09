#pragma once

#include <cuda_runtime.h>
#include <cub/device/device_radix_sort.cuh>
#include "wavefront/wavefront_types.cuh"
#include "morton_utils.cuh"  // spatial_sort::morton3D (device-only utility)

/**
 * @file ray_coherence.cuh
 * @brief Wavefront-aware ray grouping by macrocell Morton code
 *
 * Compacts the active ray set to a contiguous index list and sorts it by the
 * Morton code of each ray's current macrocell (state.dda.cell).
 *
 * The traverse kernel then processes rays in spatial order, so consecutive
 * warps naturally produce samples from the same 3D neighbourhood.
 * This improves INR tensor-core batch coherence and also eliminates the
 * wasted threads that the original 2D pixel-grid launch spends on inactive rays.
 *
 * NOTE: __global__ kernels are static to avoid multiple-definition errors
 * when this header is included in more than one translation unit.
 */

namespace ray_coherence {

//=============================================================================
// Kernels
//=============================================================================

/// Compact active rays into a contiguous index buffer (output order is arbitrary)
static __global__ void compact_active_rays_kernel(
    const TraversalState* __restrict__ ray_states,
    int* __restrict__ out_indices,
    int* __restrict__ out_count,
    int total_rays)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total_rays) return;
    if (ray_states[i].is_active()) {
        int slot = atomicAdd(out_count, 1);
        out_indices[slot] = i;
    }
}

/// Compute 30-bit Morton key from dda.cell for each entry in the ray index list
static __global__ void compute_ray_morton_keys_kernel(
    const TraversalState* __restrict__ ray_states,
    const int* __restrict__ ray_indices,
    uint32_t* __restrict__ keys,
    int count)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    int3 cell = ray_states[ray_indices[i]].dda.cell;
    // Cell coords are already non-negative integers -------- reuse spatial_sort Morton
    keys[i] = spatial_sort::morton3D(
        (uint32_t)max(cell.x, 0),
        (uint32_t)max(cell.y, 0),
        (uint32_t)max(cell.z, 0));
}

//=============================================================================
// Workspace (lazy-allocated, persists across frames)
//=============================================================================

struct Workspace {
    int*      d_active_indices[2] = {nullptr, nullptr};  // CUB double-buffer
    uint32_t* d_morton_keys[2]    = {nullptr, nullptr};  // CUB double-buffer
    int*      d_active_count      = nullptr;             // Device-side counter
    void*     d_cub_temp          = nullptr;
    size_t    cub_temp_bytes      = 0;
    int       capacity            = 0;

    void ensure(int needed) {
        if (needed <= capacity) return;
        release();
        capacity = needed;
        cudaMalloc(&d_active_indices[0], capacity * sizeof(int));
        cudaMalloc(&d_active_indices[1], capacity * sizeof(int));
        cudaMalloc(&d_morton_keys[0],    capacity * sizeof(uint32_t));
        cudaMalloc(&d_morton_keys[1],    capacity * sizeof(uint32_t));
        cudaMalloc(&d_active_count,      sizeof(int));

        cub_temp_bytes = 0;
        cub::DeviceRadixSort::SortPairs(
            nullptr, cub_temp_bytes,
            d_morton_keys[0], d_morton_keys[1],
            d_active_indices[0], d_active_indices[1],
            capacity, 0, 30);
        cudaMalloc(&d_cub_temp, cub_temp_bytes);
    }

    void release() {
        for (int i = 0; i < 2; ++i) {
            if (d_active_indices[i]) { cudaFree(d_active_indices[i]); d_active_indices[i] = nullptr; }
            if (d_morton_keys[i])    { cudaFree(d_morton_keys[i]);    d_morton_keys[i] = nullptr; }
        }
        if (d_active_count) { cudaFree(d_active_count); d_active_count = nullptr; }
        if (d_cub_temp)     { cudaFree(d_cub_temp);     d_cub_temp = nullptr; }
        cub_temp_bytes = 0;
        capacity = 0;
    }
};

static Workspace g_workspace;

//=============================================================================
// Public API
//=============================================================================

/**
 * @brief Compact the active ray set and sort by macrocell Morton code.
 *
 * @param ray_states   Per-ray state array (indexed 0..total_rays-1)
 * @param total_rays   width * height
 * @param out_sorted   [out] sorted active-ray index array (workspace-owned)
 * @param out_count    [out] number of active rays
 *
 * One cudaMemcpy (host-visible sync) is performed to retrieve the active
 * count; all kernel launches are async on the default CUDA stream.
 * Returns out_sorted=nullptr / out_count=0 when no rays are active.
 */
inline void compact_and_sort(
    const TraversalState* ray_states,
    int   total_rays,
    const int*& out_sorted,
    int&        out_count)
{
    g_workspace.ensure(total_rays);

    // Reset counter
    cudaMemsetAsync(g_workspace.d_active_count, 0, sizeof(int));

    constexpr int BLOCK = 256;

    // Step 1: Compact active pixels -------- index list
    int compact_grid = (total_rays + BLOCK - 1) / BLOCK;
    compact_active_rays_kernel<<<compact_grid, BLOCK>>>(
        ray_states,
        g_workspace.d_active_indices[0],
        g_workspace.d_active_count,
        total_rays);

    // Retrieve count -------- one sync, but unavoidable to size the sort kernel
    int active_count = 0;
    cudaMemcpy(&active_count, g_workspace.d_active_count, sizeof(int), cudaMemcpyDeviceToHost);

    if (active_count == 0) {
        out_sorted = nullptr;
        out_count  = 0;
        return;
    }

    // Step 2: Morton keys from dda.cell
    int sort_grid = (active_count + BLOCK - 1) / BLOCK;
    compute_ray_morton_keys_kernel<<<sort_grid, BLOCK>>>(
        ray_states,
        g_workspace.d_active_indices[0],
        g_workspace.d_morton_keys[0],
        active_count);

    // Step 3: CUB radix sort (30 bits)
    cub::DoubleBuffer<uint32_t> db_keys(g_workspace.d_morton_keys[0], g_workspace.d_morton_keys[1]);
    cub::DoubleBuffer<int>      db_vals(g_workspace.d_active_indices[0], g_workspace.d_active_indices[1]);

    cub::DeviceRadixSort::SortPairs(
        g_workspace.d_cub_temp, g_workspace.cub_temp_bytes,
        db_keys, db_vals,
        active_count, 0, 30);

    out_sorted = db_vals.Current();
    out_count  = active_count;
}

inline void cleanup() { g_workspace.release(); }

} // namespace ray_coherence
