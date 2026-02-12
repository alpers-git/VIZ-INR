#pragma once

#include <cuda_runtime.h>
#include <cub/device/device_radix_sort.cuh>

/**
 * @file spatial_sort.cuh
 * @brief Morton-code spatial sorting for tensor-core batch coherence
 *
 * Sorts sample coordinates by 3D Morton code (Z-curve) so that
 * consecutive batches of 16 samples process spatially nearby points.
 * This improves L1/L2 cache utilization for weight tiles and spatial caches.
 *
 * IMPORTANT: Must be #included AFTER the line
 *     __constant__ LaunchParameters launchParams;
 * because the Morton-key kernel reads volume bounds from constant memory.
 */

namespace spatial_sort {

//=============================================================================
// 30-bit 3D Morton code (10 bits per axis)
//=============================================================================

/// Expand a 10-bit integer into 30 bits by inserting 2 zeros after each bit
__device__ __forceinline__ uint32_t expand_bits_10(uint32_t v) {
    v = (v | (v << 16)) & 0x030000FFu;
    v = (v | (v <<  8)) & 0x0300F00Fu;
    v = (v | (v <<  4)) & 0x030C30C3u;
    v = (v | (v <<  2)) & 0x09249249u;
    return v;
}

/// Interleave 10-bit x, y, z into a 30-bit Morton code
__device__ __forceinline__ uint32_t morton3D(uint32_t x, uint32_t y, uint32_t z) {
    return (expand_bits_10(z) << 2) | (expand_bits_10(y) << 1) | expand_bits_10(x);
}

//=============================================================================
// Kernels
//=============================================================================

/// Compute Morton key for each coordinate and initialize identity permutation.
/// Reads volume bounds from launchParams.inrBounds (constant memory).
__global__ void compute_morton_keys_kernel(
    const float4* __restrict__ coords,
    uint32_t* __restrict__ keys,
    int* __restrict__ indices,
    int count)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;

    // Volume bounds from constant memory (L1-cached after first thread)
    const AABox<float3>& bounds = *launchParams.inrBounds;
    float3 inv_extent = make_float3(
        1023.0f / fmaxf(bounds.max.x - bounds.min.x, 1e-6f),
        1023.0f / fmaxf(bounds.max.y - bounds.min.y, 1e-6f),
        1023.0f / fmaxf(bounds.max.z - bounds.min.z, 1e-6f));

    float4 c = coords[i];
    uint32_t ix = min(1023u, (uint32_t)fmaxf((c.x - bounds.min.x) * inv_extent.x, 0.0f));
    uint32_t iy = min(1023u, (uint32_t)fmaxf((c.y - bounds.min.y) * inv_extent.y, 0.0f));
    uint32_t iz = min(1023u, (uint32_t)fmaxf((c.z - bounds.min.z) * inv_extent.z, 0.0f));

    keys[i] = morton3D(ix, iy, iz);
    indices[i] = i;
}

/// Apply sorted permutation: out[i] = in[perm[i]] for coords + ray_indices
__global__ void gather_sorted_kernel(
    float4* __restrict__ out_coords,
    int* __restrict__ out_ray_indices,
    const float4* __restrict__ in_coords,
    const int* __restrict__ in_ray_indices,
    const int* __restrict__ permutation,
    int count)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    int src = permutation[i];
    out_coords[i] = in_coords[src];
    out_ray_indices[i] = in_ray_indices[src];
}

/// Gather coords + ray_indices + 4 float metadata arrays by permutation (multi-wavefront)
__global__ void gather_multiwave_kernel(
    float4* __restrict__ out_coords,
    int*    __restrict__ out_ray_indices,
    float*  __restrict__ out_t_values,
    float*  __restrict__ out_collision_thresholds,
    float*  __restrict__ out_tau,
    float*  __restrict__ out_majorants,
    const float4* __restrict__ in_coords,
    const int*    __restrict__ in_ray_indices,
    const float*  __restrict__ in_t_values,
    const float*  __restrict__ in_collision_thresholds,
    const float*  __restrict__ in_tau,
    const float*  __restrict__ in_majorants,
    const int*    __restrict__ permutation,
    int count)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    int src = permutation[i];
    out_coords[i]                 = in_coords[src];
    out_ray_indices[i]            = in_ray_indices[src];
    out_t_values[i]               = in_t_values[src];
    out_collision_thresholds[i]   = in_collision_thresholds[src];
    out_tau[i]                    = in_tau[src];
    out_majorants[i]              = in_majorants[src];
}

//=============================================================================
// Workspace (lazy-allocated, persists across frames)
//=============================================================================

struct Workspace {
    uint32_t* d_keys[2]        = {nullptr, nullptr};   // CUB double-buffer
    int*      d_indices[2]     = {nullptr, nullptr};   // CUB double-buffer
    float4*   d_sorted_coords      = nullptr;
    int*      d_sorted_ray_indices = nullptr;
    // Multi-wavefront metadata scratch buffers
    float*    d_sorted_t_values              = nullptr;
    float*    d_sorted_collision_thresholds  = nullptr;
    float*    d_sorted_tau                   = nullptr;
    float*    d_sorted_majorants             = nullptr;
    void*     d_cub_temp           = nullptr;
    size_t    cub_temp_bytes       = 0;
    int       capacity             = 0;
    bool      multiwave_allocated  = false;

    void ensure(int needed) {
        if (needed <= capacity) return;
        release();
        capacity = needed;

        cudaMalloc(&d_keys[0],              capacity * sizeof(uint32_t));
        cudaMalloc(&d_keys[1],              capacity * sizeof(uint32_t));
        cudaMalloc(&d_indices[0],           capacity * sizeof(int));
        cudaMalloc(&d_indices[1],           capacity * sizeof(int));
        cudaMalloc(&d_sorted_coords,        capacity * sizeof(float4));
        cudaMalloc(&d_sorted_ray_indices,   capacity * sizeof(int));

        // Query CUB for required temp storage (30-bit radix sort)
        cub_temp_bytes = 0;
        cub::DeviceRadixSort::SortPairs(
            nullptr, cub_temp_bytes,
            d_keys[0], d_keys[1],
            d_indices[0], d_indices[1],
            capacity, 0, 30);
        cudaMalloc(&d_cub_temp, cub_temp_bytes);
    }

    /// Lazily allocate the 4 extra float buffers needed for multi-wavefront
    void ensure_multiwave(int needed) {
        ensure(needed);
        if (multiwave_allocated) return;
        cudaMalloc(&d_sorted_t_values,             capacity * sizeof(float));
        cudaMalloc(&d_sorted_collision_thresholds, capacity * sizeof(float));
        cudaMalloc(&d_sorted_tau,                  capacity * sizeof(float));
        cudaMalloc(&d_sorted_majorants,            capacity * sizeof(float));
        multiwave_allocated = true;
    }

    void release() {
        for (int i = 0; i < 2; ++i) {
            if (d_keys[i])    { cudaFree(d_keys[i]);    d_keys[i] = nullptr; }
            if (d_indices[i]) { cudaFree(d_indices[i]); d_indices[i] = nullptr; }
        }
        if (d_sorted_coords)                 { cudaFree(d_sorted_coords);                 d_sorted_coords = nullptr; }
        if (d_sorted_ray_indices)            { cudaFree(d_sorted_ray_indices);            d_sorted_ray_indices = nullptr; }
        if (d_sorted_t_values)               { cudaFree(d_sorted_t_values);               d_sorted_t_values = nullptr; }
        if (d_sorted_collision_thresholds)   { cudaFree(d_sorted_collision_thresholds);   d_sorted_collision_thresholds = nullptr; }
        if (d_sorted_tau)                    { cudaFree(d_sorted_tau);                    d_sorted_tau = nullptr; }
        if (d_sorted_majorants)              { cudaFree(d_sorted_majorants);              d_sorted_majorants = nullptr; }
        if (d_cub_temp)                      { cudaFree(d_cub_temp);                      d_cub_temp = nullptr; }
        cub_temp_bytes = 0;
        capacity = 0;
        multiwave_allocated = false;
    }
};

static Workspace g_workspace;

//=============================================================================
// Public API
//=============================================================================

/**
 * @brief Sort samples by 3D Morton code for spatial coherence.
 *
 * Returns pointers to workspace-owned sorted buffers.
 * The original sample_coords / sample_ray_indices are NOT modified.
 * Sorted buffers remain valid until the next call to sort_samples().
 *
 * Pipeline: morton_keys → CUB radix sort → gather permuted data.
 * All operations are async on the default CUDA stream.
 */
inline void sort_samples(
    const float4* sample_coords,
    const int*    sample_ray_indices,
    int           sample_count,
    float4*&      out_sorted_coords,
    int*&         out_sorted_ray_indices)
{
    g_workspace.ensure(sample_count);

    constexpr int BLOCK = 256;
    int grid = (sample_count + BLOCK - 1) / BLOCK;

    // Step 1: Compute Morton keys + identity permutation
    compute_morton_keys_kernel<<<grid, BLOCK>>>(
        sample_coords,
        g_workspace.d_keys[0],
        g_workspace.d_indices[0],
        sample_count);

    // Step 2: CUB radix sort (30 significant bits — skip the top 2)
    cub::DoubleBuffer<uint32_t> db_keys(g_workspace.d_keys[0], g_workspace.d_keys[1]);
    cub::DoubleBuffer<int>      db_vals(g_workspace.d_indices[0], g_workspace.d_indices[1]);

    cub::DeviceRadixSort::SortPairs(
        g_workspace.d_cub_temp, g_workspace.cub_temp_bytes,
        db_keys, db_vals,
        sample_count, 0, 30);

    // Step 3: Gather coords + ray_indices into sorted order
    gather_sorted_kernel<<<grid, BLOCK>>>(
        g_workspace.d_sorted_coords,
        g_workspace.d_sorted_ray_indices,
        sample_coords,
        sample_ray_indices,
        db_vals.Current(),      // sorted index array
        sample_count);

    out_sorted_coords      = g_workspace.d_sorted_coords;
    out_sorted_ray_indices = g_workspace.d_sorted_ray_indices;
}

/**
 * @brief Sort samples + multi-wavefront metadata by Morton code IN-PLACE.
 *
 * Sorts all arrays by the same Morton permutation so that downstream
 * evaluate and process_samples see consistent, spatially coherent data.
 * Original arrays are overwritten with sorted data.
 */
inline void sort_samples_multiwave(
    float4* sample_coords,
    int*    sample_ray_indices,
    float*  sample_t_values,
    float*  sample_collision_thresholds,
    float*  sample_tau,
    float*  sample_majorants,
    int     sample_count)
{
    g_workspace.ensure_multiwave(sample_count);

    constexpr int BLOCK = 256;
    int grid = (sample_count + BLOCK - 1) / BLOCK;

    // Step 1: Morton keys + identity permutation
    compute_morton_keys_kernel<<<grid, BLOCK>>>(
        sample_coords,
        g_workspace.d_keys[0],
        g_workspace.d_indices[0],
        sample_count);

    // Step 2: CUB radix sort
    cub::DoubleBuffer<uint32_t> db_keys(g_workspace.d_keys[0], g_workspace.d_keys[1]);
    cub::DoubleBuffer<int>      db_vals(g_workspace.d_indices[0], g_workspace.d_indices[1]);

    cub::DeviceRadixSort::SortPairs(
        g_workspace.d_cub_temp, g_workspace.cub_temp_bytes,
        db_keys, db_vals,
        sample_count, 0, 30);

    // Step 3: Gather all arrays into workspace scratch
    gather_multiwave_kernel<<<grid, BLOCK>>>(
        g_workspace.d_sorted_coords,
        g_workspace.d_sorted_ray_indices,
        g_workspace.d_sorted_t_values,
        g_workspace.d_sorted_collision_thresholds,
        g_workspace.d_sorted_tau,
        g_workspace.d_sorted_majorants,
        sample_coords,
        sample_ray_indices,
        sample_t_values,
        sample_collision_thresholds,
        sample_tau,
        sample_majorants,
        db_vals.Current(),
        sample_count);

    // Step 4: Copy sorted data back to original arrays (all async on default stream)
    cudaMemcpyAsync(sample_coords,                g_workspace.d_sorted_coords,                 sample_count * sizeof(float4), cudaMemcpyDeviceToDevice);
    cudaMemcpyAsync(sample_ray_indices,           g_workspace.d_sorted_ray_indices,            sample_count * sizeof(int),    cudaMemcpyDeviceToDevice);
    cudaMemcpyAsync(sample_t_values,              g_workspace.d_sorted_t_values,               sample_count * sizeof(float),  cudaMemcpyDeviceToDevice);
    cudaMemcpyAsync(sample_collision_thresholds,  g_workspace.d_sorted_collision_thresholds,   sample_count * sizeof(float),  cudaMemcpyDeviceToDevice);
    cudaMemcpyAsync(sample_tau,                   g_workspace.d_sorted_tau,                    sample_count * sizeof(float),  cudaMemcpyDeviceToDevice);
    cudaMemcpyAsync(sample_majorants,             g_workspace.d_sorted_majorants,              sample_count * sizeof(float),  cudaMemcpyDeviceToDevice);
}

inline void cleanup() { g_workspace.release(); }

} // namespace spatial_sort
