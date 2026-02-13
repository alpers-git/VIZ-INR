/**
 * @file renderer_sort.cu
 * @brief Spatial sorting by space-filling curve keys (CUB radix sort).
 *
 * Isolated from the WMMA-heavy renderer_tc.cu so CUB template
 * instantiation compiles in parallel with tensor-core code.
 *
 * Uses Morton (Z-order) keys by default, or Hilbert curve keys when
 * built with -DUSE_HILBERT_SORT=ON.
 *
 * Contains:
 *   - spatial_sort_wavefront       (extern "C" — called from renderer_tc.cu)
 *   - launch_multiwave_morton_sort (extern "C" — called from wavefrontTracker.cu)
 *
 * Requires CUDA_SEPARABLE_COMPILATION ON (set in CMakeLists.txt).
 */

#include <cuda_runtime.h>
#include "launchParameters.h"

// launchParams is defined in renderer.cu; access via extern + nvlink.
extern __constant__ LaunchParameters launchParams;

// Include spatial_sort AFTER extern launchParams so kernels can read bounds.
#include "spatial_sort.cuh"

//=============================================================================
// SORT WRAPPERS (extern "C" for cross-TU linkage)
//=============================================================================

/**
 * @brief Sort wavefront samples by SFC key for spatial coherence.
 *
 * Returns pointers to workspace-owned sorted buffers (valid until next call).
 * Original arrays are NOT modified.
 */
extern "C" void spatial_sort_wavefront(
    const float4* sample_coords,
    const int* sample_ray_indices,
    int sample_count,
    float4** out_sorted_coords,
    int** out_sorted_ray_indices)
{
    spatial_sort::sort_samples(
        sample_coords, sample_ray_indices, sample_count,
        *out_sorted_coords, *out_sorted_ray_indices);
}

/**
 * @brief Sort multi-wavefront samples + metadata by SFC key IN-PLACE.
 */
extern "C" void launch_multiwave_morton_sort(
    float4* sample_coords,
    int*    sample_ray_indices,
    float*  sample_t_values,
    float*  sample_collision_thresholds,
    float*  sample_tau,
    float*  sample_majorants,
    int     sample_count)
{
    if (sample_count <= 1) return;
    spatial_sort::sort_samples_multiwave(
        sample_coords, sample_ray_indices,
        sample_t_values, sample_collision_thresholds,
        sample_tau, sample_majorants,
        sample_count);
}
