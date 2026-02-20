/**
 * @file renderer_tc.cu
 * @brief Tensor-core / batched INR evaluation and scatter kernels.
 *
 * This is the ONLY translation unit that includes the heavy WMMA headers
 * (fcnn_model_tc.cuh, batched_sampler.cuh).  All other .cu files avoid
 * these includes so they compile 30-50x faster.
 *
 * Contains:
 *   - batched_inr_evaluate_kernel  (single instantiation, runtime cache dispatch)
 *   - scatter_values_to_ray_states (copy batched results to scattered ray states)
 *   - launch_wavefront_inr_evaluate   (extern "C" — called from wavefrontTracker)
 *   - launch_multiwave_inr_evaluate   (extern "C" — called from wavefrontTracker)
 *
 * Requires CUDA_SEPARABLE_COMPILATION ON (set in CMakeLists.txt).
 */

#include <cuda_runtime.h>
#include "mathHelpers.h"
#include "launchParameters.h"
#include "INR/fcnn_model_tc.cuh"  // Tensor core model (includes fcnn_model.cuh)
#include "sampler.cuh"
#include "wavefrontTracker.cuh"

// launchParams is defined in renderer.cu; access via extern + nvlink.
extern __constant__ LaunchParameters launchParams;

// Include batched_sampler AFTER extern launchParams so kernels can access it.
#include "batched_sampler.cuh"

//=============================================================================
// FORWARD DECLARATIONS — sort functions defined in renderer_sort.cu
//=============================================================================

extern "C" void spatial_sort_wavefront(
    const float4* sample_coords,
    const int* sample_ray_indices,
    int sample_count,
    float4** out_sorted_coords,
    int** out_sorted_ray_indices);

//=============================================================================
// SCATTER KERNEL: Copy batched results to scattered ray state locations
//=============================================================================

/**
 * @brief Scatter evaluated values from contiguous array to ray states
 *
 * After batched evaluation writes results to a contiguous sample_values
 * array, this kernel copies each result to the correct ray_states[ray_idx].sample.
 */
__global__ void scatter_values_to_ray_states(
    const float* __restrict__ sample_values,
    const int* __restrict__ sample_ray_indices,
    TraversalState* __restrict__ ray_states,
    int sample_count)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= sample_count) return;
    int ray_idx = sample_ray_indices[idx];
    ray_states[ray_idx].sample = sample_values[idx];
}

//=============================================================================
// INR EVALUATION LAUNCHERS (extern "C" — called from wavefrontTracker.cu)
//=============================================================================

extern "C" void launch_wavefront_inr_evaluate(
    float4* sample_coords,
    int* sample_ray_indices,
    TraversalState* ray_states,
    float* sample_values,
    int sample_count,
    int modelType,
    int cacheStrategy)
{
    if (sample_count <= 0) return;

    // Determine if tensor cores should be used based on model type
    bool use_tc = (modelType == static_cast<int>(neural::INRModelType::FCNN_BATCHED));

#if 0  // DISABLED: sample-level Morton sort — measuring overhead vs benefit
    // Sort samples by 3D Morton code so consecutive TC batches of 16 are spatially
    // coherent — improves L1/L2 hit rate for weight tiles and spatial caches.
    float4* eval_coords      = sample_coords;
    int*    eval_ray_indices  = sample_ray_indices;
    if (use_tc && sample_count > 1) {
        spatial_sort_wavefront(
            sample_coords, sample_ray_indices, sample_count,
            &eval_coords, &eval_ray_indices);
    }
#else
    // No sort — evaluate samples in original (traversal) order.
    float4* eval_coords      = sample_coords;
    int*    eval_ray_indices  = sample_ray_indices;
#endif

    // Evaluate ALL samples using batched sampler into contiguous array.
    // Model/cache/seed read from launchParams constant memory inside kernel.
    batched_sampler::launch_batched_inr_evaluate(
        eval_coords, sample_values, sample_count,
        cacheStrategy, use_tc
    );

    // Scatter results from contiguous array to scattered ray_states[ray_idx].sample.
    // Uses sorted ray_indices so sample_values[i] maps to the correct ray.
    dim3 block_size(256);
    dim3 grid_size((sample_count + block_size.x - 1) / block_size.x);
    scatter_values_to_ray_states<<<grid_size, block_size>>>(
        sample_values, eval_ray_indices, ray_states, sample_count);
}

extern "C" void launch_multiwave_inr_evaluate(
    float4* sample_coords,
    float* sample_values,
    int sample_count,
    int modelType,
    int cacheStrategy)
{
    if (sample_count <= 0) return;

    // Determine if tensor cores should be used based on model type
    bool use_tc = (modelType == static_cast<int>(neural::INRModelType::FCNN_BATCHED));

    // Direct dispatch — all pointers read from launchParams constant memory
    batched_sampler::launch_batched_inr_evaluate(
        sample_coords, sample_values, sample_count,
        cacheStrategy, use_tc
    );
}
