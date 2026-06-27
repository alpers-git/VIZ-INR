/**
 * @file wavefront_inr_eval_tc.cu
 * @brief Tensor-core / batched INR evaluation with fused scatter.
 *
 * This is the ONLY translation unit that includes the heavy WMMA headers
 * (fcnn_model_tc.cuh, batched_sampler.cuh).  All other .cu files avoid
 * these includes so they compile 30-50x faster.
 *
 * Contains:
 *   - batched_inr_evaluate_kernel      (single instantiation, runtime cache dispatch)
 *   - batched_inr_eval_fused_kernel    (fused: INR eval + scatter to ray_states in one kernel)
 *   - launch_wavefront_inr_evaluate    (called from wavefront / RT wavefront drivers)
 *   - launch_multiwave_inr_evaluate    (called from multi-wavefront driver, no scatter)
 *
 * Requires CUDA_SEPARABLE_COMPILATION ON (set in CMakeLists.txt).
 */

#include <cuda_runtime.h>
#include "launch/wavefront_launch.h"
#include "mathHelpers.h"
#include "core/launch_parameters.h"
#include "inr/fcnn_model_tc.cuh"  // Tensor core model (includes fcnn_model.cuh)
#include "inr/siren_model_tc.cuh" // SIREN tensor core model (includes siren_model.cuh)
#include "sampler.cuh"
#include "wavefront/wavefront_types.cuh"

// launchParams is defined in renderer.cu; access via extern + nvlink.
extern __constant__ LaunchParameters launchParams;

// Include batched_sampler AFTER extern launchParams so kernels can access it.
#include "batched_sampler.cuh"

//=============================================================================
// FUSED EVAL+SCATTER KERNEL: INR evaluation + direct write to ray_states
//
// Identical to batched_inr_evaluate_kernel but each lane writes its final
// scalar directly to ray_states[sample_ray_indices[global_idx]].sample
// instead of to a contiguous sample_values array.  This eliminates the
// separate scatter_values_to_ray_states kernel (saves one kernel launch +
// one full read/write pass through global memory per iteration).
//
// The contiguous sample_values buffer is still written as a side-effect
// (useful for debugging / profiling) but can be removed if desired.
//=============================================================================

__global__ __launch_bounds__(64, 2)
void batched_inr_eval_fused_kernel(
    const float4* __restrict__ sample_coords,
    float* __restrict__ sample_values,
    const int* __restrict__ sample_ray_indices,
    TraversalState* __restrict__ ray_states,
    int sample_count,
    int cache_strategy)
{
    using namespace batched_sampler;
    using namespace neural;

    // Runtime TC check — constant memory, uniform across warp
    const bool use_tc = (launchParams.inrModelBatched != nullptr);

    // Runtime cache pointer selection (uniform across grid)
    void* cache_ptr = nullptr;
    switch (cache_strategy) {
        case 1: cache_ptr = launchParams.surfaceCache; break;
        case 2: cache_ptr = launchParams.temporalCache; break;
        case 3: cache_ptr = launchParams.accumulationCache; break;
        case 4: cache_ptr = launchParams.reservoirCache; break;
    }

    unsigned int base_seed = launchParams.rngSeed ^ launchParams.frameID;

    extern __shared__ char shared_mem[];

    int warp_id = threadIdx.x / WARP_SIZE;
    int lane = threadIdx.x % WARP_SIZE;
    int warps_per_block = blockDim.x / WARP_SIZE;

    int warp_global_id = blockIdx.x * warps_per_block + warp_id;
    int batch_start = warp_global_id * batched_sampler::TC_BATCH_SIZE;

    if (batch_start >= sample_count) return;

    int batch_size = min(batched_sampler::TC_BATCH_SIZE, sample_count - batch_start);

    unsigned int warp_seed = base_seed ^ (warp_global_id * 0x85EBCA6Bu);

    const float4* batch_coords = sample_coords + batch_start;
    float* batch_values = sample_values + batch_start;

    // --- Evaluate (same as batched_inr_evaluate_kernel) ---
    const int model_type = launchParams.inrModelType;
    const bool is_siren = (model_type == (int)neural::INRModelType::SIREN_BATCHED
                        || model_type == (int)neural::INRModelType::SIREN_SCALAR);
    const bool is_coordnet = (model_type == (int)neural::INRModelType::COORDNET_SCALAR
                           || model_type == (int)neural::INRModelType::COORDNET_BATCHED);

    if (is_coordnet && use_tc) {
        CoordNetBatchEvalWorkspace* workspace =
            reinterpret_cast<CoordNetBatchEvalWorkspace*>(shared_mem) + warp_id;
        const CoordNetModelDeviceBatched* model =
            reinterpret_cast<const CoordNetModelDeviceBatched*>(launchParams.inrModelBatched);

        switch (cache_strategy) {
            case 0:  sample_batch_warp_coordnet<NoCacheTag>          (batch_coords, batch_values, batch_size, model, cache_ptr, *workspace, lane, warp_seed); break;
            case 1:  sample_batch_warp_coordnet<LazyCacheTag>        (batch_coords, batch_values, batch_size, model, cache_ptr, *workspace, lane, warp_seed); break;
            case 2:  sample_batch_warp_coordnet<TSSCacheTag>         (batch_coords, batch_values, batch_size, model, cache_ptr, *workspace, lane, warp_seed); break;
            case 3:  sample_batch_warp_coordnet<AccumulationCacheTag>(batch_coords, batch_values, batch_size, model, cache_ptr, *workspace, lane, warp_seed); break;
            default: sample_batch_warp_coordnet<ReservoirCacheTag>   (batch_coords, batch_values, batch_size, model, cache_ptr, *workspace, lane, warp_seed); break;
        }
    } else if (is_coordnet) {
        const CoordNetModelDevice* model =
            reinterpret_cast<const CoordNetModelDevice*>(launchParams.inrModel);

        switch (cache_strategy) {
            case 0:  sample_batch_scalar_coordnet<NoCacheTag>          (batch_coords, batch_values, batch_size, model, cache_ptr, lane, warp_seed); break;
            case 1:  sample_batch_scalar_coordnet<LazyCacheTag>        (batch_coords, batch_values, batch_size, model, cache_ptr, lane, warp_seed); break;
            case 2:  sample_batch_scalar_coordnet<TSSCacheTag>         (batch_coords, batch_values, batch_size, model, cache_ptr, lane, warp_seed); break;
            case 3:  sample_batch_scalar_coordnet<AccumulationCacheTag>(batch_coords, batch_values, batch_size, model, cache_ptr, lane, warp_seed); break;
            default: sample_batch_scalar_coordnet<ReservoirCacheTag>   (batch_coords, batch_values, batch_size, model, cache_ptr, lane, warp_seed); break;
        }
    } else if (use_tc && !is_siren) {
        BatchEvalWorkspace* workspace =
            reinterpret_cast<BatchEvalWorkspace*>(shared_mem) + warp_id;
        const FCNNModelDeviceBatched* model =
            reinterpret_cast<const FCNNModelDeviceBatched*>(launchParams.inrModelBatched);

        switch (cache_strategy) {
            case 0:  sample_batch_warp<NoCacheTag>          (batch_coords, batch_values, batch_size, model, cache_ptr, *workspace, lane, warp_seed); break;
            case 1:  sample_batch_warp<LazyCacheTag>        (batch_coords, batch_values, batch_size, model, cache_ptr, *workspace, lane, warp_seed); break;
            case 2:  sample_batch_warp<TSSCacheTag>         (batch_coords, batch_values, batch_size, model, cache_ptr, *workspace, lane, warp_seed); break;
            case 3:  sample_batch_warp<AccumulationCacheTag>(batch_coords, batch_values, batch_size, model, cache_ptr, *workspace, lane, warp_seed); break;
            default: sample_batch_warp<ReservoirCacheTag>   (batch_coords, batch_values, batch_size, model, cache_ptr, *workspace, lane, warp_seed); break;
        }
    } else if (use_tc && is_siren) {
        BatchEvalWorkspace* workspace =
            reinterpret_cast<BatchEvalWorkspace*>(shared_mem) + warp_id;
        const SIRENModelDeviceBatched* model =
            reinterpret_cast<const SIRENModelDeviceBatched*>(launchParams.inrModelBatched);

        switch (cache_strategy) {
            case 0:  sample_batch_warp_siren<NoCacheTag>          (batch_coords, batch_values, batch_size, model, cache_ptr, *workspace, lane, warp_seed); break;
            case 1:  sample_batch_warp_siren<LazyCacheTag>        (batch_coords, batch_values, batch_size, model, cache_ptr, *workspace, lane, warp_seed); break;
            case 2:  sample_batch_warp_siren<TSSCacheTag>         (batch_coords, batch_values, batch_size, model, cache_ptr, *workspace, lane, warp_seed); break;
            case 3:  sample_batch_warp_siren<AccumulationCacheTag>(batch_coords, batch_values, batch_size, model, cache_ptr, *workspace, lane, warp_seed); break;
            default: sample_batch_warp_siren<ReservoirCacheTag>   (batch_coords, batch_values, batch_size, model, cache_ptr, *workspace, lane, warp_seed); break;
        }
    } else if (!is_siren) {
        const FCNNModelDevice* model =
            reinterpret_cast<const FCNNModelDevice*>(launchParams.inrModel);

        switch (cache_strategy) {
            case 0:  sample_batch_scalar<NoCacheTag>          (batch_coords, batch_values, batch_size, model, cache_ptr, lane, warp_seed); break;
            case 1:  sample_batch_scalar<LazyCacheTag>        (batch_coords, batch_values, batch_size, model, cache_ptr, lane, warp_seed); break;
            case 2:  sample_batch_scalar<TSSCacheTag>         (batch_coords, batch_values, batch_size, model, cache_ptr, lane, warp_seed); break;
            case 3:  sample_batch_scalar<AccumulationCacheTag>(batch_coords, batch_values, batch_size, model, cache_ptr, lane, warp_seed); break;
            default: sample_batch_scalar<ReservoirCacheTag>   (batch_coords, batch_values, batch_size, model, cache_ptr, lane, warp_seed); break;
        }
    } else {
        const SIRENModelDevice* model =
            reinterpret_cast<const SIRENModelDevice*>(launchParams.inrModel);

        switch (cache_strategy) {
            case 0:  sample_batch_scalar_siren<NoCacheTag>          (batch_coords, batch_values, batch_size, model, cache_ptr, lane, warp_seed); break;
            case 1:  sample_batch_scalar_siren<LazyCacheTag>        (batch_coords, batch_values, batch_size, model, cache_ptr, lane, warp_seed); break;
            case 2:  sample_batch_scalar_siren<TSSCacheTag>         (batch_coords, batch_values, batch_size, model, cache_ptr, lane, warp_seed); break;
            case 3:  sample_batch_scalar_siren<AccumulationCacheTag>(batch_coords, batch_values, batch_size, model, cache_ptr, lane, warp_seed); break;
            default: sample_batch_scalar_siren<ReservoirCacheTag>   (batch_coords, batch_values, batch_size, model, cache_ptr, lane, warp_seed); break;
        }
    }

    // --- Fused scatter: write result directly to ray_states (still in registers) ---
    if (lane < batch_size) {
        int global_idx = batch_start + lane;
        int ray_idx = sample_ray_indices[global_idx];
        ray_states[ray_idx].sample = batch_values[lane];
    }
}

//=============================================================================
// INR EVALUATION LAUNCHERS
//=============================================================================

void renderer::launch::wavefront::launch_wavefront_inr_evaluate(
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
    const bool is_coordnet = (modelType == static_cast<int>(neural::INRModelType::COORDNET_BATCHED));
    bool use_tc = (modelType == static_cast<int>(neural::INRModelType::FCNN_BATCHED))
               || (modelType == static_cast<int>(neural::INRModelType::SIREN_BATCHED))
               || is_coordnet;

#if 0  // DISABLED: sample-level Morton sort ---------------------------------------------------------------------------------- measuring overhead vs benefit
    // Sort samples by 3D Morton code so consecutive TC batches of 16 are spatially
    // coherent ---------------------------------------------------------------------------------- improves L1/L2 hit rate for weight tiles and spatial caches.
    float4* eval_coords      = sample_coords;
    int*    eval_ray_indices  = sample_ray_indices;
    if (use_tc && sample_count > 1) {
        spatial_sort_wavefront(
            sample_coords, sample_ray_indices, sample_count,
            &eval_coords, &eval_ray_indices);
    }
#else
    // No sort ---------------------------------------------------------------------------------- evaluate samples in original (traversal) order.
    float4* eval_coords      = sample_coords;
    int*    eval_ray_indices  = sample_ray_indices;
#endif

    // Fused INR evaluation + scatter to ray_states in a single kernel launch.
    // Eliminates the separate scatter_values_to_ray_states kernel.
    constexpr int WARPS_PER_BLOCK = 2;
    constexpr int THREADS_PER_BLOCK = WARPS_PER_BLOCK * batched_sampler::WARP_SIZE;   // 64
    constexpr int SAMPLES_PER_BLOCK = WARPS_PER_BLOCK * batched_sampler::TC_BATCH_SIZE; // 32

    int num_blocks = (sample_count + SAMPLES_PER_BLOCK - 1) / SAMPLES_PER_BLOCK;

    size_t shared_mem_size = use_tc
        ? WARPS_PER_BLOCK * (is_coordnet ? sizeof(batched_sampler::CoordNetBatchEvalWorkspace)
                                         : sizeof(batched_sampler::BatchEvalWorkspace))
        : 0u;

    static size_t configured_smem_fused = 0;
    if (shared_mem_size > configured_smem_fused) {
        cudaFuncSetAttribute(
            batched_inr_eval_fused_kernel,
            cudaFuncAttributeMaxDynamicSharedMemorySize,
            static_cast<int>(shared_mem_size));
        configured_smem_fused = shared_mem_size;
    }

    batched_inr_eval_fused_kernel<<<num_blocks, THREADS_PER_BLOCK, shared_mem_size>>>(
        eval_coords, sample_values, eval_ray_indices, ray_states,
        sample_count, cacheStrategy & 0x7);
}

void renderer::launch::wavefront::launch_multiwave_inr_evaluate(
    float4* sample_coords,
    float* sample_values,
    int sample_count,
    int modelType,
    int cacheStrategy)
{
    if (sample_count <= 0) return;

    // Determine if tensor cores should be used based on model type
    const bool is_coordnet = (modelType == static_cast<int>(neural::INRModelType::COORDNET_BATCHED));
    bool use_tc = (modelType == static_cast<int>(neural::INRModelType::FCNN_BATCHED))
               || (modelType == static_cast<int>(neural::INRModelType::SIREN_BATCHED))
               || is_coordnet;

    // Direct dispatch ---------------------------------------------------------------------------------- all pointers read from launchParams constant memory
    batched_sampler::launch_batched_inr_evaluate(
        sample_coords, sample_values, sample_count,
        cacheStrategy, use_tc, is_coordnet
    );
}

//=============================================================================
// RT-MODE FUSED EVAL+SCATTER KERNEL (TraversalStateRT — no DDA)
//=============================================================================

__global__ __launch_bounds__(64, 2)
void batched_inr_eval_fused_rt_kernel(
    const float4* __restrict__ sample_coords,
    float* __restrict__ sample_values,
    const int* __restrict__ sample_ray_indices,
    TraversalStateRT* __restrict__ ray_states,
    int sample_count,
    int cache_strategy)
{
    using namespace batched_sampler;
    using namespace neural;

    const bool use_tc = (launchParams.inrModelBatched != nullptr);

    void* cache_ptr = nullptr;
    switch (cache_strategy) {
        case 1: cache_ptr = launchParams.surfaceCache; break;
        case 2: cache_ptr = launchParams.temporalCache; break;
        case 3: cache_ptr = launchParams.accumulationCache; break;
        case 4: cache_ptr = launchParams.reservoirCache; break;
    }

    unsigned int base_seed = launchParams.rngSeed ^ launchParams.frameID;

    extern __shared__ char shared_mem[];

    int warp_id = threadIdx.x / WARP_SIZE;
    int lane = threadIdx.x % WARP_SIZE;
    int warps_per_block = blockDim.x / WARP_SIZE;

    int warp_global_id = blockIdx.x * warps_per_block + warp_id;
    int batch_start = warp_global_id * batched_sampler::TC_BATCH_SIZE;

    if (batch_start >= sample_count) return;

    int batch_size = min(batched_sampler::TC_BATCH_SIZE, sample_count - batch_start);

    unsigned int warp_seed = base_seed ^ (warp_global_id * 0x85EBCA6Bu);

    const float4* batch_coords = sample_coords + batch_start;
    float* batch_values = sample_values + batch_start;

    const int model_type = launchParams.inrModelType;
    const bool is_siren = (model_type == (int)neural::INRModelType::SIREN_BATCHED
                        || model_type == (int)neural::INRModelType::SIREN_SCALAR);
    const bool is_coordnet = (model_type == (int)neural::INRModelType::COORDNET_SCALAR
                           || model_type == (int)neural::INRModelType::COORDNET_BATCHED);

    if (is_coordnet && use_tc) {
        CoordNetBatchEvalWorkspace* workspace =
            reinterpret_cast<CoordNetBatchEvalWorkspace*>(shared_mem) + warp_id;
        const CoordNetModelDeviceBatched* model =
            reinterpret_cast<const CoordNetModelDeviceBatched*>(launchParams.inrModelBatched);

        switch (cache_strategy) {
            case 0:  sample_batch_warp_coordnet<NoCacheTag>          (batch_coords, batch_values, batch_size, model, cache_ptr, *workspace, lane, warp_seed); break;
            case 1:  sample_batch_warp_coordnet<LazyCacheTag>        (batch_coords, batch_values, batch_size, model, cache_ptr, *workspace, lane, warp_seed); break;
            case 2:  sample_batch_warp_coordnet<TSSCacheTag>         (batch_coords, batch_values, batch_size, model, cache_ptr, *workspace, lane, warp_seed); break;
            case 3:  sample_batch_warp_coordnet<AccumulationCacheTag>(batch_coords, batch_values, batch_size, model, cache_ptr, *workspace, lane, warp_seed); break;
            default: sample_batch_warp_coordnet<ReservoirCacheTag>   (batch_coords, batch_values, batch_size, model, cache_ptr, *workspace, lane, warp_seed); break;
        }
    } else if (is_coordnet) {
        const CoordNetModelDevice* model =
            reinterpret_cast<const CoordNetModelDevice*>(launchParams.inrModel);

        switch (cache_strategy) {
            case 0:  sample_batch_scalar_coordnet<NoCacheTag>          (batch_coords, batch_values, batch_size, model, cache_ptr, lane, warp_seed); break;
            case 1:  sample_batch_scalar_coordnet<LazyCacheTag>        (batch_coords, batch_values, batch_size, model, cache_ptr, lane, warp_seed); break;
            case 2:  sample_batch_scalar_coordnet<TSSCacheTag>         (batch_coords, batch_values, batch_size, model, cache_ptr, lane, warp_seed); break;
            case 3:  sample_batch_scalar_coordnet<AccumulationCacheTag>(batch_coords, batch_values, batch_size, model, cache_ptr, lane, warp_seed); break;
            default: sample_batch_scalar_coordnet<ReservoirCacheTag>   (batch_coords, batch_values, batch_size, model, cache_ptr, lane, warp_seed); break;
        }
    } else if (use_tc && !is_siren) {
        BatchEvalWorkspace* workspace =
            reinterpret_cast<BatchEvalWorkspace*>(shared_mem) + warp_id;
        const FCNNModelDeviceBatched* model =
            reinterpret_cast<const FCNNModelDeviceBatched*>(launchParams.inrModelBatched);

        switch (cache_strategy) {
            case 0:  sample_batch_warp<NoCacheTag>          (batch_coords, batch_values, batch_size, model, cache_ptr, *workspace, lane, warp_seed); break;
            case 1:  sample_batch_warp<LazyCacheTag>        (batch_coords, batch_values, batch_size, model, cache_ptr, *workspace, lane, warp_seed); break;
            case 2:  sample_batch_warp<TSSCacheTag>         (batch_coords, batch_values, batch_size, model, cache_ptr, *workspace, lane, warp_seed); break;
            case 3:  sample_batch_warp<AccumulationCacheTag>(batch_coords, batch_values, batch_size, model, cache_ptr, *workspace, lane, warp_seed); break;
            default: sample_batch_warp<ReservoirCacheTag>   (batch_coords, batch_values, batch_size, model, cache_ptr, *workspace, lane, warp_seed); break;
        }
    } else if (use_tc && is_siren) {
        BatchEvalWorkspace* workspace =
            reinterpret_cast<BatchEvalWorkspace*>(shared_mem) + warp_id;
        const SIRENModelDeviceBatched* model =
            reinterpret_cast<const SIRENModelDeviceBatched*>(launchParams.inrModelBatched);

        switch (cache_strategy) {
            case 0:  sample_batch_warp_siren<NoCacheTag>          (batch_coords, batch_values, batch_size, model, cache_ptr, *workspace, lane, warp_seed); break;
            case 1:  sample_batch_warp_siren<LazyCacheTag>        (batch_coords, batch_values, batch_size, model, cache_ptr, *workspace, lane, warp_seed); break;
            case 2:  sample_batch_warp_siren<TSSCacheTag>         (batch_coords, batch_values, batch_size, model, cache_ptr, *workspace, lane, warp_seed); break;
            case 3:  sample_batch_warp_siren<AccumulationCacheTag>(batch_coords, batch_values, batch_size, model, cache_ptr, *workspace, lane, warp_seed); break;
            default: sample_batch_warp_siren<ReservoirCacheTag>   (batch_coords, batch_values, batch_size, model, cache_ptr, *workspace, lane, warp_seed); break;
        }
    } else if (!is_siren) {
        const FCNNModelDevice* model =
            reinterpret_cast<const FCNNModelDevice*>(launchParams.inrModel);

        switch (cache_strategy) {
            case 0:  sample_batch_scalar<NoCacheTag>          (batch_coords, batch_values, batch_size, model, cache_ptr, lane, warp_seed); break;
            case 1:  sample_batch_scalar<LazyCacheTag>        (batch_coords, batch_values, batch_size, model, cache_ptr, lane, warp_seed); break;
            case 2:  sample_batch_scalar<TSSCacheTag>         (batch_coords, batch_values, batch_size, model, cache_ptr, lane, warp_seed); break;
            case 3:  sample_batch_scalar<AccumulationCacheTag>(batch_coords, batch_values, batch_size, model, cache_ptr, lane, warp_seed); break;
            default: sample_batch_scalar<ReservoirCacheTag>   (batch_coords, batch_values, batch_size, model, cache_ptr, lane, warp_seed); break;
        }
    } else {
        const SIRENModelDevice* model =
            reinterpret_cast<const SIRENModelDevice*>(launchParams.inrModel);

        switch (cache_strategy) {
            case 0:  sample_batch_scalar_siren<NoCacheTag>          (batch_coords, batch_values, batch_size, model, cache_ptr, lane, warp_seed); break;
            case 1:  sample_batch_scalar_siren<LazyCacheTag>        (batch_coords, batch_values, batch_size, model, cache_ptr, lane, warp_seed); break;
            case 2:  sample_batch_scalar_siren<TSSCacheTag>         (batch_coords, batch_values, batch_size, model, cache_ptr, lane, warp_seed); break;
            case 3:  sample_batch_scalar_siren<AccumulationCacheTag>(batch_coords, batch_values, batch_size, model, cache_ptr, lane, warp_seed); break;
            default: sample_batch_scalar_siren<ReservoirCacheTag>   (batch_coords, batch_values, batch_size, model, cache_ptr, lane, warp_seed); break;
        }
    }

    if (lane < batch_size) {
        int global_idx = batch_start + lane;
        int ray_idx = sample_ray_indices[global_idx];
        ray_states[ray_idx].sample = batch_values[lane];
    }
}

void renderer::launch::wavefront::launch_rt_inr_evaluate(
    float4* sample_coords,
    int* sample_ray_indices,
    TraversalStateRT* ray_states,
    float* sample_values,
    int sample_count,
    int modelType,
    int cacheStrategy)
{
    if (sample_count <= 0) return;

    const bool is_coordnet = (modelType == static_cast<int>(neural::INRModelType::COORDNET_BATCHED));
    bool use_tc = (modelType == static_cast<int>(neural::INRModelType::FCNN_BATCHED))
               || (modelType == static_cast<int>(neural::INRModelType::SIREN_BATCHED))
               || is_coordnet;

    float4* eval_coords      = sample_coords;
    int*    eval_ray_indices  = sample_ray_indices;

    // CoordNet's per-warp workspace (~26 KB) is larger than FCNN/SIREN's (~22 KB).
    // Using 1 warp/block for CoordNet lets 3 blocks stay resident per SM (3 warps)
    // instead of 1 block / 2 warps at 2 warps/block — the dominant occupancy win
    // for the CoordNet TC path, which is latency-bound on dependent matmuls.
    const int warps_per_block = is_coordnet ? 1 : 2;
    const int threads_per_block = warps_per_block * batched_sampler::WARP_SIZE;
    const int samples_per_block = warps_per_block * batched_sampler::TC_BATCH_SIZE;

    int num_blocks = (sample_count + samples_per_block - 1) / samples_per_block;

    size_t shared_mem_size = use_tc
        ? warps_per_block * (is_coordnet ? sizeof(batched_sampler::CoordNetBatchEvalWorkspace)
                                         : sizeof(batched_sampler::BatchEvalWorkspace))
        : 0u;

    static size_t configured_smem_rt = 0;
    if (shared_mem_size > configured_smem_rt) {
        cudaFuncSetAttribute(
            batched_inr_eval_fused_rt_kernel,
            cudaFuncAttributeMaxDynamicSharedMemorySize,
            static_cast<int>(shared_mem_size));
        configured_smem_rt = shared_mem_size;
    }

    batched_inr_eval_fused_rt_kernel<<<num_blocks, threads_per_block, shared_mem_size>>>(
        eval_coords, sample_values, eval_ray_indices, ray_states,
        sample_count, cacheStrategy & 0x7);
}
