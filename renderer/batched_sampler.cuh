#pragma once

#include <cuda_runtime.h>
#include "sampler.cuh"
#include "launchParameters.h"
#include "INR/fcnn_model.cuh"
#include "INR/fcnn_model_tc.cuh"

/**
 * @file batched_sampler.cuh
 * @brief Warp-cooperative batched sampler infrastructure for wavefront rendering
 * 
 * This file provides batched sampling primitives that integrate:
 * - Cache strategies (None, Lazy, TSS, Accumulation)
 * - INR model variants (Scalar FCNN, WMMA Tensor Core FCNN)
 * 
 * ARCHITECTURE:
 * 
 * For wavefront/multi-wavefront renderers, samples are processed in warp-sized
 * batches (16 samples per evaluation for optimal TC utilization). The batched
 * sampler performs:
 * 
 * 1. Parallel cache lookup (all lanes check their sample's cache status)
 * 2. Warp ballot to identify cache misses
 * 3. Compact misses into contiguous array
 * 4. Batch-evaluate misses using WMMA tensor cores
 * 5. Scatter results back to outputs and update cache
 * 
 * This maintains cache benefits while leveraging tensor cores for INR evaluation.
 * 
 * COMPILE-TIME DISPATCH:
 * 
 * All strategy selection happens at compile time via templates.
 * No runtime branching on cache strategy or model type.
 */

#ifdef __CUDACC__

// Forward declaration - launchParams is defined in renderer.cu
// We access it via the extern declaration already visible when this header is included
// after renderer.cu's includes and definition.

namespace batched_sampler {

using namespace neural;

// ============================================================================
// CONSTANTS AND CONFIGURATION
// ============================================================================

constexpr int WARP_SIZE = 32;
constexpr int TC_BATCH_SIZE = 16;  // Matches WMMA_N

// ============================================================================
// WARP-LEVEL PRIMITIVES
// ============================================================================

/**
 * @brief Count set bits in a warp ballot mask
 */
__device__ __forceinline__ int popc_warp(unsigned int mask) {
    return __popc(mask);
}

/**
 * @brief Compute exclusive prefix sum of bits up to lane
 */
__device__ __forceinline__ int prefix_popc(unsigned int mask, int lane) {
    // Mask off bits at and above current lane
    unsigned int below_mask = mask & ((1u << lane) - 1u);
    return __popc(below_mask);
}

/**
 * @brief Warp-level stream compaction for cache misses
 * 
 * Given a mask of which lanes have cache misses, computes:
 * - Total number of misses
 * - Destination index for each miss in compacted array
 * 
 * @param miss_mask Ballot mask where set bit = cache miss
 * @param lane Current lane ID
 * @param[out] my_compact_idx Where this lane should write (if it's a miss)
 * @return Total number of misses
 */
__device__ __forceinline__ int compact_misses(
    unsigned int miss_mask,
    int lane,
    int& my_compact_idx)
{
    int total_misses = popc_warp(miss_mask);
    my_compact_idx = prefix_popc(miss_mask, lane);
    return total_misses;
}

// ============================================================================
// BATCHED EVALUATION CONTEXT
// ============================================================================

/**
 * @brief Shared memory workspace for batched evaluation
 * 
 * This structure should be allocated per-warp in shared memory.
 * Contains buffers for:
 * - Compacted miss coordinates
 * - Evaluated values for misses
 * - Index mapping for scatter-back
 */
struct BatchEvalWorkspace {
    // Compacted coordinates for cache misses (indices into original batch)
    float4 miss_coords[TC_BATCH_SIZE];
    float miss_values[TC_BATCH_SIZE];
    int miss_indices[TC_BATCH_SIZE];  // Original lane index of each miss
    
    // TC shared memory (reused from fcnn_model_tc.cuh)
    TCSharedMemory tc_smem;
};

// ============================================================================
// CACHE STRATEGY TAGS
// ============================================================================

// Compile-time tags for cache strategy dispatch
struct NoCacheTag {};
struct LazyCacheTag {};
struct TSSCacheTag {};
struct AccumulationCacheTag {};

// Map CacheStrategy enum to tag type
template<CacheStrategy S> struct CacheTagFor;
template<> struct CacheTagFor<CacheStrategy::NONE> { using type = NoCacheTag; };
template<> struct CacheTagFor<CacheStrategy::LAZY> { using type = LazyCacheTag; };
template<> struct CacheTagFor<CacheStrategy::TSS> { using type = TSSCacheTag; };
template<> struct CacheTagFor<CacheStrategy::ACCUMULATION> { using type = AccumulationCacheTag; };

template<CacheStrategy S>
using CacheTag = typename CacheTagFor<S>::type;

// ============================================================================
// CACHE LOOKUP/UPDATE FUNCTIONS (Tag-Dispatched)
// ============================================================================

/**
 * @brief Check cache for a coordinate (no-cache version)
 * @return Always returns false (no cache)
 */
__device__ __forceinline__ bool cache_lookup(
    NoCacheTag,
    float4 coord,
    float& cached_value,
    void* cache_ptr,
    unsigned int seed)
{
    return false;  // No cache - always miss
}

/**
 * @brief Check lazy cache for a coordinate
 */
__device__ __forceinline__ bool cache_lookup(
    LazyCacheTag,
    float4 coord,
    float& cached_value,
    void* cache_ptr,
    unsigned int seed)
{
    if (!cache_ptr) return false;
    CacheMem* cache = reinterpret_cast<CacheMem*>(cache_ptr);
    float3 world_pos = make_float3(coord.x, coord.y, coord.z);
    return cache->get(world_pos, cached_value);
}

/**
 * @brief Check TSS cache for a coordinate (with stochastic refresh)
 */
__device__ __forceinline__ bool cache_lookup(
    TSSCacheTag,
    float4 coord,
    float& cached_value,
    void* cache_ptr,
    unsigned int seed)
{
    if (!cache_ptr) return false;
    TemporalCacheMem* cache = reinterpret_cast<TemporalCacheMem*>(cache_ptr);
    float3 world_pos = make_float3(coord.x, coord.y, coord.z);
    
    float cached_time;
    if (!cache->get(world_pos, cached_value, cached_time)) {
        return false;  // Cache miss
    }
    
    // Stochastic refresh decision
    float delta_t = fabsf(coord.w - cached_time);
    if (delta_t < 1e-6f) {
        return true;  // Static scene - use cache
    }
    
    // Probability of refresh based on temporal distance
    float refresh_prob = fminf(cache->temporal_sensitivity * delta_t, 1.0f);
    
    // LCG random
    seed = seed * 1664525u + 1013904223u;
    float rand_val = float(seed) * (1.0f / 4294967296.0f);
    
    return (rand_val >= refresh_prob);  // True = use cache, False = refresh
}

/**
 * @brief Check accumulation cache for a coordinate (with probabilistic refinement)
 */
__device__ __forceinline__ bool cache_lookup(
    AccumulationCacheTag,
    float4 coord,
    float& cached_value,
    void* cache_ptr,
    unsigned int seed)
{
    if (!cache_ptr) return false;
    AccumulationCacheMem* cache = reinterpret_cast<AccumulationCacheMem*>(cache_ptr);
    float3 world_pos = make_float3(coord.x, coord.y, coord.z);
    
    // Probabilistic refinement decision first
    seed = seed * 1664525u + 1013904223u;
    float rand_val = float(seed) * (1.0f / 4294967296.0f);
    
    if (rand_val < cache->accumulation_probability) {
        return false;  // Force refinement
    }
    
    // Check cache
    unsigned int count;
    return cache->get(world_pos, cached_value, count);
}

/**
 * @brief Update cache with evaluated value (no-cache version)
 */
__device__ __forceinline__ void cache_update(
    NoCacheTag,
    float4 coord,
    float value,
    void* cache_ptr)
{
    // No-op for no-cache
}

/**
 * @brief Update lazy cache with evaluated value
 */
__device__ __forceinline__ void cache_update(
    LazyCacheTag,
    float4 coord,
    float value,
    void* cache_ptr)
{
    if (!cache_ptr) return;
    CacheMem* cache = reinterpret_cast<CacheMem*>(cache_ptr);
    float3 world_pos = make_float3(coord.x, coord.y, coord.z);
    cache->set(world_pos, value);
}

/**
 * @brief Update TSS cache with evaluated value and time
 */
__device__ __forceinline__ void cache_update(
    TSSCacheTag,
    float4 coord,
    float value,
    void* cache_ptr)
{
    if (!cache_ptr) return;
    TemporalCacheMem* cache = reinterpret_cast<TemporalCacheMem*>(cache_ptr);
    float3 world_pos = make_float3(coord.x, coord.y, coord.z);
    cache->set(world_pos, value, coord.w);  // Store value with current time
}

/**
 * @brief Update accumulation cache with evaluated value
 */
__device__ __forceinline__ void cache_update(
    AccumulationCacheTag,
    float4 coord,
    float value,
    void* cache_ptr)
{
    if (!cache_ptr) return;
    AccumulationCacheMem* cache = reinterpret_cast<AccumulationCacheMem*>(cache_ptr);
    float3 world_pos = make_float3(coord.x, coord.y, coord.z);
    cache->accumulate(world_pos, value);
}

// ============================================================================
// BATCHED SAMPLE FUNCTION (Warp-Cooperative)
// ============================================================================

/**
 * @brief Warp-cooperative batched sampling with cache integration
 * 
 * This function processes a batch of samples using tensor cores while
 * respecting the cache strategy. All 32 warp lanes must call this together.
 * 
 * Algorithm:
 * 1. Each lane checks cache for its sample (parallel)
 * 2. Warp ballot identifies cache misses
 * 3. Compact misses into contiguous array using prefix sum
 * 4. Batch-evaluate misses using WMMA tensor cores
 * 5. Scatter results back and update cache
 * 
 * @tparam CacheTag Compile-time cache strategy tag
 * @param coords Input coordinates for this warp's batch
 * @param values Output values for this warp's batch
 * @param batch_size Number of samples in this batch (may be < TC_BATCH_SIZE)
 * @param model Batched INR model pointer
 * @param cache_ptr Pointer to cache descriptor (type depends on CacheTag)
 * @param workspace Shared memory workspace for this warp
 * @param lane Warp lane ID [0-31]
 * @param seed RNG seed for stochastic strategies
 */
template<typename CacheTagType>
__device__ void sample_batch_warp(
    const float4* __restrict__ coords,
    float* __restrict__ values,
    int batch_size,
    const FCNNModelDeviceBatched* __restrict__ model,
    void* cache_ptr,
    BatchEvalWorkspace& workspace,
    int lane,
    unsigned int seed)
{
    // -------------------------------------------------------------------------
    // Step 1: Parallel cache lookup
    // -------------------------------------------------------------------------
    float cached_value = 0.0f;
    bool has_sample = (lane < batch_size);
    bool cache_hit = false;
    float4 my_coord;
    
    if (has_sample) {
        my_coord = coords[lane];
        // Per-lane seed for stochastic strategies
        unsigned int lane_seed = seed ^ (lane * 0x9E3779B9u);
        cache_hit = cache_lookup(CacheTagType{}, my_coord, cached_value, cache_ptr, lane_seed);
    }
    
    // -------------------------------------------------------------------------
    // Step 2: Identify cache misses using warp ballot
    // -------------------------------------------------------------------------
    unsigned int active_mask = __ballot_sync(0xFFFFFFFF, has_sample);
    unsigned int hit_mask = __ballot_sync(0xFFFFFFFF, cache_hit);
    unsigned int miss_mask = active_mask & (~hit_mask);
    
    int num_misses = popc_warp(miss_mask);
    
    // -------------------------------------------------------------------------
    // Step 3: Fast path - all hits, no TC evaluation needed
    // -------------------------------------------------------------------------
    if (num_misses == 0) {
        if (has_sample) {
            values[lane] = cached_value;
        }
        return;
    }
    
    // -------------------------------------------------------------------------
    // Step 4: Compact misses into workspace
    // -------------------------------------------------------------------------
    int compact_idx;
    int total_misses = compact_misses(miss_mask, lane, compact_idx);
    
    bool is_miss = has_sample && !cache_hit;
    if (is_miss) {
        workspace.miss_coords[compact_idx] = my_coord;
        workspace.miss_indices[compact_idx] = lane;
    }
    
    __syncwarp();
    
    // -------------------------------------------------------------------------
    // Step 5: Batch-evaluate misses using tensor cores
    // -------------------------------------------------------------------------
    // Only evaluate if we have misses (always true here since we checked above)
    model->evaluate_batch(
        workspace.miss_coords,
        workspace.miss_values,
        workspace.tc_smem,
        total_misses,
        lane
    );
    
    __syncwarp();
    
    // -------------------------------------------------------------------------
    // Step 6: Scatter results and update cache
    // -------------------------------------------------------------------------
    // First, write cache hits directly
    if (has_sample && cache_hit) {
        values[lane] = cached_value;
    }
    
    // Then, scatter evaluated values for misses and update cache
    // Each lane that had a miss reads its result and updates cache
    if (is_miss) {
        float evaluated = workspace.miss_values[compact_idx];
        values[lane] = evaluated;
        
        // Update cache with newly evaluated value
        cache_update(CacheTagType{}, my_coord, evaluated, cache_ptr);
    }
    
    __syncwarp();
}

/**
 * @brief Simplified batch sampling for scalar model (no TC, per-thread evaluation)
 * 
 * Fallback path when batched model is not available.
 * Still respects cache strategy.
 */
template<typename CacheTagType>
__device__ void sample_batch_scalar(
    const float4* __restrict__ coords,
    float* __restrict__ values,
    int batch_size,
    const FCNNModelDevice* __restrict__ model,
    void* cache_ptr,
    int lane,
    unsigned int seed)
{
    bool has_sample = (lane < batch_size);
    
    if (has_sample) {
        float4 coord = coords[lane];
        float cached_value;
        unsigned int lane_seed = seed ^ (lane * 0x9E3779B9u);
        
        bool cache_hit = cache_lookup(CacheTagType{}, coord, cached_value, cache_ptr, lane_seed);
        
        if (cache_hit) {
            values[lane] = cached_value;
        } else {
            float evaluated = model->evaluate(coord);
            values[lane] = evaluated;
            cache_update(CacheTagType{}, coord, evaluated, cache_ptr);
        }
    }
}

// ============================================================================
// UNIFIED BATCH EVALUATION KERNEL
// ============================================================================

/**
 * @brief Unified batched INR evaluation kernel
 * 
 * Processes all samples using warp-cooperative batching with cache integration.
 * Supports both tensor core (batched model) and scalar (per-thread) paths.
 * 
 * Reads model and cache pointers directly from launchParams constant memory.
 * NO host-device synchronization or memory copies required.
 * 
 * @tparam Cache Compile-time cache strategy
 * @tparam UseTensorCores Whether to use tensor core path
 */
template<CacheStrategy Cache, bool UseTensorCores>
__global__ void batched_inr_evaluate_kernel(
    const float4* __restrict__ sample_coords,
    float* __restrict__ sample_values,
    int sample_count)
{
    using CacheTagType = CacheTag<Cache>;
    
    // Read pointers directly from constant memory - no host-device sync!
    void* model_ptr = UseTensorCores 
        ? launchParams.inrModelBatched 
        : launchParams.inrModel;
        
    // Get cache pointer based on compile-time cache strategy
    void* cache_ptr = nullptr;
    if constexpr (Cache == CacheStrategy::LAZY) {
        cache_ptr = launchParams.surfaceCache;
    } else if constexpr (Cache == CacheStrategy::TSS) {
        cache_ptr = launchParams.temporalCache;
    } else if constexpr (Cache == CacheStrategy::ACCUMULATION) {
        cache_ptr = launchParams.accumulationCache;
    }
    
    // Base seed from launch params
    unsigned int base_seed = launchParams.rngSeed ^ launchParams.frameID;
    
    // Shared memory for warp workspaces
    extern __shared__ char shared_mem[];
    
    int warp_id = threadIdx.x / WARP_SIZE;
    int lane = threadIdx.x % WARP_SIZE;
    int warps_per_block = blockDim.x / WARP_SIZE;
    
    // Calculate which batch this warp processes
    int warp_global_id = blockIdx.x * warps_per_block + warp_id;
    int batch_start = warp_global_id * TC_BATCH_SIZE;
    
    if (batch_start >= sample_count) return;
    
    int batch_size = min(TC_BATCH_SIZE, sample_count - batch_start);
    
    // Generate per-warp seed for stochastic strategies
    unsigned int warp_seed = base_seed ^ (warp_global_id * 0x85EBCA6Bu);
    
    if constexpr (UseTensorCores) {
        // Tensor core path with batched evaluation
        BatchEvalWorkspace* workspace = reinterpret_cast<BatchEvalWorkspace*>(shared_mem) + warp_id;
        const FCNNModelDeviceBatched* model = reinterpret_cast<const FCNNModelDeviceBatched*>(model_ptr);
        
        sample_batch_warp<CacheTagType>(
            sample_coords + batch_start,
            sample_values + batch_start,
            batch_size,
            model,
            cache_ptr,
            *workspace,
            lane,
            warp_seed
        );
    } else {
        // Scalar fallback path
        const FCNNModelDevice* model = reinterpret_cast<const FCNNModelDevice*>(model_ptr);
        
        sample_batch_scalar<CacheTagType>(
            sample_coords + batch_start,
            sample_values + batch_start,
            batch_size,
            model,
            cache_ptr,
            lane,
            warp_seed
        );
    }
}

// ============================================================================
// KERNEL LAUNCHER FUNCTION POINTER TYPE
// ============================================================================

using BatchedKernelLauncher = void(*)(
    const float4*,  // sample_coords
    float*,         // sample_values
    int,            // sample_count
    dim3,           // grid
    dim3,           // block
    size_t          // shared_mem_size
);

/**
 * @brief Template kernel launcher helper
 * 
 * Model/cache/seed read from launchParams constant memory inside kernel.
 */
template<CacheStrategy Cache, bool UseTensorCores>
__host__ void launch_batched_kernel_impl(
    const float4* sample_coords,
    float* sample_values,
    int sample_count,
    dim3 grid,
    dim3 block,
    size_t shared_mem_size)
{
    auto kernel = batched_inr_evaluate_kernel<Cache, UseTensorCores>;
    
    // Opt-in to extended shared memory if needed (>48KB requires cudaFuncSetAttribute)
    if (shared_mem_size > 48u * 1024u) {
        cudaFuncSetAttribute(kernel,
            cudaFuncAttributeMaxDynamicSharedMemorySize,
            static_cast<int>(shared_mem_size));
    }
    
    kernel<<<grid, block, shared_mem_size>>>(
        sample_coords, sample_values, sample_count);
}

// ============================================================================
// DISPATCH TABLE
// ============================================================================

namespace dispatch_table {

/**
 * @brief Static dispatch table for batched kernels
 * 
 * Indexed by [cache_strategy][use_tc] for O(1) branchless lookup
 * Table layout: [4 cache strategies][2 model types (scalar, TC)]
 */
constexpr BatchedKernelLauncher launchers[4][2] = {
    // NONE
    { launch_batched_kernel_impl<CacheStrategy::NONE, false>,
      launch_batched_kernel_impl<CacheStrategy::NONE, true> },
    // LAZY  
    { launch_batched_kernel_impl<CacheStrategy::LAZY, false>,
      launch_batched_kernel_impl<CacheStrategy::LAZY, true> },
    // TSS
    { launch_batched_kernel_impl<CacheStrategy::TSS, false>,
      launch_batched_kernel_impl<CacheStrategy::TSS, true> },
    // ACCUMULATION
    { launch_batched_kernel_impl<CacheStrategy::ACCUMULATION, false>,
      launch_batched_kernel_impl<CacheStrategy::ACCUMULATION, true> }
};

} // namespace dispatch_table

/**
 * @brief Unified launcher for batched INR evaluation
 * 
 * Dispatches to correct kernel based on cache strategy and model type.
 * No runtime branching - uses table lookup.
 * 
 * Model, cache, and seed pointers are read from launchParams constant memory
 * INSIDE the kernel - no host-device synchronization required!
 * 
 * @param sample_coords Device pointer to coordinates
 * @param sample_values Device pointer to output values
 * @param sample_count Number of samples
 * @param cache_strategy Cache strategy index (0-3)
 * @param use_tensor_cores Whether to use tensor core evaluation
 */
__host__ inline void launch_batched_inr_evaluate(
    const float4* sample_coords,
    float* sample_values,
    int sample_count,
    int cache_strategy,
    bool use_tensor_cores)
{
    if (sample_count <= 0) return;
    
    // Calculate launch configuration
    // 2 warps per block: 2 * ~35KB = ~70KB shared memory (union + double-buffered weight tiles)
    // Down from ~86KB before optimizations — frees ~15KB for L1 cache on SM 8.9
    // Requires cudaFuncSetAttribute opt-in for extended shared memory (>48KB)
    constexpr int WARPS_PER_BLOCK = 2;
    constexpr int THREADS_PER_BLOCK = WARPS_PER_BLOCK * WARP_SIZE;
    constexpr int SAMPLES_PER_BLOCK = WARPS_PER_BLOCK * TC_BATCH_SIZE;
    
    int num_blocks = (sample_count + SAMPLES_PER_BLOCK - 1) / SAMPLES_PER_BLOCK;
    dim3 grid(num_blocks);
    dim3 block(THREADS_PER_BLOCK);
    
    // Shared memory: one BatchEvalWorkspace per warp
    size_t shared_mem_size = WARPS_PER_BLOCK * sizeof(BatchEvalWorkspace);
    
    // Branchless table lookup
    int cache_idx = cache_strategy & 0x3;
    int tc_idx = use_tensor_cores ? 1 : 0;
    
    dispatch_table::launchers[cache_idx][tc_idx](
        sample_coords, sample_values, sample_count,
        grid, block, shared_mem_size);
}

} // namespace batched_sampler

#endif // __CUDACC__