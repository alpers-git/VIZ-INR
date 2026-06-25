#pragma once

#include <cuda_runtime.h>
#include "sampler.cuh"
#include "core/launch_parameters.h"
#include "inr/fcnn_model.cuh"
#include "inr/fcnn_model_tc.cuh"
#include "inr/siren_model.cuh"
#include "inr/siren_model_tc.cuh"
#include "inr/coordnet_model.cuh"
#include "inr/coordnet_model_tc.cuh"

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

// CoordNet variant: same miss-compaction header but a larger TC workspace
// (CoordNetTCSharedMemory ~34 KB vs TCSharedMemory ~22 KB).  Launch sites that
// dispatch CoordNet on tensor cores must size dynamic shared memory to this.
struct CoordNetBatchEvalWorkspace {
    float4 miss_coords[TC_BATCH_SIZE];
    float miss_values[TC_BATCH_SIZE];
    int miss_indices[TC_BATCH_SIZE];
    CoordNetTCSharedMemory tc_smem;
};

// ============================================================================
// CACHE STRATEGY TAGS
// ============================================================================

// Compile-time tags for cache strategy dispatch
struct NoCacheTag {};
struct LazyCacheTag {};
struct TSSCacheTag {};
struct AccumulationCacheTag {};
struct ReservoirCacheTag {};

// Map CacheStrategy enum to tag type
template<CacheStrategy S> struct CacheTagFor;
template<> struct CacheTagFor<CacheStrategy::NONE>        { using type = NoCacheTag; };
template<> struct CacheTagFor<CacheStrategy::LAZY>        { using type = LazyCacheTag; };
template<> struct CacheTagFor<CacheStrategy::TSS>         { using type = TSSCacheTag; };
template<> struct CacheTagFor<CacheStrategy::ACCUMULATION>{ using type = AccumulationCacheTag; };
template<> struct CacheTagFor<CacheStrategy::RESTIR>      { using type = ReservoirCacheTag; };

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

// ----------------------------------------------------------------------------
// ReSTIR Reservoir cache_lookup / cache_update
// ----------------------------------------------------------------------------

/**
 * @brief Check reservoir cache for a coordinate.
 *
 * Returns true (cache hit) when the voxel has a valid reservoir sample AND
 * the stochastic refresh decision says "reuse".  Returns false (miss) when:
 *   - Voxel is empty (M == 0), or
 *   - rand() < refresh_probability (force WRS update).
 *
 * On a hit, cached_value is set to the reservoir's representative sample.
 */
__device__ __forceinline__ bool cache_lookup(
    ReservoirCacheTag,
    float4 coord,
    float& cached_value,
    void* cache_ptr,
    unsigned int seed)
{
    if (!cache_ptr) return false;
    ReservoirCacheMem* cache = reinterpret_cast<ReservoirCacheMem*>(cache_ptr);
    float3 world_pos = make_float3(coord.x, coord.y, coord.z);

    int3 idx = cache->worldToGrid(world_pos);
    if (!cache->isValidIndex(idx)) return false;

    float4 reservoir = cache->read(idx);
    if (!cache->hasValidSample(reservoir, coord.w)) return false;  // Empty or stale voxel

    // Stochastic refresh: compute per-lane random with the provided seed
    seed = seed * 1664525u + 1013904223u;
    float rand_val = float(seed) * (1.0f / 4294967296.0f);
    if (rand_val < cache->refresh_probability) return false;  // Force WRS update

    cached_value = reservoir.x;
    return true;
}

/**
 * @brief WRS-merge a newly evaluated INR value into the reservoir for this voxel.
 *
 * Derives the accept/reject random from the voxel index + value (deterministic
 * hash) to avoid needing an external RNG state.  Quality is sufficient for
 * reservoir selection purposes.
 */
__device__ __forceinline__ void cache_update(
    ReservoirCacheTag,
    float4 coord,
    float value,
    void* cache_ptr)
{
    if (!cache_ptr) return;
    ReservoirCacheMem* cache = reinterpret_cast<ReservoirCacheMem*>(cache_ptr);
    float3 world_pos = make_float3(coord.x, coord.y, coord.z);

    int3 idx = cache->worldToGrid(world_pos);
    if (!cache->isValidIndex(idx)) return;

    float4 reservoir = cache->read(idx);

    // Derive a pseudo-random accept/reject decision from position + value
    unsigned int h = __float_as_uint(value)
        ^ (unsigned int)(idx.x * 73856093)
        ^ (unsigned int)(idx.y * 19349669)
        ^ (unsigned int)(idx.z * 83492791);
    h = h * 1664525u + 1013904223u;
    float rand_u = float(h) * (1.0f / 4294967296.0f);

    float4 new_res = cache->wrsUpdate(reservoir, value, rand_u, coord.w);
    cache->write(idx, new_res);
}

// ============================================================================
// NON-INLINED EVALUATION WRAPPERS
// ============================================================================

/**
 * @brief Non-inlined wrapper around the full WMMA evaluation pipeline.
 *
 * Marked __noinline__ so ptxas compiles the heavy WMMA code ONCE and all
 * 4 cache-strategy kernel variants share the same compiled function.
 * Without this, the full 5-layer WMMA pipeline is duplicated 4 times in PTX,
 * multiplying ptxas optimization time by 4.
 *
 * Correctness: all 32 warp lanes always call this together (no divergence at
 * the call site in sample_batch_warp), so __syncwarp / WMMA convergence is preserved.
 */
__device__ __noinline__ static void do_evaluate_batch(
    const FCNNModelDeviceBatched* __restrict__ model,
    const float4* __restrict__ coords,
    float* __restrict__ values,
    TCSharedMemory& tc_smem,
    int batch_size,
    int lane)
{
    model->evaluate_batch(coords, values, tc_smem, batch_size, lane);
}

/// Non-inlined wrapper for the scalar fallback path (same reasoning: 4 duplicates -------- 1).
__device__ __noinline__ static float do_evaluate_scalar(
    const FCNNModelDevice* __restrict__ model,
    float4 coord)
{
    return model->evaluate(coord);
}

// --- SIREN parallels ------------------------------------------------------
// Separate non-inlined wrappers so each model's heavy code is compiled once
// and shared across all cache-strategy kernel variants (same trick as FCNN).
__device__ __noinline__ static void do_evaluate_batch_siren(
    const SIRENModelDeviceBatched* __restrict__ model,
    const float4* __restrict__ coords,
    float* __restrict__ values,
    TCSharedMemory& tc_smem,
    int batch_size,
    int lane)
{
    model->evaluate_batch(coords, values, tc_smem, batch_size, lane);
}

__device__ __noinline__ static float do_evaluate_scalar_siren(
    const SIRENModelDevice* __restrict__ model,
    float4 coord)
{
    return model->evaluate(coord);
}

// --- CoordNet parallels (scalar + WMMA batched) ---------------------------
__device__ __noinline__ static float do_evaluate_scalar_coordnet(
    const CoordNetModelDevice* __restrict__ model,
    float4 coord)
{
    return model->evaluate(coord);
}

__device__ __noinline__ static void do_evaluate_batch_coordnet(
    const CoordNetModelDeviceBatched* __restrict__ model,
    const float4* __restrict__ coords,
    float* __restrict__ values,
    CoordNetTCSharedMemory& tc_smem,
    int batch_size,
    int lane)
{
    // evaluate_batch's CRTP signature takes TCSharedMemory&; the backing storage
    // is actually CoordNetTCSharedMemory (larger), and evaluate_batch_impl
    // reinterprets it back, so this cast is the inverse and safe.
    model->evaluate_batch(coords, values,
                          reinterpret_cast<TCSharedMemory&>(tc_smem),
                          batch_size, lane);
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
    do_evaluate_batch(
        model,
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
            float evaluated = do_evaluate_scalar(model, coord);
            values[lane] = evaluated;
            cache_update(CacheTagType{}, coord, evaluated, cache_ptr);
        }
    }
}

// ============================================================================
// SIREN VARIANTS (parallel to FCNN versions above; identical control flow,
// only the model type and the do_evaluate_* dispatch differ).
// ============================================================================

template<typename CacheTagType>
__device__ void sample_batch_warp_siren(
    const float4* __restrict__ coords,
    float* __restrict__ values,
    int batch_size,
    const SIRENModelDeviceBatched* __restrict__ model,
    void* cache_ptr,
    BatchEvalWorkspace& workspace,
    int lane,
    unsigned int seed)
{
    float cached_value = 0.0f;
    bool has_sample = (lane < batch_size);
    bool cache_hit = false;
    float4 my_coord;

    if (has_sample) {
        my_coord = coords[lane];
        unsigned int lane_seed = seed ^ (lane * 0x9E3779B9u);
        cache_hit = cache_lookup(CacheTagType{}, my_coord, cached_value, cache_ptr, lane_seed);
    }

    unsigned int active_mask = __ballot_sync(0xFFFFFFFF, has_sample);
    unsigned int hit_mask    = __ballot_sync(0xFFFFFFFF, cache_hit);
    unsigned int miss_mask   = active_mask & (~hit_mask);
    int num_misses = popc_warp(miss_mask);

    if (num_misses == 0) {
        if (has_sample) values[lane] = cached_value;
        return;
    }

    int compact_idx;
    int total_misses = compact_misses(miss_mask, lane, compact_idx);

    bool is_miss = has_sample && !cache_hit;
    if (is_miss) {
        workspace.miss_coords[compact_idx]  = my_coord;
        workspace.miss_indices[compact_idx] = lane;
    }
    __syncwarp();

    do_evaluate_batch_siren(
        model,
        workspace.miss_coords,
        workspace.miss_values,
        workspace.tc_smem,
        total_misses,
        lane);

    __syncwarp();

    if (has_sample && cache_hit) values[lane] = cached_value;
    if (is_miss) {
        float evaluated = workspace.miss_values[compact_idx];
        values[lane] = evaluated;
        cache_update(CacheTagType{}, my_coord, evaluated, cache_ptr);
    }
    __syncwarp();
}

template<typename CacheTagType>
__device__ void sample_batch_scalar_siren(
    const float4* __restrict__ coords,
    float* __restrict__ values,
    int batch_size,
    const SIRENModelDevice* __restrict__ model,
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
            float evaluated = do_evaluate_scalar_siren(model, coord);
            values[lane] = evaluated;
            cache_update(CacheTagType{}, coord, evaluated, cache_ptr);
        }
    }
}

// CoordNet WMMA warp sampler (parallel to sample_batch_warp_siren; the only
// differences are the model type, the larger workspace, and the do_evaluate
// dispatch).
template<typename CacheTagType>
__device__ void sample_batch_warp_coordnet(
    const float4* __restrict__ coords,
    float* __restrict__ values,
    int batch_size,
    const CoordNetModelDeviceBatched* __restrict__ model,
    void* cache_ptr,
    CoordNetBatchEvalWorkspace& workspace,
    int lane,
    unsigned int seed)
{
    float cached_value = 0.0f;
    bool has_sample = (lane < batch_size);
    bool cache_hit = false;
    float4 my_coord;

    if (has_sample) {
        my_coord = coords[lane];
        unsigned int lane_seed = seed ^ (lane * 0x9E3779B9u);
        cache_hit = cache_lookup(CacheTagType{}, my_coord, cached_value, cache_ptr, lane_seed);
    }

    unsigned int active_mask = __ballot_sync(0xFFFFFFFF, has_sample);
    unsigned int hit_mask    = __ballot_sync(0xFFFFFFFF, cache_hit);
    unsigned int miss_mask   = active_mask & (~hit_mask);
    int num_misses = popc_warp(miss_mask);

    if (num_misses == 0) {
        if (has_sample) values[lane] = cached_value;
        return;
    }

    int compact_idx;
    int total_misses = compact_misses(miss_mask, lane, compact_idx);

    bool is_miss = has_sample && !cache_hit;
    if (is_miss) {
        workspace.miss_coords[compact_idx]  = my_coord;
        workspace.miss_indices[compact_idx] = lane;
    }
    __syncwarp();

    do_evaluate_batch_coordnet(
        model,
        workspace.miss_coords,
        workspace.miss_values,
        workspace.tc_smem,
        total_misses,
        lane);

    __syncwarp();

    if (has_sample && cache_hit) values[lane] = cached_value;
    if (is_miss) {
        float evaluated = workspace.miss_values[compact_idx];
        values[lane] = evaluated;
        cache_update(CacheTagType{}, my_coord, evaluated, cache_ptr);
    }
    __syncwarp();
}

// CoordNet scalar batch sampler (parallel to the SIREN/FCNN scalar versions).
template<typename CacheTagType>
__device__ void sample_batch_scalar_coordnet(
    const float4* __restrict__ coords,
    float* __restrict__ values,
    int batch_size,
    const CoordNetModelDevice* __restrict__ model,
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
            float evaluated = do_evaluate_scalar_coordnet(model, coord);
            values[lane] = evaluated;
            cache_update(CacheTagType{}, coord, evaluated, cache_ptr);
        }
    }
}

// ============================================================================
// UNIFIED BATCH EVALUATION KERNEL (single instantiation, runtime cache dispatch)
// ============================================================================

/**
 * @brief Unified batched INR evaluation kernel
 *
 * Single kernel entry point -------- cache strategy is dispatched at runtime via
 * a switch on the uniform cache_strategy argument.  This reduces cicc/ptxas
 * work from 4 kernel instantiations to 1, cutting compile time ~3--------4-----.
 *
 * TC vs scalar is also resolved at runtime by checking
 * launchParams.inrModelBatched (L1-cached constant memory, uniform read).
 *
 * The WMMA heavy-lifting is behind __noinline__ do_evaluate_batch (compiled
 * once), so the 4 switch arms only duplicate the lightweight cache glue.
 */
#ifndef BATCHED_SAMPLER_SKIP_KERNEL
// __launch_bounds__(maxThreadsPerBlock, minBlocksPerMultiprocessor)
// 64 threads = 2 warps/block.  minBlocks=2 tells ptxas to target -------64 regs/thread
// so 2 blocks (4 warps) can co-reside on an SM.  This keeps register pressure
// in check and avoids spills while maintaining the same occupancy.
__global__ __launch_bounds__(64, 2)
void batched_inr_evaluate_kernel(
    const float4* __restrict__ sample_coords,
    float* __restrict__ sample_values,
    int sample_count,
    int cache_strategy)
{
    // Runtime TC check -------- constant memory, uniform across warp
    const bool use_tc = (launchParams.inrModelBatched != nullptr);

    // Runtime cache pointer selection (uniform across grid)
    void* cache_ptr = nullptr;
    switch (cache_strategy) {
        case 1: cache_ptr = launchParams.surfaceCache; break;
        case 2: cache_ptr = launchParams.temporalCache; break;
        case 3: cache_ptr = launchParams.accumulationCache; break;
        case 4: cache_ptr = launchParams.reservoirCache; break;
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

    const float4* batch_coords = sample_coords + batch_start;
    float* batch_values = sample_values + batch_start;

    // Model-type uniform across grid (read once from constant memory).
    const int model_type = launchParams.inrModelType;
    const bool is_siren = (model_type == (int)INRModelType::SIREN_BATCHED
                        || model_type == (int)INRModelType::SIREN_SCALAR);
    const bool is_coordnet = (model_type == (int)INRModelType::COORDNET_SCALAR
                           || model_type == (int)INRModelType::COORDNET_BATCHED);

    if (is_coordnet && use_tc) {
        // CoordNet on tensor cores (WMMA on the 16-multiple ResBlocks).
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
        // CoordNet scalar fallback (no batched model loaded).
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
        // Tensor core path with batched evaluation (FCNN)
        BatchEvalWorkspace* workspace = reinterpret_cast<BatchEvalWorkspace*>(shared_mem) + warp_id;
        const FCNNModelDeviceBatched* model =
            reinterpret_cast<const FCNNModelDeviceBatched*>(launchParams.inrModelBatched);

        // Runtime cache dispatch -------- cache_strategy is a kernel arg (uniform),
        // so the switch causes zero warp divergence.
        switch (cache_strategy) {
            case 0:  sample_batch_warp<NoCacheTag>          (batch_coords, batch_values, batch_size, model, cache_ptr, *workspace, lane, warp_seed); break;
            case 1:  sample_batch_warp<LazyCacheTag>        (batch_coords, batch_values, batch_size, model, cache_ptr, *workspace, lane, warp_seed); break;
            case 2:  sample_batch_warp<TSSCacheTag>         (batch_coords, batch_values, batch_size, model, cache_ptr, *workspace, lane, warp_seed); break;
            case 3:  sample_batch_warp<AccumulationCacheTag>(batch_coords, batch_values, batch_size, model, cache_ptr, *workspace, lane, warp_seed); break;
            default: sample_batch_warp<ReservoirCacheTag>   (batch_coords, batch_values, batch_size, model, cache_ptr, *workspace, lane, warp_seed); break;
        }
    } else if (use_tc && is_siren) {
        // Tensor core path with batched evaluation (SIREN)
        BatchEvalWorkspace* workspace = reinterpret_cast<BatchEvalWorkspace*>(shared_mem) + warp_id;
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
        // Scalar fallback path (FCNN)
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
        // Scalar fallback path (SIREN)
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
}

// ============================================================================
// HOST LAUNCHER
// ============================================================================

/**
 * @brief Unified launcher for batched INR evaluation
 *
 * Launches the single batched_inr_evaluate_kernel directly -------- no dispatch
 * table or function-pointer indirection needed.
 *
 * @param sample_coords    Device pointer to coordinates
 * @param sample_values    Device pointer to output values
 * @param sample_count     Number of samples
 * @param cache_strategy   Cache strategy index (0-3)
 * @param use_tensor_cores Whether to allocate TC shared memory
 */
__host__ inline void launch_batched_inr_evaluate(
    const float4* sample_coords,
    float* sample_values,
    int sample_count,
    int cache_strategy,
    bool use_tensor_cores,
    bool is_coordnet = false)
{
    if (sample_count <= 0) return;

    // 2 warps per block: each block handles 2 ----- TC_BATCH_SIZE = 32 samples.
    // Each warp has its own independent BatchEvalWorkspace in shared memory.
    // With 2 warps/block at ~45 KB smem, 2 blocks/SM can co-reside -------- 4 warps/SM
    // on Ada (100 KB smem).  Compared to 1 warp/block ----- 4 blocks:
    //   - Same warp-level parallelism (4 warps/SM)
    //   - 2----- fewer block launches -------- lower scheduler overhead
    //   - Better L1 data sharing between sibling warps in the same block
    constexpr int WARPS_PER_BLOCK = 2;
    constexpr int THREADS_PER_BLOCK = WARPS_PER_BLOCK * WARP_SIZE;  // 64
    constexpr int SAMPLES_PER_BLOCK = WARPS_PER_BLOCK * TC_BATCH_SIZE;  // 32

    int num_blocks = (sample_count + SAMPLES_PER_BLOCK - 1) / SAMPLES_PER_BLOCK;

    // Shared memory: allocate per-warp workspace only when TC path is active.
    // Scalar path uses 0 shared memory; avoids over-reservation that would
    // reduce occupancy on non-TC launches.
    // CoordNet's TC workspace is larger (CoordNetTCSharedMemory ~34 KB/warp).
    size_t shared_mem_size = use_tensor_cores
        ? WARPS_PER_BLOCK * (is_coordnet ? sizeof(CoordNetBatchEvalWorkspace)
                                         : sizeof(BatchEvalWorkspace))
        : 0u;

    // On SM 8.0+, blocks using >48 KB dynamic shared memory require an explicit
    // opt-in.  Raise the per-kernel max on demand (grows if a larger model type
    // is launched later in the process).
    static size_t configured_smem = 0;
    if (shared_mem_size > configured_smem) {
        cudaFuncSetAttribute(
            batched_inr_evaluate_kernel,
            cudaFuncAttributeMaxDynamicSharedMemorySize,
            static_cast<int>(shared_mem_size));
        configured_smem = shared_mem_size;
    }

    batched_inr_evaluate_kernel<<<num_blocks, THREADS_PER_BLOCK, shared_mem_size>>>(
        sample_coords, sample_values, sample_count, cache_strategy & 0x7);
}

#endif // BATCHED_SAMPLER_SKIP_KERNEL

} // namespace batched_sampler

#endif // __CUDACC__