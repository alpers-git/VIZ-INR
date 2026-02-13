#pragma once
#include <cuda_runtime.h>
// surface_functions.h was removed in CUDA 13.0; surface_indirect_functions.h
// is the replacement (available since CUDA 9.2, so also fine on CUDA 12.6).
#include <surface_indirect_functions.h>

/**
 * @file sampler.cuh
 * @brief CRTP-based sampler hierarchy for INR evaluation
 * 
 * ARCHITECTURE:
 * 
 * Samplers are lightweight, GPU-resident objects that wrap INR model evaluation
 * with optional caching strategies. The cache strategy is determined at compile
 * time via CRTP - no runtime branching on strategy selection.
 * 
 * Sampler Types:
 * 
 * 1. DirectSampler<INRModel>
 *    - Direct INR evaluation with no caching
 *    - Zero overhead, used when cache is disabled
 * 
 * 2. LazySampler<INRModel>
 *    - Lazy evaluation with 3D voxel cache
 *    - Cache lookup first, INR fallback on miss
 * 
 * All samplers inherit from SamplerBase<Derived, INRModel> via CRTP.
 * The Renderer creates the appropriate sampler type at initialization.
 * GPU kernels receive the sampler by value (lightweight, fits in registers).
 * 
 * USAGE:
 * 
 * Kernels should be templated on sampler type:
 * 
 *   template<typename Sampler>
 *   __device__ float4 render_ray(Sampler sampler, const Ray& ray) {
 *       float val = sampler.sample(make_float4(x, y, z, t));
 *       ...
 *   }
 */

// ================================
// Cache Strategy Enum (Host-visible)
// ================================

/**
 * @brief Cache strategy selection enum
 * 
 * Used by host code to select which sampler type to instantiate.
 * The actual sampler type is determined at compile time based on
 * the render pipeline being used.
 */
enum class CacheStrategy : int {
    NONE = 0,           // Use DirectSampler
    LAZY = 1,           // Use LazySampler (spatial only)
    TSS = 2,            // Use TemporallyStochasticSampler (stochastic temporal refresh)
    ACCUMULATION = 3    // Use AccumulationSampler (probabilistic accumulation refinement)
};

// ================================
// Lazy Cache Memory Layout
// ================================

/**
 * @brief GPU-resident 3D voxel cache descriptor
 * 
 * This struct lives entirely on GPU and is passed by value to samplers.
 * Contains all information needed to read/write the 3D voxel cache.
 */
struct CacheMem {
    cudaSurfaceObject_t cache;  // 3D surface object for read/write
    uint3 dims;                 // Grid dimensions
    float3 bounds_min;          // World-space bounds min
    float3 bounds_max;          // World-space bounds max
    
#ifdef __CUDACC__
    // Convert world coordinates to grid indices
    __device__ __forceinline__ int3 worldToGrid(float3 world_pos) const {
        float3 normalized = make_float3(
            (world_pos.x - bounds_min.x) / (bounds_max.x - bounds_min.x),
            (world_pos.y - bounds_min.y) / (bounds_max.y - bounds_min.y),
            (world_pos.z - bounds_min.z) / (bounds_max.z - bounds_min.z)
        );
        return make_int3(
            __float2int_rd(normalized.x * dims.x),
            __float2int_rd(normalized.y * dims.y),
            __float2int_rd(normalized.z * dims.z)
        );
    }
    
    // Check if grid index is valid
    __device__ __forceinline__ bool isValidIndex(int3 idx) const {
        return idx.x >= 0 && idx.x < (int)dims.x &&
               idx.y >= 0 && idx.y < (int)dims.y &&
               idx.z >= 0 && idx.z < (int)dims.z;
    }
    
    // Read value from cache (returns NaN if not cached)
    __device__ __forceinline__ float read(int3 idx) const {
        float val;
        surf3Dread(&val, cache, idx.x * sizeof(float), idx.y, idx.z);
        return val;
    }
    
    // Write value to cache
    __device__ __forceinline__ void write(int3 idx, float value) const {
        surf3Dwrite(value, cache, idx.x * sizeof(float), idx.y, idx.z);
    }
    
    // Get cached value or return false if not cached (value is NaN)
    __device__ __forceinline__ bool get(float3 world_pos, float& value) const {
        int3 idx = worldToGrid(world_pos);
        if (!isValidIndex(idx)) return false;
        
        float cached = read(idx);
        if (!isnan(cached)) {
            value = cached;
            return true;
        }
        return false;
    }
    
    // Store value in cache
    __device__ __forceinline__ void set(float3 world_pos, float value) const {
        int3 idx = worldToGrid(world_pos);
        if (isValidIndex(idx)) {
            write(idx, value);
        }
    }
#endif // __CUDACC__
};

// ================================
// Temporal Cache Memory Layout (float2: value, time)
// ================================

/**
 * @brief GPU-resident 3D voxel cache with temporal tracking
 * 
 * Stores (value, time_cached) per voxel for stochastic temporal refresh.
 * Uses float2 surface storage - x = scalar value, y = time when cached.
 * NaN in x component indicates uncached voxel.
 */
struct TemporalCacheMem {
    cudaSurfaceObject_t cache;  // 3D surface object (float2 per voxel)
    uint3 dims;                 // Grid dimensions
    float3 bounds_min;          // World-space bounds min
    float3 bounds_max;          // World-space bounds max
    float temporal_sensitivity; // Controls refresh probability (higher = more aggressive refresh)
    
#ifdef __CUDACC__
    // Convert world coordinates to grid indices
    __device__ __forceinline__ int3 worldToGrid(float3 world_pos) const {
        float3 normalized = make_float3(
            (world_pos.x - bounds_min.x) / (bounds_max.x - bounds_min.x),
            (world_pos.y - bounds_min.y) / (bounds_max.y - bounds_min.y),
            (world_pos.z - bounds_min.z) / (bounds_max.z - bounds_min.z)
        );
        return make_int3(
            __float2int_rd(normalized.x * dims.x),
            __float2int_rd(normalized.y * dims.y),
            __float2int_rd(normalized.z * dims.z)
        );
    }
    
    // Check if grid index is valid
    __device__ __forceinline__ bool isValidIndex(int3 idx) const {
        return idx.x >= 0 && idx.x < (int)dims.x &&
               idx.y >= 0 && idx.y < (int)dims.y &&
               idx.z >= 0 && idx.z < (int)dims.z;
    }
    
    // Read (value, time) from cache
    __device__ __forceinline__ float2 read(int3 idx) const {
        float2 val;
        surf3Dread(&val, cache, idx.x * sizeof(float2), idx.y, idx.z);
        return val;
    }
    
    // Write (value, time) to cache
    __device__ __forceinline__ void write(int3 idx, float2 value_time) const {
        surf3Dwrite(value_time, cache, idx.x * sizeof(float2), idx.y, idx.z);
    }
    
    // Get cached (value, time) or return false if not cached
    __device__ __forceinline__ bool get(float3 world_pos, float& value, float& cached_time) const {
        int3 idx = worldToGrid(world_pos);
        if (!isValidIndex(idx)) return false;
        
        float2 cached = read(idx);
        if (!isnan(cached.x)) {
            value = cached.x;
            cached_time = cached.y;
            return true;
        }
        return false;
    }
    
    // Store (value, time) in cache
    __device__ __forceinline__ void set(float3 world_pos, float value, float time) const {
        int3 idx = worldToGrid(world_pos);
        if (isValidIndex(idx)) {
            write(idx, make_float2(value, time));
        }
    }
#endif // __CUDACC__
};

// ================================
// Accumulation Cache Memory Layout (float, uint: value_sum, count)
// ================================

/**
 * @brief GPU-resident 3D voxel cache with accumulation counters
 * 
 * Stores accumulated value sum and sample count per voxel for 
 * progressive refinement. Uses two surface objects:
 * - cache: float per voxel (accumulated sum)
 * - counters: uint per voxel (sample count)
 * 
 * Mean value = cache / counters
 * Stochastically queries INR with given probability to refine estimates.
 */
struct AccumulationCacheMem {
    cudaSurfaceObject_t value_cache;    // Accumulated sum per voxel (float)
    cudaSurfaceObject_t counter_cache;  // Sample count per voxel (uint)
    uint3 dims;                          // Grid dimensions
    float3 bounds_min;                   // World-space bounds min
    float3 bounds_max;                   // World-space bounds max
    float accumulation_probability;     // Probability of refining on cache hit (0-1)
    
#ifdef __CUDACC__
    // Convert world coordinates to grid indices
    __device__ __forceinline__ int3 worldToGrid(float3 world_pos) const {
        float3 normalized = make_float3(
            (world_pos.x - bounds_min.x) / (bounds_max.x - bounds_min.x),
            (world_pos.y - bounds_min.y) / (bounds_max.y - bounds_min.y),
            (world_pos.z - bounds_min.z) / (bounds_max.z - bounds_min.z)
        );
        return make_int3(
            __float2int_rd(normalized.x * dims.x),
            __float2int_rd(normalized.y * dims.y),
            __float2int_rd(normalized.z * dims.z)
        );
    }
    
    // Check if grid index is valid
    __device__ __forceinline__ bool isValidIndex(int3 idx) const {
        return idx.x >= 0 && idx.x < (int)dims.x &&
               idx.y >= 0 && idx.y < (int)dims.y &&
               idx.z >= 0 && idx.z < (int)dims.z;
    }
    
    // Read accumulated sum from cache
    __device__ __forceinline__ float readValue(int3 idx) const {
        float val;
        surf3Dread(&val, value_cache, idx.x * sizeof(float), idx.y, idx.z);
        return val;
    }
    
    // Read counter from cache
    __device__ __forceinline__ unsigned int readCounter(int3 idx) const {
        unsigned int cnt;
        surf3Dread(&cnt, counter_cache, idx.x * sizeof(unsigned int), idx.y, idx.z);
        return cnt;
    }
    
    // Write accumulated sum to cache
    __device__ __forceinline__ void writeValue(int3 idx, float value) const {
        surf3Dwrite(value, value_cache, idx.x * sizeof(float), idx.y, idx.z);
    }
    
    // Write counter to cache
    __device__ __forceinline__ void writeCounter(int3 idx, unsigned int count) const {
        surf3Dwrite(count, counter_cache, idx.x * sizeof(unsigned int), idx.y, idx.z);
    }
    
    // Get cached mean value and sample count
    __device__ __forceinline__ bool get(float3 world_pos, float& mean_value, unsigned int& count) const {
        int3 idx = worldToGrid(world_pos);
        if (!isValidIndex(idx)) return false;
        
        float sum = readValue(idx);
        unsigned int cnt = readCounter(idx);
        
        // If count is 0, value is uninitialized (NaN)
        if (cnt == 0) return false;
        
        mean_value = sum / (float)cnt;
        count = cnt;
        return true;
    }
    
    // Accumulate a new sample into the cache
    __device__ __forceinline__ void accumulate(float3 world_pos, float new_value) const {
        int3 idx = worldToGrid(world_pos);
        if (!isValidIndex(idx)) return;
        
        float old_sum = readValue(idx);
        unsigned int old_count = readCounter(idx);
        
        // If uninitialized, start fresh
        if (old_count == 0) {
            writeValue(idx, new_value);
            writeCounter(idx, 1u);
        } else {
            // Accumulate: new_sum = old_sum + new_value, new_count = old_count + 1
            writeValue(idx, old_sum + new_value);
            writeCounter(idx, old_count + 1u);
        }
    }
#endif // __CUDACC__
};

#ifdef __CUDACC__

// ================================
// CRTP Sampler Base
// ================================

/**
 * @brief CRTP base class for all samplers
 * 
 * Provides static polymorphism for sample() method.
 * Derived classes must implement sample_impl(float4 coord).
 */
template<typename Derived, typename INRModel>
class SamplerBase {
protected:
    const INRModel* model_;
    
public:
    __device__ __forceinline__ SamplerBase(const INRModel* model) 
        : model_(model) {}
    
    /**
     * @brief Sample the INR at the given coordinates
     * @param coord 4D coordinate (x, y, z, t)
     * @return Scalar value at coordinate
     */
    __device__ __forceinline__ float sample(float4 coord) {
        return static_cast<Derived*>(this)->sample_impl(coord);
    }
    
    /**
     * @brief Get the underlying INR model
     */
    __device__ __forceinline__ const INRModel* getModel() const {
        return model_;
    }
};

// ================================
// Direct Sampler (No Cache)
// ================================

/**
 * @brief Direct INR evaluation sampler
 * 
 * Evaluates the INR model directly with zero caching overhead.
 * Use when cache is disabled or for operations that shouldn't cache.
 */
template<typename INRModel>
class DirectSampler : public SamplerBase<DirectSampler<INRModel>, INRModel> {
    using Base = SamplerBase<DirectSampler<INRModel>, INRModel>;
    
public:
    __device__ __forceinline__ DirectSampler(const INRModel* model)
        : Base(model) {}
    
    __device__ __forceinline__ float sample_impl(float4 coord) {
        return Base::model_->evaluate(coord);
    }
};

// ================================
// Lazy Sampler (Cached)
// ================================

/**
 * @brief Lazy-evaluated INR sampler with voxel cache
 * 
 * Uses a 3D voxel cache for lazy evaluation during rendering.
 * On cache hit, returns cached value. On miss, evaluates INR and stores result.
 * 
 * The cache memory is carried by value (fits in registers) and set once
 * at sampler construction - no per-sample pointer lookups.
 */
template<typename INRModel>
class LazySampler : public SamplerBase<LazySampler<INRModel>, INRModel> {
    using Base = SamplerBase<LazySampler<INRModel>, INRModel>;
    
    CacheMem cache_;
    
public:
    /**
     * @brief Construct sampler with INR model and cache descriptor
     * @param model Pointer to INR model on device
     * @param cache Cache memory descriptor (copied by value)
     */
    __device__ __forceinline__ LazySampler(const INRModel* model, CacheMem cache)
        : Base(model), cache_(cache) {}
    
    __device__ __forceinline__ float sample_impl(float4 coord) {
        float3 world_pos = make_float3(coord.x, coord.y, coord.z);
        
        // Check cache first
        float cached;
        if (cache_.cache && cache_.get(world_pos, cached)) {
            return cached;  // Cache hit
        }
        
        // Cache miss - evaluate INR
        const float result = Base::model_->evaluate(coord);
        
        // Store in cache for future samples
        if (cache_.cache) {
            cache_.set(world_pos, result);
        }
        
        return result;
    }
    
    /**
     * @brief Get the cache descriptor
     */
    __device__ __forceinline__ const CacheMem& getCache() const {
        return cache_;
    }
};

// ================================
// Temporally Stochastic Sampler (TSS)
// ================================

/**
 * @brief Temporally-aware sampler with stochastic refresh
 * 
 * Stores (value, time_cached) per voxel. On cache hit:
 * - If query_time == cached_time (or Δt == 0), return cached value directly
 * - Otherwise, stochastically decide to refresh based on |Δt|
 * 
 * Refresh probability: P = clamp(temporal_sensitivity * |Δt|, 0, 1)
 * 
 * This gives unbiased results in expectation while benefiting from
 * temporal coherence. Static scenes (Δt == 0) get full cache benefit.
 */
template<typename INRModel>
class TemporallyStochasticSampler : public SamplerBase<TemporallyStochasticSampler<INRModel>, INRModel> {
    using Base = SamplerBase<TemporallyStochasticSampler<INRModel>, INRModel>;
    
    TemporalCacheMem cache_;
    unsigned int seed_;  // Per-sampler RNG state
    
    // Simple LCG random for refresh decisions
    __device__ __forceinline__ float randf() {
        seed_ = seed_ * 1664525u + 1013904223u;
        return float(seed_) * (1.0f / 4294967296.0f);
    }
    
public:
    /**
     * @brief Construct temporally stochastic sampler
     * @param model Pointer to INR model on device
     * @param cache Temporal cache memory descriptor
     * @param seed Initial RNG seed (should vary per thread)
     */
    __device__ __forceinline__ TemporallyStochasticSampler(
        const INRModel* model, 
        TemporalCacheMem cache,
        unsigned int seed)
        : Base(model), cache_(cache), seed_(seed) {}
    
    __device__ __forceinline__ float sample_impl(float4 coord) {
        float3 world_pos = make_float3(coord.x, coord.y, coord.z);
        const float query_time = coord.w;
        
        // Check cache
        float cached_value, cached_time;
        if (cache_.cache && cache_.get(world_pos, cached_value, cached_time)) {
            // Cache hit - decide if we should refresh
            const float delta_t = fabsf(query_time - cached_time);
            
            // If delta_t is zero (static scene), always use cache
            if (delta_t < 1e-6f) {
                return cached_value;
            }
            
            // Stochastic refresh based on temporal distance
            const float refresh_prob = fminf(cache_.temporal_sensitivity * delta_t, 1.0f);
            
            if (randf() >= refresh_prob) {
                // Keep cached value (no refresh)
                return cached_value;
            }
            // Fall through to re-evaluate and update cache
        }
        
        // Cache miss or stochastic refresh - evaluate INR
        const float result = Base::model_->evaluate(coord);
        
        // Store in cache with current time
        if (cache_.cache) {
            cache_.set(world_pos, result, query_time);
        }
        
        return result;
    }
    
    /**
     * @brief Get the cache descriptor
     */
    __device__ __forceinline__ const TemporalCacheMem& getCache() const {
        return cache_;
    }
};

// ================================
// Accumulation Sampler (Refinement Cache)
// ================================

/**
 * @brief Accumulation-based sampler with probabilistic refinement
 * 
 * Maintains running mean of sampled values per voxel using counters.
 * On cache hit:
 *   - With probability P, queries INR and accumulates result
 *   - With probability 1-P, returns cached mean directly
 * On cache miss:
 *   - Queries INR and initializes cache entry
 * 
 * This strategy improves estimates over time without strict coherence.
 * Higher probability = faster convergence, lower = more cache reuse.
 */
template<typename INRModel>
class AccumulationSampler : public SamplerBase<AccumulationSampler<INRModel>, INRModel> {
    using Base = SamplerBase<AccumulationSampler<INRModel>, INRModel>;
    
    AccumulationCacheMem cache_;
    unsigned int seed_;  // Per-sampler RNG state
    
    // Simple LCG random
    __device__ __forceinline__ float randf() {
        seed_ = seed_ * 1664525u + 1013904223u;
        return float(seed_) * (1.0f / 4294967296.0f);
    }
    
public:
    /**
     * @brief Construct accumulation sampler
     * @param model Pointer to INR model on device
     * @param cache Accumulation cache memory descriptor
     * @param seed Initial RNG seed (should vary per thread)
     */
    __device__ __forceinline__ AccumulationSampler(
        const INRModel* model, 
        AccumulationCacheMem cache,
        unsigned int seed)
        : Base(model), cache_(cache), seed_(seed) {}
    
    __device__ __forceinline__ float sample_impl(float4 coord) {
        float3 world_pos = make_float3(coord.x, coord.y, coord.z);
        
        // Early decision: will we refine this sample?
        // Check probability FIRST to avoid unnecessary cache reads
        bool will_refine = (randf() < cache_.accumulation_probability);
        
        if (!will_refine && cache_.value_cache) {
            // Only read cache when we're NOT going to refine
            float cached_mean;
            unsigned int count;
            if (cache_.get(world_pos, cached_mean, count)) {
                // Cache hit - return cached mean without INR query
                return cached_mean;
            }
        }
        
        // Cache miss or probabilistic refinement - evaluate INR
        const float result = Base::model_->evaluate(coord);
        
        // Accumulate into cache
        if (cache_.value_cache) {
            cache_.accumulate(world_pos, result);
        }
        
        return result;
    }
    
    /**
     * @brief Get the cache descriptor
     */
    __device__ __forceinline__ const AccumulationCacheMem& getCache() const {
        return cache_;
    }
};

// ================================
// Sampler Factory Functions
// ================================

/**
 * @brief Create a direct (non-cached) sampler
 */
template<typename INRModel>
__device__ __forceinline__ DirectSampler<INRModel> 
makeDirectSampler(const INRModel* model) {
    return DirectSampler<INRModel>(model);
}

/**
 * @brief Create a lazy-cached sampler
 */
template<typename INRModel>
__device__ __forceinline__ LazySampler<INRModel> 
makeLazySampler(const INRModel* model, CacheMem cache) {
    return LazySampler<INRModel>(model, cache);
}

/**
 * @brief Create a lazy-cached sampler from device pointer
 * 
 * Convenience function that reads CacheMem from device pointer.
 * Use when cache descriptor is stored in launch params.
 */
template<typename INRModel>
__device__ __forceinline__ LazySampler<INRModel> 
makeLazySampler(const INRModel* model, CacheMem* d_cache) {
    CacheMem cache;
    if (d_cache) {
        cache = *d_cache;  // Copy from device memory to registers
    } else {
        cache.cache = 0;
        cache.dims = make_uint3(0, 0, 0);
        cache.bounds_min = make_float3(0, 0, 0);
        cache.bounds_max = make_float3(0, 0, 0);
    }
    return LazySampler<INRModel>(model, cache);
}

/**
 * @brief Create a temporally stochastic sampler (TSS)
 */
template<typename INRModel>
__device__ __forceinline__ TemporallyStochasticSampler<INRModel> 
makeTSSSampler(const INRModel* model, TemporalCacheMem cache, unsigned int seed) {
    return TemporallyStochasticSampler<INRModel>(model, cache, seed);
}

/**
 * @brief Create a temporally stochastic sampler from device pointer
 * 
 * Convenience function that reads TemporalCacheMem from device pointer.
 * Use when cache descriptor is stored in launch params.
 */
template<typename INRModel>
__device__ __forceinline__ TemporallyStochasticSampler<INRModel> 
makeTSSSampler(const INRModel* model, TemporalCacheMem* d_cache, unsigned int seed) {
    TemporalCacheMem cache;
    if (d_cache) {
        cache = *d_cache;  // Copy from device memory to registers
    } else {
        cache.cache = 0;
        cache.dims = make_uint3(0, 0, 0);
        cache.bounds_min = make_float3(0, 0, 0);
        cache.bounds_max = make_float3(0, 0, 0);
        cache.temporal_sensitivity = 1.0f;
    }
    return TemporallyStochasticSampler<INRModel>(model, cache, seed);
}

/**
 * @brief Create an accumulation sampler
 */
template<typename INRModel>
__device__ __forceinline__ AccumulationSampler<INRModel> 
makeAccumulationSampler(const INRModel* model, AccumulationCacheMem cache, unsigned int seed) {
    return AccumulationSampler<INRModel>(model, cache, seed);
}

/**
 * @brief Create an accumulation sampler from device pointer
 * 
 * Convenience function that reads AccumulationCacheMem from device pointer.
 * Use when cache descriptor is stored in launch params.
 */
template<typename INRModel>
__device__ __forceinline__ AccumulationSampler<INRModel> 
makeAccumulationSampler(const INRModel* model, AccumulationCacheMem* d_cache, unsigned int seed) {
    AccumulationCacheMem cache;
    if (d_cache) {
        cache = *d_cache;  // Copy from device memory to registers
    } else {
        cache.value_cache = 0;
        cache.counter_cache = 0;
        cache.dims = make_uint3(0, 0, 0);
        cache.bounds_min = make_float3(0, 0, 0);
        cache.bounds_max = make_float3(0, 0, 0);
        cache.accumulation_probability = 0.5f;
    }
    return AccumulationSampler<INRModel>(model, cache, seed);
}

#endif // __CUDACC__
