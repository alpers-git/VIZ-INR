#pragma once
#include <cuda_runtime.h>
#include <surface_functions.h>

// ================================
// Cache Strategy Enum (visible to both host and device)
// ================================
enum class CacheStrategy : int {
    NONE = 0,     // Direct INR evaluation, no caching
    SURFACE = 1   // 3D surface texture cache (gradual resampling)
};


// ================================
// Surface-based 3D texture cache
// Gradually resamples the volume to a uniform grid during rendering
// ================================
struct SurfaceCache {
    cudaSurfaceObject_t surface;  // 3D surface object for read/write
    uint3 dims;                   // Grid dimensions
    float3 bounds_min;            // World-space bounds min
    float3 bounds_max;            // World-space bounds max
    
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
        surf3Dread(&val, surface, idx.x * sizeof(float), idx.y, idx.z);
        return val;
    }
    
    // Write value to cache
    __device__ __forceinline__ void write(int3 idx, float value) {
        surf3Dwrite(value, surface, idx.x * sizeof(float), idx.y, idx.z);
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
    __device__ __forceinline__ void set(float3 world_pos, float value) {
        int3 idx = worldToGrid(world_pos);
        if (isValidIndex(idx)) {
            write(idx, value);
        }
    }
#endif // __CUDACC__
};

#ifdef __CUDACC__
// ================================
// Samplers (CUDA device code only)
// ================================

// Direct sampler - no caching, evaluates INR directly
template <typename INRType>
class DirectSampler {
    const INRType* inrModel;

public:
    __device__ __forceinline__ DirectSampler(const INRType* inr)
        : inrModel(inr) {}

    __device__ __forceinline__ float sample(float4 coord) {
        return inrModel->evaluate(coord);
    }
};

// Surface cache sampler - uses 3D surface texture for gradual resampling
template <typename INRType>
class SurfaceCacheSampler {
    const INRType* inrModel;
    SurfaceCache* cache;

public:
    __device__ __forceinline__ SurfaceCacheSampler(const INRType* inr, SurfaceCache* c)
        : inrModel(inr), cache(c) {}

    __device__ __forceinline__ float sample(float4 coord) {
        float3 world_pos = make_float3(coord.x, coord.y, coord.z);
        
        // Check if value is in cache
        float cached;
        if (cache && cache->surface && cache->get(world_pos, cached)) {
            return cached;  // Hit - use cached value
        }
        
        // Miss - evaluate INR and store in cache
        const float result = inrModel->evaluate(coord);
        if (cache && cache->surface) {
            cache->set(world_pos, result);
        }
        return result;
    }
};

// Unified Sampler that selects strategy at runtime
template <typename INRType>
class Sampler {
    const INRType* inrModel;
    SurfaceCache* surfaceCache;
    CacheStrategy strategy;

public:
    __device__ __forceinline__ Sampler(const INRType* inr, SurfaceCache* sc, CacheStrategy strat)
        : inrModel(inr), surfaceCache(sc), strategy(strat) {}
    
    // Convenience constructor - no cache
    __device__ __forceinline__ Sampler(const INRType* inr)
        : inrModel(inr), surfaceCache(nullptr),
          strategy(CacheStrategy::NONE) {}

    __device__ __forceinline__ float sample(float4 coord) {
        if (strategy == CacheStrategy::NONE || !surfaceCache || !surfaceCache->surface) {
            return inrModel->evaluate(coord);
        }
        
        // SURFACE strategy
        float3 world_pos = make_float3(coord.x, coord.y, coord.z);
        float cached;
        if (surfaceCache->get(world_pos, cached)) {
            return cached;  // Cache hit
        }
        const float result = inrModel->evaluate(coord);
        surfaceCache->set(world_pos, result);  // Cache miss - store result
        return result;
    }
};

#endif // __CUDACC__
