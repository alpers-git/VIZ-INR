#pragma once
#include <cuda_runtime.h>

// ================================
// Cache Strategy Enum (visible to both host and device)
// ================================
enum class CacheStrategy : int {
    NONE = 0,  // Direct INR evaluation, no caching
    HASH = 1   // Hash-based spatial cache
};

// ================================
// Cache structures (visible to both host and device)
// ================================

// Cache entry: 24 bytes (16 + 4 + 4)
struct GlobalCacheEntry {
    float4 coord;  // 4D coordinate (x, y, z, t)
    float  value;  // Cached INR evaluation result
    int    valid;  // 1 = valid, 0 = invalid
};

// Global spatial cache with hash-based lookup
struct GlobalCache {
    GlobalCacheEntry* entries;
    int capacity;
    
#ifdef __CUDACC__
    // ================================
    // Device-only methods
    // ================================
    
    // Compile-time constant for linear probing distance
    static constexpr int PROBE_DISTANCE = 4;
    
    // Optimized hash: quantize coords and use MurmurHash3 finalizer
    __device__ __forceinline__ unsigned int hash(float4 coord) const {
        // Quantize to integer grid (1000x scale = 0.001 resolution)
        int ix = __float2int_rn(coord.x * 1000.0f);
        int iy = __float2int_rn(coord.y * 1000.0f);
        int iz = __float2int_rn(coord.z * 1000.0f);
        int iw = __float2int_rn(coord.w * 1000.0f);
        
        // Combine using FNV-1a
        unsigned int h = 2166136261u;
        h = (h ^ ix) * 16777619u;
        h = (h ^ iy) * 16777619u;
        h = (h ^ iz) * 16777619u;
        h = (h ^ iw) * 16777619u;
        
        // MurmurHash3 finalizer for better distribution
        h ^= h >> 16;
        h *= 0x85ebca6bu;
        h ^= h >> 13;
        h *= 0xc2b2ae35u;
        h ^= h >> 16;
        
        return h % (unsigned int)capacity;
    }
    
    // Cache lookup with tolerance-based matching
    __device__ __forceinline__ bool get(float4 coord, float& value, float tolerance) const {
        const unsigned int slot = hash(coord);
        const float tol2 = tolerance * tolerance;
        
        // Linear probe nearby slots
        #pragma unroll
        for (int i = 0; i < PROBE_DISTANCE; i++) {
            const unsigned int idx = (slot + i) % capacity;
            const GlobalCacheEntry e = entries[idx];  // Coalesced read
            
            if (!e.valid) continue;
            
            // 4D distance check
            const float dx = e.coord.x - coord.x;
            const float dy = e.coord.y - coord.y;
            const float dz = e.coord.z - coord.z;
            const float dw = e.coord.w - coord.w;
            const float dist2 = dx*dx + dy*dy + dz*dz + dw*dw;
            
            if (dist2 < tol2) {
                value = e.value;
                return true;
            }
        }
        return false;
    }
    
    // Cache store at primary slot (simple replacement policy)
    __device__ __forceinline__ void set(float4 coord, float value) {
        const unsigned int slot = hash(coord);
        GlobalCacheEntry& e = entries[slot];
        e.coord = coord;
        e.value = value;
        e.valid = 1;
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
    __device__ __forceinline__ DirectSampler(const INRType* inr, GlobalCache* = nullptr)
        : inrModel(inr) {}

    __device__ __forceinline__ float sample(float4 coord, float = 0.0f) {
        return inrModel->evaluate(coord);
    }
};

// Hash cache sampler - uses global spatial hash cache
template <typename INRType>
class HashCacheSampler {
    const INRType* inrModel;
    GlobalCache* cache;

public:
    __device__ __forceinline__ HashCacheSampler(const INRType* inr, GlobalCache* c)
        : inrModel(inr), cache(c) {}

    __device__ __forceinline__ float sample(float4 coord, float cacheTolerance = 0.1f) {
        float cached;
        if (cache && cache->entries && cache->get(coord, cached, cacheTolerance)) {
            return cached;  // Hit
        }
        
        // Miss - evaluate and store
        const float result = inrModel->evaluate(coord);
        if (cache && cache->entries) {
            cache->set(coord, result);
        }
        return result;
    }
};

// Unified Sampler that selects strategy at runtime
// Use this when strategy is not known at compile time
template <typename INRType>
class Sampler {
    const INRType* inrModel;
    GlobalCache* cache;
    CacheStrategy strategy;

public:
    __device__ __forceinline__ Sampler(const INRType* inr, GlobalCache* c, CacheStrategy strat)
        : inrModel(inr), cache(c), strategy(strat) {}
    
    // Convenience constructor - auto-detect strategy based on cache availability
    __device__ __forceinline__ Sampler(const INRType* inr, GlobalCache* c = nullptr)
        : inrModel(inr), cache(c), 
          strategy((c && c->entries) ? CacheStrategy::HASH : CacheStrategy::NONE) {}

    __device__ __forceinline__ float sample(float4 coord, float cacheTolerance = 0.1f) {
        if (strategy == CacheStrategy::NONE) {
            return inrModel->evaluate(coord);
        }
        
        // HASH strategy
        float cached;
        if (cache->get(coord, cached, cacheTolerance)) {
            return cached;
        }
        
        const float result = inrModel->evaluate(coord);
        cache->set(coord, result);
        return result;
    }
};

#endif // __CUDACC__
