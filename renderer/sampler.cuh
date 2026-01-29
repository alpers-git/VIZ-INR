#pragma once
#include <cuda_runtime.h>

// Enum for cache strategies
enum class CacheStrategy {
	None,
	LRU,
	LFU,
	Custom
};

// Sampler base class template
template <typename CacheType>
class Sampler {
public:
	CacheStrategy strategy;
	CacheType cache;

	// Constructor
	__host__ __device__ Sampler(CacheStrategy strat = CacheStrategy::None) : strategy(strat) {}

	// Setup cache (host/device)
	__host__ void setupCacheHost() {}
	__device__ void setupCacheDevice() {}

	// Query INR (host/device)
	__host__ float queryINRHost(/* params */) { return 0.0f; }
	__device__ float queryINRDevice(/* params */) { return 0.0f; }

	// Switch cache strategy
	__host__ __device__ void setStrategy(CacheStrategy strat) { strategy = strat; }
};
