#ifndef RAY_CUH
#define RAY_CUH

#include <cuda_runtime.h>

/**
 * @brief Ray structure for ray tracing operations
 */
struct Ray {
    float3 origin;
    float3 direction;
    float2 range;
    float t;
    
    __host__ __device__ Ray() : origin({0.0f, 0.0f, 0.0f}), 
                                 direction({0.0f, 0.0f, 1.0f}), 
                                 range({0.0f, 1e10f}), 
                                 t(0.0f) {}
    
    __host__ __device__ Ray(float3 orig, float3 dir, float2 rng = {0.0f, 1e10f}) 
        : origin(orig), direction(dir), range(rng), t(0.0f) {}
};

struct RayPayload{
    float hitT;
    bool hit = false;
    float4 color;
};

#endif // RAY_CUH
