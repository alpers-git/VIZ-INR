#pragma once

#include <cuda_runtime.h>
#include "launchParameters.h"
#include "INR/fcnn_model.cuh"  // for neural::FCNNModelDevice (DefaultINRModel)

/**
 * @file renderer_device_helpers.cuh
 * @brief Shared constants, typedefs, and __device__ helper functions used by
 *        multiple renderer translation units (renderer.cu, renderer_std.cu).
 *
 * Functions are __forceinline__ so each TU compiles its own copy without
 * generating an external device symbol.
 *
 * Requires: __constant__ LaunchParameters launchParams  to be visible (defined or
 * declared extern) in the including TU.
 */

// Light-marker visual constants (used by render_kernel, wavefront finalize, etc.)
constexpr float kLightMarkerRadius  = 0.05f;
constexpr float kLightMarkerColorR  = 1.0f;
constexpr float kLightMarkerColorG  = 0.95f;
constexpr float kLightMarkerColorB  = 0.85f;

// Default scalar INR model alias (shared by both renderer TUs)
using DefaultINRModel = neural::FCNNModelDevice;

__device__ __forceinline__ float4 applyTransferFunction(float val)
{
    return launchParams.transferFunction->map(val);
}

__device__ __forceinline__ float randf(unsigned int &seed)
{
    constexpr unsigned int PHILOX_M0 = 0xD2511F53u;
    constexpr unsigned int PHILOX_M1 = 0xCD9E8D57u;

    unsigned int s0 = seed;
    unsigned int s1 = seed >> 16;

    unsigned int hi = __umulhi(s0, PHILOX_M0);
    unsigned int lo = s0 * PHILOX_M1;
    s0 = hi ^ s1;
    s1 = lo;

    seed = (s0 << 16) ^ s1;
    seed = (seed * 1664525u) + 1013904223u;

    return float(s0) * (1.0f / 4294967296.0f);
}

__device__ __forceinline__ float length_f3(float3 v)
{
    return sqrtf(v.x * v.x + v.y * v.y + v.z * v.z);
}

__device__ __forceinline__ void calculateAttenuation(float4 &color, bool shadow_hit)
{
    float intensity = launchParams.pointLightIntensity;
    float ambient   = launchParams.ambientTerm;

    if (!shadow_hit) {
        color.x = (1.f - ambient) * intensity * color.x + ambient;
        color.y = (1.f - ambient) * intensity * color.y + ambient;
        color.z = (1.f - ambient) * intensity * color.z + ambient;
    } else {
        color.x *= ambient * intensity;
        color.y *= ambient * intensity;
        color.z *= ambient * intensity;
    }
}
