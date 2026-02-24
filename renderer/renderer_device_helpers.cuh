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

/**
 * @brief Generate a high-quality per-pixel, per-frame RNG seed using TEA (Tiny Encryption Algorithm).
 *
 * XOR-ing a sequential frameID with pixel hashes produces only ~1 bit of
 * change between adjacent frames, creating correlated noise that shows up as
 * grid artifacts at macrocell boundaries. TEA (4 rounds) gives excellent
 * decorrelation both spatially and temporally.
 *
 * @param pixel_index  Linearised pixel index (y * width + x)
 * @param frame_id     Frame counter (incremented each frame)
 * @return A well-distributed 32-bit seed
 */
__device__ __forceinline__ unsigned int seed_tea(unsigned int pixel_index, unsigned int frame_id)
{
    unsigned int v0 = pixel_index;
    unsigned int v1 = frame_id;
    unsigned int s0 = 0u;

    // 4 rounds of TEA
    s0 += 0x9e3779b9u;
    v0 += ((v1 << 4) + 0xa341316cu) ^ (v1 + s0) ^ ((v1 >> 5) + 0xc8013ea4u);
    v1 += ((v0 << 4) + 0xad90777du) ^ (v0 + s0) ^ ((v0 >> 5) + 0x7e95761eu);

    s0 += 0x9e3779b9u;
    v0 += ((v1 << 4) + 0xa341316cu) ^ (v1 + s0) ^ ((v1 >> 5) + 0xc8013ea4u);
    v1 += ((v0 << 4) + 0xad90777du) ^ (v0 + s0) ^ ((v0 >> 5) + 0x7e95761eu);

    s0 += 0x9e3779b9u;
    v0 += ((v1 << 4) + 0xa341316cu) ^ (v1 + s0) ^ ((v1 >> 5) + 0xc8013ea4u);
    v1 += ((v0 << 4) + 0xad90777du) ^ (v0 + s0) ^ ((v0 >> 5) + 0x7e95761eu);

    s0 += 0x9e3779b9u;
    v0 += ((v1 << 4) + 0xa341316cu) ^ (v1 + s0) ^ ((v1 >> 5) + 0xc8013ea4u);
    v1 += ((v0 << 4) + 0xad90777du) ^ (v0 + s0) ^ ((v0 >> 5) + 0x7e95761eu);

    return v0;
}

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

//=============================================================================
// RAY BUDGET DIVERGENCE HELPERS
//=============================================================================

/// Number of histogram bins for divergence distribution (maps [0,1] → 256 bins)
constexpr int RAY_BUDGET_HISTOGRAM_BINS = 256;

/**
 * @brief Compute color divergence and contribute to histogram.
 *
 * Call BEFORE the accumulation blend so that finalColor is the raw new-frame
 * result and accumBuffer still holds the previous blended value.
 *
 * @param finalColor   The new frame's color for this pixel
 * @param ray_idx      Linear pixel index (y * width + x)
 * @return The computed divergence value [0,1]
 */
__device__ __forceinline__
float rayBudgetComputeDivergence(const float4& finalColor, int ray_idx)
{
    if (!launchParams.enableRayBudgeting ||
        !launchParams.rayBudgetDivergenceBuffer ||
        !launchParams.rayBudgetHistogram ||
        !launchParams.accumBuffer ||
        launchParams.accumID == 0)
        return 0.0f;

    float4 prev = launchParams.accumBuffer[ray_idx];
    float diff = (fabsf(finalColor.x - prev.x) +
                  fabsf(finalColor.y - prev.y) +
                  fabsf(finalColor.z - prev.z)) * (1.0f / 3.0f);
    diff = fminf(diff, 1.0f);

    // Store per-pixel divergence
    launchParams.rayBudgetDivergenceBuffer[ray_idx] = diff;

    // Contribute to histogram
    int bin = min(__float2int_rd(diff * RAY_BUDGET_HISTOGRAM_BINS), RAY_BUDGET_HISTOGRAM_BINS - 1);
    atomicAdd(&launchParams.rayBudgetHistogram[bin], 1u);

    return diff;
}

/**
 * @brief Assign skip countdown based on divergence vs threshold.
 *
 * Pixels above the threshold (most divergent) get skip=0 (render next frame).
 * Pixels below get a skip proportional to how far below they are, up to
 * rayBudgetMaxSkipFrames.
 *
 * Call AFTER the accumulation blend and divergence computation.
 *
 * @param ray_idx    Linear pixel index
 * @param divergence Per-pixel divergence computed by rayBudgetComputeDivergence
 */
__device__ __forceinline__
void rayBudgetAssignSkip(int ray_idx, float divergence)
{
    if (!launchParams.enableRayBudgeting || !launchParams.rayBudgetBuffer)
        return;

    float threshold = launchParams.rayBudgetDivergenceThreshold;
    unsigned int maxSkip = launchParams.rayBudgetMaxSkipFrames;
    // Ramp max skip with accumID so early frames aren't over-skipped
    maxSkip = min(maxSkip, launchParams.accumID / 4u);

    if (threshold <= 0.0f || divergence >= threshold) {
        // Above threshold → render next frame
        launchParams.rayBudgetBuffer[ray_idx] = 0;
    } else {
        // Below threshold → skip proportional to stability
        float ratio = 1.0f - (divergence / threshold);  // 0..1, higher = more stable
        unsigned int skip = (unsigned int)(ratio * maxSkip + 0.5f);
        skip = min(skip, maxSkip);
        launchParams.rayBudgetBuffer[ray_idx] = (unsigned char)skip;
    }
}
