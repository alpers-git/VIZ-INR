#pragma once

#include "core/launch_parameters.h"

namespace renderer::launch::core {

void upload_launch_params(const LaunchParameters* params);

// Reproject ray-budget state (divergence + skip countdown) on camera change.
// Reads reprojWorldPos + old buffers, writes to back-buffers; caller swaps.
void launch_reproj_budget(
    const float4* reprojWorldPos,
    float* divergenceIn,
    float* divergenceOut,
    unsigned char* skipIn,
    unsigned char* skipOut,
    int width,
    int height);

// Build a 256-bin histogram from validly-reprojected divergence only.
// Pixels where reprojWorldPos.w <= 0 (background / disoccluded) are excluded
// so they don't overwhelm the threshold with their default 1.0 divergence.
void launch_histogram_from_divergence(
    const float* divergence,
    const float4* reprojWorldPos,
    unsigned int* histogram,
    int pixelCount);

} // namespace renderer::launch::core