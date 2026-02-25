/**
 * @file launch_params.cu
 * @brief LaunchParameters constant-memory definition and upload entry point.
 */

#include <cuda_runtime.h>

#include "core/launch_parameters.h"
#include "launch/core_launch.h"

// Single definition shared across CUDA translation units via separable compilation.
__constant__ LaunchParameters launchParams;

void renderer::launch::core::upload_launch_params(const LaunchParameters* params) {
    cudaMemcpyToSymbol(launchParams, params, sizeof(LaunchParameters));
}
