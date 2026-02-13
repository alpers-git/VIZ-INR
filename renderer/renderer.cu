/**
 * @file renderer.cu
 * @brief LaunchParameters constant memory definition and upload.
 *
 * Minimal translation unit: defines the __constant__ LaunchParameters
 * shared by all other .cu files via nvlink (CUDA_SEPARABLE_COMPILATION).
 *
 * Heavy code has been split into dedicated TUs that compile in parallel:
 *   renderer_tc.cu    — WMMA/tensor-core batched evaluation (includes mma.h)
 *   renderer_sort.cu  — CUB radix sort for Morton-code spatial coherence
 *   renderer_wavefront.cu / renderer_multiwave.cu — traversal kernels
 *   renderer_std.cu   — standard (non-wavefront) rendering kernels
 */

#include <cuda_runtime.h>
#include "launchParameters.h"

// launchParams is DEFINED here; other .cu files declare it extern.
__constant__ LaunchParameters launchParams;

//=============================================================================
// UPLOAD LAUNCH PARAMS  (must live here — launchParams is defined in this TU)
//=============================================================================

extern "C" void upload_launch_params(const LaunchParameters *params)
{
    cudaMemcpyToSymbol(launchParams, params, sizeof(LaunchParameters));
}
