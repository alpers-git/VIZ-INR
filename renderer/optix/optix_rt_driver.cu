/**
 * @file optix_rt_driver.cu
 * @brief Driver loop for the RT-core wavefront tracker.
 *
 * The collision test is merged into the OptiX raygen program (Phase 1 of
 * __raygen__rt_traverse), so this driver is a simple loop:
 *   init_rays → [optixTrace → sync → INR eval] → shadow → finalize
 */

#include <cuda_runtime.h>

#include "core/launch_parameters.h"
#include "wavefront/wavefront_types.cuh"
#include "accel/macrocell_grid.cuh"
#include "launch/wavefront_launch.h"
#include "wavefront/wavefront_tracking_api.h"
#include "optix/optix_rt_tracker.h"

// launchParams is DEFINED in core/launch_params.cu — declare extern here.
extern __constant__ LaunchParameters launchParams;

// Include device helpers (needs launchParams declared first)
#include "renderer_device_helpers.cuh"

//=============================================================================
// MAIN DRIVER: RT WAVEFRONT TRACKING
//=============================================================================

namespace renderer::launch::wavefront {

void launch_rt_wavefront_tracking(
    unsigned char* framebuffer,
    int width, int height,
    MacrocellGrid* grid,
    WavefrontBuffers* wavefront_buffers,
    int modelType,
    int cacheStrategy,
    bool enablePointLight,
    OptiXRTTracker* rt_tracker,
    const LaunchParameters& lp)
{
    if (!wavefront_buffers || !wavefront_buffers->d_ray_states || !rt_tracker)
        return;

    TraversalState* ray_states = reinterpret_cast<TraversalState*>(wavefront_buffers->d_ray_states);
    int* active_ray_count = reinterpret_cast<int*>(wavefront_buffers->d_active_ray_count);
    float4* sample_coords = reinterpret_cast<float4*>(wavefront_buffers->d_sample_coords);
    int* sample_ray_indices = reinterpret_cast<int*>(wavefront_buffers->d_sample_ray_indices);
    int* sample_count_ptr = reinterpret_cast<int*>(wavefront_buffers->d_sample_count);

    const int total_rays = width * height;

    // Stage 0: Initialize all ray states (reuse existing init kernel)
    launch_wavefront_init_rays(ray_states, active_ray_count, width, height, grid);

    // Main rendering loop
    int iteration = 0;
    while (iteration < WAVEFRONT_MAX_ITERATIONS) {
        iteration++;

        // Reset sample counter
        wavefront_buffers->resetSampleCounter();

        // OptiX trace (2D launch over all pixels; raygen skips inactive rays)
        rt_tracker->trace(
            ray_states, sample_coords, sample_ray_indices,
            sample_count_ptr, wavefront_buffers->wavefront_capacity,
            width, height, lp, grid
        );

        // D2H sync
        wavefront_buffers->syncSampleCount();
        int sample_count = wavefront_buffers->h_sample_count;

        if (sample_count == 0)
            break;  // All rays resolved (hit or exited)

        // Batched INR evaluation (unchanged from standard wavefront)
        float* sample_values = reinterpret_cast<float*>(wavefront_buffers->d_sample_values);
        launch_wavefront_inr_evaluate(
            sample_coords, sample_ray_indices, ray_states,
            sample_values, sample_count, modelType, cacheStrategy
        );
    }

    // Shadow ray phase (if point light enabled)
    if (enablePointLight) {
        launch_wavefront_shadow_init_single(ray_states, width, height, grid);

        // Shadow rays reuse the standard DDA-based traverse
        int shadow_iteration = 0;
        while (shadow_iteration < WAVEFRONT_MAX_ITERATIONS) {
            shadow_iteration++;
            wavefront_buffers->resetSampleCounter();

            launch_wavefront_traverse(
                ray_states, sample_coords, sample_ray_indices,
                sample_count_ptr, wavefront_buffers->wavefront_capacity,
                width, height, grid
            );

            wavefront_buffers->syncSampleCount();
            int shadow_count = wavefront_buffers->h_sample_count;
            if (shadow_count == 0) break;

            float* shadow_values = reinterpret_cast<float*>(wavefront_buffers->d_sample_values);
            launch_wavefront_inr_evaluate(
                sample_coords, sample_ray_indices, ray_states,
                shadow_values, shadow_count, modelType, cacheStrategy
            );
        }

        launch_wavefront_shadow_finalize(framebuffer, ray_states, width, height);
    } else {
        launch_wavefront_finalize(framebuffer, ray_states, width, height);
    }

    cudaDeviceSynchronize();

    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        printf("CUDA Error in RT wavefront tracking: %s\n", cudaGetErrorString(err));
    }
}

} // namespace renderer::launch::wavefront
