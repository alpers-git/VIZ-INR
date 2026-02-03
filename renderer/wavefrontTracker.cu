/**
 * @file wavefrontTracker.cu
 * @brief Host-side implementation for wavefront tracking
 * 
 * This file contains host-side memory management and launch functions.
 * The actual CUDA kernels are in renderer.cu where they can access
 * the launchParams constant memory.
 */

#include <cuda_runtime.h>
#include <stdio.h>
#include "wavefrontTracker.h"
#include "wavefrontTracker.cuh"

//=============================================================================
// BATCH BUFFERS IMPLEMENTATION
//=============================================================================

WavefrontBuffers::WavefrontBuffers() 
    : d_sample_coords(nullptr), d_sample_values(nullptr),
      d_sample_ray_indices(nullptr), d_sample_count(nullptr),
      d_ray_states(nullptr), d_active_ray_count(nullptr),
      wavefront_capacity(0), num_pixels(0),
      h_sample_count(0), h_active_ray_count(0) {}

WavefrontBuffers::~WavefrontBuffers() {
    free();
}

void WavefrontBuffers::allocate(int pixels, int capacity) {
    num_pixels = pixels;
    wavefront_capacity = capacity;
    
    cudaMalloc(&d_sample_coords, capacity * sizeof(float4));
    cudaMalloc(&d_sample_values, capacity * sizeof(float));
    cudaMalloc(&d_sample_ray_indices, capacity * sizeof(int));
    cudaMalloc(&d_sample_count, sizeof(int));
    cudaMalloc(&d_ray_states, pixels * sizeof(TraversalState));
    cudaMalloc(&d_active_ray_count, sizeof(int));
    // Note: Global cache is managed separately via GlobalCacheHost in renderer.cpp
    
    // Initialize counters
    h_sample_count = 0;
    h_active_ray_count = pixels;
    cudaMemset(d_sample_count, 0, sizeof(int));
    cudaMemcpy(d_active_ray_count, &h_active_ray_count, sizeof(int), cudaMemcpyHostToDevice);
}

void WavefrontBuffers::free() {
    if (d_sample_coords) { cudaFree(d_sample_coords); d_sample_coords = nullptr; }
    if (d_sample_values) { cudaFree(d_sample_values); d_sample_values = nullptr; }
    if (d_sample_ray_indices) { cudaFree(d_sample_ray_indices); d_sample_ray_indices = nullptr; }
    if (d_sample_count) { cudaFree(d_sample_count); d_sample_count = nullptr; }
    if (d_ray_states) { cudaFree(d_ray_states); d_ray_states = nullptr; }
    if (d_active_ray_count) { cudaFree(d_active_ray_count); d_active_ray_count = nullptr; }
}

void WavefrontBuffers::resetForNewFrame() {
    h_sample_count = 0;
    h_active_ray_count = num_pixels;
    cudaMemset(d_sample_count, 0, sizeof(int));
    cudaMemcpy(d_active_ray_count, &h_active_ray_count, sizeof(int), cudaMemcpyHostToDevice);
}

void WavefrontBuffers::resetSampleCounter() {
    h_sample_count = 0;
    cudaMemset(d_sample_count, 0, sizeof(int));
}

void WavefrontBuffers::syncCounters() {
    cudaMemcpy(&h_sample_count, d_sample_count, sizeof(int), cudaMemcpyDeviceToHost);
    cudaMemcpy(&h_active_ray_count, d_active_ray_count, sizeof(int), cudaMemcpyDeviceToHost);
}

// Forward declarations of kernel launch wrappers defined in renderer.cu
extern "C" void launch_wavefront_init_rays(
    TraversalState* ray_states,
    int* active_ray_count,
    int width,
    int height,
    MacrocellGrid* grid
);

extern "C" void launch_wavefront_traverse(
    TraversalState* ray_states,
    float4* sample_coords,
    int* sample_ray_indices,
    int* sample_count,
    int wavefront_capacity,
    int width,
    int height,
    MacrocellGrid* grid
);

extern "C" void launch_wavefront_inr_evaluate(
    float4* sample_coords,
    int* sample_ray_indices,
    TraversalState* ray_states,
    int sample_count,
    int modelType,
    int cacheStrategy
);

extern "C" void launch_wavefront_finalize(
    unsigned char* framebuffer,
    TraversalState* ray_states,
    int width,
    int height
);

//=============================================================================
// MAIN PIPELINE ORCHESTRATION
//=============================================================================

extern "C" void launch_wavefront_tracking(
    unsigned char* framebuffer,
    int width,
    int height,
    MacrocellGrid* grid,
    WavefrontBuffers* wavefront_buffers,
    int modelType,
    int cacheStrategy)
{
    if (!wavefront_buffers || !wavefront_buffers->d_ray_states)
        return;

    // Cast void* to typed pointers for CUDA calls
    TraversalState* ray_states = reinterpret_cast<TraversalState*>(wavefront_buffers->d_ray_states);
    int* active_ray_count = reinterpret_cast<int*>(wavefront_buffers->d_active_ray_count);
    float4* sample_coords = reinterpret_cast<float4*>(wavefront_buffers->d_sample_coords);
    int* sample_ray_indices = reinterpret_cast<int*>(wavefront_buffers->d_sample_ray_indices);
    int* sample_count_ptr = reinterpret_cast<int*>(wavefront_buffers->d_sample_count);
    // Note: Global cache is accessed via launchParams.globalCache in kernels

    // Stage 0: Initialize all ray states
    launch_wavefront_init_rays(
        ray_states,
        active_ray_count,
        width, height, grid
    );
    cudaDeviceSynchronize();

    // Main rendering loop - iterate until all rays terminate
    int iteration = 0;
    while (iteration < WAVEFRONT_MAX_ITERATIONS) {
        iteration++;

        // Reset sample counter for this iteration
        wavefront_buffers->resetSampleCounter();
        cudaDeviceSynchronize();

        // Stage 1: Traverse until samples needed
        launch_wavefront_traverse(
            ray_states,
            sample_coords,
            sample_ray_indices,
            sample_count_ptr,
            wavefront_buffers->wavefront_capacity,
            width, height, grid
        );
        cudaDeviceSynchronize();

        // Get sample count from device
        wavefront_buffers->syncCounters();
        int sample_count = wavefront_buffers->h_sample_count;

        // If no samples needed, all rays are done
        if (sample_count == 0)
            break;

        // Stage 2: Wavefront INR evaluation (uses global cache via launchParams)
        launch_wavefront_inr_evaluate(
            sample_coords,
            sample_ray_indices,
            ray_states,
            sample_count,
            modelType,
            cacheStrategy
        );
        cudaDeviceSynchronize();
    }

    // Final: Write results to framebuffer
    launch_wavefront_finalize(
        framebuffer,
        ray_states,
        width, height
    );
    cudaDeviceSynchronize();

    // Check for errors
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        printf("CUDA Error in wavefront tracking: %s\n", cudaGetErrorString(err));
    }
}
