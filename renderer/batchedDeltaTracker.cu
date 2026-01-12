/**
 * @file batchedDeltaTracker.cu
 * @brief Host-side implementation for batched delta tracking
 * 
 * This file contains host-side memory management and launch functions.
 * The actual CUDA kernels are in renderer.cu where they can access
 * the launchParams constant memory.
 */

#include <cuda_runtime.h>
#include <stdio.h>
#include "batchedDeltaTracker.h"
#include "batchedDeltaTracker.cuh"

//=============================================================================
// BATCH BUFFERS IMPLEMENTATION
//=============================================================================

BatchBuffers::BatchBuffers() 
    : d_sample_coords(nullptr), d_sample_values(nullptr),
      d_sample_ray_indices(nullptr), d_sample_count(nullptr),
      d_ray_states(nullptr), d_active_ray_count(nullptr),
      batch_capacity(0), num_pixels(0),
      h_sample_count(0), h_active_ray_count(0) {}

BatchBuffers::~BatchBuffers() {
    free();
}

void BatchBuffers::allocate(int pixels, int capacity) {
    num_pixels = pixels;
    batch_capacity = capacity;
    
    cudaMalloc(&d_sample_coords, capacity * sizeof(float4));
    cudaMalloc(&d_sample_values, capacity * sizeof(float));
    cudaMalloc(&d_sample_ray_indices, capacity * sizeof(int));
    cudaMalloc(&d_sample_count, sizeof(int));
    cudaMalloc(&d_ray_states, pixels * sizeof(RayState));
    cudaMalloc(&d_active_ray_count, sizeof(int));
    
    // Initialize counters
    h_sample_count = 0;
    h_active_ray_count = pixels;
    cudaMemset(d_sample_count, 0, sizeof(int));
    cudaMemcpy(d_active_ray_count, &h_active_ray_count, sizeof(int), cudaMemcpyHostToDevice);
}

void BatchBuffers::free() {
    if (d_sample_coords) { cudaFree(d_sample_coords); d_sample_coords = nullptr; }
    if (d_sample_values) { cudaFree(d_sample_values); d_sample_values = nullptr; }
    if (d_sample_ray_indices) { cudaFree(d_sample_ray_indices); d_sample_ray_indices = nullptr; }
    if (d_sample_count) { cudaFree(d_sample_count); d_sample_count = nullptr; }
    if (d_ray_states) { cudaFree(d_ray_states); d_ray_states = nullptr; }
    if (d_active_ray_count) { cudaFree(d_active_ray_count); d_active_ray_count = nullptr; }
}

void BatchBuffers::resetForNewFrame() {
    h_sample_count = 0;
    h_active_ray_count = num_pixels;
    cudaMemset(d_sample_count, 0, sizeof(int));
    cudaMemcpy(d_active_ray_count, &h_active_ray_count, sizeof(int), cudaMemcpyHostToDevice);
}

void BatchBuffers::resetSampleCounter() {
    h_sample_count = 0;
    cudaMemset(d_sample_count, 0, sizeof(int));
}

void BatchBuffers::syncCounters() {
    cudaMemcpy(&h_sample_count, d_sample_count, sizeof(int), cudaMemcpyDeviceToHost);
    cudaMemcpy(&h_active_ray_count, d_active_ray_count, sizeof(int), cudaMemcpyDeviceToHost);
}

// Forward declarations of kernel launch wrappers defined in renderer.cu
extern "C" void launch_batched_init_rays(
    RayState* ray_states,
    int* active_ray_count,
    int width,
    int height,
    MacrocellGrid* grid
);

extern "C" void launch_batched_traverse(
    RayState* ray_states,
    float4* sample_coords,
    int* sample_ray_indices,
    int* sample_count,
    int batch_capacity,
    int width,
    int height,
    MacrocellGrid* grid
);

extern "C" void launch_batched_inr_evaluate(
    float4* sample_coords,
    float* sample_values,
    int sample_count
);

extern "C" void launch_batched_resolve(
    RayState* ray_states,
    float* sample_values,
    int* sample_ray_indices,
    int sample_count,
    int width,
    int height,
    MacrocellGrid* grid
);

extern "C" void launch_batched_finalize(
    unsigned char* framebuffer,
    RayState* ray_states,
    int width,
    int height
);

//=============================================================================
// MAIN PIPELINE ORCHESTRATION
//=============================================================================

extern "C" void launch_batched_delta_tracking(
    unsigned char* framebuffer,
    int width,
    int height,
    MacrocellGrid* grid,
    BatchBuffers* batch_buffers)
{
    if (!batch_buffers || !batch_buffers->d_ray_states)
        return;
    
    // Cast void* to typed pointers for CUDA calls
    RayState* ray_states = reinterpret_cast<RayState*>(batch_buffers->d_ray_states);
    int* active_ray_count = reinterpret_cast<int*>(batch_buffers->d_active_ray_count);
    float4* sample_coords = reinterpret_cast<float4*>(batch_buffers->d_sample_coords);
    int* sample_ray_indices = reinterpret_cast<int*>(batch_buffers->d_sample_ray_indices);
    int* sample_count_ptr = reinterpret_cast<int*>(batch_buffers->d_sample_count);
    float* sample_values = reinterpret_cast<float*>(batch_buffers->d_sample_values);
    
    // Stage 0: Initialize all ray states
    launch_batched_init_rays(
        ray_states,
        active_ray_count,
        width, height, grid
    );
    cudaDeviceSynchronize();
    
    // Main rendering loop - iterate until all rays terminate
    int iteration = 0;
    while (iteration < BATCHED_MAX_ITERATIONS) {
        iteration++;
        
        // Reset sample counter for this iteration
        batch_buffers->resetSampleCounter();
        cudaDeviceSynchronize();
        
        // Stage 1: Traverse until samples needed
        launch_batched_traverse(
            ray_states,
            sample_coords,
            sample_ray_indices,
            sample_count_ptr,
            batch_buffers->batch_capacity,
            width, height, grid
        );
        cudaDeviceSynchronize();
        
        // Get sample count from device
        batch_buffers->syncCounters();
        int sample_count = batch_buffers->h_sample_count;
        
        // If no samples needed, all rays are done
        if (sample_count == 0)
            break;
        
        // Stage 2: Batch INR evaluation
        launch_batched_inr_evaluate(
            sample_coords,
            sample_values,
            sample_count
        );
        cudaDeviceSynchronize();
        
        // Stage 3: Resolve samples (determine hits, continue traversal for misses)
        launch_batched_resolve(
            ray_states,
            sample_values,
            sample_ray_indices,
            sample_count,
            width, height, grid
        );
        cudaDeviceSynchronize();
    }
    
    // Final: Write results to framebuffer
    launch_batched_finalize(
        framebuffer,
        ray_states,
        width, height
    );
    cudaDeviceSynchronize();
    
    // Check for errors
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        printf("CUDA Error in batched delta tracking: %s\n", cudaGetErrorString(err));
    }
}
