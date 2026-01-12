#pragma once

/**
 * @file batchedDeltaTracker.h
 * @brief Host-side interface for batched delta tracking
 * 
 * This header provides the C++ interface for the batched delta tracking
 * renderer without exposing CUDA-specific types that can't be compiled
 * by regular C++ compilers.
 */

// Forward declarations
struct MacrocellGrid;

// Constants
constexpr int DEFAULT_BATCH_CAPACITY = 4 * 1024 * 1024;  // 4M samples

/**
 * @brief Buffers for batched INR evaluation (host-side management)
 * 
 * This struct manages GPU memory for the batched delta tracking pipeline.
 * All device pointers are opaque to C++ code.
 */
struct BatchBuffers {
    // Device pointers (opaque to host code)
    void* d_sample_coords;      // float4* - sample coordinates
    void* d_sample_values;      // float* - INR evaluation results
    void* d_sample_ray_indices; // int* - ray index for each sample
    void* d_sample_count;       // int* - atomic counter
    void* d_ray_states;         // RayState* - per-ray state
    void* d_active_ray_count;   // int* - active ray counter
    
    // Capacity
    int batch_capacity;
    int num_pixels;
    
    // Host-accessible counters
    int h_sample_count;
    int h_active_ray_count;
    
    BatchBuffers();
    ~BatchBuffers();
    
    void allocate(int pixels, int capacity = DEFAULT_BATCH_CAPACITY);
    void free();
    void resetForNewFrame();
    void resetSampleCounter();
    void syncCounters();
};

/**
 * @brief Main entry point for batched delta tracking rendering
 */
extern "C" void launch_batched_delta_tracking(
    unsigned char* framebuffer,
    int width,
    int height,
    MacrocellGrid* grid,
    BatchBuffers* batch_buffers
);
