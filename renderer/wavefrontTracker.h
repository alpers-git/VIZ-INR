#pragma once

/**
 * @file wavefrontTracker.h
 * @brief Host-side interface for wavefront tracking
 * 
 * This header provides the C++ interface for the wavefront tracking
 * renderer without exposing CUDA-specific types that can't be compiled
 * by regular C++ compilers.
 */

// Forward declarations
struct MacrocellGrid;

// Constants
constexpr int DEFAULT_BATCH_CAPACITY = 4 * 1024 * 1024;  // 4M samples

/**
 * @brief Buffers for wavefront INR evaluation (host-side management)
 * 
 * This struct manages GPU memory for the wavefront tracking pipeline.
 * All device pointers are opaque to C++ code.
 */
struct WavefrontBuffers {
    // Device pointers (opaque to host code)
    void* d_sample_coords;      // float4* - sample coordinates
    void* d_sample_values;      // float* - INR evaluation results
    void* d_sample_ray_indices; // int* - ray index for each sample
    void* d_sample_count;       // int* - atomic counter
    void* d_ray_states;         // RayState* - per-ray state
    void* d_active_ray_count;   // int* - active ray counter
    // Note: Global cache is managed separately in launchParams.globalCache
    
    // Capacity
    int wavefront_capacity;
    int num_pixels;
    
    // Host-accessible counters
    int h_sample_count;
    int h_active_ray_count;
    
    WavefrontBuffers();
    ~WavefrontBuffers();
    
    void allocate(int pixels, int capacity = DEFAULT_BATCH_CAPACITY);
    void free();
    void resetForNewFrame();
    void resetSampleCounter();
    void syncCounters();
};

/**
 * @brief Main entry point for wavefront tracking rendering
 * @param modelType INR model type (0 = FCNN, add more as needed)
 * @param cacheStrategy Cache strategy (0=none, 1=lazy, 2=TSS)
 */
extern "C" void launch_wavefront_tracking(
    unsigned char* framebuffer,
    int width,
    int height,
    MacrocellGrid* grid,
    WavefrontBuffers* wavefront_buffers,
    int modelType,
    int cacheStrategy
);
