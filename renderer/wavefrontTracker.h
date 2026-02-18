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
 * This struct manages GPU memory for both wavefront and multi-wavefront tracking.
 * The unified TraversalState works for both modes.
 * All device pointers are opaque to C++ code.
 */
struct WavefrontBuffers {
    // Device pointers (opaque to host code)
    void* d_sample_coords;      // float4* - sample coordinates
    void* d_sample_values;      // float* - INR evaluation results
    void* d_sample_ray_indices; // int* - ray index for each sample
    void* d_sample_count;       // int* - atomic counter
    void* d_ray_states;         // TraversalState* - unified per-ray state (works for both modes)
    void* d_active_ray_count;   // int* - active ray counter
    
    // Multi-wavefront per-ray accumulators and per-sample metadata
    void* d_mw_extras;                    // MultiWaveExtras* - per-ray MIS/tau accumulators
    void* d_sample_t_values;              // float* - t_world for each sample
    void* d_sample_collision_thresholds;  // float* - collision thresholds for each sample
    void* d_sample_tau;                   // float* - accumulated optical depth τ at sample point
    void* d_sample_majorants;             // float* - local majorant σ̂ at sample point
    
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
    void syncCounters();       // copies both h_sample_count and h_active_ray_count (use externally)
    void syncSampleCount();    // copies only h_sample_count — use in hot render loops
};

/**
 * @brief Main entry point for wavefront tracking rendering
 * @param modelType INR model type (0 = FCNN, add more as needed)
 * @param cacheStrategy Cache strategy (0=none, 1=lazy, 2=TSS)
 * @param enablePointLight Whether to cast shadow rays toward point light
 */
extern "C" void launch_wavefront_tracking(
    unsigned char* framebuffer,
    int width,
    int height,
    MacrocellGrid* grid,
    WavefrontBuffers* wavefront_buffers,
    int modelType,
    int cacheStrategy,
    bool enablePointLight = false
);

/**
 * @brief Main entry point for multi-wavefront tracking rendering
 * 
 * Multi-wavefront tracking samples multiple DDA cells ahead per ray,
 * batching INR queries across waves. The closest non-null collision
 * is chosen from all sampled positions.
 * 
 * @param framebuffer Output framebuffer
 * @param width Frame width
 * @param height Frame height
 * @param grid Macrocell acceleration structure
 * @param wavefront_buffers Buffers for wavefront processing
 * @param modelType INR model type (0 = FCNN)
 * @param cacheStrategy Cache strategy (0=none, 1=lazy, 2=TSS)
 * @param enablePointLight Whether to cast shadow rays toward point light
 */
extern "C" void launch_multi_wavefront_tracking(
    unsigned char* framebuffer,
    int width,
    int height,
    MacrocellGrid* grid,
    WavefrontBuffers* wavefront_buffers,
    int modelType,
    int cacheStrategy,
    bool enablePointLight = false
);
