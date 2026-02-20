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
#include <nvtx3/nvToolsExt.h>
#include "wavefrontTracker.h"
#include "wavefrontTracker.cuh"

// Lightweight NVTX helpers — push a named+colored range, pop on scope exit
#define NVTX_PUSH(msg, rgb) /*do { \
    nvtxEventAttributes_t _a = {}; \
    _a.version = NVTX_VERSION; \
    _a.size    = NVTX_EVENT_ATTRIB_STRUCT_SIZE; \
    _a.colorType    = NVTX_COLOR_ARGB; \
    _a.color        = 0xFF000000u | (rgb); \
    _a.messageType  = NVTX_MESSAGE_TYPE_ASCII; \
    _a.message.ascii = (msg); \
    nvtxRangePushEx(&_a); \
} while(0)*/
#define NVTX_POP() //nvtxRangePop()

//=============================================================================
// BATCH BUFFERS IMPLEMENTATION
//=============================================================================

WavefrontBuffers::WavefrontBuffers()
    : d_sample_coords(nullptr), d_sample_values(nullptr),
      d_sample_ray_indices(nullptr), d_sample_count(nullptr),
      d_ray_states(nullptr), d_active_ray_count(nullptr),
      d_mw_extras(nullptr),
      d_sample_t_values(nullptr), d_sample_collision_thresholds(nullptr),
      d_sample_tau(nullptr), d_sample_majorants(nullptr),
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

    // Multi-wavefront per-ray accumulators
    cudaMalloc(&d_mw_extras, pixels * sizeof(MultiWaveExtras));

    // Multi-wavefront per-sample metadata
    cudaMalloc(&d_sample_t_values, capacity * sizeof(float));
    cudaMalloc(&d_sample_collision_thresholds, capacity * sizeof(float));
    
    // MIS-related buffers for multi-wavefront tracking
    cudaMalloc(&d_sample_tau, capacity * sizeof(float));        // Optical depth at each sample
    cudaMalloc(&d_sample_majorants, capacity * sizeof(float));  // Local majorant at each sample
    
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
    if (d_mw_extras) { cudaFree(d_mw_extras); d_mw_extras = nullptr; }
    if (d_sample_t_values) { cudaFree(d_sample_t_values); d_sample_t_values = nullptr; }
    if (d_sample_collision_thresholds) { cudaFree(d_sample_collision_thresholds); d_sample_collision_thresholds = nullptr; }
    if (d_sample_tau) { cudaFree(d_sample_tau); d_sample_tau = nullptr; }
    if (d_sample_majorants) { cudaFree(d_sample_majorants); d_sample_majorants = nullptr; }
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

void WavefrontBuffers::syncSampleCount() {
    // Only copies h_sample_count — saves one D2H transfer per iteration.
    // h_active_ray_count is NOT needed to drive the render loop.
    cudaMemcpy(&h_sample_count, d_sample_count, sizeof(int), cudaMemcpyDeviceToHost);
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
    float* sample_values,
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

// Shadow ray kernel launchers (defined in renderer.cu)
extern "C" void launch_wavefront_shadow_init_single(
    TraversalState* ray_states,
    int width,
    int height,
    MacrocellGrid* grid
);

extern "C" void launch_wavefront_shadow_init_mis(
    TraversalState* ray_states,
    MultiWaveExtras* mw_extras,
    int width,
    int height,
    MacrocellGrid* grid
);

extern "C" void launch_wavefront_shadow_finalize(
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
    int cacheStrategy,
    bool enablePointLight)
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
    // No sync needed — traverse is on the same stream and will naturally follow.

    // Main rendering loop - iterate until all rays terminate
    int iteration = 0;
    while (iteration < WAVEFRONT_MAX_ITERATIONS) {
        iteration++;

        // Reset sample counter for this iteration (async cudaMemset, same stream).
        wavefront_buffers->resetSampleCounter();

        // Stage 1: Traverse until samples needed
        launch_wavefront_traverse(
            ray_states,
            sample_coords,
            sample_ray_indices,
            sample_count_ptr,
            wavefront_buffers->wavefront_capacity,
            width, height, grid
        );

        // D2H copy — this is the ONE necessary sync point per iteration.
        // cudaMemcpy(DeviceToHost) blocks until all prior stream-0 work completes,
        // so no explicit cudaDeviceSynchronize() is needed before or after traverse.
        wavefront_buffers->syncSampleCount();
        int sample_count = wavefront_buffers->h_sample_count;

        // If no samples needed, all rays are done
        if (sample_count == 0)
            break;

        // Stage 2: Wavefront INR evaluation using WMMA tensor cores
        float* sample_values = reinterpret_cast<float*>(wavefront_buffers->d_sample_values);
        launch_wavefront_inr_evaluate(
            sample_coords,
            sample_ray_indices,
            ray_states,
            sample_values,
            sample_count,
            modelType,
            cacheStrategy
        );
        // No sync — next iteration's resetSampleCounter + traverse follow on same stream.
    }

    // Shadow ray phase (if point light enabled)
    if (enablePointLight) {
        // Initialize shadow rays from primary hit points
        launch_wavefront_shadow_init_single(
            ray_states, width, height, grid
        );
        // No sync — shadow traverse follows on same stream.

        // Shadow ray traverse loop - reuses single-sample wavefront traverse
        int shadow_iteration = 0;
        while (shadow_iteration < WAVEFRONT_MAX_ITERATIONS) {
            shadow_iteration++;

            wavefront_buffers->resetSampleCounter();  // async cudaMemset, same stream

            launch_wavefront_traverse(
                ray_states,
                sample_coords,
                sample_ray_indices,
                sample_count_ptr,
                wavefront_buffers->wavefront_capacity,
                width, height, grid
            );

            wavefront_buffers->syncSampleCount();  // D2H — only necessary sync
            int shadow_sample_count = wavefront_buffers->h_sample_count;

            if (shadow_sample_count == 0)
                break;

            float* shadow_sample_values = reinterpret_cast<float*>(wavefront_buffers->d_sample_values);
            launch_wavefront_inr_evaluate(
                sample_coords,
                sample_ray_indices,
                ray_states,
                shadow_sample_values,
                shadow_sample_count,
                modelType,
                cacheStrategy
            );
            // No sync — next iteration follows on same stream.
        }

        // Final: Apply shadow shading and write to framebuffer
        NVTX_PUSH("WF: shadow finalize", 0xE91E63);  // pink
        launch_wavefront_shadow_finalize(
            framebuffer, ray_states, width, height
        );
    } else {
        // No shadows: Write results to framebuffer directly
        NVTX_PUSH("WF: finalize", 0xF44336);  // red
        launch_wavefront_finalize(
            framebuffer, ray_states, width, height
        );
    }
    cudaDeviceSynchronize();
    NVTX_POP();  // finalize or shadow finalize

    // Check for errors
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        printf("CUDA Error in wavefront tracking: %s\n", cudaGetErrorString(err));
    }
}

//=============================================================================
// MULTI-WAVEFRONT TRACKING
//=============================================================================

extern "C" void launch_init_mw_extras(MultiWaveExtras* mw_extras, int count);

// Forward declarations for multi-wavefront kernels (defined in renderer_multiwave.cu / renderer_wavefront.cu)
extern "C" void launch_multiwave_init_rays(
    TraversalState* ray_states,
    int* active_ray_count,
    int width,
    int height,
    MacrocellGrid* grid
);

extern "C" void launch_multiwave_traverse(
    TraversalState* ray_states,
    MultiWaveExtras* mw_extras,
    float4* sample_coords,
    int* sample_ray_indices,
    float* sample_t_values,
    float* sample_collision_thresholds,
    float* sample_tau,
    float* sample_majorants,
    int* sample_count,
    int batch_capacity,
    int num_waves,
    int width,
    int height,
    MacrocellGrid* grid
);

extern "C" void launch_multiwave_process_samples(
    TraversalState* ray_states,
    MultiWaveExtras* mw_extras,
    float4* sample_coords,
    int* sample_ray_indices,
    float* sample_t_values,
    float* sample_collision_thresholds,
    float* sample_tau,
    float* sample_majorants,
    float* sample_values,
    int sample_count,
    MacrocellGrid* grid
);

extern "C" void launch_multiwave_finalize(
    unsigned char* framebuffer,
    TraversalState* ray_states,
    MultiWaveExtras* mw_extras,
    int width,
    int height
);

extern "C" void launch_multiwave_morton_sort(
    float4* sample_coords,
    int*    sample_ray_indices,
    float*  sample_t_values,
    float*  sample_collision_thresholds,
    float*  sample_tau,
    float*  sample_majorants,
    int     sample_count
);

extern "C" void launch_multiwave_inr_evaluate(
    float4* sample_coords,
    float* sample_values,
    int sample_count,
    int modelType,
    int cacheStrategy
);

extern "C" void launch_multiwave_update_resolved_front(
    TraversalState* ray_states,
    MultiWaveExtras* mw_extras,
    int width,
    int height
);

extern "C" void launch_multi_wavefront_tracking(
    unsigned char* framebuffer,
    int width,
    int height,
    MacrocellGrid* grid,
    WavefrontBuffers* wavefront_buffers,
    int modelType,
    int cacheStrategy,
    bool enablePointLight)
{
    if (!wavefront_buffers || !wavefront_buffers->d_ray_states)
        return;

    // Cast void* to typed pointers
    TraversalState* ray_states = reinterpret_cast<TraversalState*>(wavefront_buffers->d_ray_states);
    MultiWaveExtras* mw_extras = reinterpret_cast<MultiWaveExtras*>(wavefront_buffers->d_mw_extras);
    int* active_ray_count = reinterpret_cast<int*>(wavefront_buffers->d_active_ray_count);

    // Initialize mw_extras via kernel each frame. Ensures best_hit_value=NaN,
    // best_hit_t=1e20f, and accumulators=0 for ALL rays including miss rays
    // that never enter the traverse kernel (and thus never call extras.reset()).
    NVTX_PUSH("MWF: init extras", 0x4CAF50);  // green
    launch_init_mw_extras(mw_extras, wavefront_buffers->num_pixels);
    float4* sample_coords = reinterpret_cast<float4*>(wavefront_buffers->d_sample_coords);
    int* sample_ray_indices = reinterpret_cast<int*>(wavefront_buffers->d_sample_ray_indices);
    float* sample_t_values = reinterpret_cast<float*>(wavefront_buffers->d_sample_t_values);
    float* sample_collision_thresholds = reinterpret_cast<float*>(wavefront_buffers->d_sample_collision_thresholds);
    float* sample_tau = reinterpret_cast<float*>(wavefront_buffers->d_sample_tau);
    float* sample_majorants = reinterpret_cast<float*>(wavefront_buffers->d_sample_majorants);
    float* sample_values = reinterpret_cast<float*>(wavefront_buffers->d_sample_values);
    int* sample_count_ptr = reinterpret_cast<int*>(wavefront_buffers->d_sample_count);
    
    // Stage 0: Initialize all ray states
    launch_multiwave_init_rays(
        ray_states,
        active_ray_count,
        width, height, grid
    );
    // No sync — traverse is on the same stream and will naturally follow.

    // Main rendering loop - iterate until all rays terminate
    int iteration = 0;
    while (iteration < WAVEFRONT_MAX_ITERATIONS) {
        iteration++;

        // Reset sample counter (async cudaMemset, same stream).
        wavefront_buffers->resetSampleCounter();

        // Stage 1: Traverse and collect multiple samples per ray across waves
        launch_multiwave_traverse(
            ray_states, mw_extras,
            sample_coords,
            sample_ray_indices,
            sample_t_values,
            sample_collision_thresholds,
            sample_tau,
            sample_majorants,
            sample_count_ptr,
            wavefront_buffers->wavefront_capacity,
            0,  // numWaves read from launchParams in kernel
            width, height, grid
        );

        // D2H copy — only necessary sync point per iteration.
        wavefront_buffers->syncSampleCount();
        int sample_count = wavefront_buffers->h_sample_count;

        if (sample_count == 0)
            break;

#if 0  // DISABLED: multiwave Morton sort — measuring overhead vs benefit
        // Stage 2a: Morton-code sort for spatial coherence (same stream, no sync needed)
        launch_multiwave_morton_sort(
            sample_coords, sample_ray_indices,
            sample_t_values, sample_collision_thresholds,
            sample_tau, sample_majorants,
            sample_count
        );
#endif

        // Stage 2b: INR evaluation (same stream, safe)
        launch_multiwave_inr_evaluate(
            sample_coords,
            sample_values,
            sample_count,
            modelType,
            cacheStrategy
        );

        // Stage 3: MIS-weighted sample processing (reads sample_values from stage 2b)
        launch_multiwave_process_samples(
            ray_states, mw_extras,
            sample_coords,
            sample_ray_indices,
            sample_t_values,
            sample_collision_thresholds,
            sample_tau,
            sample_majorants,
            sample_values,
            sample_count,
            grid
        );

        // Stage 4: Resolved-front update (reads ray_states from stage 3, same stream)
        launch_multiwave_update_resolved_front(
            ray_states, mw_extras,
            width, height
        );
        // No sync — next iteration's resetSampleCounter + traverse follow on same stream.
    }

    // Shadow ray phase (if point light enabled)
    if (enablePointLight) {
        // Initialize shadow rays from MIS-weighted primary hits
        launch_wavefront_shadow_init_mis(
            ray_states, mw_extras, width, height, grid
        );
        // No sync — shadow traverse follows on same stream.

        int shadow_iteration = 0;
        while (shadow_iteration < WAVEFRONT_MAX_ITERATIONS) {
            shadow_iteration++;

            wavefront_buffers->resetSampleCounter();  // async cudaMemset, same stream

            launch_wavefront_traverse(
                ray_states,
                sample_coords,
                sample_ray_indices,
                sample_count_ptr,
                wavefront_buffers->wavefront_capacity,
                width, height, grid
            );

            wavefront_buffers->syncSampleCount();  // D2H — only necessary sync
            int shadow_sample_count = wavefront_buffers->h_sample_count;

            if (shadow_sample_count == 0)
                break;

            float* shadow_sample_values = reinterpret_cast<float*>(wavefront_buffers->d_sample_values);
            launch_wavefront_inr_evaluate(
                sample_coords,
                sample_ray_indices,
                ray_states,
                shadow_sample_values,
                shadow_sample_count,
                modelType,
                cacheStrategy
            );
            // No sync — next iteration follows on same stream.
        }

        // Final: Apply shadow shading and write to framebuffer
        NVTX_PUSH("MWF: shadow finalize", 0xE91E63);  // pink
        launch_wavefront_shadow_finalize(
            framebuffer, ray_states, width, height
        );
    } else {
        // No shadows: Write results to framebuffer using MIS-weighted value
        NVTX_PUSH("MWF: finalize", 0xF44336);  // red
        launch_multiwave_finalize(
            framebuffer, ray_states, mw_extras, width, height
        );
    }
    cudaDeviceSynchronize();
    NVTX_POP();  // finalize or shadow finalize

    // Check for errors
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        printf("CUDA Error in multi-wavefront tracking: %s\n", cudaGetErrorString(err));
    }
}
