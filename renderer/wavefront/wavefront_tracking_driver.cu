/**
 * @file wavefront_tracking_driver.cu
 * @brief Host-side implementation for wavefront tracking
 * 
 * This file contains host-side memory management and launch functions.
 * The CUDA kernels are split across pipelines/wavefront/*.cu and share
 * launchParams constant memory from core/launch_params.cu.
 */

#include <cuda_runtime.h>
#include "launch/wavefront_launch.h"
#include <stdio.h>
#include <nvtx3/nvToolsExt.h>
#include "wavefront/wavefront_tracking_api.h"
#include "wavefront/wavefront_types.cuh"

//=============================================================================
// PROFILING INFRASTRUCTURE (compile with -DVIZINR_PROFILE)
//=============================================================================
#ifdef VIZINR_PROFILE

struct WavefrontProfileStats {
    // Frame-level events
    cudaEvent_t ev_start, ev_after_init, ev_before_finalize, ev_after_finalize;
    // Per-iteration events (reused each iteration)
    cudaEvent_t ev_iter_start, ev_after_traverse, ev_after_inr;

    double accum_init_ms       = 0.0;
    double accum_traverse_ms   = 0.0;  // sum of all traverse calls
    double accum_inr_ms        = 0.0;  // sum of all INR eval calls
    double accum_finalize_ms   = 0.0;
    double accum_total_ms      = 0.0;
    double accum_iterations    = 0.0;
    int    frame_count         = 0;
    bool   events_created      = false;

    // Per-frame temporaries (accumulated across iterations within one frame)
    double frame_traverse_ms   = 0.0;
    double frame_inr_ms        = 0.0;

    void ensureEvents() {
        if (!events_created) {
            cudaEventCreate(&ev_start);
            cudaEventCreate(&ev_after_init);
            cudaEventCreate(&ev_iter_start);
            cudaEventCreate(&ev_after_traverse);
            cudaEventCreate(&ev_after_inr);
            cudaEventCreate(&ev_before_finalize);
            cudaEventCreate(&ev_after_finalize);
            events_created = true;
        }
    }

    void resetFrameAccum() {
        frame_traverse_ms = 0.0;
        frame_inr_ms      = 0.0;
    }

    void report(const char* label, int interval) {
        frame_count++;
        if (frame_count >= interval) {
            double inv = 1.0 / frame_count;
            printf("[PROFILE] %s avg over %d frames: "
                   "init=%.2f ms, traverse=%.2f ms, INR=%.2f ms, finalize=%.2f ms, "
                   "total=%.2f ms, iters=%.1f\n",
                   label, frame_count,
                   accum_init_ms     * inv,
                   accum_traverse_ms * inv,
                   accum_inr_ms      * inv,
                   accum_finalize_ms * inv,
                   accum_total_ms    * inv,
                   accum_iterations  * inv);
            fflush(stdout);
            accum_init_ms = accum_traverse_ms = accum_inr_ms = 0.0;
            accum_finalize_ms = accum_total_ms = accum_iterations = 0.0;
            frame_count = 0;
        }
    }
};

// One stats object per pipeline (static lifetime)
static WavefrontProfileStats s_wf_profile;
static WavefrontProfileStats s_mwf_profile;

static constexpr int PROFILE_REPORT_INTERVAL = 50;

#endif // VIZINR_PROFILE

// Lightweight NVTX helpers ---------------------------------------------------------------------------------- push a named+colored range, pop on scope exit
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
      d_sample_t_values(nullptr), d_sample_collision_products(nullptr),
      d_sample_tau(nullptr),
      d_rt_ray_states(nullptr),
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
    cudaMalloc(&d_sample_collision_products, capacity * sizeof(float));

    // MIS-related buffers for multi-wavefront tracking
    cudaMalloc(&d_sample_tau, capacity * sizeof(float));        // Optical depth at each sample

    // RT-mode per-ray state (no DDA fields, smaller footprint)
    cudaMalloc(&d_rt_ray_states, pixels * sizeof(TraversalStateRT));
    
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
    if (d_sample_collision_products) { cudaFree(d_sample_collision_products); d_sample_collision_products = nullptr; }
    if (d_sample_tau) { cudaFree(d_sample_tau); d_sample_tau = nullptr; }
    if (d_rt_ray_states) { cudaFree(d_rt_ray_states); d_rt_ray_states = nullptr; }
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
    // Only copies h_sample_count ---------------------------------------------------------------------------------- saves one D2H transfer per iteration.
    // h_active_ray_count is NOT needed to drive the render loop.
    cudaMemcpy(&h_sample_count, d_sample_count, sizeof(int), cudaMemcpyDeviceToHost);
}

//=============================================================================
// MAIN PIPELINE ORCHESTRATION
//=============================================================================

void renderer::launch::wavefront::launch_wavefront_tracking(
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

#ifdef VIZINR_PROFILE
    s_wf_profile.ensureEvents();
    s_wf_profile.resetFrameAccum();
    cudaEventRecord(s_wf_profile.ev_start);
#endif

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
    // No sync needed ---------------------------------------------------------------------------------- traverse is on the same stream and will naturally follow.

#ifdef VIZINR_PROFILE
    cudaEventRecord(s_wf_profile.ev_after_init);
#endif

    // Main rendering loop - iterate until all rays terminate
    int iteration = 0;
    while (iteration < WAVEFRONT_MAX_ITERATIONS) {
        iteration++;

#ifdef VIZINR_PROFILE
        cudaEventRecord(s_wf_profile.ev_iter_start);
#endif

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

#ifdef VIZINR_PROFILE
        cudaEventRecord(s_wf_profile.ev_after_traverse);
#endif

        // D2H copy ---------------------------------------------------------------------------------- this is the ONE necessary sync point per iteration.
        // cudaMemcpy(DeviceToHost) blocks until all prior stream-0 work completes,
        // so no explicit cudaDeviceSynchronize() is needed before or after traverse.
        wavefront_buffers->syncSampleCount();
        int sample_count = wavefront_buffers->h_sample_count;

        // If no samples needed, all rays are done
        if (sample_count == 0) {
#ifdef VIZINR_PROFILE
            cudaEventSynchronize(s_wf_profile.ev_after_traverse);
            float t_ms = 0;
            cudaEventElapsedTime(&t_ms, s_wf_profile.ev_iter_start, s_wf_profile.ev_after_traverse);
            s_wf_profile.frame_traverse_ms += t_ms;
#endif
            break;
        }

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

#ifdef VIZINR_PROFILE
        cudaEventRecord(s_wf_profile.ev_after_inr);
        cudaEventSynchronize(s_wf_profile.ev_after_inr);
        {
            float t_ms = 0, i_ms = 0;
            cudaEventElapsedTime(&t_ms, s_wf_profile.ev_iter_start,     s_wf_profile.ev_after_traverse);
            cudaEventElapsedTime(&i_ms, s_wf_profile.ev_after_traverse, s_wf_profile.ev_after_inr);
            s_wf_profile.frame_traverse_ms += t_ms;
            s_wf_profile.frame_inr_ms      += i_ms;
        }
#endif
        // No sync ---------------------------------------------------------------------------------- next iteration's resetSampleCounter + traverse follow on same stream.
    }

    // Shadow ray phase (if point light enabled)
    if (enablePointLight) {
        // Initialize shadow rays from primary hit points
        launch_wavefront_shadow_init_single(
            ray_states, width, height, grid
        );
        // No sync ---------------------------------------------------------------------------------- shadow traverse follows on same stream.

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

            wavefront_buffers->syncSampleCount();  // D2H ---------------------------------------------------------------------------------- only necessary sync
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
            // No sync ---------------------------------------------------------------------------------- next iteration follows on same stream.
        }

        // Final: Apply shadow shading and write to framebuffer
        NVTX_PUSH("WF: shadow finalize", 0xE91E63);  // pink
#ifdef VIZINR_PROFILE
        cudaEventRecord(s_wf_profile.ev_before_finalize);
#endif
        launch_wavefront_shadow_finalize(
            framebuffer, ray_states, width, height
        );
    } else {
        // No shadows: Write results to framebuffer directly
        NVTX_PUSH("WF: finalize", 0xF44336);  // red
#ifdef VIZINR_PROFILE
        cudaEventRecord(s_wf_profile.ev_before_finalize);
#endif
        launch_wavefront_finalize(
            framebuffer, ray_states, width, height
        );
    }
    cudaDeviceSynchronize();
    NVTX_POP();  // finalize or shadow finalize

#ifdef VIZINR_PROFILE
    cudaEventRecord(s_wf_profile.ev_after_finalize);
    cudaEventSynchronize(s_wf_profile.ev_after_finalize);
    {
        float init_ms = 0, finalize_ms = 0, total_ms = 0;
        cudaEventElapsedTime(&init_ms,     s_wf_profile.ev_start,           s_wf_profile.ev_after_init);
        cudaEventElapsedTime(&finalize_ms, s_wf_profile.ev_before_finalize, s_wf_profile.ev_after_finalize);
        cudaEventElapsedTime(&total_ms,    s_wf_profile.ev_start,           s_wf_profile.ev_after_finalize);
        s_wf_profile.accum_init_ms       += init_ms;
        s_wf_profile.accum_traverse_ms   += s_wf_profile.frame_traverse_ms;
        s_wf_profile.accum_inr_ms        += s_wf_profile.frame_inr_ms;
        s_wf_profile.accum_finalize_ms   += finalize_ms;
        s_wf_profile.accum_total_ms      += total_ms;
        s_wf_profile.accum_iterations    += iteration;
    }
    s_wf_profile.report("WF", PROFILE_REPORT_INTERVAL);
#endif

    // Check for errors
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        printf("CUDA Error in wavefront tracking: %s\n", cudaGetErrorString(err));
    }
}

//=============================================================================
// MULTI-WAVEFRONT TRACKING
//=============================================================================

void renderer::launch::wavefront::launch_multi_wavefront_tracking(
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

#ifdef VIZINR_PROFILE
    s_mwf_profile.ensureEvents();
    s_mwf_profile.resetFrameAccum();
    cudaEventRecord(s_mwf_profile.ev_start);
#endif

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
    float* sample_collision_products = reinterpret_cast<float*>(wavefront_buffers->d_sample_collision_products);
    float* sample_tau = reinterpret_cast<float*>(wavefront_buffers->d_sample_tau);
    float* sample_values = reinterpret_cast<float*>(wavefront_buffers->d_sample_values);
    int* sample_count_ptr = reinterpret_cast<int*>(wavefront_buffers->d_sample_count);

    // Stage 0: Initialize all ray states
    launch_multiwave_init_rays(
        ray_states,
        active_ray_count,
        width, height, grid
    );
    // No sync ---------------------------------------------------------------------------------- traverse is on the same stream and will naturally follow.

#ifdef VIZINR_PROFILE
    cudaEventRecord(s_mwf_profile.ev_after_init);
#endif

    // Main rendering loop - iterate until all rays terminate
    int iteration = 0;
    while (iteration < WAVEFRONT_MAX_ITERATIONS) {
        iteration++;

#ifdef VIZINR_PROFILE
        cudaEventRecord(s_mwf_profile.ev_iter_start);
#endif

        // Reset sample counter (async cudaMemset, same stream).
        wavefront_buffers->resetSampleCounter();

        // Stage 1: Traverse and collect multiple samples per ray across waves
        launch_multiwave_traverse(
            ray_states, mw_extras,
            sample_coords,
            sample_ray_indices,
            sample_t_values,
            sample_collision_products,
            sample_tau,
            sample_count_ptr,
            wavefront_buffers->wavefront_capacity,
            0,  // numWaves read from launchParams in kernel
            width, height, grid
        );

#ifdef VIZINR_PROFILE
        cudaEventRecord(s_mwf_profile.ev_after_traverse);
#endif

        // D2H copy ---------------------------------------------------------------------------------- only necessary sync point per iteration.
        wavefront_buffers->syncSampleCount();
        int sample_count = wavefront_buffers->h_sample_count;

        if (sample_count == 0) {
#ifdef VIZINR_PROFILE
            cudaEventSynchronize(s_mwf_profile.ev_after_traverse);
            float t_ms = 0;
            cudaEventElapsedTime(&t_ms, s_mwf_profile.ev_iter_start, s_mwf_profile.ev_after_traverse);
            s_mwf_profile.frame_traverse_ms += t_ms;
#endif
            break;
        }

#if 0  // DISABLED: multiwave Morton sort ---------------------------------------------------------------------------------- measuring overhead vs benefit
        // Stage 2a: Morton-code sort for spatial coherence (same stream, no sync needed)
        launch_multiwave_morton_sort(
            sample_coords, sample_ray_indices,
            sample_t_values, sample_collision_products,
            sample_tau,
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
            sample_collision_products,
            sample_tau,
            sample_values,
            sample_count,
            grid
        );

        // Stage 4: Resolved-front update (reads ray_states from stage 3, same stream)
        launch_multiwave_update_resolved_front(
            ray_states, mw_extras,
            width, height
        );

#ifdef VIZINR_PROFILE
        cudaEventRecord(s_mwf_profile.ev_after_inr);
        cudaEventSynchronize(s_mwf_profile.ev_after_inr);
        {
            float t_ms = 0, i_ms = 0;
            cudaEventElapsedTime(&t_ms, s_mwf_profile.ev_iter_start,     s_mwf_profile.ev_after_traverse);
            cudaEventElapsedTime(&i_ms, s_mwf_profile.ev_after_traverse, s_mwf_profile.ev_after_inr);
            s_mwf_profile.frame_traverse_ms += t_ms;
            s_mwf_profile.frame_inr_ms      += i_ms;
        }
#endif
        // No sync ---------------------------------------------------------------------------------- next iteration's resetSampleCounter + traverse follow on same stream.
    }

    // Shadow ray phase (if point light enabled)
    if (enablePointLight) {
        // Initialize shadow rays from MIS-weighted primary hits
        launch_wavefront_shadow_init_mis(
            ray_states, mw_extras, width, height, grid
        );
        // No sync ---------------------------------------------------------------------------------- shadow traverse follows on same stream.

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

            wavefront_buffers->syncSampleCount();  // D2H ---------------------------------------------------------------------------------- only necessary sync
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
            // No sync ---------------------------------------------------------------------------------- next iteration follows on same stream.
        }

        // Final: Apply shadow shading and write to framebuffer
        NVTX_PUSH("MWF: shadow finalize", 0xE91E63);  // pink
#ifdef VIZINR_PROFILE
        cudaEventRecord(s_mwf_profile.ev_before_finalize);
#endif
        launch_wavefront_shadow_finalize(
            framebuffer, ray_states, width, height
        );
    } else {
        // No shadows: Write results to framebuffer using MIS-weighted value
        NVTX_PUSH("MWF: finalize", 0xF44336);  // red
#ifdef VIZINR_PROFILE
        cudaEventRecord(s_mwf_profile.ev_before_finalize);
#endif
        launch_multiwave_finalize(
            framebuffer, ray_states, mw_extras, width, height
        );
    }
    cudaDeviceSynchronize();
    NVTX_POP();  // finalize or shadow finalize

#ifdef VIZINR_PROFILE
    cudaEventRecord(s_mwf_profile.ev_after_finalize);
    cudaEventSynchronize(s_mwf_profile.ev_after_finalize);
    {
        float init_ms = 0, finalize_ms = 0, total_ms = 0;
        cudaEventElapsedTime(&init_ms,     s_mwf_profile.ev_start,            s_mwf_profile.ev_after_init);
        cudaEventElapsedTime(&finalize_ms, s_mwf_profile.ev_before_finalize,  s_mwf_profile.ev_after_finalize);
        cudaEventElapsedTime(&total_ms,    s_mwf_profile.ev_start,            s_mwf_profile.ev_after_finalize);
        s_mwf_profile.accum_init_ms       += init_ms;
        s_mwf_profile.accum_traverse_ms   += s_mwf_profile.frame_traverse_ms;
        s_mwf_profile.accum_inr_ms        += s_mwf_profile.frame_inr_ms;
        s_mwf_profile.accum_finalize_ms   += finalize_ms;
        s_mwf_profile.accum_total_ms      += total_ms;
        s_mwf_profile.accum_iterations    += iteration;
    }
    s_mwf_profile.report("MWF", PROFILE_REPORT_INTERVAL);
#endif

    // Check for errors
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        printf("CUDA Error in multi-wavefront tracking: %s\n", cudaGetErrorString(err));
    }
}
