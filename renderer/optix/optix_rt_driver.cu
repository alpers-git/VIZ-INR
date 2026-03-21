/**
 * @file optix_rt_driver.cu
 * @brief Driver loop for the RT-core wavefront tracker.
 *
 * Uses TraversalStateRT (no DDA fields) for both primary and shadow rays.
 * Shadow rays also traverse via OptiX (no DDA fallback).
 *
 * The collision test is merged into the OptiX raygen program, so the driver
 * is a simple loop:
 *   rt_init_rays → [optixTrace → sync → INR eval] → rt_shadow_init
 *     → [optixTrace → sync → INR eval] → rt_shadow_finalize
 */

#include <cuda_runtime.h>
#ifdef VIZINR_PROFILE
#include <cstdio>
#endif

#include "core/launch_parameters.h"
#include "wavefront/wavefront_types.cuh"
#include "accel/macrocell_grid.cuh"
#include "launch/wavefront_launch.h"
#include "wavefront/wavefront_tracking_api.h"
#include "optix/optix_rt_tracker.h"
#include "rt_utils.cuh"

// launchParams is DEFINED in core/launch_params.cu — declare extern here.
extern __constant__ LaunchParameters launchParams;

// Include device helpers (needs launchParams declared first)
#include "renderer_device_helpers.cuh"

//=============================================================================
// RT-SPECIFIC KERNELS (TraversalStateRT — no DDA)
//=============================================================================

/**
 * @brief Initialize ray states for RT wavefront mode (no DDA setup).
 */
__global__ void rt_init_rays_kernel(
    TraversalStateRT* ray_states,
    int width,
    int height)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= width || y >= height) return;

    int ray_idx = y * width + x;

    // Ray budgeting
    if (launchParams.enableRayBudgeting && !launchParams.forceFullFrame) {
        if (launchParams.rayBudgetMode == 1) {
            if (!stbnShouldRender(x, y, launchParams.frameID)) {
                TraversalStateRT state;
                state.set_budget_skipped(true);
                ray_states[ray_idx] = state;
                return;
            }
        } else if (launchParams.rayBudgetMode == 2) {
            if (!stbnAntiStarvation(
                    stbnShouldRenderWeighted(x, y, launchParams.frameID, ray_idx), ray_idx)) {
                TraversalStateRT state;
                state.set_budget_skipped(true);
                ray_states[ray_idx] = state;
                return;
            }
        } else if (launchParams.rayBudgetMode == 3) {
            if (!stbnAntiStarvation(
                    stbnShouldRenderQuantile(x, y, launchParams.frameID, ray_idx), ray_idx)) {
                TraversalStateRT state;
                state.set_budget_skipped(true);
                ray_states[ray_idx] = state;
                return;
            }
        } else if ((launchParams.accumID > 0 || launchParams.budgetDivergenceReprojected) &&
                   launchParams.rayBudgetBuffer && launchParams.accumBuffer) {
            unsigned char skip = launchParams.rayBudgetBuffer[ray_idx];
            if (skip > 0) {
                launchParams.rayBudgetBuffer[ray_idx] = skip - 1;
                TraversalStateRT state;
                state.set_budget_skipped(true);
                ray_states[ray_idx] = state;
                return;
            }
        }
    }

    rayBudgetRecordPrimaryLaunch(ray_idx);

    unsigned int seed = seed_tea(y * width + x, launchParams.frameID);
    float2 jitter = make_float2(randf(seed), randf(seed));
    Ray ray = generate_camera_ray(*launchParams.camera, make_uint2(x, y),
                                  make_uint2(width, height), jitter);

    float t_light = 0.0f;
    bool light_hit = launchParams.enablePointLight &&
                     intersect_sphere(ray, launchParams.pointLightPosition,
                                      kLightMarkerRadius, t_light);
    if (light_hit) ray.range.y = t_light;

    float t_near, t_far;
    bool hit = intersect_box(ray, launchParams.inrBounds->min,
                             launchParams.inrBounds->max, t_near, t_far);

    if (!hit) {
        TraversalStateRT state(ray, seed);
        state.set_light_hit(light_hit);
        ray_states[ray_idx] = state;
        return;
    }

    t_near = fmaxf(t_near, 0.0f);
    if (light_hit) {
        t_far = fminf(t_far, t_light);
        if (t_far <= t_near) {
            TraversalStateRT state(ray, seed);
            state.set_light_hit(light_hit);
            ray_states[ray_idx] = state;
            return;
        }
    }
    ray.range = make_float2(t_near, t_far);

    TraversalStateRT state(ray, seed, true);
    state.set_light_hit(light_hit);
    ray_states[ray_idx] = state;
}

/**
 * @brief Shadow ray initialization for RT mode (no DDA).
 *
 * After primary traversal, ray.range.x holds the world-space t of the hit.
 * Shadow rays also traverse via OptiX, so no DDA setup is needed.
 */
__global__ void rt_shadow_init_kernel(
    TraversalStateRT* ray_states,
    int width,
    int height)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= width || y >= height) return;

    int ray_idx = y * width + x;
    TraversalStateRT& state = ray_states[ray_idx];

    // In RT mode, ray.range.x was advanced to the hit t by closest-hit.
    // A real hit leaves a non-NaN sample after the primary phase.
    bool had_hit = !isnan(state.sample);
    float hitT = state.ray.range.x;

    state.set_had_primary_hit(had_hit);

    // Reprojection: store hit position before overwriting the ray
    if (launchParams.enableReprojection && launchParams.reprojWorldPos) {
        if (had_hit && hitT > 0.0f && hitT < 1e19f) {
            float3 hp = state.ray.origin + hitT * state.ray.direction;
            reprojStoreHit(ray_idx, hp);
        } else {
            reprojStoreMiss(ray_idx);
        }
    }

    if (!had_hit || !launchParams.enablePointLight) {
        state.set_active(false);
        return;
    }

    // Stash primary scalar in ray.t for shadow_finalize to reconstruct color
    float primary_scalar = state.sample;

    float3 hit_point = state.ray.origin + hitT * state.ray.direction;
    float3 light_dir = normalize(launchParams.pointLightPosition - hit_point);

    Ray shadow_ray;
    shadow_ray.origin = hit_point;
    shadow_ray.direction = light_dir;

    float t_near, t_far;
    bool box_hit = intersect_box(shadow_ray,
        launchParams.inrBounds->min, launchParams.inrBounds->max,
        t_near, t_far);

    if (!box_hit) {
        state.set_active(false);
        return;
    }

    t_near = fmaxf(t_near, 0.0f);
    shadow_ray.range = make_float2(t_near, t_far);
    shadow_ray.t = primary_scalar;

    state.ray = shadow_ray;
    state.set_active(true);
    state.sample = nanf("");
    state.collision_product = randf(state.seed);
}

/**
 * @brief Finalize kernel for RT mode (no shadow, no DDA).
 *
 * In RT mode, ray.range.x holds the world-space hit t directly.
 */
__global__ void rt_finalize_kernel(
    unsigned char* framebuffer,
    TraversalStateRT* ray_states,
    int width,
    int height)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= width || y >= height) return;

    int ray_idx = y * width + x;
    const TraversalStateRT& state = ray_states[ray_idx];

    // Ray budgeting: handle skipped pixels
    if (state.is_budget_skipped()) {
        if (launchParams.accumBuffer) {
            if (launchParams.enableReprojection || launchParams.rayBudgetMode == 0) {
                set_pixel(framebuffer, x, y, width, launchParams.accumBuffer[ray_idx]);
            } else {
                set_pixel(framebuffer, x, y, width, stbnGetDisplayColor(ray_idx));
            }
        }
        return;
    }

    float3 bgColor = launchParams.backgroundColor;
    float4 bg = make_float4(bgColor.x, bgColor.y, bgColor.z, 1.0f);
    float4 finalColor;

    if (!isnan(state.sample)) {
        float4 hit_color = applyTransferFunction(state.sample);
        hit_color.w = 1.0f;
        finalColor = over(hit_color, bg);
    } else {
        finalColor = (launchParams.enablePointLight && state.is_light_hit())
            ? make_float4(kLightMarkerColorR, kLightMarkerColorG, kLightMarkerColorB, 1.0f)
            : bg;
    }

    // Reprojection: ray.range.x == world-space hit t in RT mode
    if (launchParams.enableReprojection && launchParams.reprojWorldPos) {
        if (!isnan(state.sample)) {
            float3 hp = state.ray.origin + state.ray.range.x * state.ray.direction;
            reprojStoreHit(ray_idx, hp);
        } else {
            reprojStoreMiss(ray_idx);
        }
    }

    // Post-render accumulation / ray budgeting
    if (launchParams.enableRayBudgeting && launchParams.rayBudgetMode == 1
        && launchParams.accumBuffer && launchParams.stbnSampleCount)
    {
        stbnAccumulate(ray_idx, finalColor);
        finalColor = stbnGetDisplayColor(ray_idx);
    }
    else if (launchParams.enableRayBudgeting &&
             (launchParams.rayBudgetMode == 2 || launchParams.rayBudgetMode == 3)
             && launchParams.accumBuffer && launchParams.stbnSampleCount)
    {
        bool updateDivergence =
            (launchParams.rayBudgetMode != 3) ||
            (launchParams.stbnAdaptivity > 1e-6f &&
             ((launchParams.frameID & (QUANTILE_STBN_HIST_UPDATE_PERIOD - 1u)) == 0u));
        if (updateDivergence) {
            rayBudgetComputeDivergence(finalColor, ray_idx);
        }
        stbnAccumulate(ray_idx, finalColor);
        finalColor = stbnGetDisplayColor(ray_idx);
    }
    else
    {
        float divergence = rayBudgetComputeDivergence(finalColor, ray_idx);

        if (launchParams.enableAccumulation && launchParams.accumID > 0 && launchParams.accumBuffer) {
            int accum_idx = y * width + x;
            float4 accum_color = launchParams.accumBuffer[accum_idx];
            float weight_new = 1.0f / (float)(launchParams.accumID + 1);
            float weight_old = (float)(launchParams.accumID) / (float)(launchParams.accumID + 1);
            finalColor.x = finalColor.x * weight_new + accum_color.x * weight_old;
            finalColor.y = finalColor.y * weight_new + accum_color.y * weight_old;
            finalColor.z = finalColor.z * weight_new + accum_color.z * weight_old;
            finalColor.w = finalColor.w * weight_new + accum_color.w * weight_old;
            launchParams.accumBuffer[accum_idx] = finalColor;
        }
        else if (launchParams.enableAccumulation && launchParams.accumBuffer) {
            int accum_idx = y * width + x;
            launchParams.accumBuffer[accum_idx] = finalColor;
        }

        rayBudgetAssignSkip(ray_idx, divergence);
    }

    set_pixel(framebuffer, x, y, width, finalColor);
}

/**
 * @brief Shadow finalize kernel for RT mode.
 *
 * Primary scalar was stashed in ray.t by rt_shadow_init_kernel.
 * Shadow hit is indicated by non-NaN sample after shadow traversal.
 */
__global__ void rt_shadow_finalize_kernel(
    unsigned char* framebuffer,
    TraversalStateRT* ray_states,
    int width,
    int height)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= width || y >= height) return;

    int ray_idx = y * width + x;
    const TraversalStateRT& state = ray_states[ray_idx];

    if (state.is_budget_skipped()) {
        if (launchParams.accumBuffer) {
            if (launchParams.enableReprojection || launchParams.rayBudgetMode == 0) {
                set_pixel(framebuffer, x, y, width, launchParams.accumBuffer[ray_idx]);
            } else {
                set_pixel(framebuffer, x, y, width, stbnGetDisplayColor(ray_idx));
            }
        }
        return;
    }

    float3 bgColor = launchParams.backgroundColor;
    float4 bg = make_float4(bgColor.x, bgColor.y, bgColor.z, 1.0f);
    float4 finalColor;

    if (state.is_had_primary_hit()) {
        float4 color = applyTransferFunction(state.ray.t);
        color.w = 1.0f;
        bool shadow_hit = !isnan(state.sample);
        calculateAttenuation(color, shadow_hit);
        finalColor = color;
    } else {
        finalColor = (launchParams.enablePointLight && state.is_light_hit())
            ? make_float4(kLightMarkerColorR, kLightMarkerColorG, kLightMarkerColorB, 1.0f)
            : bg;
    }

    // Post-render accumulation / ray budgeting
    if (launchParams.enableRayBudgeting && launchParams.rayBudgetMode == 1
        && launchParams.accumBuffer && launchParams.stbnSampleCount)
    {
        stbnAccumulate(ray_idx, finalColor);
        finalColor = stbnGetDisplayColor(ray_idx);
    }
    else if (launchParams.enableRayBudgeting &&
             (launchParams.rayBudgetMode == 2 || launchParams.rayBudgetMode == 3)
             && launchParams.accumBuffer && launchParams.stbnSampleCount)
    {
        bool updateDivergence =
            (launchParams.rayBudgetMode != 3) ||
            (launchParams.stbnAdaptivity > 1e-6f &&
             ((launchParams.frameID & (QUANTILE_STBN_HIST_UPDATE_PERIOD - 1u)) == 0u));
        if (updateDivergence) {
            rayBudgetComputeDivergence(finalColor, ray_idx);
        }
        stbnAccumulate(ray_idx, finalColor);
        finalColor = stbnGetDisplayColor(ray_idx);
    }
    else
    {
        float divergence = rayBudgetComputeDivergence(finalColor, ray_idx);

        if (launchParams.enableAccumulation && launchParams.accumBuffer && launchParams.accumID > 0) {
            int accum_idx = y * width + x;
            float4 accum_color = launchParams.accumBuffer[accum_idx];
            float weight_new = 1.0f / (float)(launchParams.accumID + 1);
            float weight_old = (float)(launchParams.accumID) / (float)(launchParams.accumID + 1);
            finalColor.x = finalColor.x * weight_new + accum_color.x * weight_old;
            finalColor.y = finalColor.y * weight_new + accum_color.y * weight_old;
            finalColor.z = finalColor.z * weight_new + accum_color.z * weight_old;
            finalColor.w = finalColor.w * weight_new + accum_color.w * weight_old;
            launchParams.accumBuffer[accum_idx] = finalColor;
        }
        else if (launchParams.enableAccumulation && launchParams.accumBuffer) {
            int accum_idx = y * width + x;
            launchParams.accumBuffer[accum_idx] = finalColor;
        }

        rayBudgetAssignSkip(ray_idx, divergence);
    }

    set_pixel(framebuffer, x, y, width, finalColor);
}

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
#ifdef VIZINR_PROFILE
    static cudaEvent_t ev_start, ev_after_init, ev_iter_start, ev_after_traverse, ev_after_inr, ev_before_finalize, ev_after_finalize;
    static bool events_created = false;
    static double accum_init_ms = 0, accum_traverse_ms = 0, accum_inr_ms = 0;
    static double accum_finalize_ms = 0, accum_total_ms = 0, accum_iters = 0;
    static int profile_frame_count = 0;
    constexpr int PROFILE_REPORT_INTERVAL = 50;
    if (!events_created) {
        cudaEventCreate(&ev_start); cudaEventCreate(&ev_after_init);
        cudaEventCreate(&ev_iter_start); cudaEventCreate(&ev_after_traverse);
        cudaEventCreate(&ev_after_inr); cudaEventCreate(&ev_before_finalize);
        cudaEventCreate(&ev_after_finalize);
        events_created = true;
    }
    double frame_traverse_ms = 0, frame_inr_ms = 0;
    cudaEventRecord(ev_start);
#endif

    if (!wavefront_buffers || !wavefront_buffers->d_rt_ray_states || !rt_tracker)
        return;

    TraversalStateRT* ray_states = reinterpret_cast<TraversalStateRT*>(wavefront_buffers->d_rt_ray_states);
    float4* sample_coords = reinterpret_cast<float4*>(wavefront_buffers->d_sample_coords);
    int* sample_ray_indices = reinterpret_cast<int*>(wavefront_buffers->d_sample_ray_indices);
    int* sample_count_ptr = reinterpret_cast<int*>(wavefront_buffers->d_sample_count);

    // Stage 0: Initialize all ray states (RT-specific, no DDA)
    {
        dim3 block(16, 16);
        dim3 grid_size((width + 15) / 16, (height + 15) / 16);
        rt_init_rays_kernel<<<grid_size, block>>>(ray_states, width, height);
    }

#ifdef VIZINR_PROFILE
    cudaEventRecord(ev_after_init);
#endif

    // Primary traversal loop
    int iteration = 0;
    while (iteration < WAVEFRONT_MAX_ITERATIONS) {
        iteration++;

#ifdef VIZINR_PROFILE
        cudaEventRecord(ev_iter_start);
#endif

        wavefront_buffers->resetSampleCounter();

        rt_tracker->trace(
            ray_states, sample_coords, sample_ray_indices,
            sample_count_ptr, wavefront_buffers->wavefront_capacity,
            width, height, lp, grid
        );

#ifdef VIZINR_PROFILE
        cudaEventRecord(ev_after_traverse);
#endif

        wavefront_buffers->syncSampleCount();
        int sample_count = wavefront_buffers->h_sample_count;
        if (sample_count == 0) {
#ifdef VIZINR_PROFILE
            cudaEventSynchronize(ev_after_traverse);
            float t_ms = 0;
            cudaEventElapsedTime(&t_ms, ev_iter_start, ev_after_traverse);
            frame_traverse_ms += t_ms;
#endif
            break;
        }

        float* sample_values = reinterpret_cast<float*>(wavefront_buffers->d_sample_values);
        launch_rt_inr_evaluate(
            sample_coords, sample_ray_indices, ray_states,
            sample_values, sample_count, modelType, cacheStrategy
        );

#ifdef VIZINR_PROFILE
        cudaEventRecord(ev_after_inr);
        cudaEventSynchronize(ev_after_inr);
        {
            float t_ms = 0, i_ms = 0;
            cudaEventElapsedTime(&t_ms, ev_iter_start,     ev_after_traverse);
            cudaEventElapsedTime(&i_ms, ev_after_traverse, ev_after_inr);
            frame_traverse_ms += t_ms;
            frame_inr_ms      += i_ms;
        }
#endif
    }

    // Shadow ray phase
    int shadow_iteration = 0;
    if (enablePointLight) {
        {
            dim3 block(16, 16);
            dim3 grid_size((width + 15) / 16, (height + 15) / 16);
            rt_shadow_init_kernel<<<grid_size, block>>>(ray_states, width, height);
        }

        // Shadow rays also traverse via OptiX (no DDA fallback)
        while (shadow_iteration < WAVEFRONT_MAX_ITERATIONS) {
            shadow_iteration++;
            wavefront_buffers->resetSampleCounter();

            rt_tracker->trace(
                ray_states, sample_coords, sample_ray_indices,
                sample_count_ptr, wavefront_buffers->wavefront_capacity,
                width, height, lp, grid
            );

            wavefront_buffers->syncSampleCount();
            int shadow_count = wavefront_buffers->h_sample_count;
            if (shadow_count == 0) break;

            float* shadow_values = reinterpret_cast<float*>(wavefront_buffers->d_sample_values);
            launch_rt_inr_evaluate(
                sample_coords, sample_ray_indices, ray_states,
                shadow_values, shadow_count, modelType, cacheStrategy
            );
        }

#ifdef VIZINR_PROFILE
        cudaEventRecord(ev_before_finalize);
#endif
        {
            dim3 block(16, 16);
            dim3 grid_size((width + 15) / 16, (height + 15) / 16);
            rt_shadow_finalize_kernel<<<grid_size, block>>>(
                framebuffer, ray_states, width, height);
        }
    } else {
#ifdef VIZINR_PROFILE
        cudaEventRecord(ev_before_finalize);
#endif
        dim3 block(16, 16);
        dim3 grid_size((width + 15) / 16, (height + 15) / 16);
        rt_finalize_kernel<<<grid_size, block>>>(
            framebuffer, ray_states, width, height);
    }

    cudaDeviceSynchronize();

#ifdef VIZINR_PROFILE
    cudaEventRecord(ev_after_finalize);
    cudaEventSynchronize(ev_after_finalize);
    {
        float init_ms = 0, finalize_ms = 0, total_ms = 0;
        cudaEventElapsedTime(&init_ms,     ev_start,           ev_after_init);
        cudaEventElapsedTime(&finalize_ms, ev_before_finalize, ev_after_finalize);
        cudaEventElapsedTime(&total_ms,    ev_start,           ev_after_finalize);
        accum_init_ms     += init_ms;
        accum_traverse_ms += frame_traverse_ms;
        accum_inr_ms      += frame_inr_ms;
        accum_finalize_ms += finalize_ms;
        accum_total_ms    += total_ms;
        accum_iters       += iteration;
    }
    profile_frame_count++;
    if (profile_frame_count >= PROFILE_REPORT_INTERVAL) {
        double inv = 1.0 / profile_frame_count;
        printf("[PROFILE] RT avg over %d frames: "
               "init=%.2f ms, traverse=%.2f ms, INR=%.2f ms, finalize=%.2f ms, "
               "total=%.2f ms, iters=%.1f\n",
               profile_frame_count,
               accum_init_ms     * inv,
               accum_traverse_ms * inv,
               accum_inr_ms      * inv,
               accum_finalize_ms * inv,
               accum_total_ms    * inv,
               accum_iters       * inv);
        fflush(stdout);
        accum_init_ms = accum_traverse_ms = accum_inr_ms = 0;
        accum_finalize_ms = accum_total_ms = accum_iters = 0;
        profile_frame_count = 0;
    }
#endif

    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        printf("CUDA Error in RT wavefront tracking: %s\n", cudaGetErrorString(err));
    }
}

} // namespace renderer::launch::wavefront
