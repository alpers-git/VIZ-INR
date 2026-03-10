#pragma once

#include <cuda_runtime.h>

struct MacrocellGrid;
struct WavefrontBuffers;
struct TraversalState;
struct TraversalStateRT;
struct MultiWaveExtras;
struct LaunchParameters;
class OptiXRTTracker;

namespace renderer::launch::wavefront {

void launch_wavefront_tracking(
    unsigned char* framebuffer,
    int width,
    int height,
    MacrocellGrid* grid,
    WavefrontBuffers* wavefront_buffers,
    int modelType,
    int cacheStrategy,
    bool enablePointLight = false);

void launch_multi_wavefront_tracking(
    unsigned char* framebuffer,
    int width,
    int height,
    MacrocellGrid* grid,
    WavefrontBuffers* wavefront_buffers,
    int modelType,
    int cacheStrategy,
    bool enablePointLight = false);

void launch_wavefront_init_rays(
    TraversalState* ray_states,
    int* active_ray_count,
    int width,
    int height,
    MacrocellGrid* grid);

void launch_wavefront_traverse(
    TraversalState* ray_states,
    float4* sample_coords,
    int* sample_ray_indices,
    int* sample_count,
    int wavefront_capacity,
    int width,
    int height,
    MacrocellGrid* grid);

void launch_wavefront_inr_evaluate(
    float4* sample_coords,
    int* sample_ray_indices,
    TraversalState* ray_states,
    float* sample_values,
    int sample_count,
    int modelType,
    int cacheStrategy);

void launch_wavefront_finalize(
    unsigned char* framebuffer,
    TraversalState* ray_states,
    int width,
    int height);

void launch_wavefront_shadow_init_single(
    TraversalState* ray_states,
    int width,
    int height,
    MacrocellGrid* grid);

void launch_wavefront_shadow_init_mis(
    TraversalState* ray_states,
    MultiWaveExtras* mw_extras,
    int width,
    int height,
    MacrocellGrid* grid);

void launch_wavefront_shadow_finalize(
    unsigned char* framebuffer,
    TraversalState* ray_states,
    int width,
    int height);

void launch_init_mw_extras(MultiWaveExtras* mw_extras, int count);

void launch_multiwave_init_rays(
    TraversalState* ray_states,
    int* active_ray_count,
    int width,
    int height,
    MacrocellGrid* grid);

void launch_multiwave_traverse(
    TraversalState* ray_states,
    MultiWaveExtras* mw_extras,
    float4* sample_coords,
    int* sample_ray_indices,
    float* sample_t_values,
    float* sample_collision_products,
    float* sample_tau,
    int* sample_count,
    int batch_capacity,
    int num_waves,
    int width,
    int height,
    MacrocellGrid* grid);

void launch_multiwave_process_samples(
    TraversalState* ray_states,
    MultiWaveExtras* mw_extras,
    float4* sample_coords,
    int* sample_ray_indices,
    float* sample_t_values,
    float* sample_collision_products,
    float* sample_tau,
    float* sample_values,
    int sample_count,
    MacrocellGrid* grid);

void launch_multiwave_finalize(
    unsigned char* framebuffer,
    TraversalState* ray_states,
    MultiWaveExtras* mw_extras,
    int width,
    int height);

void launch_multiwave_morton_sort(
    float4* sample_coords,
    int* sample_ray_indices,
    float* sample_t_values,
    float* sample_collision_products,
    float* sample_tau,
    int sample_count);

void launch_multiwave_inr_evaluate(
    float4* sample_coords,
    float* sample_values,
    int sample_count,
    int modelType,
    int cacheStrategy);

void launch_multiwave_update_resolved_front(
    TraversalState* ray_states,
    MultiWaveExtras* mw_extras,
    int width,
    int height);

void spatial_sort_wavefront(
    const float4* sample_coords,
    const int* sample_ray_indices,
    int sample_count,
    float4** out_sorted_coords,
    int** out_sorted_ray_indices);

void launch_rt_wavefront_tracking(
    unsigned char* framebuffer,
    int width,
    int height,
    MacrocellGrid* grid,
    WavefrontBuffers* wavefront_buffers,
    int modelType,
    int cacheStrategy,
    bool enablePointLight,
    OptiXRTTracker* rt_tracker,
    const LaunchParameters& lp);

void launch_rt_inr_evaluate(
    float4* sample_coords,
    int* sample_ray_indices,
    TraversalStateRT* ray_states,
    float* sample_values,
    int sample_count,
    int modelType,
    int cacheStrategy);

} // namespace renderer::launch::wavefront