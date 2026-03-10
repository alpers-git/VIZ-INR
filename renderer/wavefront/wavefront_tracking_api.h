#pragma once

/**
 * @file wavefront_tracking_api.h
 * @brief Host-side interface for wavefront tracking resources
 */

struct MacrocellGrid;

constexpr int DEFAULT_BATCH_CAPACITY = 4 * 1024 * 1024;  // 4M samples

struct WavefrontBuffers {
    void* d_sample_coords;
    void* d_sample_values;
    void* d_sample_ray_indices;
    void* d_sample_count;
    void* d_ray_states;
    void* d_active_ray_count;

    void* d_mw_extras;
    void* d_sample_t_values;
    void* d_sample_collision_products;
    void* d_sample_tau;

    void* d_rt_ray_states;           // TraversalStateRT* (RT-only, no DDA)

    int wavefront_capacity;
    int num_pixels;

    int h_sample_count;
    int h_active_ray_count;

    WavefrontBuffers();
    ~WavefrontBuffers();

    void allocate(int pixels, int capacity = DEFAULT_BATCH_CAPACITY);
    void free();
    void resetForNewFrame();
    void resetSampleCounter();
    void syncCounters();
    void syncSampleCount();
};