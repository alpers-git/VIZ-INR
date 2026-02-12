#include <cuda_runtime.h>
#include "rt_utils.cuh"
#include "mathHelpers.h"
#include "transferFunction.h"
#include "launchParameters.h"
#include "INR/fcnn_model_tc.cuh"  // Tensor core optimized model (includes fcnn_model.cuh)
#include "renderer.h"
#include "macrocellGrid.cuh"
#include "dda.h"
#include "sampler.cuh"

// Simple POD struct in constant memory - contains only device pointers
__constant__ LaunchParameters launchParams;

// Include batched_sampler AFTER launchParams definition so it can access it
#include "batched_sampler.cuh"  // Unified batched evaluation with cache integration
#include "spatial_sort.cuh"    // Morton-code sorting for tensor-core batch coherence
#include "ray_coherence.cuh"   // Active-ray compaction + macrocell Morton sort

constexpr float kLightMarkerRadius = 0.05f;
constexpr float kLightMarkerColorR = 1.0f;
constexpr float kLightMarkerColorG = 0.95f;
constexpr float kLightMarkerColorB = 0.85f;

//=============================================================================
// SHARED HELPER FUNCTIONS
//=============================================================================

__device__ float4 applyTransferFunction(float val)
{
    return launchParams.transferFunction->map(val);
}

__device__ float randf(unsigned int &seed)
{
    constexpr unsigned int PHILOX_M0 = 0xD2511F53u;
    constexpr unsigned int PHILOX_M1 = 0xCD9E8D57u;
    
    unsigned int s0 = seed;
    unsigned int s1 = seed >> 16;
    
    unsigned int hi = __umulhi(s0, PHILOX_M0);
    unsigned int lo = s0 * PHILOX_M1;
    s0 = hi ^ s1;
    s1 = lo;
    
    seed = (s0 << 16) ^ s1;
    seed = (seed * 1664525u) + 1013904223u;
    
    return float(s0) * (1.0f / 4294967296.0f);
}

__device__ float length_f3(float3 v)
{
    return sqrtf(v.x * v.x + v.y * v.y + v.z * v.z);
}

/**
 * @brief Calculate color attenuation based on shadow condition
 * 
 * If shadow_hit is false (ray is not in shadow):
 *   Applies illumination: color = 0.9 * intensity * color + ambient
 * If shadow_hit is true (ray is in shadow):
 *   Darkens the color: color *= ambient * intensity
 * 
 * @param color The color to attenuate (modified in-place, RGB components)
 * @param shadow_hit Whether the shadow ray hit something (true = in shadow)
 */
__device__ void calculateAttenuation(float4 &color, bool shadow_hit)
{
    float intensity = launchParams.pointLightIntensity;
    float ambient = launchParams.ambientTerm;
    
    if (!shadow_hit) {
        // Not in shadow - apply illumination with ambient term
        color.x = (1.f-ambient) * intensity * color.x + ambient;
        color.y = (1.f-ambient) * intensity * color.y + ambient;
        color.z = (1.f-ambient) * intensity * color.z + ambient;
    } else {
        // In shadow - darken with ambient term
        color.x *= ambient * intensity;
        color.y *= ambient * intensity;
        color.z *= ambient * intensity;
    }
}

// Default INR model type alias for explicit instantiation
using DefaultINRModel = neural::FCNNModelDevice;

//=============================================================================
// RENDERING STRATEGY IMPLEMENTATIONS
//=============================================================================

template<typename INRModel, typename Sampler>
__device__ void ray_march_impl(const Ray &ray, float dt, float2 range, 
    Sampler sampler, RayPayload &payload)
{
    float t = range.x;
    float4 accumulated_color = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    constexpr float EARLY_TERMINATION_ALPHA = 0.98f;
    constexpr int MAX_STEPS = 50;
    const float timeStep = launchParams.timeStep;
    
    int step_count = 0;
    while (t < range.y && step_count < MAX_STEPS)
    {
        float3 sample_pos = ray.origin + t * ray.direction;
        float value = sampler.sample(make_float4(sample_pos.x, sample_pos.y, sample_pos.z, timeStep));
        
        float4 sample_color = applyTransferFunction(value);
        sample_color.w = 1.0f - powf(1.0f - sample_color.w, dt);
        
        accumulated_color = over(accumulated_color, sample_color);
        
        if (accumulated_color.w >= EARLY_TERMINATION_ALPHA)
        {
            accumulated_color.w = 1.0f;
            break;
        }
        
        t += dt;
        step_count++;
    }
    payload.color = accumulated_color;
    payload.hit = (accumulated_color.w > 0.0f);
    payload.hitT = t;
}

/**
 * @brief Ray marching with compile-time cache strategy dispatch
 * 
 * Templated on CacheStrategy for zero runtime GPU branching.
 * The appropriate sampler is created at compile time.
 */
template<CacheStrategy Cache, typename INRModel>
__device__ void ray_march(const Ray &ray, float dt, float2 range, 
    unsigned int &seed, RayPayload &payload)
{
    const INRModel* __restrict__ model = reinterpret_cast<INRModel*>(launchParams.inrModel);
    
    // Compile-time sampler selection - no runtime branching!
    if constexpr (Cache == CacheStrategy::TSS) {
        TemporalCacheMem* d_cache = reinterpret_cast<TemporalCacheMem*>(launchParams.temporalCache);
        auto sampler = makeTSSSampler(model, d_cache, seed);
        ray_march_impl<INRModel>(ray, dt, range, sampler, payload);
    } else if constexpr (Cache == CacheStrategy::LAZY) {
        CacheMem* d_cache = reinterpret_cast<CacheMem*>(launchParams.surfaceCache);
        auto sampler = makeLazySampler(model, d_cache);
        ray_march_impl<INRModel>(ray, dt, range, sampler, payload);
    } else if constexpr (Cache == CacheStrategy::ACCUMULATION) {
        AccumulationCacheMem* d_cache = reinterpret_cast<AccumulationCacheMem*>(launchParams.accumulationCache);
        auto sampler = makeAccumulationSampler(model, d_cache, seed);
        ray_march_impl<INRModel>(ray, dt, range, sampler, payload);
    } else {
        auto sampler = makeDirectSampler(model);
        ray_march_impl<INRModel>(ray, dt, range, sampler, payload);
    }
}

/**
 * @brief Delta tracking with templated sampler
 * 
 * The sampler type is determined at compile time, eliminating runtime branching
 * on cache strategy. The sampler carries its cache memory (if any) internally.
 */
template<typename INRModel, typename Sampler>
__device__ void delta_tracking_impl(
    const Ray &ray, float dt, float2 range, 
    MacrocellGrid* grid_ptr, unsigned int &seed,
    Sampler sampler, RayPayload &payload)
{
    payload.color = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    payload.hit = false;
    payload.hitT = range.y;
    if (!grid_ptr || !grid_ptr->d_majorants_texture)
    {
        return;
    }

    // Cache frequently accessed values in registers
    const MacrocellGrid& grid = *grid_ptr;
    const float3 bounds_min = grid.bounds.min;
    const float3 bounds_max = grid.bounds.max;
    const uint3 dims = grid.dims;
    const float timeStep = launchParams.timeStep;

    
    // Compute coordinate conversion factors using vectorized operations
    const float3 world_bounds_size = bounds_max - bounds_min;
    const float3 world_to_grid_scale = make_float3(
        float(dims.x) / world_bounds_size.x,
        float(dims.y) / world_bounds_size.y,
        float(dims.z) / world_bounds_size.z
    );
    
    // Compute scaled ray direction in grid space and its length
    const float3 grid_dir_unnormalized = ray.direction * world_to_grid_scale;
    const float grid_dir_length = length_f3(grid_dir_unnormalized);
    
    // Early exit for degenerate rays
    if (grid_dir_length <= 1e-8f)
    {
        payload.color = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        payload.hit = false;
        return;
    }
    
    const float inv_grid_dir_length = 1.0f / grid_dir_length;
    const float3 grid_direction = grid_dir_unnormalized * inv_grid_dir_length;
    const float world_per_grid = inv_grid_dir_length;
    
    // Hoist invariants out of lambda
    const float range_min = range.x;
    const float range_max = range.y;
    const float3 ray_origin = ray.origin;
    const float3 ray_direction = ray.direction;
    const int dims_x = (int)dims.x;
    const int dims_y = (int)dims.y;
    const int dims_z = (int)dims.z;
    
    // Lambda for processing each macrocell - explicit captures for compiler optimization
    auto process_cell = [&seed, &payload, &grid, &sampler,
                         dims_x, dims_y, dims_z, dt, grid_dir_length,
                         range_min, range_max, world_per_grid,
                         ray_origin, ray_direction, timeStep]
                        (int3 cellIdx, float cell_t0_grid, float cell_t1_grid) -> bool {
        // Validate cell indices with single branch
        if (cellIdx.x < 0 || cellIdx.x >= dims_x ||
            cellIdx.y < 0 || cellIdx.y >= dims_y ||
            cellIdx.z < 0 || cellIdx.z >= dims_z)
            return true;
        
        // Get majorant for this macrocell
        const float majorant = grid.getMajorant(cellIdx.x, cellIdx.y, cellIdx.z);
        
        if (majorant < 1e-6f)
            return true;
        
        // Precompute invariants for this cell
        const float inv_majorant = 1.0f / majorant;
        const int cell_linear_idx = grid.getIndex(cellIdx.x, cellIdx.y, cellIdx.z);
        
        // Delta tracking loop within this cell
        float t_grid = cell_t0_grid;
        
        while (t_grid < cell_t1_grid)
        {
            // Sample exponential distance and advance
            const float u = randf(seed);
            const float step_grid = -__logf(1.0f - u) * inv_majorant * dt * grid_dir_length;
            t_grid += step_grid;

            // Early exit if we crossed cell boundary
            if (t_grid >= cell_t1_grid)
                break;

            // Compute world t and check overall volume range
            const float t_world = range_min + t_grid * world_per_grid;
            if (t_world >= range_max)
                return false;

            // World-space sample position using fused multiply-add
            const float3 world_pos = ray_origin + t_world * ray_direction;
            
            // Evaluate using the templated sampler (no runtime branching on cache strategy)
            const float scalar = sampler.sample(make_float4(world_pos.x, world_pos.y, world_pos.z, timeStep));
            
            // Update min/max with single memory access
            float2 current_minmax = grid.d_minmax[cell_linear_idx];
            grid.d_minmax[cell_linear_idx] = make_float2(
                fminf(current_minmax.x, scalar),
                fmaxf(current_minmax.y, scalar)
            );
            
            const float4 sample_color = applyTransferFunction(scalar);
            
            // Collision test with precomputed reciprocal
            const float collision_test = randf(seed);
            
            if (collision_test < sample_color.w * inv_majorant)
            {
                payload.color = sample_color;
                payload.hit = true;
                //Calculate the world space hit distance
                payload.hitT = t_world;
                payload.color.w = 1.0f;
                return false;
            }
        }
        
        return true;
    };
    
    // Setup DDA call with precomputed values
    const float3 world_start = ray_origin + range_min * ray_direction;
    const float3 grid_start = (world_start - bounds_min) * world_to_grid_scale;
    const float t_max_grid = (range_max - range_min) * grid_dir_length;
    const dda::uint3_dda grid_dims_struct = {dims.x, dims.y, dims.z};
    
    dda::dda3(grid_start, grid_direction, t_max_grid, grid_dims_struct, process_cell, false);
}

/**
 * @brief Delta tracking with compile-time cache strategy dispatch
 * 
 * Templated on CacheStrategy for zero runtime GPU branching.
 * The appropriate sampler is created at compile time.
 */
template<CacheStrategy Cache, typename INRModel>
__device__ void delta_tracking(const Ray &ray, float dt, float2 range, 
    MacrocellGrid* grid_ptr, unsigned int &seed, RayPayload &payload)
{
    const INRModel* __restrict__ model = reinterpret_cast<INRModel*>(launchParams.inrModel);
    
    // Compile-time sampler selection - no runtime branching!
    if constexpr (Cache == CacheStrategy::TSS) {
        TemporalCacheMem* d_cache = reinterpret_cast<TemporalCacheMem*>(launchParams.temporalCache);
        auto sampler = makeTSSSampler(model, d_cache, seed);
        delta_tracking_impl<INRModel>(ray, dt, range, grid_ptr, seed, sampler, payload);
    } else if constexpr (Cache == CacheStrategy::LAZY) {
        CacheMem* d_cache = reinterpret_cast<CacheMem*>(launchParams.surfaceCache);
        auto sampler = makeLazySampler(model, d_cache);
        delta_tracking_impl<INRModel>(ray, dt, range, grid_ptr, seed, sampler, payload);
    } else if constexpr (Cache == CacheStrategy::ACCUMULATION) {
        AccumulationCacheMem* d_cache = reinterpret_cast<AccumulationCacheMem*>(launchParams.accumulationCache);
        auto sampler = makeAccumulationSampler(model, d_cache, seed);
        delta_tracking_impl<INRModel>(ray, dt, range, grid_ptr, seed, sampler, payload);
    } else {
        auto sampler = makeDirectSampler(model);
        delta_tracking_impl<INRModel>(ray, dt, range, grid_ptr, seed, sampler, payload);
    }
}

//=============================================================================
// MACROCELL VISUALIZATION
//=============================================================================

__device__ void visualize_macrocells(const Ray &ray, float dt, float2 range, 
    MacrocellGrid* grid_ptr, unsigned int &seed, RayPayload &payload)
{
    payload.color = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    payload.hit = false;
    payload.hitT = range.y;
    if (!grid_ptr || !grid_ptr->d_majorants_texture)
        return;

    // Cache frequently accessed values in registers
    const MacrocellGrid& grid = *grid_ptr;
    const float3 bounds_min = grid.bounds.min;
    const float3 bounds_max = grid.bounds.max;
    const uint3 dims = grid.dims;

    float4 result = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    
    // Compute coordinate conversion factors
    const float3 world_bounds_size = bounds_max - bounds_min;
    const float3 world_to_grid_scale = make_float3(
        float(dims.x) / world_bounds_size.x,
        float(dims.y) / world_bounds_size.y,
        float(dims.z) / world_bounds_size.z
    );
    
    // Compute scaled ray direction in grid space
    const float3 grid_dir_unnormalized = ray.direction * world_to_grid_scale;
    const float grid_dir_length = length_f3(grid_dir_unnormalized);
    
    // Early exit for degenerate rays
    if (grid_dir_length <= 1e-8f)
        return;
    
    const float inv_grid_dir_length = 1.0f / grid_dir_length;
    const float3 grid_direction = grid_dir_unnormalized * inv_grid_dir_length;
    
    // Grid dimensions for bounds checking
    const int dims_x = (int)dims.x;
    const int dims_y = (int)dims.y;
    const int dims_z = (int)dims.z;
    
    // Lambda for processing each macrocell - simple compositing like OptiX version
    auto process_cell = [&](int3 cellIdx, float cell_t0_grid, float cell_t1_grid) -> bool {
        // Validate cell indices
        if (cellIdx.x < 0 || cellIdx.x >= dims_x ||
            cellIdx.y < 0 || cellIdx.y >= dims_y ||
            cellIdx.z < 0 || cellIdx.z >= dims_z)
            return true;
        
        // Get majorant for this macrocell
        const float majorant = grid.getMajorant(cellIdx.x, cellIdx.y, cellIdx.z);
        
        // Create white color with alpha = majorant (matching OptiX behavior)
        // float4 c = make_float4(1.f, 1.f, 1.f, majorant);
        float4 c = make_float4(1.0f, 1.0f, 1.0f, majorant);
        
        // Front-to-back compositing
        payload.color = over(payload.color, c);
        payload.hit = true;

        return true;  // Keep going through all cells
    };
    
    // Setup DDA call
    const float range_min = range.x;
    const float range_max = range.y;
    const float3 world_start = ray.origin + range_min * ray.direction;
    const float3 grid_start = (world_start - bounds_min) * world_to_grid_scale;
    const float t_max_grid = (range_max - range_min) * grid_dir_length;
    const dda::uint3_dda grid_dims_struct = {dims.x, dims.y, dims.z};
    
    dda::dda3(grid_start, grid_direction, t_max_grid, grid_dims_struct, process_cell, false);
}

//=============================================================================
// RENDER KERNEL - Compile-time strategy and cache dispatch
//=============================================================================

template<RenderStrategy Strategy, CacheStrategy Cache, typename INRModel>
__global__ void render_kernel(unsigned char *framebuffer, int width, int height)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height)
        return;

    // Generate ray for this pixel
    uint2 pixel_id = make_uint2(x, y);
    uint2 resolution = make_uint2(width, height);
    
    // Initialize per-pixel RNG seed to ensure uncorrelated random numbers between rays
    // Combine pixel coordinates, frame ID, and base seed for unique per-pixel randomness
    unsigned int seed = launchParams.rngSeed;
    seed ^= launchParams.frameID;  // Vary seed by frame for temporal variation
    seed ^= (pixel_id.x * 73856093u) ^ (pixel_id.y * 19349663u);
    
    // Generate jitter using per-pixel random seed
    float2 jitter = make_float2(randf(seed), randf(seed));

    const Camera &camera = *launchParams.camera;
    Ray ray = generate_camera_ray(camera, pixel_id, resolution, jitter);

    // Cache constant memory reads
    float3 box_min = launchParams.inrBounds->min;
    float3 box_max = launchParams.inrBounds->max;
    float3 bgColor = launchParams.backgroundColor;
    float dt = launchParams.dt;

    float t_light = 0.0f;
    bool light_hit = launchParams.enablePointLight &&
                     intersect_sphere(ray, launchParams.pointLightPosition, kLightMarkerRadius, t_light);

    float t_near, t_far;
    bool hit = intersect_box(ray, box_min, box_max, t_near, t_far);
    
    float4 finalColor = make_float4(bgColor.x, bgColor.y, bgColor.z, 1.0f);
    RayPayload payload;
    if (hit)
    {
        t_near = fmaxf(t_near, 0.0f);
        if (light_hit) {
            t_far = fminf(t_far, t_light);
            if (t_far <= t_near) {
                finalColor = make_float4(kLightMarkerColorR, kLightMarkerColorG, kLightMarkerColorB, 1.0f);
                set_pixel(framebuffer, x, y, width, finalColor);
                return;
            }
        }
        
        if constexpr (Strategy == RenderStrategy::RAY_MARCHER) {
            ray_march<Cache, INRModel>(ray, dt, make_float2(t_near, t_far), seed, payload);
        } 
        else if constexpr (Strategy == RenderStrategy::DELTA_TRACKER) {
            delta_tracking<Cache, INRModel>(ray, dt, make_float2(t_near, t_far), 
                launchParams.macrocellGrid, seed, payload);
        }
        else if constexpr (Strategy == RenderStrategy::MAJORANT_VISUALIZER) {
            visualize_macrocells(ray, dt, make_float2(t_near, t_far), 
                launchParams.macrocellGrid, seed, payload);
        }
        if(launchParams.enablePointLight && payload.color.w > 0.0f)
        {
            //Create a shadow ray from the sample point towards the light
            Ray shadow_ray;
            shadow_ray.origin = ray.origin + payload.hitT * ray.direction; // Hit point
            shadow_ray.direction = normalize(launchParams.pointLightPosition - shadow_ray.origin); // Direction to light
            RayPayload shadow_payload;
            intersect_box(shadow_ray, box_min, box_max, t_near, t_far);
            t_near = fmaxf(t_near, 0.0f);
            
            if constexpr (Strategy == RenderStrategy::RAY_MARCHER) {
                ray_march<Cache, INRModel>(shadow_ray, dt, make_float2(t_near, t_far),
                                seed, shadow_payload);
                if(!shadow_payload.hit)
                {
                    //Darken based on the 1-w of the shadow payload color (which represents transmittance)
                    payload.color.x = 0.9f * (1.0f - shadow_payload.color.w) * launchParams.pointLightIntensity *
                                    payload.color.x + 0.1f;
                    payload.color.y = 0.9f * (1.0f - shadow_payload.color.w) * launchParams.pointLightIntensity *
                                    payload.color.y + 0.1f;
                    payload.color.z = 0.9f * (1.0f - shadow_payload.color.w) * launchParams.pointLightIntensity *
                                    payload.color.z + 0.1f;
                }
                else
                {
                    // In shadow - darken color by light intensity factor
                    payload.color.x *= 0.1f;
                    payload.color.y *= 0.1f;
                    payload.color.z *= 0.1f;
                }
            } 
            else if constexpr (Strategy == RenderStrategy::DELTA_TRACKER) {
                delta_tracking<Cache, INRModel>(shadow_ray, dt,
                    make_float2(t_near, t_far), launchParams.macrocellGrid, seed, shadow_payload);
                calculateAttenuation(payload.color, shadow_payload.hit);
            }
            else if constexpr (Strategy == RenderStrategy::MAJORANT_VISUALIZER) {
                visualize_macrocells(shadow_ray, dt, 
                    make_float2(t_near, t_far), launchParams.macrocellGrid, seed, shadow_payload);
            }
        }
        finalColor = over(payload.color, finalColor);
    }
    else if (light_hit)
    {
        finalColor = make_float4(kLightMarkerColorR, kLightMarkerColorG, kLightMarkerColorB, 1.0f);
    }

    // Apply accumulation blending if enabled
    if (launchParams.enableAccumulation && launchParams.accumBuffer && launchParams.accumID > 0)
    {
        // Index for float4 accumulation buffer
        int accum_idx = y * width + x;
        float4 accum_color = launchParams.accumBuffer[accum_idx];
        
        // Blend: finalColor = (newColor + accumID * accumColor) / (accumID + 1)
        const float weight_new = 1.0f / (float)(launchParams.accumID + 1);
        const float weight_old = (float)(launchParams.accumID) / (float)(launchParams.accumID + 1);
        
        finalColor.x = finalColor.x * weight_new + accum_color.x * weight_old;
        finalColor.y = finalColor.y * weight_new + accum_color.y * weight_old;
        finalColor.z = finalColor.z * weight_new + accum_color.z * weight_old;
        finalColor.w = finalColor.w * weight_new + accum_color.w * weight_old;
        
        // Update accumulation buffer
        launchParams.accumBuffer[accum_idx] = finalColor;
    }
    else if (launchParams.enableAccumulation && launchParams.accumBuffer)
    {
        // First frame: just store the color
        int accum_idx = y * width + x;
        launchParams.accumBuffer[accum_idx] = finalColor;
    }

    set_pixel(framebuffer, x, y, width, finalColor);
}

//=============================================================================
// FRAMEBUFFER SCALING
//=============================================================================

__global__ void scale_framebuffer_kernel(unsigned char *src, unsigned char *dst,
                                         int src_width, int src_height,
                                         int dst_width, int dst_height)
{
    int dst_x = blockIdx.x * blockDim.x + threadIdx.x;
    int dst_y = blockIdx.y * blockDim.y + threadIdx.y;

    if (dst_x >= dst_width || dst_y >= dst_height)
        return;

    // Calculate corresponding source coordinates using nearest neighbor scaling
    float scale_x = (float)src_width / (float)dst_width;
    float scale_y = (float)src_height / (float)dst_height;

    int src_x = (int)(dst_x * scale_x);
    int src_y = (int)(dst_y * scale_y);

    // Clamp to source bounds
    src_x = min(src_x, src_width - 1);
    src_y = min(src_y, src_height - 1);

    int src_idx = (src_y * src_width + src_x) * 4;
    int dst_idx = (dst_y * dst_width + dst_x) * 4;

    // Copy RGBA values
    dst[dst_idx + 0] = src[src_idx + 0]; // R
    dst[dst_idx + 1] = src[src_idx + 1]; // G
    dst[dst_idx + 2] = src[src_idx + 2]; // B
    dst[dst_idx + 3] = src[src_idx + 3]; // A
}

//=============================================================================
// KERNEL LAUNCH FUNCTIONS - Explicit Instantiation
//=============================================================================

// Explicit template instantiation for all Strategy × Cache combinations
// RAY_MARCHER now supports all cache strategies
template __global__ void render_kernel<RenderStrategy::RAY_MARCHER, CacheStrategy::NONE, DefaultINRModel>(unsigned char*, int, int);
template __global__ void render_kernel<RenderStrategy::RAY_MARCHER, CacheStrategy::LAZY, DefaultINRModel>(unsigned char*, int, int);
template __global__ void render_kernel<RenderStrategy::RAY_MARCHER, CacheStrategy::TSS, DefaultINRModel>(unsigned char*, int, int);
template __global__ void render_kernel<RenderStrategy::RAY_MARCHER, CacheStrategy::ACCUMULATION, DefaultINRModel>(unsigned char*, int, int);

// DELTA_TRACKER needs all cache strategies
template __global__ void render_kernel<RenderStrategy::DELTA_TRACKER, CacheStrategy::NONE, DefaultINRModel>(unsigned char*, int, int);
template __global__ void render_kernel<RenderStrategy::DELTA_TRACKER, CacheStrategy::LAZY, DefaultINRModel>(unsigned char*, int, int);
template __global__ void render_kernel<RenderStrategy::DELTA_TRACKER, CacheStrategy::TSS, DefaultINRModel>(unsigned char*, int, int);
template __global__ void render_kernel<RenderStrategy::DELTA_TRACKER, CacheStrategy::ACCUMULATION, DefaultINRModel>(unsigned char*, int, int);

// MAJORANT_VISUALIZER doesn't use cache
template __global__ void render_kernel<RenderStrategy::MAJORANT_VISUALIZER, CacheStrategy::NONE, DefaultINRModel>(unsigned char*, int, int);

// Kernel launcher with compile-time dispatch on both Strategy and CacheStrategy
// Host-side switch selects the appropriate fully-specialized kernel - zero GPU branching
static void launch_render_impl(RenderStrategy strategy, CacheStrategy cache, 
                               unsigned char* fb, int w, int h, 
                               dim3 grid, dim3 block, MacrocellGrid* mc)
{
    switch (strategy) {
        case RenderStrategy::RAY_MARCHER:
            // Ray marcher dispatches on cache strategy
            switch (cache) {
                case CacheStrategy::TSS:
                    render_kernel<RenderStrategy::RAY_MARCHER, CacheStrategy::TSS, DefaultINRModel><<<grid, block>>>(fb, w, h);
                    break;
                case CacheStrategy::LAZY:
                    render_kernel<RenderStrategy::RAY_MARCHER, CacheStrategy::LAZY, DefaultINRModel><<<grid, block>>>(fb, w, h);
                    break;
                case CacheStrategy::ACCUMULATION:
                    render_kernel<RenderStrategy::RAY_MARCHER, CacheStrategy::ACCUMULATION, DefaultINRModel><<<grid, block>>>(fb, w, h);
                    break;
                default:
                    render_kernel<RenderStrategy::RAY_MARCHER, CacheStrategy::NONE, DefaultINRModel><<<grid, block>>>(fb, w, h);
                    break;
            }
            break;
        case RenderStrategy::DELTA_TRACKER:
            // Delta tracker dispatches on cache strategy
            switch (cache) {
                case CacheStrategy::TSS:
                    render_kernel<RenderStrategy::DELTA_TRACKER, CacheStrategy::TSS, DefaultINRModel><<<grid, block>>>(fb, w, h);
                    break;
                case CacheStrategy::LAZY:
                    render_kernel<RenderStrategy::DELTA_TRACKER, CacheStrategy::LAZY, DefaultINRModel><<<grid, block>>>(fb, w, h);
                    break;
                case CacheStrategy::ACCUMULATION:
                    render_kernel<RenderStrategy::DELTA_TRACKER, CacheStrategy::ACCUMULATION, DefaultINRModel><<<grid, block>>>(fb, w, h);
                    break;
                default:
                    render_kernel<RenderStrategy::DELTA_TRACKER, CacheStrategy::NONE, DefaultINRModel><<<grid, block>>>(fb, w, h);
                    break;
            }
            break;
        case RenderStrategy::MAJORANT_VISUALIZER:
            render_kernel<RenderStrategy::MAJORANT_VISUALIZER, CacheStrategy::NONE, DefaultINRModel><<<grid, block>>>(fb, w, h);
            break;
    }
}

extern "C" void launch_render_2D(
    unsigned char *framebuffer, int width, int height, 
    int strategy, int modelType, int cacheStrategy, MacrocellGrid* macrocellGrid = nullptr)
{
    dim3 block_size(16, 16);
    dim3 grid_size((width + block_size.x - 1) / block_size.x,
                   (height + block_size.y - 1) / block_size.y);

    if (strategy < 0 || strategy > 2) {
        printf("Invalid strategy: %d\n", strategy);
        return;
    }

    launch_render_impl(static_cast<RenderStrategy>(strategy), 
                       static_cast<CacheStrategy>(cacheStrategy),
                       framebuffer, width, height, grid_size, block_size, macrocellGrid);

    cudaError_t err = cudaDeviceSynchronize();
    if (err != cudaSuccess) {
        printf("CUDA Error: %s\n", cudaGetErrorString(err));
    }
}

extern "C" void upload_launch_params(const LaunchParameters *params)
{
    // Upload POD struct to constant memory
    cudaMemcpyToSymbol(launchParams, params, sizeof(LaunchParameters));
}

extern "C" void launch_scale_framebuffer(unsigned char *src, unsigned char *dst,
                                         int src_width, int src_height,
                                         int dst_width, int dst_height)
{
    dim3 block_size(16, 16);
    dim3 grid_size((dst_width + block_size.x - 1) / block_size.x,
                   (dst_height + block_size.y - 1) / block_size.y);

    scale_framebuffer_kernel<<<grid_size, block_size>>>(src, dst,
                                                        src_width, src_height,
                                                        dst_width, dst_height);
}

//=============================================================================
// Wavefront DELTA TRACKING KERNELS
//=============================================================================

#include "wavefrontTracker.cuh"

/**
 * @brief Stage 0: Initialize ray states for all pixels
 */
__global__ void wf_init_rays_kernel(
    TraversalState* ray_states,
    int* active_ray_count,
    int width,
    int height,
    MacrocellGrid* grid_ptr)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    
    if (x >= width || y >= height)
        return;
    
    int ray_idx = y * width + x;
    
    // Initialize RNG seed
    unsigned int seed = launchParams.rngSeed ^ launchParams.frameID ^ (x * 73856093u) ^ (y * 19349663u);
    
    // Generate camera ray with jitter
    float2 jitter = make_float2(randf(seed), randf(seed));
    Ray ray = generate_camera_ray(*launchParams.camera, make_uint2(x, y), make_uint2(width, height), jitter);

    float t_light = 0.0f;
    bool light_hit = launchParams.enablePointLight &&
                     intersect_sphere(ray, launchParams.pointLightPosition, kLightMarkerRadius, t_light);
    if (light_hit) {
        ray.range.y = t_light;
    }
    
    // Intersect with volume bounds
    float t_near, t_far;
    bool hit = intersect_box(ray, launchParams.inrBounds->min, launchParams.inrBounds->max, t_near, t_far);
    
    if (!hit || !grid_ptr || !grid_ptr->d_majorants_texture) {
        TraversalState state(ray, seed);
        state.light_hit = light_hit;
        ray_states[ray_idx] = state;
        return;
    }
    
    t_near = fmaxf(t_near, 0.0f);
    if (light_hit) {
        t_far = fminf(t_far, t_light);
        if (t_far <= t_near) {
            TraversalState state(ray, seed);
            state.light_hit = light_hit;
            ray_states[ray_idx] = state;
            return;
        }
    }
    ray.range = make_float2(t_near, t_far);
    
    // Cache grid information
    const MacrocellGrid& grid = *grid_ptr;
    float3 world_bounds_size = grid.bounds.max - grid.bounds.min;
    float3 world_to_grid_scale = make_float3(
        float(grid.dims.x) / world_bounds_size.x,
        float(grid.dims.y) / world_bounds_size.y,
        float(grid.dims.z) / world_bounds_size.z
    );
    
    // Compute grid direction
    float3 grid_dir_unnormalized = ray.direction * world_to_grid_scale;
    float grid_dir_length = length_f3(grid_dir_unnormalized);
    
    if (grid_dir_length <= 1e-8f) {
        TraversalState state(ray, seed);
        state.light_hit = light_hit;
        ray_states[ray_idx] = state;
        return;
    }
    
    float3 grid_direction = grid_dir_unnormalized * (1.0f / grid_dir_length);
    
    // Setup DDA traversal
    float3 world_start = ray.origin + t_near * ray.direction;
    float3 grid_start = (world_start - grid.bounds.min) * world_to_grid_scale;
    float t_max_grid = (t_far - t_near) * grid_dir_length;
    
    // Initialize DDA state
    dda::DDAState dda_state;
    dda::uint3_dda gridSize = {grid.dims.x, grid.dims.y, grid.dims.z};
    if (!dda::dda_init(dda_state, grid_start, grid_direction, t_max_grid, gridSize)) {
        TraversalState state(ray, seed);
        state.light_hit = light_hit;
        ray_states[ray_idx] = state;
        return;
    }
    
    // Ray is valid and active - use full constructor
    {
        TraversalState state(ray, seed, dda_state);
        state.light_hit = light_hit;
        ray_states[ray_idx] = state;
    }
}

__global__ void wf_traverse_kernel(
    TraversalState* ray_states,
    float4* sample_coords,
    int* sample_ray_indices,
    int* sample_count,
    int batch_capacity,
    int width,
    int height,
    MacrocellGrid* grid_ptr,
    const int* sorted_ray_indices,  // non-null → 1D sorted mode
    int active_ray_count)           // used in sorted mode
{
    int ray_idx;
    if (sorted_ray_indices) {
        // 1D sorted mode: each thread processes one active ray in Morton order
        int flat = blockIdx.x * blockDim.x + threadIdx.x;
        if (flat >= active_ray_count) return;
        ray_idx = sorted_ray_indices[flat];
    } else {
        // Original 2D pixel-grid mode
        int x = blockIdx.x * blockDim.x + threadIdx.x;
        int y = blockIdx.y * blockDim.y + threadIdx.y;
        if (x >= width || y >= height) return;
        ray_idx = y * width + x;
    }
    TraversalState& state = ray_states[ray_idx];
    
    // Only process active rays
    if (!state.active)
        return;
    
    if (!grid_ptr)
        return;
    
    const MacrocellGrid& grid = *grid_ptr;
    const float dt = launchParams.dt;
    const float timeStep = launchParams.timeStep;
    
    // Compute coordinate conversion factors from grid
    float3 world_bounds_size = grid.bounds.max - grid.bounds.min;
    float3 world_to_grid_scale = make_float3(
        float(grid.dims.x) / world_bounds_size.x,
        float(grid.dims.y) / world_bounds_size.y,
        float(grid.dims.z) / world_bounds_size.z
    );
    
    // Compute grid direction and length for this ray
    float3 grid_dir_unnormalized = state.ray.direction * world_to_grid_scale;
    float grid_dir_length = length_f3(grid_dir_unnormalized);
    float inv_grid_dir_length = 1.0f / grid_dir_length;
    float3 grid_direction = grid_dir_unnormalized * inv_grid_dir_length;
    dda::uint3_dda gridSize = {grid.dims.x, grid.dims.y, grid.dims.z};
    
    // Check if we have a pending sample to process (collision test)
    if (!isnan(state.sample)) {
        float scalar = state.sample;
        
        // Update macrocell min/max statistics
        if (grid_ptr->d_minmax) {
            int cell_linear_idx = grid_ptr->getIndex(state.dda.cell.x, state.dda.cell.y, state.dda.cell.z);
            float2 current_minmax = grid_ptr->d_minmax[cell_linear_idx];
            grid_ptr->d_minmax[cell_linear_idx] = make_float2(
                fminf(current_minmax.x, scalar),
                fmaxf(current_minmax.y, scalar)
            );
        }
        
        // Apply transfer function for collision test
        float4 sample_color = applyTransferFunction(scalar);
        
        // Collision test using pre-generated random value
        float majorant = grid_ptr->getMajorant(state.dda.cell.x, state.dda.cell.y, state.dda.cell.z);
        const float inv_majorant = (majorant > 1e-6f) ? (1.0f / majorant) : 0.0f;
        
        if (state.collision_threshold < sample_color.w * inv_majorant) {
            // Hit! sample holds the value for TF lookup in finalize
            state.active = false;
            return;
        }
        // No hit - clear sample and continue traversal
        state.sample = nanf("");
    }
    
    // Capture variables for lambda
    const float range_x = state.ray.range.x;
    const float range_y = state.ray.range.y;
    const float3 ray_origin = state.ray.origin;
    const float3 ray_direction = state.ray.direction;
    unsigned int& seed = state.seed;
    int steps = 0;
    constexpr int MAX_STEPS_PER_LAUNCH = 64;
    bool need_sample = false;
    float3 sample_world_pos;
    
    // Lambda for delta tracking within each macrocell - explicit captures for compiler optimization
    auto process_cell = [&seed, &state, &steps, &need_sample, &sample_world_pos, &grid,
                         sample_coords, sample_ray_indices, sample_count,
                         dt, grid_dir_length, inv_grid_dir_length,
                         range_x, range_y, ray_origin, ray_direction,
                         timeStep, ray_idx, batch_capacity]
                        (int3 cellIdx, float& t_grid, float cell_t1) -> dda::TraverseAction {
        constexpr int MAX_STEPS_PER_LAUNCH = 64;
        // Get majorant for current cell
        float majorant = grid.getMajorant(cellIdx.x, cellIdx.y, cellIdx.z);
        
        // Skip empty cells
        if (majorant < 1e-6f) {
            return dda::TraverseAction::CONTINUE;
        }
        
        const float inv_majorant = 1.0f / majorant;
        
        // Delta tracking loop within this cell
        while (t_grid < cell_t1) {
            if (++steps > MAX_STEPS_PER_LAUNCH) {
                return dda::TraverseAction::PAUSE;  // Yield to prevent timeout
            }
            
            // Sample exponential distance
            float u = randf(seed);
            float step_grid = -__logf(1.0f - u) * inv_majorant * dt * grid_dir_length;
            t_grid += step_grid;
            
            // Check if we crossed cell boundary
            if (t_grid >= cell_t1)
                break;
            
            // Compute world t and check overall volume range
            float t_world = range_x + t_grid * inv_grid_dir_length;
            if (t_world >= range_y) {
                return dda::TraverseAction::STOP;  // Exited volume
            }
            
            // Compute world position for INR sample
            sample_world_pos = ray_origin + t_world * ray_direction;
            
            // Pre-generate the collision test random number
            state.collision_threshold = randf(seed);
            
            // Atomically allocate a slot in the sample buffer
            int sample_idx = atomicAdd(sample_count, 1);
            
            if (sample_idx < batch_capacity) {
                // Store sample request
                sample_coords[sample_idx] = make_float4(sample_world_pos.x, sample_world_pos.y, sample_world_pos.z, timeStep);
                sample_ray_indices[sample_idx] = ray_idx;
                need_sample = true;
                return dda::TraverseAction::PAUSE;  // Wait for INR evaluation
            } else {
                // Buffer overflow - revert and retry next iteration
                t_grid -= step_grid;
                atomicSub(sample_count, 1);
                return dda::TraverseAction::PAUSE;
            }
        }
        
        return dda::TraverseAction::CONTINUE;  // Move to next cell
    };
    
    // Run resumable DDA traversal
    dda::TraverseAction result = dda::dda3(
        state.dda, state.t_grid, grid_direction, gridSize, process_cell
    );
    
    // Handle traversal result
    if (result == dda::TraverseAction::STOP && !need_sample) {
        state.active = false;  // Ray exited grid without hit
    }
    // PAUSE means we're waiting for INR eval or yielded for timeout prevention
}

//=============================================================================
// UNIFIED INR EVALUATION KERNEL (shared by wavefront and multi-wavefront)
//=============================================================================

/**
 * @brief Output mode for INR evaluation
 * 
 * SINGLE_SAMPLE: Store result in ray_states[ray_idx].sample (wavefront tracker)
 * BATCH_ARRAY:   Store result in sample_values[idx] array (multi-wavefront tracker)
 */
enum class INREvalOutputMode {
    SINGLE_SAMPLE,  // Output to ray_states[ray_idx].sample
    BATCH_ARRAY     // Output to sample_values[idx]
};

/**
 * @brief Unified INR evaluate kernel (compile-time cache + output mode dispatch)
 * 
 * This kernel handles both wavefront (single-sample) and multi-wavefront (batch)
 * modes through compile-time template specialization - zero runtime branching.
 * 
 * For SINGLE_SAMPLE mode: stores result in ray_states[ray_idx].sample
 * For BATCH_ARRAY mode:   stores result in sample_values[idx]
 */
template<CacheStrategy Cache, INREvalOutputMode OutputMode, typename INRModel>
__global__ void unified_inr_evaluate_kernel(
    float4* sample_coords,
    int* sample_ray_indices,    // Used for SINGLE_SAMPLE mode
    TraversalState* ray_states, // Used for SINGLE_SAMPLE mode (and seed for TSS)
    float* sample_values,       // Used for BATCH_ARRAY mode
    int sample_count)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= sample_count)
        return;
    
    INRModel* model = reinterpret_cast<INRModel*>(launchParams.inrModel);
    float4 coord = sample_coords[idx];
    
    // Get seed - for SINGLE_SAMPLE we use ray's seed for correlation,
    // for BATCH_ARRAY we generate a thread-local seed
    unsigned int seed;
    if constexpr (OutputMode == INREvalOutputMode::SINGLE_SAMPLE) {
        int ray_idx = sample_ray_indices[idx];
        seed = ray_states[ray_idx].seed;
    } else {
        seed = launchParams.rngSeed ^ launchParams.frameID ^ (idx * 73856093u);
    }
    
    // Evaluate INR with compile-time cache strategy dispatch
    float value;
    if constexpr (Cache == CacheStrategy::TSS) {
        TemporalCacheMem* d_cache = reinterpret_cast<TemporalCacheMem*>(launchParams.temporalCache);
        auto sampler = makeTSSSampler(model, d_cache, seed);
        value = sampler.sample(coord);
    } else if constexpr (Cache == CacheStrategy::LAZY) {
        CacheMem* d_cache = reinterpret_cast<CacheMem*>(launchParams.surfaceCache);
        auto sampler = makeLazySampler(model, d_cache);
        value = sampler.sample(coord);
    } else if constexpr (Cache == CacheStrategy::ACCUMULATION) {
        AccumulationCacheMem* d_cache = reinterpret_cast<AccumulationCacheMem*>(launchParams.accumulationCache);
        auto sampler = makeAccumulationSampler(model, d_cache, seed);
        value = sampler.sample(coord);
    } else {
        auto sampler = makeDirectSampler(model);
        value = sampler.sample(coord);
    }
    
    // Output to appropriate target based on compile-time mode
    if constexpr (OutputMode == INREvalOutputMode::SINGLE_SAMPLE) {
        int ray_idx = sample_ray_indices[idx];
        ray_states[ray_idx].sample = value;
    } else {
        sample_values[idx] = value;
    }
}

//=============================================================================
// UNIFIED FINALIZE KERNEL (shared by wavefront and multi-wavefront)
//=============================================================================

/**
 * @brief Finalize mode for pixel output
 * 
 * SINGLE_HIT: Use state.sample if set, else background (wavefront tracker)
 * MIS_WEIGHTED: Use MIS-weighted accumulation, fallback to best_hit (multi-wavefront)
 */
enum class FinalizeMode {
    SINGLE_HIT,     // Single sample hit detection
    MIS_WEIGHTED    // MIS-weighted multi-sample accumulation
};

/**
 * @brief Unified finalize kernel (compile-time mode dispatch)
 * 
 * This kernel writes the final pixel color to the framebuffer.
 * For SINGLE_HIT mode: uses state.sample (hit) or background (miss)
 * For MIS_WEIGHTED mode: uses MIS-weighted average of all hits
 */
template<FinalizeMode Mode>
__global__ void unified_finalize_kernel(
    unsigned char* framebuffer,
    TraversalState* ray_states,
    int width,
    int height)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    
    if (x >= width || y >= height)
        return;
    
    int ray_idx = y * width + x;
    const TraversalState& state = ray_states[ray_idx];
    
    // Composite volume color over background
    float3 bgColor = launchParams.backgroundColor;
    float4 bg = make_float4(bgColor.x, bgColor.y, bgColor.z, 1.0f);
    float4 finalColor;
    
    if constexpr (Mode == FinalizeMode::SINGLE_HIT) {
        // Single-sample mode: check for hit in state.sample
        if (!isnan(state.sample)) {
            float4 hit_color = applyTransferFunction(state.sample);
            hit_color.w = 1.0f;
            finalColor = over(hit_color, bg);
        } else {
            finalColor = (launchParams.enablePointLight && state.light_hit)
                ? make_float4(kLightMarkerColorR, kLightMarkerColorG, kLightMarkerColorB, 1.0f)
                : bg;
        }
    } else {
        // MIS-weighted mode: use accumulated weighted colors in RGB space
        if (state.mis_weight_sum > 1e-10f) {
            // Compute normalized weighted average color: Σ(w_i * c_i) / Σ(w_i)
            float inv_weight = 1.0f / state.mis_weight_sum;
            float4 hit_color = make_float4(
                state.mis_weighted_color.x * inv_weight,
                state.mis_weighted_color.y * inv_weight,
                state.mis_weighted_color.z * inv_weight,
                1.0f
            );
            finalColor = over(hit_color, bg);
        } else if (!isnan(state.best_hit_value)) {
            // Fallback to closest hit if MIS weights degenerate
            float4 hit_color = applyTransferFunction(state.best_hit_value);
            hit_color.w = 1.0f;
            finalColor = over(hit_color, bg);
        } else {
            finalColor = (launchParams.enablePointLight && state.light_hit)
                ? make_float4(kLightMarkerColorR, kLightMarkerColorG, kLightMarkerColorB, 1.0f)
                : bg;
        }
    }
    
    // Apply accumulation blending if enabled (shared logic)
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
    
    set_pixel(framebuffer, x, y, width, finalColor);
}

//=============================================================================
// TENSOR CORE INR EVALUATION KERNEL (optimized batched inference)
//=============================================================================

/**
 * @brief Tensor Core INR evaluate kernel using WMMA instructions
 * 
 * This kernel uses tensor cores for batched matrix multiplications in the
 * neural network. Each warp processes 16 samples cooperatively.
 * 
 * Best for: Wavefront and multi-wavefront trackers with high sample counts
 * Requirement: SM 7.0+ (Volta or later with tensor cores)
 * 
 * Note: The model must be FCNNModelDeviceBatched from launchParams.inrModelBatched
 */
__global__ void tc_inr_evaluate_kernel_internal(
    const float4* __restrict__ sample_coords,
    float* __restrict__ sample_values,
    int sample_count)
{
    // Shared memory for this block - one TCSharedMemory per warp
    extern __shared__ char shared_mem[];
    
    int warp_id = threadIdx.x / 32;
    int lane = threadIdx.x % 32;
    int warps_per_block = blockDim.x / 32;
    
    neural::TCSharedMemory* smem = reinterpret_cast<neural::TCSharedMemory*>(shared_mem) + warp_id;
    
    // Warp-level batch processing
    int warp_global_id = blockIdx.x * warps_per_block + warp_id;
    int batch_start = warp_global_id * neural::TC_BATCH_SIZE;
    
    if (batch_start >= sample_count)
        return;
    
    int batch_size = min(neural::TC_BATCH_SIZE, sample_count - batch_start);
    
    // Get batched model from launch params
    const neural::FCNNModelDeviceBatched* model = 
        reinterpret_cast<const neural::FCNNModelDeviceBatched*>(launchParams.inrModelBatched);
    
    // Use CRTP batched evaluation interface
    model->evaluate_batch(
        sample_coords + batch_start,
        sample_values + batch_start,
        *smem,
        batch_size,
        lane);
}

/**
 * @brief Launch tensor core INR evaluation
 * 
 * This launcher configures the kernel for optimal tensor core utilization.
 * Only use when launchParams.inrModelBatched is properly set.
 * 
 * @param sample_coords Device pointer to input coordinates
 * @param sample_values Device pointer to output values  
 * @param sample_count Number of samples to evaluate
 */
static void launch_tc_inr_evaluate(
    float4* sample_coords,
    float* sample_values,
    int sample_count)
{
    if (sample_count <= 0) return;
    
    // Configure for tensor core efficiency
    // 2 warps per block: 2 * ~35KB = ~70KB shared memory (union + double-buffered weight tiles)
    // Down from ~86KB before union optimization — frees ~15KB for L1 cache
    constexpr int WARPS_PER_BLOCK = 2;
    constexpr int THREADS_PER_BLOCK = WARPS_PER_BLOCK * 32;
    constexpr int SAMPLES_PER_BLOCK = WARPS_PER_BLOCK * neural::TC_BATCH_SIZE;  // 32 samples
    
    int num_blocks = (sample_count + SAMPLES_PER_BLOCK - 1) / SAMPLES_PER_BLOCK;
    size_t shared_mem_size = WARPS_PER_BLOCK * sizeof(neural::TCSharedMemory);
    
    // Opt-in to extended shared memory (>48KB)
    cudaFuncSetAttribute(tc_inr_evaluate_kernel_internal,
        cudaFuncAttributeMaxDynamicSharedMemorySize,
        static_cast<int>(shared_mem_size));
    
    tc_inr_evaluate_kernel_internal<<<num_blocks, THREADS_PER_BLOCK, shared_mem_size>>>(
        sample_coords, sample_values, sample_count);
}

//=============================================================================
// UNIFIED KERNEL LAUNCHERS - Explicit Instantiation
//=============================================================================

// Explicit instantiation for unified INR evaluate kernel (all Cache × OutputMode combinations)
// Wavefront mode (SINGLE_SAMPLE output)
template __global__ void unified_inr_evaluate_kernel<CacheStrategy::NONE, INREvalOutputMode::SINGLE_SAMPLE, DefaultINRModel>(float4*, int*, TraversalState*, float*, int);
template __global__ void unified_inr_evaluate_kernel<CacheStrategy::LAZY, INREvalOutputMode::SINGLE_SAMPLE, DefaultINRModel>(float4*, int*, TraversalState*, float*, int);
template __global__ void unified_inr_evaluate_kernel<CacheStrategy::TSS, INREvalOutputMode::SINGLE_SAMPLE, DefaultINRModel>(float4*, int*, TraversalState*, float*, int);
template __global__ void unified_inr_evaluate_kernel<CacheStrategy::ACCUMULATION, INREvalOutputMode::SINGLE_SAMPLE, DefaultINRModel>(float4*, int*, TraversalState*, float*, int);

// Multi-wavefront mode (BATCH_ARRAY output)
template __global__ void unified_inr_evaluate_kernel<CacheStrategy::NONE, INREvalOutputMode::BATCH_ARRAY, DefaultINRModel>(float4*, int*, TraversalState*, float*, int);
template __global__ void unified_inr_evaluate_kernel<CacheStrategy::LAZY, INREvalOutputMode::BATCH_ARRAY, DefaultINRModel>(float4*, int*, TraversalState*, float*, int);
template __global__ void unified_inr_evaluate_kernel<CacheStrategy::TSS, INREvalOutputMode::BATCH_ARRAY, DefaultINRModel>(float4*, int*, TraversalState*, float*, int);
template __global__ void unified_inr_evaluate_kernel<CacheStrategy::ACCUMULATION, INREvalOutputMode::BATCH_ARRAY, DefaultINRModel>(float4*, int*, TraversalState*, float*, int);

// Explicit instantiation for unified finalize kernel
template __global__ void unified_finalize_kernel<FinalizeMode::SINGLE_HIT>(unsigned char*, TraversalState*, int, int);
template __global__ void unified_finalize_kernel<FinalizeMode::MIS_WEIGHTED>(unsigned char*, TraversalState*, int, int);

//=============================================================================
// BRANCHLESS DISPATCH INFRASTRUCTURE
//=============================================================================

// Forward declarations for dispatch table
template<CacheStrategy Cache, INREvalOutputMode OutputMode>
static void launch_unified_inr_kernel(float4*, int*, TraversalState*, float*, int, dim3, dim3);

// Kernel launcher function pointer type
using INRKernelLauncher = void(*)(float4*, int*, TraversalState*, float*, int, dim3, dim3);

/**
 * @brief Compile-time specialized kernel launcher
 * 
 * This template generates type-safe launchers for each Cache × OutputMode combination.
 * No runtime branching occurs within the launcher itself.
 */
template<CacheStrategy Cache, INREvalOutputMode OutputMode>
static void launch_unified_inr_kernel(
    float4* coords, int* indices, TraversalState* states, float* values,
    int count, dim3 grid, dim3 block)
{
    unified_inr_evaluate_kernel<Cache, OutputMode, DefaultINRModel><<<grid, block>>>(
        coords, indices, states, values, count);
}

/**
 * @brief Static dispatch tables for branchless kernel selection
 * 
 * Tables are indexed by (cacheStrategy) to avoid runtime conditionals.
 * For single-sample output mode (wavefront tracker with scatter writes).
 */
namespace dispatch {

// Dispatch table for SINGLE_SAMPLE output mode (wavefront - scatter to ray states)
constexpr INRKernelLauncher single_sample_launchers[4] = {
    launch_unified_inr_kernel<CacheStrategy::NONE, INREvalOutputMode::SINGLE_SAMPLE>,
    launch_unified_inr_kernel<CacheStrategy::LAZY, INREvalOutputMode::SINGLE_SAMPLE>,
    launch_unified_inr_kernel<CacheStrategy::TSS, INREvalOutputMode::SINGLE_SAMPLE>,
    launch_unified_inr_kernel<CacheStrategy::ACCUMULATION, INREvalOutputMode::SINGLE_SAMPLE>
};

} // namespace dispatch

/**
 * @brief Unified multi-wavefront INR evaluate with cache integration
 * 
 * Uses batched sampler infrastructure for both TC and scalar paths.
 * This ensures TC (tensor core) path RESPECTS cache strategies.
 * 
 * Model, cache, and seed are read from launchParams constant memory
 * inside the kernel - NO host-device synchronization!
 */
__forceinline__ static void launch_mwf_inr_evaluate_dispatch(
    float4* coords, 
    float* values,
    int count, 
    int cacheStrategy,
    bool use_tensor_cores)
{
    if (count <= 0) return;
    
    // Use unified batched sampler - reads model/cache from constant memory
    batched_sampler::launch_batched_inr_evaluate(
        coords, values, count,
        cacheStrategy, use_tensor_cores
    );
}

//=============================================================================
// SCATTER KERNEL: Copy batched WMMA results to scattered ray state locations
//=============================================================================

/**
 * @brief Scatter evaluated values from contiguous array to ray states
 * 
 * After WMMA batched evaluation writes results to a contiguous sample_values
 * array, this kernel copies each result to the correct ray_states[ray_idx].sample.
 */
__global__ void scatter_values_to_ray_states(
    const float* __restrict__ sample_values,
    const int* __restrict__ sample_ray_indices,
    TraversalState* __restrict__ ray_states,
    int sample_count)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= sample_count) return;
    int ray_idx = sample_ray_indices[idx];
    ray_states[ray_idx].sample = sample_values[idx];
}

extern "C" void launch_wavefront_init_rays(
    TraversalState* ray_states,
    int* active_ray_count,
    int width,
    int height,
    MacrocellGrid* grid)
{
    dim3 block_size(16, 16);
    dim3 grid_size((width + block_size.x - 1) / block_size.x,
                   (height + block_size.y - 1) / block_size.y);
    
    wf_init_rays_kernel<<<grid_size, block_size>>>(
        ray_states, active_ray_count, width, height, grid
    );
}

extern "C" void launch_wavefront_traverse(
    TraversalState* ray_states,
    float4* sample_coords,
    int* sample_ray_indices,
    int* sample_count,
    int batch_capacity,
    int width,
    int height,
    MacrocellGrid* grid)
{
    // Compact active rays and sort by macrocell Morton code.
    // This groups spatially nearby rays together so each TC batch
    // of 16 samples comes from the same 3D neighbourhood.
    const int* sorted_indices = nullptr;
    int active_count = 0;
    ray_coherence::compact_and_sort(ray_states, width * height, sorted_indices, active_count);

    if (active_count == 0) return;

    // Launch 1D over sorted active rays (no wasted threads on inactive pixels)
    constexpr int BLOCK = 128;
    dim3 block_1d(BLOCK);
    dim3 grid_1d((active_count + BLOCK - 1) / BLOCK);

    wf_traverse_kernel<<<grid_1d, block_1d>>>(
        ray_states, sample_coords, sample_ray_indices, sample_count,
        batch_capacity, width, height, grid,
        sorted_indices, active_count
    );
}

extern "C" void launch_wavefront_inr_evaluate(
    float4* sample_coords,
    int* sample_ray_indices,
    TraversalState* ray_states,
    float* sample_values,
    int sample_count,
    int modelType,
    int cacheStrategy)
{
    if (sample_count <= 0) return;

    // Determine if tensor cores should be used based on model type
    bool use_tc = (modelType == static_cast<int>(neural::INRModelType::FCNN_BATCHED));

    // Sort samples by 3D Morton code so consecutive TC batches of 16 are spatially
    // coherent — improves L1/L2 hit rate for weight tiles and spatial caches.
    float4* eval_coords      = sample_coords;
    int*    eval_ray_indices  = sample_ray_indices;
    if (use_tc && sample_count > 1) {
        spatial_sort::sort_samples(
            sample_coords, sample_ray_indices, sample_count,
            eval_coords, eval_ray_indices);
    }

    // Step 1: Evaluate ALL samples using WMMA batched sampler into contiguous array
    // Model/cache/seed read from launchParams constant memory inside kernel - no host-device sync
    batched_sampler::launch_batched_inr_evaluate(
        eval_coords, sample_values, sample_count,
        cacheStrategy, use_tc
    );

    // Step 2: Scatter results from contiguous array to scattered ray_states[ray_idx].sample
    // Uses sorted ray_indices so sample_values[i] maps to the correct ray.
    dim3 block_size(256);
    dim3 grid_size((sample_count + block_size.x - 1) / block_size.x);
    scatter_values_to_ray_states<<<grid_size, block_size>>>(
        sample_values, eval_ray_indices, ray_states, sample_count);
}

extern "C" void launch_wavefront_finalize(
    unsigned char* framebuffer,
    TraversalState* ray_states,
    int width,
    int height)
{
    dim3 block_size(16, 16);
    dim3 grid_size((width + block_size.x - 1) / block_size.x,
                   (height + block_size.y - 1) / block_size.y);
    
    unified_finalize_kernel<FinalizeMode::SINGLE_HIT><<<grid_size, block_size>>>(
        framebuffer, ray_states, width, height
    );
}

//=============================================================================
// WAVEFRONT SHADOW RAY KERNELS
//=============================================================================

/**
 * @brief Shadow init mode - determines how primary color is computed
 * 
 * SINGLE_HIT: Primary color from state.sample via transfer function (wavefront tracker)
 * MIS_WEIGHTED: Primary color from MIS-weighted accumulation (multi-wavefront tracker)
 */
enum class ShadowInitMode {
    SINGLE_HIT,
    MIS_WEIGHTED
};

/**
 * @brief Initialize shadow rays from primary hit points
 * 
 * For each pixel that had a primary hit:
 * 1. Computes and stores the primary color (mode-dependent)
 * 2. Constructs a shadow ray from hit point toward the point light
 * 3. Initializes DDA traversal for the shadow ray
 * 4. Marks the ray as active for shadow traversal
 * 
 * For pixels without hits, stores had_primary_hit=false and active=false.
 * The existing wf_traverse_kernel + INR evaluate loop is reused for shadow rays.
 */
template<ShadowInitMode Mode>
__global__ void wf_shadow_init_kernel(
    TraversalState* ray_states,
    int width,
    int height,
    MacrocellGrid* grid_ptr)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    
    if (x >= width || y >= height)
        return;
    
    int ray_idx = y * width + x;
    TraversalState& state = ray_states[ray_idx];
    
    // Compute primary color based on mode
    float4 primary_color = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    bool had_hit = false;
    float hitT = 0.0f;
    
    if constexpr (Mode == ShadowInitMode::SINGLE_HIT) {
        // Single-sample wavefront: color from state.sample
        if (!isnan(state.sample)) {
            primary_color = applyTransferFunction(state.sample);
            primary_color.w = 1.0f;
            had_hit = true;
            // Reconstruct hitT: for single wavefront, the traverse kernel
            // stores the world-space t in the collision test path.
            // We need hitT from the ray. The sample position can be reconstructed
            // from the DDA state, but it's simpler to use the accumulated grid t.
            // Actually, for wavefront tracker the hit distance isn't directly stored.
            // We compute it from the DDA state: t_world = range.x + t_grid * world_per_grid
            float3 world_bounds_size = grid_ptr->bounds.max - grid_ptr->bounds.min;
            float3 world_to_grid_scale = make_float3(
                float(grid_ptr->dims.x) / world_bounds_size.x,
                float(grid_ptr->dims.y) / world_bounds_size.y,
                float(grid_ptr->dims.z) / world_bounds_size.z
            );
            float3 grid_dir = state.ray.direction * world_to_grid_scale;
            float grid_dir_length = length_f3(grid_dir);
            if (grid_dir_length > 1e-8f) {
                hitT = state.ray.range.x + state.t_grid / grid_dir_length;
            }
        }
    } else {
        // MIS-weighted multi-wavefront: color from weighted accumulation
        if (state.mis_weight_sum > 1e-10f) {
            float inv_weight = 1.0f / state.mis_weight_sum;
            primary_color = make_float4(
                state.mis_weighted_color.x * inv_weight,
                state.mis_weighted_color.y * inv_weight,
                state.mis_weighted_color.z * inv_weight,
                1.0f
            );
            had_hit = true;
            hitT = state.best_hit_t;
        } else if (!isnan(state.best_hit_value)) {
            primary_color = applyTransferFunction(state.best_hit_value);
            primary_color.w = 1.0f;
            had_hit = true;
            hitT = state.best_hit_t;
        }
    }
    
    // Store primary results
    state.had_primary_hit = had_hit;
    state.primary_color = primary_color;
    state.primary_hitT = hitT;
    
    // Setup shadow ray if we had a primary hit and point light is enabled
    if (!had_hit || !launchParams.enablePointLight || !grid_ptr) {
        state.active = false;
        return;
    }
    
    // Construct shadow ray: from hit point toward the light
    float3 hit_point = state.ray.origin + hitT * state.ray.direction;
    float3 light_dir = normalize(launchParams.pointLightPosition - hit_point);
    
    Ray shadow_ray;
    shadow_ray.origin = hit_point;
    shadow_ray.direction = light_dir;
    
    // Intersect shadow ray with volume bounds
    float t_near, t_far;
    bool box_hit = intersect_box(shadow_ray, 
        launchParams.inrBounds->min, launchParams.inrBounds->max, 
        t_near, t_far);
    
    if (!box_hit) {
        state.active = false;
        return;
    }
    
    t_near = fmaxf(t_near, 0.0f);
    shadow_ray.range = make_float2(t_near, t_far);
    
    // Setup DDA for shadow ray
    const MacrocellGrid& grid = *grid_ptr;
    float3 world_bounds_size = grid.bounds.max - grid.bounds.min;
    float3 world_to_grid_scale = make_float3(
        float(grid.dims.x) / world_bounds_size.x,
        float(grid.dims.y) / world_bounds_size.y,
        float(grid.dims.z) / world_bounds_size.z
    );
    
    float3 grid_dir_unnormalized = shadow_ray.direction * world_to_grid_scale;
    float grid_dir_length = length_f3(grid_dir_unnormalized);
    
    if (grid_dir_length <= 1e-8f) {
        state.active = false;
        return;
    }
    
    float3 grid_direction = grid_dir_unnormalized * (1.0f / grid_dir_length);
    float3 world_start = shadow_ray.origin + t_near * shadow_ray.direction;
    float3 grid_start = (world_start - grid.bounds.min) * world_to_grid_scale;
    float t_max_grid = (t_far - t_near) * grid_dir_length;
    
    dda::DDAState dda_state;
    dda::uint3_dda gridSize = {grid.dims.x, grid.dims.y, grid.dims.z};
    if (!dda::dda_init(dda_state, grid_start, grid_direction, t_max_grid, gridSize)) {
        state.active = false;
        return;
    }
    
    // Reinitialize traversal state for shadow ray
    state.ray = shadow_ray;
    state.dda = dda_state;
    state.t_grid = 0.0f;
    state.active = true;
    state.sample = nanf("");
    state.collision_threshold = 0.0f;
}

// Explicit template instantiation for shadow init kernel
template __global__ void wf_shadow_init_kernel<ShadowInitMode::SINGLE_HIT>(TraversalState*, int, int, MacrocellGrid*);
template __global__ void wf_shadow_init_kernel<ShadowInitMode::MIS_WEIGHTED>(TraversalState*, int, int, MacrocellGrid*);

/**
 * @brief Shadow finalize kernel - applies shadow shading and writes to framebuffer
 * 
 * Uses the same shading calculation as the non-wavefront delta tracker:
 * If shadow ray hit: darken primary color by light intensity factor
 * If no shadow hit: keep primary color as-is
 * 
 * Applies accumulation blending if enabled.
 */
__global__ void wf_shadow_finalize_kernel(
    unsigned char* framebuffer,
    TraversalState* ray_states,
    int width,
    int height)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    
    if (x >= width || y >= height)
        return;
    
    int ray_idx = y * width + x;
    const TraversalState& state = ray_states[ray_idx];
    
    float3 bgColor = launchParams.backgroundColor;
    float4 bg = make_float4(bgColor.x, bgColor.y, bgColor.z, 1.0f);
    float4 finalColor;
    
    if (state.had_primary_hit) {
        float4 color = state.primary_color;
        
        // Check if shadow ray found a hit (same as delta tracker shading)
        // Shadow hit is indicated by a non-NaN sample value after shadow traversal
        bool shadow_hit = !isnan(state.sample);
        
        calculateAttenuation(color, shadow_hit);
        
        finalColor = color;
    } else {
        finalColor = (launchParams.enablePointLight && state.light_hit)
            ? make_float4(kLightMarkerColorR, kLightMarkerColorG, kLightMarkerColorB, 1.0f)
            : bg;
    }
    
    // Apply accumulation blending if enabled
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
    
    set_pixel(framebuffer, x, y, width, finalColor);
}

//=============================================================================
// SHADOW KERNEL LAUNCHERS
//=============================================================================

extern "C" void launch_wavefront_shadow_init_single(
    TraversalState* ray_states,
    int width,
    int height,
    MacrocellGrid* grid)
{
    dim3 block_size(16, 16);
    dim3 grid_size((width + block_size.x - 1) / block_size.x,
                   (height + block_size.y - 1) / block_size.y);
    
    wf_shadow_init_kernel<ShadowInitMode::SINGLE_HIT><<<grid_size, block_size>>>(
        ray_states, width, height, grid
    );
}

extern "C" void launch_wavefront_shadow_init_mis(
    TraversalState* ray_states,
    int width,
    int height,
    MacrocellGrid* grid)
{
    dim3 block_size(16, 16);
    dim3 grid_size((width + block_size.x - 1) / block_size.x,
                   (height + block_size.y - 1) / block_size.y);
    
    wf_shadow_init_kernel<ShadowInitMode::MIS_WEIGHTED><<<grid_size, block_size>>>(
        ray_states, width, height, grid
    );
}

extern "C" void launch_wavefront_shadow_finalize(
    unsigned char* framebuffer,
    TraversalState* ray_states,
    int width,
    int height)
{
    dim3 block_size(16, 16);
    dim3 grid_size((width + block_size.x - 1) / block_size.x,
                   (height + block_size.y - 1) / block_size.y);
    
    wf_shadow_finalize_kernel<<<grid_size, block_size>>>(
        framebuffer, ray_states, width, height
    );
}

//=============================================================================
// LAZY CACHE CLEAR KERNEL
//=============================================================================

__global__ void clear_lazy_cache_kernel(cudaSurfaceObject_t cache, uint3 dims)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    int z = blockIdx.z * blockDim.z + threadIdx.z;
    
    if (x >= dims.x || y >= dims.y || z >= dims.z)
        return;
    
    // Write NaN to indicate uninitialized/invalid cache entry
    float nan_val = __int_as_float(0x7FC00000);  // Quiet NaN
    surf3Dwrite(nan_val, cache, x * sizeof(float), y, z);
}

extern "C" void launch_clear_lazy_cache(cudaSurfaceObject_t cache, uint3 dims)
{
    // Use 8x8x8 thread blocks for good occupancy on 3D grids
    dim3 block_size(8, 8, 8);
    dim3 grid_size(
        (dims.x + block_size.x - 1) / block_size.x,
        (dims.y + block_size.y - 1) / block_size.y,
        (dims.z + block_size.z - 1) / block_size.z
    );
    
    clear_lazy_cache_kernel<<<grid_size, block_size>>>(cache, dims);
    // Note: No cudaDeviceSynchronize() - let it run async
}

//=============================================================================
// TEMPORAL CACHE CLEAR KERNEL (float2: value, time)
//=============================================================================

__global__ void clear_temporal_cache_kernel(cudaSurfaceObject_t cache, uint3 dims)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    int z = blockIdx.z * blockDim.z + threadIdx.z;
    
    if (x >= dims.x || y >= dims.y || z >= dims.z)
        return;

    float nan_val = __int_as_float(0x7FC00000);  // Quiet NaN
    float2 init_val = make_float2(nan_val, 0.0f);
    surf3Dwrite(init_val, cache, x * sizeof(float2), y, z);
}

extern "C" void launch_clear_temporal_cache(cudaSurfaceObject_t cache, uint3 dims)
{
    // Use 8x8x8 thread blocks for good occupancy on 3D grids
    dim3 block_size(8, 8, 8);
    dim3 grid_size(
        (dims.x + block_size.x - 1) / block_size.x,
        (dims.y + block_size.y - 1) / block_size.y,
        (dims.z + block_size.z - 1) / block_size.z
    );
    
    clear_temporal_cache_kernel<<<grid_size, block_size>>>(cache, dims);
}

//=============================================================================
// ACCUMULATION CACHE CLEAR KERNEL (float + uint: sum, count)
//=============================================================================

__global__ void clear_accumulation_cache_kernel(
    cudaSurfaceObject_t value_cache, 
    cudaSurfaceObject_t counter_cache, 
    uint3 dims)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    int z = blockIdx.z * blockDim.z + threadIdx.z;
    
    if (x >= dims.x || y >= dims.y || z >= dims.z)
        return;
    
    // Reset value to 0.0f and counter to 0u
    surf3Dwrite(0.0f, value_cache, x * sizeof(float), y, z);
    surf3Dwrite(0u, counter_cache, x * sizeof(unsigned int), y, z);
}

extern "C" void launch_clear_accumulation_cache(
    cudaSurfaceObject_t value_cache, 
    cudaSurfaceObject_t counter_cache, 
    uint3 dims)
{
    // Use 8x8x8 thread blocks for good occupancy on 3D grids
    dim3 block_size(8, 8, 8);
    dim3 grid_size(
        (dims.x + block_size.x - 1) / block_size.x,
        (dims.y + block_size.y - 1) / block_size.y,
        (dims.z + block_size.z - 1) / block_size.z
    );
    
    clear_accumulation_cache_kernel<<<grid_size, block_size>>>(value_cache, counter_cache, dims);
}

//=============================================================================
// MULTI-WAVEFRONT DELTA TRACKING KERNELS
// Note: Uses wf_init_rays_kernel (shared with single wavefront since 
// TraversalState and MultiWaveTraversalState are now unified)
//=============================================================================

// mwf_init_rays_kernel removed - use wf_init_rays_kernel instead
// (TraversalState handles both single and multi-wave modes)

/**
 * @brief Multi-wave traverse kernel - collect samples from multiple cells ahead
 * 
 * Each ray generates up to numWaves samples from consecutive DDA cells per iteration.
 * All samples are batched for INR evaluation, then collision tests are performed.
 * 
 * Key design for multi-sample acceptance:
 * - Ray continues traversing even after finding hits (does NOT terminate on first hit)
 * - MIS accumulators (mis_weight_sum, mis_weighted_value) persist across iterations
 * - Each hit contributes to the final weighted average via transmittance weighting
 * - Ray only terminates when it exits the volume or exceeds iteration limit
 */
__global__ void mwf_traverse_kernel(
    TraversalState* ray_states,
    float4* sample_coords,
    int* sample_ray_indices,
    float* sample_t_values,
    float* sample_collision_thresholds,
    float* sample_tau,
    float* sample_majorants,
    int* sample_count,
    int batch_capacity,
    int width,
    int height,
    MacrocellGrid* grid_ptr,
    const int* sorted_ray_indices,  // non-null → 1D sorted mode
    int active_ray_count)
{
    int ray_idx;
    if (sorted_ray_indices) {
        int flat = blockIdx.x * blockDim.x + threadIdx.x;
        if (flat >= active_ray_count) return;
        ray_idx = sorted_ray_indices[flat];
    } else {
        int x = blockIdx.x * blockDim.x + threadIdx.x;
        int y = blockIdx.y * blockDim.y + threadIdx.y;
        if (x >= width || y >= height) return;
        ray_idx = y * width + x;
    }
    TraversalState& state = ray_states[ray_idx];

    // Only process active rays
    if (!state.active)
        return;
    
    // Note: We do NOT terminate after finding a hit - we continue traversing
    // to collect multiple samples along the ray for MIS-weighted accumulation
    
    if (!grid_ptr)
        return;
    
    const MacrocellGrid& grid = *grid_ptr;
    const float dt = launchParams.dt;
    const float timeStep = launchParams.timeStep;
    const int numWaves = launchParams.numWaves;
    
    // Compute coordinate conversion factors
    float3 world_bounds_size = grid.bounds.max - grid.bounds.min;
    float3 world_to_grid_scale = make_float3(
        float(grid.dims.x) / world_bounds_size.x,
        float(grid.dims.y) / world_bounds_size.y,
        float(grid.dims.z) / world_bounds_size.z
    );
    
    // Compute grid direction and length
    float3 grid_dir_unnormalized = state.ray.direction * world_to_grid_scale;
    float grid_dir_length = length_f3(grid_dir_unnormalized);
    float inv_grid_dir_length = 1.0f / grid_dir_length;
    float3 grid_direction = grid_dir_unnormalized * inv_grid_dir_length;
    dda::uint3_dda gridSize = {grid.dims.x, grid.dims.y, grid.dims.z};
    
    const float range_x = state.ray.range.x;
    const float range_y = state.ray.range.y;
    const float3 ray_origin = state.ray.origin;
    const float3 ray_direction = state.ray.direction;
    unsigned int& seed = state.seed;
    
    int samples_collected = 0;
    int steps = 0;
    constexpr int MAX_STEPS_PER_LAUNCH = 128;
    
    // Reset pending samples count for this iteration
    // Note: MIS accumulators (mis_weight_sum, mis_weighted_value) are NOT reset
    // They accumulate contributions from ALL hits along the entire ray path
    state.num_pending_samples = 0;
    
    // Lambda for multi-wave delta tracking - explicit captures for compiler optimization
    auto process_cell = [&seed, &state, &steps, &samples_collected, &grid,
                         sample_coords, sample_ray_indices, sample_t_values,
                         sample_collision_thresholds, sample_tau, sample_majorants, sample_count,
                         dt, grid_dir_length, inv_grid_dir_length,
                         range_x, range_y, ray_origin, ray_direction,
                         timeStep, ray_idx, batch_capacity, numWaves]
                        (int3 cellIdx, float& t_grid, float cell_t1) -> dda::TraverseAction {
        constexpr int MAX_STEPS_PER_LAUNCH = 128;
        float majorant = grid.getMajorant(cellIdx.x, cellIdx.y, cellIdx.z);
        
        // Track optical depth through empty cells too (τ += σ̂ · ℓ)
        // Empty cells contribute 0 to τ, so skip is correct
        if (majorant < 1e-6f) {
            return dda::TraverseAction::CONTINUE;
        }
        
        const float inv_majorant = 1.0f / majorant;
        float cell_start_t = t_grid;
        
        // Delta tracking loop within this cell
        while (t_grid < cell_t1) {
            if (++steps > MAX_STEPS_PER_LAUNCH) {
                // Update accumulated tau for distance traveled before pause
                float segment_length_grid = t_grid - cell_start_t;
                float segment_length_world = segment_length_grid * inv_grid_dir_length;
                state.accumulated_tau += majorant * segment_length_world * dt;
                return dda::TraverseAction::PAUSE;
            }
            
            // Sample exponential distance
            float u = randf(seed);
            float step_grid = -__logf(1.0f - u) * inv_majorant * dt * grid_dir_length;
            
            // Track τ contribution from this step: τ += σ̂ · ℓ
            // (step_grid is in grid units, convert to world for consistent τ)
            float step_world = step_grid * inv_grid_dir_length;
            state.accumulated_tau += majorant * step_world * dt;
            
            t_grid += step_grid;
            
            if (t_grid >= cell_t1)
                break;
            
            float t_world = range_x + t_grid * inv_grid_dir_length;
            if (t_world >= range_y) {
                return dda::TraverseAction::STOP;
            }
            
            // Compute world position for INR sample
            float3 sample_world_pos = ray_origin + t_world * ray_direction;
            
            // Pre-generate collision test random number
            float collision_threshold = randf(seed);
            
            // Atomically allocate a slot in the sample buffer
            int sample_idx = atomicAdd(sample_count, 1);
            
            if (sample_idx < batch_capacity) {
                // Store sample request with additional info for later collision test
                sample_coords[sample_idx] = make_float4(sample_world_pos.x, sample_world_pos.y, sample_world_pos.z, timeStep);
                sample_ray_indices[sample_idx] = ray_idx;
                sample_t_values[sample_idx] = t_world;
                sample_collision_thresholds[sample_idx] = collision_threshold;
                
                // Store MIS-related data: optical depth to this point and local majorant
                sample_tau[sample_idx] = state.accumulated_tau;
                sample_majorants[sample_idx] = majorant;
                
                samples_collected++;
                state.num_pending_samples++;
                
                // Stop collecting once we have numWaves samples for this ray
                if (samples_collected >= numWaves) {
                    return dda::TraverseAction::PAUSE;
                }
            } else {
                // Buffer overflow - revert τ contribution
                state.accumulated_tau -= majorant * step_world * dt;
                t_grid -= step_grid;
                atomicSub(sample_count, 1);
                return dda::TraverseAction::PAUSE;
            }
        }
        
        return dda::TraverseAction::CONTINUE;
    };
    
    // Run resumable DDA traversal
    dda::TraverseAction result = dda::dda3(
        state.dda, state.t_grid, grid_direction, gridSize, process_cell
    );
    
    // Handle traversal result
    if (result == dda::TraverseAction::STOP && samples_collected == 0) {
        state.active = false;  // Ray exited grid without any samples
    }
}

// Note: mwf_inr_evaluate_kernel removed - now uses unified_inr_evaluate_kernel<BATCH_ARRAY>

/**
 * @brief Process evaluated samples with MIS weighting for multi-sample acceptance
 * 
 * For each sample that passes the collision test (real scatter event), we compute
 * an MIS weight based on transmittance:
 * 
 *   w_i = T(x_i) = exp(-τ_i)
 * 
 * where τ_i is the accumulated optical depth to sample i along the ray.
 * 
 * Unlike single-scattering delta tracking, this kernel does NOT terminate the ray
 * after finding a hit. Instead, it accumulates weighted color contributions from ALL
 * scatter events along the ray path. The weighting is done in COLOR SPACE (RGB),
 * not scalar space, because the transfer function is non-linear.
 * 
 * The final color is computed in finalize:
 * 
 *   color = Σ(w_i * c_i) / Σ(w_i)
 * 
 * where c_i = TransferFunction(scalar_i) is the RGB color at sample i.
 * This gives a transmittance-weighted average of all hit colors, with closer
 * samples (higher transmittance) contributing more to the final result.
 */
__global__ void mwf_process_samples_kernel(
    TraversalState* ray_states,
    float4* sample_coords,
    int* sample_ray_indices,
    float* sample_t_values,
    float* sample_collision_thresholds,
    float* sample_tau,       // Optical depth to each sample
    float* sample_majorants, // Majorant at each sample
    float* sample_values,
    int sample_count,
    MacrocellGrid* grid_ptr)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= sample_count)
        return;
    
    int ray_idx = sample_ray_indices[idx];
    TraversalState& state = ray_states[ray_idx];
    
    float scalar = sample_values[idx];
    float t_world = sample_t_values[idx];
    float collision_threshold = sample_collision_thresholds[idx];
    float tau = sample_tau[idx];
    float majorant = sample_majorants[idx];
    
    // Get majorant for collision test (may differ from stored due to grid lookup precision)
    if (!grid_ptr) return;
    
    const MacrocellGrid& grid = *grid_ptr;
    float4 coord = sample_coords[idx];
    
    // Convert world position to grid cell for majorant lookup
    float3 world_bounds_size = grid.bounds.max - grid.bounds.min;
    float3 world_pos = make_float3(coord.x, coord.y, coord.z);
    float3 normalized = (world_pos - grid.bounds.min);
    normalized.x /= world_bounds_size.x;
    normalized.y /= world_bounds_size.y;
    normalized.z /= world_bounds_size.z;
    
    int cellX = min(max(0, (int)(normalized.x * grid.dims.x)), (int)grid.dims.x - 1);
    int cellY = min(max(0, (int)(normalized.y * grid.dims.y)), (int)grid.dims.y - 1);
    int cellZ = min(max(0, (int)(normalized.z * grid.dims.z)), (int)grid.dims.z - 1);
    
    float cell_majorant = grid.getMajorant(cellX, cellY, cellZ);
    
    // Update min/max statistics
    if (grid.d_minmax) {
        int cell_linear_idx = grid.getIndex(cellX, cellY, cellZ);
        float2 current_minmax = grid.d_minmax[cell_linear_idx];
        grid.d_minmax[cell_linear_idx] = make_float2(
            fminf(current_minmax.x, scalar),
            fmaxf(current_minmax.y, scalar)
        );
    }
    
    // Apply transfer function for collision test
    float4 sample_color = applyTransferFunction(scalar);
    
    const float inv_majorant = (cell_majorant > 1e-6f) ? (1.0f / cell_majorant) : 0.0f;
    
    // Collision test
    if (collision_threshold < sample_color.w * inv_majorant) {
        // Hit! Compute MIS weight using resolved-front clamping
        // 
        // Resolved-front clamping: A sample never claims survival probability
        // from an unresolved region. We clamp tau to the resolved front.
        float effective_tau = fmaxf(tau, state.resolved_tau);
        float transmittance = expf(-effective_tau);
        float mis_weight = transmittance;
        
        // Atomically accumulate MIS weight and weighted COLOR (in RGB space)
        // The transfer function is non-linear, so we must weight colors, not scalars
        // Using atomicAdd for thread-safe accumulation across samples from same ray
        atomicAdd(&state.mis_weight_sum, mis_weight);
        
        // Accumulate weighted RGB color (sample_color already has TF applied)
        atomicAdd(&state.mis_weighted_color.x, mis_weight * sample_color.x);
        atomicAdd(&state.mis_weighted_color.y, mis_weight * sample_color.y);
        atomicAdd(&state.mis_weighted_color.z, mis_weight * sample_color.z);
        
        // Track the best (closest) hit for fallback/visualization
        // This is still useful for debugging and as the reference point
        float old_best = state.best_hit_t;
        if (t_world < old_best) {
            state.best_hit_t = t_world;
            state.best_hit_value = scalar;
            state.best_hit_weight = mis_weight;
        }
    }
    
    // Decrement pending samples
    atomicSub(&state.num_pending_samples, 1);
    
    // Note: We do NOT mark inactive here - the ray continues collecting samples
    // until it exits the volume. The traverse kernel handles termination.
}

// Note: mwf_finalize_kernel removed - now uses unified_finalize_kernel<FinalizeMode::MIS_WEIGHTED>

/**
 * @brief Update resolved tau front for multi-wavefront tracking
 * 
 * After each wavefront iteration, we advance the resolved front:
 *   resolved_tau = max(resolved_tau, accumulated_tau)
 * 
 * This ensures that future samples cannot claim survival probability from
 * regions that haven't been fully resolved yet, improving stability for numWaves > 1.
 */
__global__ void mwf_update_resolved_front_kernel(
    TraversalState* ray_states,
    int width,
    int height)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    
    if (x >= width || y >= height)
        return;
    
    int ray_idx = y * width + x;
    TraversalState& state = ray_states[ray_idx];
    
    // Only update active rays
    if (!state.active)
        return;
    
    // Advance the resolved front: resolved_tau = max(resolved_tau, accumulated_tau)
    // This guarantees that samples never claim survival from unresolved regions
    state.resolved_tau = fmaxf(state.resolved_tau, state.accumulated_tau);
}

//=============================================================================
// MULTI-WAVEFRONT KERNEL LAUNCHERS (use unified kernels)
//=============================================================================

extern "C" void launch_multiwave_init_rays(
    TraversalState* ray_states,
    int* active_ray_count,
    int width,
    int height,
    MacrocellGrid* grid)
{
    dim3 block_size(16, 16);
    dim3 grid_size((width + block_size.x - 1) / block_size.x,
                   (height + block_size.y - 1) / block_size.y);
    
    wf_init_rays_kernel<<<grid_size, block_size>>>(
        ray_states, active_ray_count, width, height, grid
    );
}

extern "C" void launch_multiwave_traverse(
    TraversalState* ray_states,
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
    MacrocellGrid* grid)
{
    // Compact + sort active rays by macrocell Morton code
    const int* sorted_indices = nullptr;
    int active_count = 0;
    ray_coherence::compact_and_sort(ray_states, width * height, sorted_indices, active_count);

    if (active_count == 0) return;

    constexpr int BLOCK = 128;
    dim3 block_1d(BLOCK);
    dim3 grid_1d((active_count + BLOCK - 1) / BLOCK);

    mwf_traverse_kernel<<<grid_1d, block_1d>>>(
        ray_states, sample_coords, sample_ray_indices,
        sample_t_values, sample_collision_thresholds,
        sample_tau, sample_majorants, sample_count,
        batch_capacity, width, height, grid,
        sorted_indices, active_count
    );
}

extern "C" void launch_multiwave_morton_sort(
    float4* sample_coords,
    int*    sample_ray_indices,
    float*  sample_t_values,
    float*  sample_collision_thresholds,
    float*  sample_tau,
    float*  sample_majorants,
    int     sample_count)
{
    if (sample_count <= 1) return;
    spatial_sort::sort_samples_multiwave(
        sample_coords, sample_ray_indices,
        sample_t_values, sample_collision_thresholds,
        sample_tau, sample_majorants,
        sample_count);
}

extern "C" void launch_multiwave_inr_evaluate(
    float4* sample_coords,
    float* sample_values,
    int sample_count,
    int modelType,
    int cacheStrategy)
{
    if (sample_count <= 0) return;

    // Determine if tensor cores should be used based on model type
    // (launchParams.inrModelBatched is checked inside the kernel)
    bool use_tc = (modelType == static_cast<int>(neural::INRModelType::FCNN_BATCHED));

    // Direct dispatch - all pointers read from launchParams constant memory inside kernel
    launch_mwf_inr_evaluate_dispatch(
        sample_coords, sample_values, sample_count,
        cacheStrategy, use_tc
    );
}

extern "C" void launch_multiwave_process_samples(
    TraversalState* ray_states,
    float4* sample_coords,
    int* sample_ray_indices,
    float* sample_t_values,
    float* sample_collision_thresholds,
    float* sample_tau,
    float* sample_majorants,
    float* sample_values,
    int sample_count,
    MacrocellGrid* grid)
{
    if (sample_count <= 0) return;
    
    dim3 block_size(256);
    dim3 grid_size((sample_count + block_size.x - 1) / block_size.x);
    
    mwf_process_samples_kernel<<<grid_size, block_size>>>(
        ray_states, sample_coords, sample_ray_indices,
        sample_t_values, sample_collision_thresholds,
        sample_tau, sample_majorants, sample_values,
        sample_count, grid
    );
}

extern "C" void launch_multiwave_finalize(
    unsigned char* framebuffer,
    TraversalState* ray_states,
    int width,
    int height)
{
    dim3 block_size(16, 16);
    dim3 grid_size((width + block_size.x - 1) / block_size.x,
                   (height + block_size.y - 1) / block_size.y);
    
    // Use unified finalize kernel with MIS_WEIGHTED mode
    unified_finalize_kernel<FinalizeMode::MIS_WEIGHTED><<<grid_size, block_size>>>(
        framebuffer, ray_states, width, height
    );
}

extern "C" void launch_multiwave_update_resolved_front(
    TraversalState* ray_states,
    int width,
    int height)
{
    dim3 block_size(16, 16);
    dim3 grid_size((width + block_size.x - 1) / block_size.x,
                   (height + block_size.y - 1) / block_size.y);
    
    mwf_update_resolved_front_kernel<<<grid_size, block_size>>>(
        ray_states, width, height
    );
}
