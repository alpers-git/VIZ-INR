#include <cuda_runtime.h>
#include "rt_utils.cuh"
#include "mathHelpers.h"
#include "transferFunction.h"
#include "launchParameters.h"
#include "INR/fcnn_model.cuh"
#include "renderer.h"
#include "macrocellGrid.cuh"
#include "dda.h"
#include "sampler.cuh"

// Simple POD struct in constant memory - contains only device pointers
__constant__ LaunchParameters launchParams;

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

// Default INR model type alias for explicit instantiation
using DefaultINRModel = neural::FCNNModelDevice;

//=============================================================================
// RENDERING STRATEGY IMPLEMENTATIONS
//=============================================================================

template<typename INRModel>
__device__ float4 ray_march(const Ray &ray, float dt, float2 range)
{
    INRModel* model = reinterpret_cast<INRModel*>(launchParams.inrModel);
    
    float t = range.x;
    float4 accumulated_color = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    constexpr float EARLY_TERMINATION_ALPHA = 0.98f;
    constexpr int MAX_STEPS = 50;
    
    int step_count = 0;
    while (t < range.y && step_count < MAX_STEPS)
    {
        float3 sample_pos = ray.origin + t * ray.direction;
        float value = model->evaluate(make_float4(sample_pos.x, sample_pos.y, sample_pos.z, launchParams.timeStep));
        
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
    
    return accumulated_color;
}

/**
 * @brief Delta tracking with templated sampler
 * 
 * The sampler type is determined at compile time, eliminating runtime branching
 * on cache strategy. The sampler carries its cache memory (if any) internally.
 */
template<typename INRModel, typename Sampler>
__device__ float4 delta_tracking_impl(
    const Ray &ray, float dt, float2 range, 
    MacrocellGrid* grid_ptr, unsigned int &seed,
    Sampler sampler)
{
    if (!grid_ptr || !grid_ptr->d_majorants_texture)
        return make_float4(0.0f, 0.0f, 0.0f, 0.0f);

    // Cache frequently accessed values in registers
    const MacrocellGrid& grid = *grid_ptr;
    const float3 bounds_min = grid.bounds.min;
    const float3 bounds_max = grid.bounds.max;
    const uint3 dims = grid.dims;
    const float timeStep = launchParams.timeStep;

    float4 result = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    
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
        return make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    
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
    
    // Lambda for processing each macrocell
    auto process_cell = [&](int3 cellIdx, float cell_t0_grid, float cell_t1_grid) -> bool {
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
                result = sample_color;
                result.w = 1.0f;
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
    
    return result;
}

/**
 * @brief Wrapper that creates sampler based on cache strategy
 * 
 * This is the entry point called from render kernels. It reads the cache strategy
 * once and dispatches to the appropriate templated implementation.
 */
template<typename INRModel>
__device__ float4 delta_tracking(const Ray &ray, float dt, float2 range, MacrocellGrid* grid_ptr, unsigned int &seed)
{
    const INRModel* __restrict__ model = reinterpret_cast<INRModel*>(launchParams.inrModel);
    
    // Read cache strategy and create appropriate sampler
    const int cacheStrategy = launchParams.cacheStrategy;
    
    if (cacheStrategy == static_cast<int>(CacheStrategy::TSS)) {
        // Create TSS sampler - stochastic refresh for time-varying data
        TemporalCacheMem* d_cache = reinterpret_cast<TemporalCacheMem*>(launchParams.temporalCache);
        auto sampler = makeTSSSampler(model, d_cache, seed);
        return delta_tracking_impl<INRModel>(ray, dt, range, grid_ptr, seed, sampler);
    } else if (cacheStrategy == static_cast<int>(CacheStrategy::LAZY)) {
        // Create lazy-cached sampler - cache memory is copied into sampler
        CacheMem* d_cache = reinterpret_cast<CacheMem*>(launchParams.surfaceCache);
        auto sampler = makeLazySampler(model, d_cache);
        return delta_tracking_impl<INRModel>(ray, dt, range, grid_ptr, seed, sampler);
    } else {
        // Create direct sampler - no caching
        auto sampler = makeDirectSampler(model);
        return delta_tracking_impl<INRModel>(ray, dt, range, grid_ptr, seed, sampler);
    }
}

//=============================================================================
// MACROCELL VISUALIZATION
//=============================================================================

__device__ float4 visualize_macrocells(const Ray &ray, float dt, float2 range, MacrocellGrid* grid_ptr, unsigned int &seed)
{
    if (!grid_ptr || !grid_ptr->d_majorants_texture)
        return make_float4(0.0f, 0.0f, 0.0f, 0.0f);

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
        return make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    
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
        result = over(result, c);
        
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
    
    return result;
}

//=============================================================================
// RENDER KERNEL - Compile-time strategy dispatch
//=============================================================================

template<RenderStrategy Strategy, typename INRModel>
__global__ void render_kernel(unsigned char *framebuffer, int width, int height, MacrocellGrid* macrocellGrid = nullptr)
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

    float t_near, t_far;
    bool hit = intersect_box(ray, box_min, box_max, t_near, t_far);
    
    float4 finalColor = make_float4(bgColor.x, bgColor.y, bgColor.z, 1.0f);

    if (hit)
    {
        t_near = fmaxf(t_near, 0.0f);
        
        // COMPILE-TIME STRATEGY DISPATCH - No runtime branching!
        float4 volume_color;
        if constexpr (Strategy == RenderStrategy::RAY_MARCHER) {
            volume_color = ray_march<INRModel>(ray, dt, make_float2(t_near, t_far));
        } 
        else if constexpr (Strategy == RenderStrategy::DELTA_TRACKER) {
            volume_color = delta_tracking<INRModel>(ray, dt, make_float2(t_near, t_far), macrocellGrid, seed);
        }
        else if constexpr (Strategy == RenderStrategy::MAJORANT_VISUALIZER) {
            volume_color = visualize_macrocells(ray, dt, make_float2(t_near, t_far), macrocellGrid, seed);
        }
        
        finalColor = over(volume_color, finalColor);
    }

    // Apply accumulation blending if enabled
    if (launchParams.enableAccumulation && launchParams.accumBuffer && launchParams.accumID > 0)
    {
        // Index for float4 accumulation buffer
        int accum_idx = y * width + x;
        float4 accum_color = launchParams.accumBuffer[accum_idx];
        
        // Blend: finalColor = (newColor + accumID * accumColor) / (accumID + 1)
        float weight_new = 1.0f / (float)(launchParams.accumID + 1);
        float weight_old = (float)(launchParams.accumID) / (float)(launchParams.accumID + 1);
        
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

// Explicit template instantiation macro for render kernel
#define INSTANTIATE_RENDER_KERNEL(Strategy) \
    template __global__ void render_kernel<Strategy, DefaultINRModel>( \
        unsigned char*, int, int, MacrocellGrid*)

INSTANTIATE_RENDER_KERNEL(RenderStrategy::RAY_MARCHER);
INSTANTIATE_RENDER_KERNEL(RenderStrategy::DELTA_TRACKER);
INSTANTIATE_RENDER_KERNEL(RenderStrategy::MAJORANT_VISUALIZER);

#undef INSTANTIATE_RENDER_KERNEL

// Kernel launcher (no shared memory needed - uses global cache)
static void launch_render_impl(RenderStrategy strategy, unsigned char* fb, int w, int h, 
                               dim3 grid, dim3 block, MacrocellGrid* mc)
{
    switch (strategy) {
        case RenderStrategy::RAY_MARCHER:
            render_kernel<RenderStrategy::RAY_MARCHER, DefaultINRModel><<<grid, block>>>(fb, w, h, mc);
            break;
        case RenderStrategy::DELTA_TRACKER:
            render_kernel<RenderStrategy::DELTA_TRACKER, DefaultINRModel><<<grid, block>>>(fb, w, h, mc);
            break;
        case RenderStrategy::MAJORANT_VISUALIZER:
            render_kernel<RenderStrategy::MAJORANT_VISUALIZER, DefaultINRModel><<<grid, block>>>(fb, w, h, mc);
            break;
    }
}

extern "C" void launch_render_2D(
    unsigned char *framebuffer, int width, int height, 
    int strategy, int modelType, MacrocellGrid* macrocellGrid = nullptr)
{
    dim3 block_size(16, 16);
    dim3 grid_size((width + block_size.x - 1) / block_size.x,
                   (height + block_size.y - 1) / block_size.y);

    if (strategy < 0 || strategy > 2) {
        printf("Invalid strategy: %d\n", strategy);
        return;
    }

    launch_render_impl(static_cast<RenderStrategy>(strategy), 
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
    
    // Intersect with volume bounds
    float t_near, t_far;
    bool hit = intersect_box(ray, launchParams.inrBounds->min, launchParams.inrBounds->max, t_near, t_far);
    
    if (!hit || !grid_ptr || !grid_ptr->d_majorants_texture) {
        ray_states[ray_idx] = TraversalState(ray, seed);
        return;
    }
    
    t_near = fmaxf(t_near, 0.0f);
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
        ray_states[ray_idx] = TraversalState(ray, seed);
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
        ray_states[ray_idx] = TraversalState(ray, seed);
        return;
    }
    
    // Ray is valid and active - use full constructor
    ray_states[ray_idx] = TraversalState(ray, seed, dda_state);
}

__global__ void wf_traverse_kernel(
    TraversalState* ray_states,
    float4* sample_coords,
    int* sample_ray_indices,
    int* sample_count,
    int batch_capacity,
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
    
    // Lambda for delta tracking within each macrocell
    auto process_cell = [&](int3 cellIdx, float& t_grid, float cell_t1) -> dda::TraverseAction {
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

/**
 * @brief Wavefront INR evaluation kernel (templated on sampler type)
 * 
 * Evaluates INR at sample coordinates using the specified sampler.
 * The sampler carries its cache memory internally - no per-sample pointer lookups.
 */
template<typename INRModel, typename Sampler>
__global__ void wf_inr_evaluate_kernel_impl(
    float4* sample_coords,
    int* sample_ray_indices,
    TraversalState* ray_states,
    int sample_count,
    Sampler sampler)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= sample_count)
        return;
    
    float4 coord = sample_coords[idx];
    int ray_idx = sample_ray_indices[idx];
    
    float value = sampler.sample(coord);
    
    ray_states[ray_idx].sample = value;
}

/**
 * @brief Wavefront INR evaluate kernel (compile-time strategy dispatch)
 * 
 * Uses if constexpr for zero-cost abstraction - no runtime branching.
 * Uses the ray's seed for TSS stochastic decisions for proper correlation.
 */
template<CacheStrategy Strategy, typename INRModel>
__global__ void wf_inr_evaluate_kernel(
    float4* sample_coords,
    int* sample_ray_indices,
    TraversalState* ray_states,
    int sample_count)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= sample_count)
        return;
    
    INRModel* model = reinterpret_cast<INRModel*>(launchParams.inrModel);
    
    float4 coord = sample_coords[idx];
    int ray_idx = sample_ray_indices[idx];
    
    // Use the ray's seed for proper temporal correlation
    unsigned int seed = ray_states[ray_idx].seed;
    
    float value;
    
    if constexpr (Strategy == CacheStrategy::TSS) {
        TemporalCacheMem* d_cache = reinterpret_cast<TemporalCacheMem*>(launchParams.temporalCache);
        auto sampler = makeTSSSampler(model, d_cache, seed);
        value = sampler.sample(coord);
    } else if constexpr (Strategy == CacheStrategy::LAZY) {
        CacheMem* d_cache = reinterpret_cast<CacheMem*>(launchParams.surfaceCache);
        auto sampler = makeLazySampler(model, d_cache);
        value = sampler.sample(coord);
    } else {
        auto sampler = makeDirectSampler(model);
        value = sampler.sample(coord);
    }
    
    ray_states[ray_idx].sample = value;
}

__global__ void wf_finalize_kernel(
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
    
    if (!isnan(state.sample)) {
        // Hit - apply transfer function and composite over background
        float4 hit_color = applyTransferFunction(state.sample);
        hit_color.w = 1.0f;
        finalColor = over(hit_color, bg);
    } else {
        // Miss - use background
        finalColor = bg;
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
// WAVEFRONT KERNEL LAUNCHERS - Explicit Instantiation
//=============================================================================

// Explicit instantiation macro for wavefront INR evaluate kernel
#define INSTANTIATE_WF_INR_KERNEL(Strategy) \
    template __global__ void wf_inr_evaluate_kernel<Strategy, DefaultINRModel>( \
        float4*, int*, TraversalState*, int)

INSTANTIATE_WF_INR_KERNEL(CacheStrategy::NONE);
INSTANTIATE_WF_INR_KERNEL(CacheStrategy::LAZY);
INSTANTIATE_WF_INR_KERNEL(CacheStrategy::TSS);

#undef INSTANTIATE_WF_INR_KERNEL

// Kernel launcher with compile-time dispatch (single branch at host level)
static void launch_wf_inr_evaluate(float4* coords, int* indices, TraversalState* states, 
                                int count, dim3 grid, dim3 block, int cacheStrategy)
{
    switch (static_cast<CacheStrategy>(cacheStrategy)) {
        case CacheStrategy::TSS:
            wf_inr_evaluate_kernel<CacheStrategy::TSS, DefaultINRModel><<<grid, block>>>(coords, indices, states, count);
            break;
        case CacheStrategy::LAZY:
            wf_inr_evaluate_kernel<CacheStrategy::LAZY, DefaultINRModel><<<grid, block>>>(coords, indices, states, count);
            break;
        default:
            wf_inr_evaluate_kernel<CacheStrategy::NONE, DefaultINRModel><<<grid, block>>>(coords, indices, states, count);
            break;
    }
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
    dim3 block_size(16, 16);
    dim3 grid_size((width + block_size.x - 1) / block_size.x,
                   (height + block_size.y - 1) / block_size.y);
    
    wf_traverse_kernel<<<grid_size, block_size>>>(
        ray_states, sample_coords, sample_ray_indices, sample_count,
        batch_capacity, width, height, grid
    );
}

extern "C" void launch_wavefront_inr_evaluate(
    float4* sample_coords,
    int* sample_ray_indices,
    TraversalState* ray_states,
    int sample_count,
    int modelType,
    int cacheStrategy)
{
    if (sample_count <= 0) return;
    
    dim3 block_size(256);
    dim3 grid_size((sample_count + block_size.x - 1) / block_size.x);
    
    launch_wf_inr_evaluate(sample_coords, sample_ray_indices, ray_states, 
                       sample_count, grid_size, block_size, cacheStrategy);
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
    
    wf_finalize_kernel<<<grid_size, block_size>>>(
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
// MULTI-WAVEFRONT DELTA TRACKING KERNELS
// Note: Uses wf_init_rays_kernel (shared with single wavefront since 
// TraversalState and MultiWaveTraversalState are now unified)
//=============================================================================

// mwf_init_rays_kernel removed - use wf_init_rays_kernel instead
// (TraversalState handles both single and multi-wave modes)

/**
 * @brief Multi-wave traverse kernel - collect samples from multiple cells ahead
 * 
 * Each ray generates up to numWaves samples from consecutive DDA cells.
 * All samples are batched for INR evaluation, then collisions are tested.
 */
__global__ void mwf_traverse_kernel(
    TraversalState* ray_states,
    float4* sample_coords,
    int* sample_ray_indices,
    float* sample_t_values,
    float* sample_collision_thresholds,
    int* sample_count,
    int batch_capacity,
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
    
    // Only process active rays that don't have a best hit yet
    if (!state.active)
        return;
    
    // If we already found a hit, we're done
    if (!isnan(state.best_hit_value)) {
        state.active = false;
        return;
    }
    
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
    state.num_pending_samples = 0;
    
    // Lambda for multi-wave delta tracking - collect samples across cells
    auto process_cell = [&](int3 cellIdx, float& t_grid, float cell_t1) -> dda::TraverseAction {
        float majorant = grid.getMajorant(cellIdx.x, cellIdx.y, cellIdx.z);
        
        // Skip empty cells
        if (majorant < 1e-6f) {
            return dda::TraverseAction::CONTINUE;
        }
        
        const float inv_majorant = 1.0f / majorant;
        
        // Delta tracking loop within this cell
        while (t_grid < cell_t1) {
            if (++steps > MAX_STEPS_PER_LAUNCH) {
                return dda::TraverseAction::PAUSE;
            }
            
            // Sample exponential distance
            float u = randf(seed);
            float step_grid = -__logf(1.0f - u) * inv_majorant * dt * grid_dir_length;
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
                
                samples_collected++;
                state.num_pending_samples++;
                
                // Stop collecting once we have numWaves samples for this ray
                if (samples_collected >= numWaves) {
                    return dda::TraverseAction::PAUSE;
                }
            } else {
                // Buffer overflow - revert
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

/**
 * @brief Multi-wave INR evaluate kernel 
 */
template<CacheStrategy Strategy, typename INRModel>
__global__ void mwf_inr_evaluate_kernel(
    float4* sample_coords,
    float* sample_values,
    int sample_count)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= sample_count)
        return;
    
    INRModel* model = reinterpret_cast<INRModel*>(launchParams.inrModel);
    float4 coord = sample_coords[idx];
    
    float value;
    
    // Use a thread-local seed for TSS sampler
    unsigned int seed = launchParams.rngSeed ^ launchParams.frameID ^ (idx * 73856093u);
    
    if constexpr (Strategy == CacheStrategy::TSS) {
        TemporalCacheMem* d_cache = reinterpret_cast<TemporalCacheMem*>(launchParams.temporalCache);
        auto sampler = makeTSSSampler(model, d_cache, seed);
        value = sampler.sample(coord);
    } else if constexpr (Strategy == CacheStrategy::LAZY) {
        CacheMem* d_cache = reinterpret_cast<CacheMem*>(launchParams.surfaceCache);
        auto sampler = makeLazySampler(model, d_cache);
        value = sampler.sample(coord);
    } else {
        auto sampler = makeDirectSampler(model);
        value = sampler.sample(coord);
    }
    
    sample_values[idx] = value;
}

/**
 * @brief Process evaluated samples - test collisions and update best hit
 */
__global__ void mwf_process_samples_kernel(
    TraversalState* ray_states,
    float4* sample_coords,
    int* sample_ray_indices,
    float* sample_t_values,
    float* sample_collision_thresholds,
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
    
    // Get majorant for collision test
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
    
    float majorant = grid.getMajorant(cellX, cellY, cellZ);
    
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
    
    const float inv_majorant = (majorant > 1e-6f) ? (1.0f / majorant) : 0.0f;
    
    // Collision test
    if (collision_threshold < sample_color.w * inv_majorant) {
        // Hit! Atomically update best hit if this is closer
        // Use atomicMin on float by bit-casting (assuming positive values)
        float old_best = state.best_hit_t;
        if (t_world < old_best) {
            // Simple atomic update - in case of race, any valid hit is acceptable
            state.best_hit_t = t_world;
            state.best_hit_value = scalar;
        }
    }
    
    // Decrement pending samples
    atomicSub(&state.num_pending_samples, 1);
    
    // If all samples processed and we have a hit, mark as inactive
    if (state.num_pending_samples <= 0 && !isnan(state.best_hit_value)) {
        state.active = false;
    }
}

/**
 * @brief Finalize multi-wavefront - write best hit to framebuffer
 */
__global__ void mwf_finalize_kernel(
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
    
    if (!isnan(state.best_hit_value)) {
        // Hit - apply transfer function and composite over background
        float4 hit_color = applyTransferFunction(state.best_hit_value);
        hit_color.w = 1.0f;
        finalColor = over(hit_color, bg);
    } else {
        // Miss - use background
        finalColor = bg;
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
// MULTI-WAVEFRONT KERNEL LAUNCHERS
//=============================================================================

// Explicit instantiation macro for multi-wavefront INR evaluate kernel
#define INSTANTIATE_MWF_INR_KERNEL(Strategy) \
    template __global__ void mwf_inr_evaluate_kernel<Strategy, DefaultINRModel>( \
        float4*, float*, int)

INSTANTIATE_MWF_INR_KERNEL(CacheStrategy::NONE);
INSTANTIATE_MWF_INR_KERNEL(CacheStrategy::LAZY);
INSTANTIATE_MWF_INR_KERNEL(CacheStrategy::TSS);

#undef INSTANTIATE_MWF_INR_KERNEL

// Kernel launcher with compile-time dispatch
static void launch_mwf_inr_evaluate(float4* coords, float* values, 
                                    int count, dim3 grid, dim3 block, int cacheStrategy)
{
    switch (static_cast<CacheStrategy>(cacheStrategy)) {
        case CacheStrategy::TSS:
            mwf_inr_evaluate_kernel<CacheStrategy::TSS, DefaultINRModel><<<grid, block>>>(coords, values, count);
            break;
        case CacheStrategy::LAZY:
            mwf_inr_evaluate_kernel<CacheStrategy::LAZY, DefaultINRModel><<<grid, block>>>(coords, values, count);
            break;
        default:
            mwf_inr_evaluate_kernel<CacheStrategy::NONE, DefaultINRModel><<<grid, block>>>(coords, values, count);
            break;
    }
}

extern "C" void launch_multiwave_init_rays(
    TraversalState* ray_states,
    int* active_ray_count,
    int width,
    int height,
    MacrocellGrid* grid)
{
    // Reuse wf_init_rays_kernel since TraversalState is unified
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
    int* sample_count,
    int batch_capacity,
    int num_waves,  // Unused - read from launchParams
    int width,
    int height,
    MacrocellGrid* grid)
{
    dim3 block_size(16, 16);
    dim3 grid_size((width + block_size.x - 1) / block_size.x,
                   (height + block_size.y - 1) / block_size.y);
    
    mwf_traverse_kernel<<<grid_size, block_size>>>(
        ray_states, sample_coords, sample_ray_indices,
        sample_t_values, sample_collision_thresholds, sample_count,
        batch_capacity, width, height, grid
    );
}

extern "C" void launch_multiwave_inr_evaluate(
    float4* sample_coords,
    float* sample_values,
    int sample_count,
    int modelType,
    int cacheStrategy)
{
    if (sample_count <= 0) return;
    
    dim3 block_size(256);
    dim3 grid_size((sample_count + block_size.x - 1) / block_size.x);
    
    launch_mwf_inr_evaluate(sample_coords, sample_values, sample_count, grid_size, block_size, cacheStrategy);
}

extern "C" void launch_multiwave_process_samples(
    TraversalState* ray_states,
    float4* sample_coords,
    int* sample_ray_indices,
    float* sample_t_values,
    float* sample_collision_thresholds,
    float* sample_values,
    int sample_count,
    MacrocellGrid* grid)
{
    if (sample_count <= 0) return;
    
    dim3 block_size(256);
    dim3 grid_size((sample_count + block_size.x - 1) / block_size.x);
    
    mwf_process_samples_kernel<<<grid_size, block_size>>>(
        ray_states, sample_coords, sample_ray_indices,
        sample_t_values, sample_collision_thresholds, sample_values,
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
    
    mwf_finalize_kernel<<<grid_size, block_size>>>(
        framebuffer, ray_states, width, height
    );
}
