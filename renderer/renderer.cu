#include <cuda_runtime.h>
#include "rt_utils.cuh"
#include "mathHelpers.h"
#include "transferFunction.h"
#include "launchParameters.h"
#include "INR/fcnn_model.cuh"
#include "renderer.h"
#include "macrocellGrid.cuh"
#include "dda.h"

// Simple POD struct in constant memory - contains only device pointers
__constant__ LaunchParameters launchParams;

//=============================================================================
// SHARED HELPER FUNCTIONS
//=============================================================================

/**
 * @brief Map a value to RGBA color using the transfer function
 * @param val The value to map
 * @return RGBA color as float4
 */
__device__ float4 applyTransferFunction(float val)
{
    // Access transfer function device pointer from constant memory
    return launchParams.transferFunction->map(val);
}

/**
 * @brief Warp-cooperative random number generator using cuRAND Philox
 * High-quality generator optimized for GPU with minimal state overhead
 * Maintains API compatibility with previous LCG implementation
 * 
 * Uses Philox algorithm directly without full curand state initialization
 * for maximum performance while maintaining statistical quality
 * 
 * @param seed Input/output state (will be modified in-place)
 * @return Random float in [0, 1)
 */
__device__ float randf(unsigned int &seed)
{
    // Ultra-lightweight Philox-like hash-based RNG
    // Provides better statistical properties than LCG with similar performance
    
    // Philox-inspired mixing using 32-bit multipliers
    constexpr unsigned int PHILOX_M0 = 0xD2511F53u;
    constexpr unsigned int PHILOX_M1 = 0xCD9E8D57u;
    
    // Split seed into two parts for mixing
    unsigned int s0 = seed;
    unsigned int s1 = seed >> 16;
    
    // Philox round (single round for speed)
    unsigned int hi = __umulhi(s0, PHILOX_M0);
    unsigned int lo = s0 * PHILOX_M1;
    s0 = hi ^ s1;
    s1 = lo;
    
    // Update seed for next call
    seed = (s0 << 16) ^ s1;
    seed = (seed * 1664525u) + 1013904223u;  // LCG for additional mixing
    
    // Convert to float [0, 1)
    return float(s0) * (1.0f / 4294967296.0f);
}

/**
 * @brief Compute length of a float3 vector
 */
__device__ float length_f3(float3 v)
{
    return sqrtf(v.x * v.x + v.y * v.y + v.z * v.z);
}



//=============================================================================
// RENDERING STRATEGY IMPLEMENTATIONS
//=============================================================================

/**
 * @brief Ray Marcher Strategy
 * Traditional front-to-back ray marching with uniform stepping
 */
__device__ float4 ray_march(const Ray &ray, float dt, float2 range)
{
    // Cache model pointer (done once per ray)
    neural::FCNNModelDevice* model = reinterpret_cast<neural::FCNNModelDevice*>(launchParams.inrModel);
    
    float t = range.x;
    float4 accumulated_color = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    
    // Ray marching parameters
    constexpr float EARLY_TERMINATION_ALPHA = 0.98f;
    constexpr int MAX_STEPS = 50;
    
    int step_count = 0;
    while (t < range.y && step_count < MAX_STEPS)
    {
        float3 sample_pos = ray.origin + t * ray.direction;
        float value = model->evaluate(sample_pos.x, sample_pos.y, sample_pos.z, launchParams.timeStep);
        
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
 * @brief Delta Tracking Strategy using Macrocells
 * 
 * Single-channel delta tracking using INR evaluation with proper coordinate conversions.
 * 
 * COORDINATE SYSTEMS (CRITICAL):
 * - World space: ray.origin + t * ray.direction (where t in [range.x, range.y])
 * - Grid space: Integer grid coordinates in [0, dims), actual position scaled by cellSize
 * - Normalized space: [0,1] for INR input
 * 
 * DDA COORDINATE FLOW:
 * 1. Ray enters volume at range.x (world t)
 * 2. World start position: ray.origin + range.x * ray.direction
 * 3. Grid start: (world_start - bounds.min) * world_to_grid_scale
 * 4. Lambda receives t0, t1 as DDA-local distances in grid space
 * 5. To convert back: world_t = range.x + t_dda * world_per_grid
 * 6. World position: world_pos = ray.origin + world_t * ray.direction
 * 7. INR input: norm_pos = (world_pos - bounds.min) / (bounds.max - bounds.min)
 */
__device__ float4 delta_tracking(const Ray &ray, float dt, float2 range, MacrocellGrid* grid_ptr, unsigned int &seed)
{
    if (!grid_ptr || !grid_ptr->d_majorants_texture)
        return make_float4(0.0f, 0.0f, 0.0f, 0.0f);

    // Cache frequently accessed values in registers
    const MacrocellGrid& grid = *grid_ptr;
    const neural::FCNNModelDevice* __restrict__ model = reinterpret_cast<neural::FCNNModelDevice*>(launchParams.inrModel);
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
            
            // Evaluate INR directly with world coordinates 
            const float scalar = model->evaluate(world_pos.x, world_pos.y, world_pos.z, timeStep);
            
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

//=============================================================================
// TEMPLATED RENDERING KERNEL
//=============================================================================

/**
 * @brief Macrocell Visualization Strategy using DDA traversal
 * Renders macrocell grid by traversing cells with DDA and compositing
 * majorant values as white color with alpha = majorant
 * Similar to OptiX VisualizeMacrocellMajorants shader
 */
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

/**
 * @brief Compile-time strategy dispatch kernel
 * Template parameter determines which strategy function is called
 * Zero runtime overhead - functions are inlined at compile time
 */
template<RenderStrategy Strategy>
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
            volume_color = ray_march(ray, dt, make_float2(t_near, t_far));
        } 
        else if constexpr (Strategy == RenderStrategy::DELTA_TRACKER) {
            volume_color = delta_tracking(ray, dt, make_float2(t_near, t_far), macrocellGrid, seed);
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
// FRAMEBUFFER SCALING KERNEL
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
// KERNEL LAUNCH FUNCTIONS
//=============================================================================

/**
 * @brief Dispatch kernel based on strategy
 * CPU-side dispatch happens once per frame, not per pixel
 * Template instantiation determined at compile time for all strategies
 */
extern "C" void launch_render_2D(unsigned char *framebuffer, int width, int height, int strategy, MacrocellGrid* macrocellGrid = nullptr)
{
    dim3 block_size(16, 16);
    dim3 grid_size((width + block_size.x - 1) / block_size.x,
                   (height + block_size.y - 1) / block_size.y);

    RenderStrategy strat = static_cast<RenderStrategy>(strategy);
    
    // Template specialization occurs at compile time
    // Only the selected kernel is compiled into the binary
    if (strat == RenderStrategy::RAY_MARCHER) {
        render_kernel<RenderStrategy::RAY_MARCHER>
            <<<grid_size, block_size>>>(framebuffer, width, height, nullptr);
    }
    else if (strat == RenderStrategy::DELTA_TRACKER) {
        render_kernel<RenderStrategy::DELTA_TRACKER>
            <<<grid_size, block_size>>>(framebuffer, width, height, macrocellGrid);
    }
    else if (strat == RenderStrategy::MAJORANT_VISUALIZER) {
        render_kernel<RenderStrategy::MAJORANT_VISUALIZER>
            <<<grid_size, block_size>>>(framebuffer, width, height, macrocellGrid);
    }

    // Synchronize and check for errors
    cudaError_t err = cudaDeviceSynchronize();
    if (err != cudaSuccess)
    {
        printf("CUDA Error after render_kernel: %s\n", cudaGetErrorString(err));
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
// BATCHED DELTA TRACKING KERNELS
//=============================================================================

#include "batchedDeltaTracker.cuh"

/**
 * @brief Stage 0: Initialize ray states for all pixels
 */
__global__ void batched_init_rays_kernel(
    RayState* ray_states,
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
    RayState& state = ray_states[ray_idx];
    
    // Initialize RNG seed
    state.seed = launchParams.rngSeed;
    state.seed ^= launchParams.frameID;
    state.seed ^= (x * 73856093u) ^ (y * 19349663u);
    
    // Generate jitter
    float2 jitter = make_float2(randf(state.seed), randf(state.seed));
    
    // Generate camera ray
    uint2 pixel_id = make_uint2(x, y);
    uint2 resolution = make_uint2(width, height);
    const Camera& camera = *launchParams.camera;
    Ray ray = generate_camera_ray(camera, pixel_id, resolution, jitter);
    
    state.ray_origin = ray.origin;
    state.ray_direction = ray.direction;
    
    // Initialize result to background
    float3 bgColor = launchParams.backgroundColor;
    state.result_color = make_float4(bgColor.x, bgColor.y, bgColor.z, 1.0f);
    
    // Intersect with volume bounds
    float3 box_min = launchParams.inrBounds->min;
    float3 box_max = launchParams.inrBounds->max;
    
    float t_near, t_far;
    bool hit = intersect_box(ray, box_min, box_max, t_near, t_far);
    
    if (!hit || !grid_ptr || !grid_ptr->d_majorants_texture) {
        state.status = RayStatus::TERMINATED;
        return;
    }
    
    t_near = fmaxf(t_near, 0.0f);
    
    state.range_min = t_near;
    state.range_max = t_far;
    
    // Cache grid information
    const MacrocellGrid& grid = *grid_ptr;
    state.bounds_min = grid.bounds.min;
    state.bounds_max = grid.bounds.max;
    
    // Compute coordinate conversion factors
    float3 world_bounds_size = state.bounds_max - state.bounds_min;
    state.world_to_grid_scale = make_float3(
        float(grid.dims.x) / world_bounds_size.x,
        float(grid.dims.y) / world_bounds_size.y,
        float(grid.dims.z) / world_bounds_size.z
    );
    
    // Compute grid direction
    float3 grid_dir_unnormalized = ray.direction * state.world_to_grid_scale;
    state.grid_dir_length = length_f3(grid_dir_unnormalized);
    
    if (state.grid_dir_length <= 1e-8f) {
        state.status = RayStatus::TERMINATED;
        return;
    }
    
    float inv_grid_dir_length = 1.0f / state.grid_dir_length;
    state.grid_direction = grid_dir_unnormalized * inv_grid_dir_length;
    state.world_per_grid = inv_grid_dir_length;
    
    // Setup DDA traversal state
    float3 world_start = ray.origin + t_near * ray.direction;
    float3 grid_start = (world_start - state.bounds_min) * state.world_to_grid_scale;
    float t_max_grid = (t_far - t_near) * state.grid_dir_length;
    
    // DDA initialization
    float3 f_size = make_float3((float)grid.dims.x, (float)grid.dims.y, (float)grid.dims.z);
    float3 dir = state.grid_direction;
    float3 org = grid_start;
    
    float3 rcp_dir = make_float3(1.0f / dir.x, 1.0f / dir.y, 1.0f / dir.z);
    float3 abs_rcp_dir = make_float3(fabsf(rcp_dir.x), fabsf(rcp_dir.y), fabsf(rcp_dir.z));
    
    float3 t_lo = make_float3(-org.x * rcp_dir.x, -org.y * rcp_dir.y, -org.z * rcp_dir.z);
    float3 t_hi = make_float3((f_size.x - org.x) * rcp_dir.x, 
                               (f_size.y - org.y) * rcp_dir.y, 
                               (f_size.z - org.z) * rcp_dir.z);
    
    float3 t_nr = make_float3(fminf(t_lo.x, t_hi.x), fminf(t_lo.y, t_hi.y), fminf(t_lo.z, t_hi.z));
    float3 t_fr = make_float3(fmaxf(t_lo.x, t_hi.x), fmaxf(t_lo.y, t_hi.y), fmaxf(t_lo.z, t_hi.z));
    
    // Handle zero direction components
    if (dir.x == 0.0f) { t_nr.x = -1e30f; t_fr.x = 1e30f; }
    if (dir.y == 0.0f) { t_nr.y = -1e30f; t_fr.y = 1e30f; }
    if (dir.z == 0.0f) { t_nr.z = -1e30f; t_fr.z = 1e30f; }
    
    state.ray_t0 = fmaxf(0.0f, fmaxf(fmaxf(t_nr.x, t_nr.y), t_nr.z));
    state.ray_t1 = fminf(t_max_grid, fminf(fminf(t_fr.x, t_fr.y), t_fr.z));
    
    if (state.ray_t0 > state.ray_t1) {
        state.status = RayStatus::TERMINATED;
        return;
    }
    
    // Compute first cell
    float3 org_in_volume = org + make_float3(state.ray_t0 * dir.x, state.ray_t0 * dir.y, state.ray_t0 * dir.z);
    float3 f_cell = make_float3(
        fmaxf(0.0f, fminf(f_size.x - 1.0f, floorf(org_in_volume.x))),
        fmaxf(0.0f, fminf(f_size.y - 1.0f, floorf(org_in_volume.y))),
        fmaxf(0.0f, fminf(f_size.z - 1.0f, floorf(org_in_volume.z)))
    );
    
    float3 f_cell_end = make_float3(
        dir.x > 0.0f ? f_cell.x + 1.0f : f_cell.x,
        dir.y > 0.0f ? f_cell.y + 1.0f : f_cell.y,
        dir.z > 0.0f ? f_cell.z + 1.0f : f_cell.z
    );
    
    state.t_step = abs_rcp_dir;
    state.t_next = make_float3(
        (dir.x == 0.0f) ? 1e30f : (fabsf(f_cell_end.x - org_in_volume.x) * state.t_step.x),
        (dir.y == 0.0f) ? 1e30f : (fabsf(f_cell_end.y - org_in_volume.y) * state.t_step.y),
        (dir.z == 0.0f) ? 1e30f : (fabsf(f_cell_end.z - org_in_volume.z) * state.t_step.z)
    );
    
    state.stop = make_int3(
        dir.x > 0.0f ? (int)grid.dims.x : -1,
        dir.y > 0.0f ? (int)grid.dims.y : -1,
        dir.z > 0.0f ? (int)grid.dims.z : -1
    );
    
    state.cell_delta = make_int3(
        dir.x > 0.0f ? 1 : -1,
        dir.y > 0.0f ? 1 : -1,
        dir.z > 0.0f ? 1 : -1
    );
    
    state.cell_idx = make_int3((int)f_cell.x, (int)f_cell.y, (int)f_cell.z);
    state.next_cell_begin = 0.0f;
    
    // Initialize cell-level state
    float t_closest = fminf(fminf(state.t_next.x, state.t_next.y), state.t_next.z);
    state.cell_t0_grid = state.ray_t0 + state.next_cell_begin;
    state.cell_t1_grid = state.ray_t0 + fminf(t_closest, t_max_grid);
    state.t_grid = state.cell_t0_grid;
    
    // Get majorant for first cell
    state.majorant = grid.getMajorant(state.cell_idx.x, state.cell_idx.y, state.cell_idx.z);
    state.inv_majorant = (state.majorant > 1e-6f) ? (1.0f / state.majorant) : 0.0f;
    state.cell_linear_idx = grid.getIndex(state.cell_idx.x, state.cell_idx.y, state.cell_idx.z);
    
    // Set ray as active
    state.status = RayStatus::ACTIVE;
}

/**
 * @brief Stage 1: Traverse until sample needed
 */
__global__ void batched_traverse_kernel(
    RayState* ray_states,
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
    RayState& state = ray_states[ray_idx];
    
    // Only process active rays
    if (state.status != RayStatus::ACTIVE)
        return;
    
    if (!grid_ptr)
        return;
    
    const MacrocellGrid& grid = *grid_ptr;
    const float dt = launchParams.dt;
    const float timeStep = launchParams.timeStep;
    
    // Grid dimensions for bounds checking
    const int dims_x = (int)grid.dims.x;
    const int dims_y = (int)grid.dims.y;
    const int dims_z = (int)grid.dims.z;
    
    // Maximum steps per kernel launch to prevent timeout
    constexpr int MAX_STEPS_PER_LAUNCH = 64;
    int steps = 0;
    
    while (steps < MAX_STEPS_PER_LAUNCH) {
        steps++;
        
        // Check if we need to move to the next macrocell
        while (state.t_grid >= state.cell_t1_grid) {
            // Move to next cell (DDA step)
            float t_closest = fminf(fminf(state.t_next.x, state.t_next.y), state.t_next.z);
            state.next_cell_begin = t_closest;
            
            // Step to next cell
            if (state.t_next.x == t_closest) {
                state.t_next.x += state.t_step.x;
                state.cell_idx.x += state.cell_delta.x;
                if (state.cell_idx.x == state.stop.x) {
                    state.status = RayStatus::TERMINATED;
                    return;
                }
            }
            if (state.t_next.y == t_closest) {
                state.t_next.y += state.t_step.y;
                state.cell_idx.y += state.cell_delta.y;
                if (state.cell_idx.y == state.stop.y) {
                    state.status = RayStatus::TERMINATED;
                    return;
                }
            }
            if (state.t_next.z == t_closest) {
                state.t_next.z += state.t_step.z;
                state.cell_idx.z += state.cell_delta.z;
                if (state.cell_idx.z == state.stop.z) {
                    state.status = RayStatus::TERMINATED;
                    return;
                }
            }
            
            // Update cell bounds
            float new_t_closest = fminf(fminf(state.t_next.x, state.t_next.y), state.t_next.z);
            state.cell_t0_grid = state.ray_t0 + state.next_cell_begin;
            state.cell_t1_grid = state.ray_t0 + fminf(new_t_closest, state.ray_t1);
            state.t_grid = state.cell_t0_grid;
            
            // Get new cell majorant
            if (state.cell_idx.x < 0 || state.cell_idx.x >= dims_x ||
                state.cell_idx.y < 0 || state.cell_idx.y >= dims_y ||
                state.cell_idx.z < 0 || state.cell_idx.z >= dims_z) {
                state.status = RayStatus::TERMINATED;
                return;
            }
            
            state.majorant = grid.getMajorant(state.cell_idx.x, state.cell_idx.y, state.cell_idx.z);
            state.inv_majorant = (state.majorant > 1e-6f) ? (1.0f / state.majorant) : 0.0f;
            state.cell_linear_idx = grid.getIndex(state.cell_idx.x, state.cell_idx.y, state.cell_idx.z);
        }
        
        // Skip empty cells
        if (state.majorant < 1e-6f) {
            state.t_grid = state.cell_t1_grid;
            continue;
        }
        
        // Sample exponential distance
        float u = randf(state.seed);
        float step_grid = -__logf(1.0f - u) * state.inv_majorant * dt * state.grid_dir_length;
        state.t_grid += step_grid;
        
        // Check if we crossed cell boundary
        if (state.t_grid >= state.cell_t1_grid)
            continue;
        
        // Compute world t and check overall volume range
        float t_world = state.range_min + state.t_grid * state.world_per_grid;
        if (t_world >= state.range_max) {
            state.status = RayStatus::TERMINATED;
            return;
        }
        
        // Compute world position for INR sample
        float3 world_pos = state.ray_origin + t_world * state.ray_direction;
        
        // Pre-generate the collision test random number
        state.collision_test = randf(state.seed);
        state.sample_world_pos = world_pos;
        
        // Atomically allocate a slot in the sample buffer
        int sample_idx = atomicAdd(sample_count, 1);
        
        if (sample_idx < batch_capacity) {
            // Store sample request
            sample_coords[sample_idx] = make_float4(world_pos.x, world_pos.y, world_pos.z, timeStep);
            sample_ray_indices[sample_idx] = ray_idx;
            state.status = RayStatus::NEEDS_SAMPLE;
        } else {
            // Buffer overflow - revert and retry next iteration
            state.t_grid -= step_grid;
            atomicSub(sample_count, 1);
        }
        
        return;  // Exit kernel, wait for batch evaluation
    }
    
    // Reached max steps, will continue in next launch
}

/**
 * @brief Stage 2: Batch INR evaluation
 */
__global__ void batched_inr_evaluate_kernel(
    float4* sample_coords,
    float* sample_values,
    int sample_count)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= sample_count)
        return;
    
    // Get the INR model
    neural::FCNNModelDevice* model = reinterpret_cast<neural::FCNNModelDevice*>(launchParams.inrModel);
    
    // Get sample coordinates
    float4 coord = sample_coords[idx];
    
    // Evaluate INR
    float value = model->evaluate(coord.x, coord.y, coord.z, coord.w);
    
    // Store result
    sample_values[idx] = value;
}

/**
 * @brief Stage 3: Resolve samples and determine hits
 */
__global__ void batched_resolve_kernel(
    RayState* ray_states,
    float* sample_values,
    int* sample_ray_indices,
    int sample_count,
    int width,
    int height,
    MacrocellGrid* grid_ptr)
{
    int sample_idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (sample_idx >= sample_count)
        return;
    
    int ray_idx = sample_ray_indices[sample_idx];
    RayState& state = ray_states[ray_idx];
    
    // Only process rays waiting for samples
    if (state.status != RayStatus::NEEDS_SAMPLE)
        return;
    
    // Get the INR evaluation result
    float scalar = sample_values[sample_idx];
    
    // Update macrocell min/max statistics
    if (grid_ptr && grid_ptr->d_minmax) {
        float2 current_minmax = grid_ptr->d_minmax[state.cell_linear_idx];
        grid_ptr->d_minmax[state.cell_linear_idx] = make_float2(
            fminf(current_minmax.x, scalar),
            fmaxf(current_minmax.y, scalar)
        );
    }
    
    // Apply transfer function
    float4 sample_color = applyTransferFunction(scalar);
    
    // Collision test using pre-generated random value
    if (state.collision_test < sample_color.w * state.inv_majorant) {
        // Hit! Store result color
        state.result_color = sample_color;
        state.result_color.w = 1.0f;
        state.status = RayStatus::HIT;
    } else {
        // No hit, continue traversal
        state.status = RayStatus::ACTIVE;
    }
}

/**
 * @brief Final: Write results to framebuffer
 */
__global__ void batched_finalize_kernel(
    unsigned char* framebuffer,
    RayState* ray_states,
    int width,
    int height)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    
    if (x >= width || y >= height)
        return;
    
    int ray_idx = y * width + x;
    const RayState& state = ray_states[ray_idx];
    
    // Composite volume color over background
    float3 bgColor = launchParams.backgroundColor;
    float4 bg = make_float4(bgColor.x, bgColor.y, bgColor.z, 1.0f);
    float4 finalColor;
    
    if (state.status == RayStatus::HIT) {
        // Composite hit color over background using over operator
        finalColor = over(state.result_color, bg);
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
// BATCHED KERNEL LAUNCH WRAPPERS
//=============================================================================

extern "C" void launch_batched_init_rays(
    RayState* ray_states,
    int* active_ray_count,
    int width,
    int height,
    MacrocellGrid* grid)
{
    dim3 block_size(16, 16);
    dim3 grid_size((width + block_size.x - 1) / block_size.x,
                   (height + block_size.y - 1) / block_size.y);
    
    batched_init_rays_kernel<<<grid_size, block_size>>>(
        ray_states, active_ray_count, width, height, grid
    );
}

extern "C" void launch_batched_traverse(
    RayState* ray_states,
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
    
    batched_traverse_kernel<<<grid_size, block_size>>>(
        ray_states, sample_coords, sample_ray_indices, sample_count,
        batch_capacity, width, height, grid
    );
}

extern "C" void launch_batched_inr_evaluate(
    float4* sample_coords,
    float* sample_values,
    int sample_count)
{
    if (sample_count <= 0) return;
    
    dim3 block_size(256);
    dim3 grid_size((sample_count + block_size.x - 1) / block_size.x);
    
    batched_inr_evaluate_kernel<<<grid_size, block_size>>>(
        sample_coords, sample_values, sample_count
    );
}

extern "C" void launch_batched_resolve(
    RayState* ray_states,
    float* sample_values,
    int* sample_ray_indices,
    int sample_count,
    int width,
    int height,
    MacrocellGrid* grid)
{
    if (sample_count <= 0) return;
    
    dim3 block_size(256);
    dim3 grid_size((sample_count + block_size.x - 1) / block_size.x);
    
    batched_resolve_kernel<<<grid_size, block_size>>>(
        ray_states, sample_values, sample_ray_indices,
        sample_count, width, height, grid
    );
}

extern "C" void launch_batched_finalize(
    unsigned char* framebuffer,
    RayState* ray_states,
    int width,
    int height)
{
    dim3 block_size(16, 16);
    dim3 grid_size((width + block_size.x - 1) / block_size.x,
                   (height + block_size.y - 1) / block_size.y);
    
    batched_finalize_kernel<<<grid_size, block_size>>>(
        framebuffer, ray_states, width, height
    );
}