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
 * @brief Efficient linear congruential generator (LCG) for random numbers
 * Very fast pseudo-random number generator suitable for GPU
 * Uses the MINSTD LCG parameters: a=16807, c=0, m=2^31-1
 * 
 * @param seed Input seed (will be modified in-place)
 * @return Random float in [0, 1)
 */
__device__ float randf(unsigned int &seed)
{
    // MINSTD LCG parameters
    constexpr unsigned int a = 16807u;
    constexpr unsigned int m = 2147483647u;  // 2^31 - 1
    
    // LCG recurrence: x_{n+1} = (a * x_n) mod m
    seed = (a * seed) % m;
    
    // Normalize to [0, 1)
    return float(seed) * (1.0f / 2147483647.0f);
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
 * Stochastic sampling with null-collision handling using majorants from macrocell grid
 */
__device__ float4 delta_tracking(const Ray &ray, float dt, float2 range, MacrocellGrid* grid_ptr, unsigned int &seed)
{
    if (!grid_ptr || !grid_ptr->d_majorants)
        return make_float4(0.0f, 0.0f, 0.0f, 0.0f);

    MacrocellGrid grid = *grid_ptr;
    neural::FCNNModelDevice* model = reinterpret_cast<neural::FCNNModelDevice*>(launchParams.inrModel);

    
    // Result color if collision occurs
    float4 collision_color = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    bool collision_found = false;
    
    // World-space ray parameter (in world coordinates, not grid)
    float t_world = range.x;
    
    // DDA lambda for delta tracking through macrocells
    auto delta_tracking_lambda = [&](int3 cellIdx, float t0, float t1) -> bool {
        if (collision_found)
            return false;  // Already found collision, terminate
        
        // Get linear index into majorants array
        int cellID = cellIdx.z * grid.dims.x * grid.dims.y + cellIdx.y * grid.dims.x + cellIdx.x;
        
        // Get majorant for this cell
        float majorant = grid.d_majorants[cellID];
        
        // Skip empty cells
        if (majorant <= 0.0000001f)
            return true;  // Continue to next cell
        
        // Delta tracking loop within this macrocell
        // t0 and t1 are in ray parameter space (along ray direction)
        float t_sample = t_world;  // Start from current world-space t
        
        while (t_sample < t1)
        {
            // Sample exponential distance: dt = -ln(1-rand)/majorant
            // This is scaled by dt (the unit/opacity scale)
            float rand_val = randf(seed);
            // Clamp random value to avoid log(0)
            rand_val = fmaxf(rand_val, 1e-6f);
            float dt_sample = -logf(1.0f - rand_val) / majorant * dt;
            
            t_sample += dt_sample;
            
            // Check if we've exited the cell
            if (t_sample >= t1)
                break;
            
            // Check if we've exited the volume
            if (t_sample >= range.y)
                return false;  // Terminate traversal
            
            // Sample position in world space
            float3 sample_pos = ray.origin + t_sample * ray.direction;
            
            // Evaluate INR at sampled position
            float value = model->evaluate(sample_pos.x, sample_pos.y, sample_pos.z, launchParams.timeStep);
            
            // Apply transfer function
            float4 sample_color = applyTransferFunction(value);
            
            // Null collision test: compare random number directly to opacity
            // (not pre-multiplied by majorant like in reference)
            float null_collision_threshold = randf(seed) * majorant;
            
            if (sample_color.w > 0.0f && null_collision_threshold < sample_color.w)
            {
                // Absorption event - store this color and terminate
                collision_color = sample_color;
                collision_color.w = 1.0f;  // Mark as absorption
                collision_found = true;
                t_world = t_sample;  // Update world position
                return false;  // Stop traversal
            }
            // Otherwise null collision - continue sampling in this cell
        }
        
        // Update world-space t when exiting cell
        t_world = t_sample;
        
        // Continue to next cell
        return true;
    };
    
    // Convert ray to grid space and perform DDA traversal
    float3 grid_origin = ray.origin - grid.bounds.min;
    float3 grid_direction = ray.direction;
    float t_max = range.y - range.x;
    dda::uint3_dda grid_dims = {grid.dims.x, grid.dims.y, grid.dims.z};
    
    dda::dda3(grid_origin, grid_direction, t_max, grid_dims, delta_tracking_lambda, false);
    
    return collision_color;
}

//=============================================================================
// TEMPLATED RENDERING KERNEL
//=============================================================================

/**
 * @brief Macrocell Visualization Strategy
 * Renders macrocell grid by sampling majorant values and applying transfer function
 */
__device__ float4 visualize_macrocells(const Ray &ray, float dt, float2 range, MacrocellGrid* grid_ptr)
{
    if (!grid_ptr || !grid_ptr->d_majorants)
        return make_float4(0.0f, 0.0f, 0.0f, 0.0f);

    MacrocellGrid grid = *grid_ptr;  // Dereference in device code
    
    float t = range.x;
    float4 accumulated_color = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    
    constexpr float EARLY_TERMINATION_ALPHA = 0.98f;
    constexpr int MAX_STEPS = 100;
    
    int step_count = 0;
    while (t < range.y && step_count < MAX_STEPS && accumulated_color.w < EARLY_TERMINATION_ALPHA)
    {
        float3 sample_pos = ray.origin + t * ray.direction;
        
        // Determine which macrocell contains this position
        int3 cell_idx;
        cell_idx.x = (int)((sample_pos.x - grid.bounds.min.x) / grid.cellSize.x);
        cell_idx.y = (int)((sample_pos.y - grid.bounds.min.y) / grid.cellSize.y);
        cell_idx.z = (int)((sample_pos.z - grid.bounds.min.z) / grid.cellSize.z);
        
        // Clamp to grid bounds (safe access)
        cell_idx.x = max(min(cell_idx.x, (int)grid.dims.x - 1), 0);
        cell_idx.y = max(min(cell_idx.y, (int)grid.dims.y - 1), 0);
        cell_idx.z = max(min(cell_idx.z, (int)grid.dims.z - 1), 0);
        
        // Get index into device array
        int linear_idx = cell_idx.z * grid.dims.x * grid.dims.y + cell_idx.y * grid.dims.x + cell_idx.x;
        
        // Safely access majorant value from device memory
        float majorant = grid.d_majorants[linear_idx];
        
        // Use majorant opacity for visualization
        float4 sample_color = applyTransferFunction(majorant);
        
        // Apply opacity
        sample_color.w = 1.0f - powf(1.0f - sample_color.w, dt);
        
        // Front-to-back compositing
        accumulated_color = over(accumulated_color, sample_color);
        
        t += dt;
        step_count++;
    }
    
    return accumulated_color;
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
        else if constexpr (Strategy == RenderStrategy::MACROCELL_VISUALIZER) {
            volume_color = visualize_macrocells(ray, dt, make_float2(t_near, t_far), macrocellGrid);
        }
        
        finalColor = over(volume_color, finalColor);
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
    else if (strat == RenderStrategy::MACROCELL_VISUALIZER) {
        render_kernel<RenderStrategy::MACROCELL_VISUALIZER>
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