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
 * @tparam INRModel Device-side INR model type (must have evaluate(x,y,z,t) method)
 */
template<typename INRModel>
__device__ float4 ray_march(const Ray &ray, float dt, float2 range)
{
    // Cache model pointer (done once per ray)
    INRModel* model = reinterpret_cast<INRModel*>(launchParams.inrModel);
    
    float t = range.x;
    float4 accumulated_color = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    
    // Ray marching parameters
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
 * 
 * @tparam INRModel Device-side INR model type (must have evaluate(x,y,z,t) method)
 */
template<typename INRModel>
__device__ float4 delta_tracking(const Ray &ray, float dt, float2 range, MacrocellGrid* grid_ptr, unsigned int &seed)
{
    if (!grid_ptr || !grid_ptr->d_majorants_texture)
        return make_float4(0.0f, 0.0f, 0.0f, 0.0f);

    // Cache frequently accessed values in registers
    const MacrocellGrid& grid = *grid_ptr;
    const INRModel* __restrict__ model = reinterpret_cast<INRModel*>(launchParams.inrModel);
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
            const float scalar = model->evaluate(make_float4(world_pos.x, world_pos.y, world_pos.z, timeStep));
            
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
 * Template parameters determine which strategy function and INR model type are used
 * Zero runtime overhead - functions are inlined at compile time
 * 
 * @tparam Strategy Rendering strategy (ray marching, delta tracking, etc.)
 * @tparam INRModel Device-side INR model type (must have evaluate(x,y,z,t) method)
 */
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
// KERNEL LAUNCH FUNCTIONS - X-MACRO DISPATCH SYSTEM
//=============================================================================

/**
 * X-Macro definitions for all supported model types and strategies.
 * Adding a new model type or strategy only requires updating these lists.
 * All template instantiations are generated at compile time.
 */

// X-Macro: List of all INR model types (ID, Type)
// To add a new model: add entry here and include its header
#define INR_MODEL_TYPES(X) \
    X(0, neural::FCNNModelDevice)
    /* X(1, neural::TriplaneModelDevice) */
    /* X(2, neural::HashGridModelDevice) */

// X-Macro: List of all render strategies (ID, Enum, NeedsGrid)
#define RENDER_STRATEGIES(X) \
    X(0, RenderStrategy::RAY_MARCHER,         false) \
    X(1, RenderStrategy::DELTA_TRACKER,       true)  \
    X(2, RenderStrategy::MAJORANT_VISUALIZER, true)

// Generate all render_kernel instantiations at compile time
// This creates a 2D dispatch table indexed by [strategy][modelType]
namespace dispatch {

// Function pointer type for render kernel launchers
using RenderLauncher = void(*)(unsigned char*, int, int, dim3, dim3, MacrocellGrid*);

// Template wrapper that captures kernel launch
template<RenderStrategy Strategy, typename INRModel>
__host__ void launch_render_kernel_impl(
    unsigned char* fb, int w, int h, dim3 grid, dim3 block, MacrocellGrid* mc)
{
    render_kernel<Strategy, INRModel><<<grid, block>>>(fb, w, h, mc);
}

// Generate launcher for each (Strategy, Model) combination
#define INSTANTIATE_RENDER_LAUNCHER(ModelID, ModelType) \
    template __host__ void launch_render_kernel_impl<RenderStrategy::RAY_MARCHER, ModelType>( \
        unsigned char*, int, int, dim3, dim3, MacrocellGrid*); \
    template __host__ void launch_render_kernel_impl<RenderStrategy::DELTA_TRACKER, ModelType>( \
        unsigned char*, int, int, dim3, dim3, MacrocellGrid*); \
    template __host__ void launch_render_kernel_impl<RenderStrategy::MAJORANT_VISUALIZER, ModelType>( \
        unsigned char*, int, int, dim3, dim3, MacrocellGrid*);

INR_MODEL_TYPES(INSTANTIATE_RENDER_LAUNCHER)
#undef INSTANTIATE_RENDER_LAUNCHER

// Build dispatch table at compile time
// Table[strategy][modelType] -> function pointer
#define COUNT_MODELS(ID, Type) +1
constexpr int NUM_MODEL_TYPES = 0 INR_MODEL_TYPES(COUNT_MODELS);
#undef COUNT_MODELS

#define COUNT_STRATEGIES(ID, Enum, Grid) +1
constexpr int NUM_STRATEGIES = 0 RENDER_STRATEGIES(COUNT_STRATEGIES);
#undef COUNT_STRATEGIES

// Dispatch table initialization
#define MAKE_TABLE_ENTRY_MODEL(ModelID, ModelType) \
    &launch_render_kernel_impl<CURRENT_STRATEGY, ModelType>,

#define CURRENT_STRATEGY RenderStrategy::RAY_MARCHER
static const RenderLauncher ray_march_table[] = { INR_MODEL_TYPES(MAKE_TABLE_ENTRY_MODEL) };
#undef CURRENT_STRATEGY

#define CURRENT_STRATEGY RenderStrategy::DELTA_TRACKER
static const RenderLauncher delta_track_table[] = { INR_MODEL_TYPES(MAKE_TABLE_ENTRY_MODEL) };
#undef CURRENT_STRATEGY

#define CURRENT_STRATEGY RenderStrategy::MAJORANT_VISUALIZER
static const RenderLauncher majorant_viz_table[] = { INR_MODEL_TYPES(MAKE_TABLE_ENTRY_MODEL) };
#undef CURRENT_STRATEGY

#undef MAKE_TABLE_ENTRY_MODEL

// Master dispatch table indexed by strategy
static const RenderLauncher* const strategy_tables[] = {
    ray_march_table,      // 0: RAY_MARCHER
    delta_track_table,    // 1: DELTA_TRACKER  
    majorant_viz_table    // 2: MAJORANT_VISUALIZER
};

} // namespace dispatch

/**
 * @brief Single-branch dispatch using compile-time generated tables
 * O(1) lookup - no runtime if/else chains
 */
extern "C" void launch_render_2D(
    unsigned char *framebuffer, int width, int height, 
    int strategy, int modelType, MacrocellGrid* macrocellGrid = nullptr)
{
    dim3 block_size(16, 16);
    dim3 grid_size((width + block_size.x - 1) / block_size.x,
                   (height + block_size.y - 1) / block_size.y);

    // Bounds check (single branch, predictable)
    if (strategy < 0 || strategy >= dispatch::NUM_STRATEGIES ||
        modelType < 0 || modelType >= dispatch::NUM_MODEL_TYPES) {
        printf("Invalid strategy(%d) or modelType(%d)\n", strategy, modelType);
        return;
    }

    // O(1) table lookup - no branching on strategy/model combinations
    dispatch::strategy_tables[strategy][modelType](
        framebuffer, width, height, grid_size, block_size, macrocellGrid
    );

    cudaError_t err = cudaDeviceSynchronize();
    if (err != cudaSuccess) {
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

/**
 * @brief Stage 1: Traverse until sample needed or process pending sample
 * 
 * Uses dda3(resumabble) with a lambda for delta tracking within cells.
 * The lambda handles exponential sampling and pauses when INR evaluation is needed.
 */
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
        float inv_majorant = (majorant > 1e-6f) ? (1.0f / majorant) : 0.0f;
        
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
        
        float inv_majorant = 1.0f / majorant;
        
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
 * @brief Stage 2: Batch INR evaluation - writes results directly to ray state
 * @tparam INRModel Device-side INR model type (must have evaluate(x,y,z,t) method)
 */
template<typename INRModel>
__global__ void wf_inr_evaluate_kernel(
    float4* sample_coords,
    int* sample_ray_indices,
    TraversalState* ray_states,
    int sample_count)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= sample_count)
        return;
    
    // Get the INR model using template type
    INRModel* model = reinterpret_cast<INRModel*>(launchParams.inrModel);
    
    // Get sample coordinates
    float4 coord = sample_coords[idx];
    
    // Evaluate INR
    float value = model->evaluate(coord);
    
    // Store result directly in ray state
    int ray_idx = sample_ray_indices[idx];
    ray_states[ray_idx].sample = value;
}

/**
 * @brief Final: Write results to framebuffer
 */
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
// BATCHED KERNEL LAUNCH WRAPPERS - X-MACRO DISPATCH
//=============================================================================

namespace wavefront_dispatch {

// Function pointer type for batched INR evaluate launchers
using INREvaluateLauncher = void(*)(float4*, int*, TraversalState*, int, dim3, dim3);

// Template wrapper for batched INR evaluation
template<typename INRModel>
__host__ void launch_batched_inr_impl(
    float4* coords, int* indices, TraversalState* states, int count, dim3 grid, dim3 block)
{
    wf_inr_evaluate_kernel<INRModel><<<grid, block>>>(coords, indices, states, count);
}

// Generate instantiations for all model types
#define INSTANTIATE_INR_LAUNCHER(ModelID, ModelType) \
    template __host__ void launch_batched_inr_impl<ModelType>( \
        float4*, int*, TraversalState*, int, dim3, dim3);

INR_MODEL_TYPES(INSTANTIATE_INR_LAUNCHER)
#undef INSTANTIATE_INR_LAUNCHER

// Build dispatch table for INR evaluation
#define MAKE_INR_TABLE_ENTRY(ModelID, ModelType) &launch_batched_inr_impl<ModelType>,
static const INREvaluateLauncher inr_evaluate_table[] = { INR_MODEL_TYPES(MAKE_INR_TABLE_ENTRY) };
#undef MAKE_INR_TABLE_ENTRY

} // namespace wavefront_dispatch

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
    int modelType)
{
    if (sample_count <= 0) return;
    
    dim3 block_size(256);
    dim3 grid_size((sample_count + block_size.x - 1) / block_size.x);
    
    // Bounds check (single predictable branch)
    if (modelType < 0 || modelType >= dispatch::NUM_MODEL_TYPES) {
        printf("Invalid modelType in wavefront INR evaluate: %d\n", modelType);
        return;
    }
    
    // O(1) table lookup - no branching on model type
    wavefront_dispatch::inr_evaluate_table[modelType](
        sample_coords, sample_ray_indices, ray_states, sample_count, grid_size, block_size
    );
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
