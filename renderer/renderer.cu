#include <cuda_runtime.h>
#include "rt_utils.cuh"
#include "mathHelpers.h"
#include "transferFunction.h"
#include "launchParameters.h"
#include "INR/fcnn_model.cuh"
#include "renderer.h"
#include "macrocellGrid.cuh"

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
        float value = model->evaluate(sample_pos.x, sample_pos.y, sample_pos.z, 0.0f);
        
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
 * @brief Delta Tracking Strategy (Placeholder)
 * Stochastic sampling with null-collision handling
 * TODO: Implement full delta tracking with RNG
 */
__device__ float4 delta_tracking(const Ray &ray, float dt, float2 range)
{
    // Placeholder: Currently just renders a test pattern
    // Will be replaced with proper delta tracking implementation
    
    float t = (range.x + range.y) * 0.5f;
    float3 sample_pos = ray.origin + t * ray.direction;
    
    // Simple test: color based on position
    float3 norm_pos = normalize(sample_pos);
    float3 color = make_float3(
        fabsf(norm_pos.x),
        fabsf(norm_pos.y),
        fabsf(norm_pos.z)
    );
    
    return make_float4(color.x, color.y, color.z, 0.5f);
}

//=============================================================================
// TEMPLATED RENDERING KERNEL
//=============================================================================

/**
 * @brief Visualize macrocell grid by rendering majorant values with transfer function
 */
__global__ void visualize_macrocellGrid_kernel_v2(
    unsigned char *framebuffer, int width, int height,
    MacrocellGrid* grid_ptr)  // Pass pointer - will be dereferenced in kernel
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height || !grid_ptr || !grid_ptr->d_majorants)
        return;

    MacrocellGrid grid = *grid_ptr;  // Dereference in device code
    
    // Debug: Print majorant info on first thread
    if (x == 0 && y == 0) {
        printf("Grid dims: %u x %u x %u\n", grid.dims.x, grid.dims.y, grid.dims.z);
        if (grid.d_majorants) {
            printf("Majorant[0]: %f\n", grid.d_majorants[0]);
            printf("Majorant[1]: %f\n", grid.d_majorants[1]);
        }
    }
    
    // Generate ray for this pixel
    uint2 pixel_id = make_uint2(x, y);
    uint2 resolution = make_uint2(width, height);
    float2 jitter = make_float2(0.5f, 0.5f);

    const Camera &camera = *launchParams.camera;
    Ray ray = generate_camera_ray(camera, pixel_id, resolution, jitter);

    // Get box bounds
    float3 box_min = launchParams.inrBounds->min;
    float3 box_max = launchParams.inrBounds->max;
    float3 bgColor = *launchParams.backgroundColor;
    float dt = *launchParams.dt;

    float t_near, t_far;
    bool hit = intersect_box(ray, box_min, box_max, t_near, t_far);
    
    float4 finalColor = make_float4(bgColor.x, bgColor.y, bgColor.z, 1.0f);

    if (hit)
    {
        t_near = fmaxf(t_near, 0.0f);
        
        // Ray march through the grid, sampling macrocell max values
        float4 accumulated_color = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        constexpr float EARLY_TERMINATION_ALPHA = 0.98f;
        constexpr int MAX_STEPS = 100;
        
        int step_count = 0;
        float t = t_near;
        
        while (t < t_far && step_count < MAX_STEPS && accumulated_color.w < EARLY_TERMINATION_ALPHA)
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
            
            // Debug: print majorant value for first pixel
            if (x == 100 && y == 100 && step_count == 0) {
                printf("Sample pos: (%f, %f, %f), cell: (%d, %d, %d), idx: %d, majorant: %f\n",
                       sample_pos.x, sample_pos.y, sample_pos.z, cell_idx.x, cell_idx.y, cell_idx.z, linear_idx, majorant);
            }
            
            // Use majorant opacity for visualization
            float4 sample_color = applyTransferFunction(majorant);
            
            // Apply opacity
            sample_color.w = 1.0f - powf(1.0f - sample_color.w, dt);
            
            // Front-to-back compositing
            accumulated_color = over(accumulated_color, sample_color);
            
            t += dt;
            step_count++;
        }
        
        finalColor = over(accumulated_color, finalColor);
    }

    set_pixel(framebuffer, x, y, width, finalColor);
}

/**
 * @brief Compile-time strategy dispatch kernel
 * Template parameter determines which strategy function is called
 * Zero runtime overhead - functions are inlined at compile time
 */
template<RenderStrategy Strategy>
__global__ void render_kernel(unsigned char *framebuffer, int width, int height)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height)
        return;

    // Generate ray for this pixel
    uint2 pixel_id = make_uint2(x, y);
    uint2 resolution = make_uint2(width, height);
    float2 jitter = make_float2(0.5f, 0.5f);

    const Camera &camera = *launchParams.camera;
    Ray ray = generate_camera_ray(camera, pixel_id, resolution, jitter);

    // Cache constant memory reads
    float3 box_min = launchParams.inrBounds->min;
    float3 box_max = launchParams.inrBounds->max;
    float3 bgColor = *launchParams.backgroundColor;
    float dt = *launchParams.dt;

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
            volume_color = delta_tracking(ray, dt, make_float2(t_near, t_far));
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
 * Template instantiation determined at compile time for both strategies
 */
extern "C" void launch_render_2D(unsigned char *framebuffer, int width, int height, int strategy)
{
    dim3 block_size(16, 16);
    dim3 grid_size((width + block_size.x - 1) / block_size.x,
                   (height + block_size.y - 1) / block_size.y);

    RenderStrategy strat = static_cast<RenderStrategy>(strategy);
    
    // Template specialization occurs at compile time
    // Only the selected kernel is compiled into the binary
    if (strat == RenderStrategy::RAY_MARCHER) {
        render_kernel<RenderStrategy::RAY_MARCHER>
            <<<grid_size, block_size>>>(framebuffer, width, height);
    }
    else {
        render_kernel<RenderStrategy::DELTA_TRACKER>
            <<<grid_size, block_size>>>(framebuffer, width, height);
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

/**
 * @brief Visualize macrocell grid by rendering max values with transfer function
 */
extern "C" void launch_visualize_macrocellGrid(unsigned char *framebuffer, int width, int height,
                                                MacrocellGrid* grid)
{
    dim3 block_size(16, 16);
    dim3 grid_size((width + block_size.x - 1) / block_size.x,
                   (height + block_size.y - 1) / block_size.y);

    // Pass grid pointer directly - kernel will dereference it in device code
    visualize_macrocellGrid_kernel_v2<<<grid_size, block_size>>>(framebuffer, width, height, grid);

    // Synchronize and check for errors
    cudaError_t err = cudaDeviceSynchronize();
    if (err != cudaSuccess)
    {
        printf("CUDA Error after visualize_macrocellGrid_kernel: %s\n", cudaGetErrorString(err));
    }
}