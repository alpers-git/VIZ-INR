#include <cuda_runtime.h>
#include "rt_utils.cuh"
#include "mathHelpers.h"
#include "transferFunction.h"
#include "launchParameters.h"

// Simple POD struct in constant memory - contains only device pointers
__constant__ LaunchParamsData launchParams;

//=============================================================================
// HELPER FUNCTIONS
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

__device__ float4 ray_march(const Ray &ray, float dt, float2 range)
{
    // Cache model pointer (done once per ray)
    neural::FCNNModelDevice* model = reinterpret_cast<neural::FCNNModelDevice*>(launchParams.inrModel);
    
    float t = range.x;
    float4 accumulated_color = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    
    // Adaptive step size parameters
    constexpr float MIN_DENSITY_THRESHOLD = 0.01f;  // Skip near-empty regions
    constexpr float EARLY_TERMINATION_ALPHA = 0.98f;  // More aggressive termination
    
    while (t < range.y)
    {
        // Get the sample position in world space
        float3 sample_pos = ray.origin + t * ray.direction;

        // Evaluate INR model at this position (using t=0 for now, can be animated later)
        float value = model->evaluate(sample_pos.x, sample_pos.y, sample_pos.z, 0.0f);
        
        // Clamp value to [0, 1] for transfer function
        // value = fminf(fmaxf(value, 0.0f), 1.0f);

        // Map the scalar value to RGBA using the transfer function
        float4 sample_color = applyTransferFunction(value);
        
        // Scale opacity based on step size for correct density integration
        sample_color.w = 1.0f - powf(1.0f - sample_color.w, dt);

        // Composite using "over" operator
        accumulated_color = over(accumulated_color, sample_color);

        // Early termination if alpha reaches threshold
        if (accumulated_color.w >= EARLY_TERMINATION_ALPHA)
        {
            accumulated_color.w = 1.0f;  // Clamp to fully opaque
            break;
        }

        t += dt;
    }

    return accumulated_color;
}

//=============================================================================
// MAIN RENDERING KERNEL
//=============================================================================

__global__ void render_kernel(unsigned char *framebuffer, int width, int height)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height)
        return;

    // Generate ray for this pixel using the camera from constant memory
    uint2 pixel_id = make_uint2(x, y);
    uint2 resolution = make_uint2(width, height);
    float2 jitter = make_float2(0.5f, 0.5f); // Center of pixel

    // Access camera device pointer from constant memory
    const Camera &camera = *launchParams.camera;
    Ray ray = generate_camera_ray(camera, pixel_id, resolution, jitter);

    // Cache constant memory reads (single access per thread)
    float3 box_min = launchParams.inrBounds->min;
    float3 box_max = launchParams.inrBounds->max;
    float3 bgColor = *launchParams.backgroundColor;
    float dt = *launchParams.dt;

    float t_near, t_far;
    bool hit = intersect_box(ray, box_min, box_max, t_near, t_far);
    
    float4 finalColor = make_float4(bgColor.x, bgColor.y, bgColor.z, 1.0f);

    if (hit)
    {
        // Ensure t_near is positive (ray starts from camera or box entry)
        t_near = fmaxf(t_near, 0.0f);
        
        // Ray march through the volume
        float4 volume_color = ray_march(ray, dt, make_float2(t_near, t_far));
        
        // Composite volume over background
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

extern "C" void launch_render_2D(unsigned char *framebuffer, int width, int height)
{
    dim3 block_size(16, 16);
    dim3 grid_size((width + block_size.x - 1) / block_size.x,
                   (height + block_size.y - 1) / block_size.y);

    render_kernel<<<grid_size, block_size>>>(framebuffer, width, height);

    // Synchronize to flush printf buffer and check for errors
    cudaError_t err = cudaDeviceSynchronize();
    if (err != cudaSuccess)
    {
        printf("CUDA Error after render_kernel: %s\n", cudaGetErrorString(err));
    }
}

extern "C" void upload_launch_params(const LaunchParamsData *params)
{
    // Upload POD struct to constant memory
    cudaMemcpyToSymbol(launchParams, params, sizeof(LaunchParamsData));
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