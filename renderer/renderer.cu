#include <cuda_runtime.h>
#include "rt_utils.cuh"
#include "mathHelpers.h"
#include "transferFunction.h"
#include "launchParameters.h"

// Simple POD struct in constant memory - contains only device pointers
__constant__ LaunchParamsData launchParams;

// Bring Renderer::RenderMode into scope for CUDA code
using RenderMode = Renderer::RenderMode;

//=============================================================================
// RENDERING STRATEGY KERNELS
// Each rendering mode has its own kernel function with matching signature:
// float4 kernel_name(const Ray&, float dt, float2 range)
//=============================================================================

/**
 * @brief Ray marching rendering strategy
 * Traditional volume ray marching with front-to-back compositing
 */
__device__ float4 ray_march_kernel(const Ray &ray, float dt, float2 range);

/**
 * @brief Delta tracking rendering strategy
 * Stochastic sampling for unbiased rendering (to be implemented)
 */
__device__ float4 delta_tracking_kernel(const Ray &ray, float dt, float2 range);

//=============================================================================
// HELPER FUNCTIONS (shared across all strategies)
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

/**
 * @brief Delta tracking rendering strategy (TEST: renders a ball)
 * 
 * This is a temporary test implementation that renders a simple sphere
 * to verify the strategy pattern switching works correctly.
 * 
 * TODO: Implement proper delta tracking algorithm with:
 * - Majorant tracking for efficient sampling
 * - Null-collision handling
 * - Random number generation (curand or custom RNG)
 */
__device__ float4 delta_tracking_kernel(const Ray &ray, float dt, float2 range)
{
    // TEST: Render a sphere to verify strategy switching
    
    // Sphere parameters (centered at origin)
    float3 sphere_center = make_float3(0.0f, 0.0f, 0.0f);
    float sphere_radius = 15.0f;
    
    // Ray-sphere intersection
    float3 oc = ray.origin - sphere_center;
    float a = dot(ray.direction, ray.direction);
    float b = 2.0f * dot(oc, ray.direction);
    float c = dot(oc, oc) - sphere_radius * sphere_radius;
    float discriminant = b * b - 4.0f * a * c;
    
    if (discriminant < 0.0f) {
        // No intersection
        return make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }
    
    // Find intersection point
    float t_hit = (-b - sqrtf(discriminant)) / (2.0f * a);
    
    // Check if intersection is within ray range
    if (t_hit < range.x || t_hit > range.y) {
        return make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }
    
    // Calculate hit point and normal
    float3 hit_point = ray.origin + t_hit * ray.direction;
    float3 normal = (hit_point - sphere_center) / sphere_radius;
    
    // Simple shading: use normal as color (abs values for RGB)
    float3 color = make_float3(
        fabsf(normal.x),
        fabsf(normal.y),
        fabsf(normal.z)
    );
    
    // Add some simple lighting
    float3 light_dir = normalize(make_float3(1.0f, 1.0f, 1.0f));
    float diffuse = fmaxf(0.0f, dot(normal, light_dir));
    color = color * (0.3f + 0.7f * diffuse); // Ambient + diffuse
    
    // Return colored sphere with full opacity
    return make_float4(color.x, color.y, color.z, 1.0f);
}

//=============================================================================
// MAIN RENDERING KERNEL
//=============================================================================

//=============================================================================
// MAIN RENDERING KERNEL (TEMPLATE SPECIALIZATION)
//=============================================================================

/**
 * @brief Templated rendering kernel - strategy selected at kernel launch time
 * 
 * By using a template parameter, we generate separate kernel instances for each
 * strategy at compile time. No runtime branching occurs within the kernel.
 */
template<RenderMode Strategy>
__global__ void render_kernel_templated(unsigned char *framebuffer, int width, int height)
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
        
        // Compile-time dispatch - no branching!
        // The template parameter determines which function gets called
        float4 volume_color;
        if constexpr (Strategy == RenderMode::MARCHER) {
            volume_color = ray_march_kernel(ray, dt, make_float2(t_near, t_far));
        } else if constexpr (Strategy == RenderMode::TRACKING) {
            volume_color = delta_tracking_kernel(ray, dt, make_float2(t_near, t_far));
        }
        
        // Composite volume over background
        finalColor = over(volume_color, finalColor);
    }

    set_pixel(framebuffer, x, y, width, finalColor);
}

/**
 * @brief Wrapper kernel that dispatches to the correct templated version
 * This is only called once per frame, so the branch here is acceptable
 */
__global__ void render_kernel(unsigned char *framebuffer, int width, int height)
{
    // This should never be called directly - we'll use the host-side dispatcher
    // Left here for compatibility but will be replaced by proper dispatch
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

extern "C" void launch_render_2D(unsigned char *framebuffer, int width, int height, int strategy_value)
{
    dim3 block_size(16, 16);
    dim3 grid_size((width + block_size.x - 1) / block_size.x,
                   (height + block_size.y - 1) / block_size.y);

    // Dispatch to the correct templated kernel based on strategy
    // This branch happens ONCE per frame on the CPU, not per-pixel on GPU
    RenderMode strategy = static_cast<RenderMode>(strategy_value);
    
    switch (strategy) {
        case RenderMode::MARCHER:
            render_kernel_templated<RenderMode::MARCHER>
                <<<grid_size, block_size>>>(framebuffer, width, height);
            break;
        case RenderMode::TRACKING:
            render_kernel_templated<RenderMode::TRACKING>
                <<<grid_size, block_size>>>(framebuffer, width, height);
            break;
    }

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