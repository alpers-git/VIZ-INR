#include <cuda_runtime.h>
#include "renderer.h"
#include "camera.h"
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
 * @brief Over operator for compositing two RGBA colors
 * @param src Source color (foreground)
 * @param dst Destination color (background)
 * @return Composited color (float4)
 */
inline __device__ float3 over(float3 Cin, float3 Cx, float Ain, float Ax)
{
    return Cin + Cx * Ax * (1.f - Ain);
}

inline __device__ float over(const float Ain, const float Ax)
{
    return Ain + (1.f - Ain) * Ax;
}

inline __device__ float4 over(const float4 &in, const float4 &x)
{
    auto c = over(make_float3(in), make_float3(x), in.w, x.w);
    auto a = over(in.w, x.w);
    return make_float4(c, a);
}

inline __device__ void set_pixel(unsigned char *framebuffer, int x, int y, int width, float4 color)
{
    int idx = (y * width + x) * 4;  // RGBA
    
    // Clamp and convert to unsigned char in one operation per channel
    // Using saturate for hardware-accelerated clamping [0,1]
    framebuffer[idx + 0] = static_cast<unsigned char>(__saturatef(color.x) * 255.0f); // R
    framebuffer[idx + 1] = static_cast<unsigned char>(__saturatef(color.y) * 255.0f); // G
    framebuffer[idx + 2] = static_cast<unsigned char>(__saturatef(color.z) * 255.0f); // B
    framebuffer[idx + 3] = static_cast<unsigned char>(__saturatef(color.w) * 255.0f); // A
}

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

__device__ Ray generate_camera_ray(uint2 pixelID, uint2 resolution, float2 jitter)
{
    // Access camera device pointer from constant memory
    const Camera &camera = *launchParams.camera;

    // Compute normalized device coordinates (NDC)
    float u = (pixelID.x + jitter.x) / resolution.x;
    float v = (pixelID.y + jitter.y) / resolution.y;

    // Convert NDC to screen space coordinates [-1, 1]
    float px = 2.0f * u - 1.0f;
    float py = 1.0f - 2.0f * v; // Invert y for screen space

    // Get camera basis vectors
    float3 position = camera.getPosition();
    float3 forward = camera.getForward();
    float3 right = camera.getRight();
    float3 up = camera.getUp();

    // Compute ray direction in world space (assuming perspective camera)
    // You may need to add FOV or focal length parameter
    float aspect_ratio = (float)resolution.x / (float)resolution.y;
    float3 ray_direction = make_float3(
        forward.x + px * aspect_ratio * right.x + py * up.x,
        forward.y + px * aspect_ratio * right.y + py * up.y,
        forward.z + px * aspect_ratio * right.z + py * up.z);

    // Normalize ray direction
    float len = sqrtf(ray_direction.x * ray_direction.x +
                      ray_direction.y * ray_direction.y +
                      ray_direction.z * ray_direction.z);
    ray_direction.x /= len;
    ray_direction.y /= len;
    ray_direction.z /= len;

    return Ray(position, ray_direction);
}

// Ray-box intersection test using slab method (optimized)
__device__ bool intersect_box(const Ray &ray, float3 box_min, float3 box_max, float &t_near, float &t_far)
{
    // Precompute inverse direction (avoid division in loop)
    float3 inv_dir = make_float3(
        1.0f / ray.direction.x, 
        1.0f / ray.direction.y, 
        1.0f / ray.direction.z
    );

    // Compute intersection distances for all three slabs
    float3 t0 = make_float3(
        (box_min.x - ray.origin.x) * inv_dir.x,
        (box_min.y - ray.origin.y) * inv_dir.y,
        (box_min.z - ray.origin.z) * inv_dir.z
    );

    float3 t1 = make_float3(
        (box_max.x - ray.origin.x) * inv_dir.x,
        (box_max.y - ray.origin.y) * inv_dir.y,
        (box_max.z - ray.origin.z) * inv_dir.z
    );

    // Find min and max for each axis (handles negative directions)
    float3 t_min = make_float3(fminf(t0.x, t1.x), fminf(t0.y, t1.y), fminf(t0.z, t1.z));
    float3 t_max = make_float3(fmaxf(t0.x, t1.x), fmaxf(t0.y, t1.y), fmaxf(t0.z, t1.z));

    // Find the largest t_min and smallest t_max across all axes
    t_near = fmaxf(fmaxf(t_min.x, t_min.y), t_min.z);
    t_far = fminf(fminf(t_max.x, t_max.y), t_max.z);

    // Ray intersects box if t_near <= t_far and t_far >= 0
    return (t_near <= t_far) & (t_far >= 0.0f);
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

    Ray ray = generate_camera_ray(pixel_id, resolution, jitter);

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