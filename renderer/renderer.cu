#include <cuda_runtime.h>
#include "renderer.h"
#include "camera.h"
#include "mathHelpers.h"
#include "transferFunction.h"
#include "launchParameters.h"

// Constant memory for launch parameters (fast access from all threads)
__constant__ LaunchParams launchParams;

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
    int idx = (y * width + x) * 4;                                                                 // RGBA
    framebuffer[idx + 0] = static_cast<unsigned char>(fminf(fmaxf(color.x, 0.0f), 1.0f) * 255.0f); // R
    framebuffer[idx + 1] = static_cast<unsigned char>(fminf(fmaxf(color.y, 0.0f), 1.0f) * 255.0f); // G
    framebuffer[idx + 2] = static_cast<unsigned char>(fminf(fmaxf(color.z, 0.0f), 1.0f) * 255.0f); // B
    framebuffer[idx + 3] = static_cast<unsigned char>(fminf(fmaxf(color.w, 0.0f), 1.0f) * 255.0f); // A
}

/**
 * @brief Map a value to RGBA color using the transfer function
 * @param val The value to map
 * @return RGBA color as float4
 */
__device__ float4 applyTransferFunction(float val)
{
    // Access transfer function from constant memory
    return launchParams.transferFunction->map(val);
}

__device__ Ray generate_camera_ray(uint2 pixelID, uint2 resolution, float2 jitter)
{
    // Access camera from constant memory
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

// Ray-box intersection test using slab method
__device__ bool intersect_box(const Ray &ray, float3 box_min, float3 box_max, float &t_near, float &t_far)
{
    float3 inv_dir = make_float3(1.0f / ray.direction.x, 1.0f / ray.direction.y, 1.0f / ray.direction.z);

    float3 t0 = make_float3(
        (box_min.x - ray.origin.x) * inv_dir.x,
        (box_min.y - ray.origin.y) * inv_dir.y,
        (box_min.z - ray.origin.z) * inv_dir.z);

    float3 t1 = make_float3(
        (box_max.x - ray.origin.x) * inv_dir.x,
        (box_max.y - ray.origin.y) * inv_dir.y,
        (box_max.z - ray.origin.z) * inv_dir.z);

    // Ensure t0 is the near plane and t1 is the far plane for each axis
    float3 t_min = make_float3(fminf(t0.x, t1.x), fminf(t0.y, t1.y), fminf(t0.z, t1.z));
    float3 t_max = make_float3(fmaxf(t0.x, t1.x), fmaxf(t0.y, t1.y), fmaxf(t0.z, t1.z));

    // Find the largest t_min and smallest t_max
    t_near = fmaxf(fmaxf(t_min.x, t_min.y), t_min.z);
    t_far = fminf(fminf(t_max.x, t_max.y), t_max.z);

    // Ray intersects box if t_near <= t_far and t_far >= 0
    return t_near <= t_far && t_far >= 0.0f;
}

__device__ float4 ray_march(const Ray &ray, float dt, float2 range)
{
    // Loop over the ray from range.x to range.y with step dt
    // Sample different regions of the volume with test values
    // convert value to RGBA via transfer function and composite using "over" operator
    // Return final accumulated color. terminate early if alpha reaches 0.95
    float t = range.x;
    float4 accumulated_color = make_float4(0.0f, 0.0f, 0.0f, 0.0f); // RGBA

    // Get bounding box dimensions for normalization
    float3 box_min = launchParams.inrBounds->min;
    float3 box_max = launchParams.inrBounds->max;
    float3 box_size = make_float3(box_max.x - box_min.x, 
                                   box_max.y - box_min.y, 
                                   box_max.z - box_min.z);

    // Calculate center of bounding box (do this once outside the loop)
    float3 center = make_float3(
        (box_min.x + box_max.x) * 0.5f,
        (box_min.y + box_max.y) * 0.5f,
        (box_min.z + box_max.z) * 0.5f
    );
    
    float sphere_radius = fminf(fminf(box_size.x, box_size.y), box_size.z) * 0.3f;

    int sample_count = 0;
    while (t < range.y)
    {
        // Get the sample position in world space
        float3 sample_pos = ray.origin + t * ray.direction;

        // Signed Distance Field: Distance from center point (sphere SDF)
        float3 to_center = make_float3(
            sample_pos.x - center.x,
            sample_pos.y - center.y,
            sample_pos.z - center.z
        );
        float dist_from_center = sqrtf(to_center.x * to_center.x + 
                                       to_center.y * to_center.y + 
                                       to_center.z * to_center.z);
        
        // Signed distance: negative inside, positive outside
        float sdf = dist_from_center - sphere_radius;
        
        // Normalize SDF to [0,1] for transfer function
        // Map distance to value: 1.0 at center, 0.0 at edge and beyond
        float max_dist = sphere_radius * 2.0f;
        float value = 1.0f - fminf(fmaxf((dist_from_center / max_dist), 0.0f), 1.0f);
        
        // Alternative SDF patterns (uncomment to try):
        // Box SDF:
        // float3 d = make_float3(fabsf(to_center.x) - box_size.x * 0.2f,
        //                        fabsf(to_center.y) - box_size.y * 0.2f,
        //                        fabsf(to_center.z) - box_size.z * 0.2f);
        // float box_sdf = fminf(fmaxf(d.x, fmaxf(d.y, d.z)), 0.0f);
        // value = 1.0f - fminf(fmaxf((-box_sdf / (sphere_radius)), 0.0f), 1.0f);

        // Map the scalar value to RGBA using the transfer function
        float4 sample_color = applyTransferFunction(value);
        
        // Scale opacity based on step size for correct density integration
        sample_color.w = 1.0f - powf(1.0f - sample_color.w, dt);

        // Composite using "over" operator
        accumulated_color = over(accumulated_color, sample_color);

        // Early termination if alpha reaches threshold
        if (accumulated_color.w >= 0.95f)
        {
            break;
        }

        t += dt;
    }

    return accumulated_color;
}

__global__ void render_kernel(unsigned char *framebuffer, int width, int height)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height)
        return;

    int idx = (y * width + x) * 4; // RGBA

    // Generate ray for this pixel using the camera from constant memory
    uint2 pixel_id = make_uint2(x, y);
    uint2 resolution = make_uint2(width, height);
    float2 jitter = make_float2(0.5f, 0.5f); // Center of pixel

    Ray ray = generate_camera_ray(pixel_id, resolution, jitter);

    // Use INR bounding box from constant memory
    float3 box_min = launchParams.inrBounds->min;
    float3 box_max = launchParams.inrBounds->max;

    float t_near, t_far;
    bool hit = intersect_box(ray, box_min, box_max, t_near, t_far);
    float4 finalColor = make_float4(0.0f, 0.0f, 0.0f, 1.0f); // Default to opaque black

    int tile_size = 32;
    int tile_x = x / tile_size;
    int tile_y = y / tile_size;

    bool is_blue = (tile_x + tile_y) % 2 == 0;

    if (is_blue) // Blue
        finalColor = make_float4(0.0f, 0.0f, 1.0f, 1.0f);
    else
    {
        // White tile
        finalColor = make_float4(1.0f, 1.0f, 1.0f, 1.0f);
    }

    if (hit)
    {
        // Ensure t_near is positive (ray starts from camera or box entry)
        t_near = fmaxf(t_near, 0.0f);
        
        // Ray hits the box - ray march through the volume
        // Use smaller step size for better quality
        float4 volume_color = ray_march(ray, 0.5f, make_float2(t_near, t_far));
        
        // Composite volume over background
        finalColor = over(volume_color, finalColor);
    }

    set_pixel(framebuffer, x, y, width, finalColor); // Example usage
}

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

extern "C" void upload_launch_params(const LaunchParams *params)
{
    // Upload to constant memory
    cudaMemcpyToSymbol(launchParams, params, sizeof(LaunchParams));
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