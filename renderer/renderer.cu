#include <cuda_runtime.h>
#include "renderer.h"
#include "camera.h"
#include "mathHelpers.h"

__device__ Ray generate_camera_ray(const Camera& camera, uint2 pixelID, uint2 resolution, float2 jitter) {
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
        forward.z + px * aspect_ratio * right.z + py * up.z
    );
    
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
__device__ bool intersect_box(const Ray& ray, float3 box_min, float3 box_max, float& t_near, float& t_far) {
    float3 inv_dir = make_float3(1.0f / ray.direction.x, 1.0f / ray.direction.y, 1.0f / ray.direction.z);
    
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
    
    // Ensure t0 is the near plane and t1 is the far plane for each axis
    float3 t_min = make_float3(fminf(t0.x, t1.x), fminf(t0.y, t1.y), fminf(t0.z, t1.z));
    float3 t_max = make_float3(fmaxf(t0.x, t1.x), fmaxf(t0.y, t1.y), fmaxf(t0.z, t1.z));
    
    // Find the largest t_min and smallest t_max
    t_near = fmaxf(fmaxf(t_min.x, t_min.y), t_min.z);
    t_far = fminf(fminf(t_max.x, t_max.y), t_max.z);
    
    // Ray intersects box if t_near <= t_far and t_far >= 0
    return t_near <= t_far && t_far >= 0.0f;
}

__global__ void render_kernel(unsigned char* framebuffer, int width, int height, 
                             const Camera* camera, const AABox<float3>* inrBounds) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    
    if (x >= width || y >= height) return;
    
    int idx = (y * width + x) * 4; // RGBA
    
    // Generate ray for this pixel using the camera
    uint2 pixel_id = make_uint2(x, y);
    uint2 resolution = make_uint2(width, height);
    float2 jitter = make_float2(0.5f, 0.5f); // Center of pixel
    
    Ray ray = generate_camera_ray(*camera, pixel_id, resolution, jitter);
    
    // Use INR bounding box from device memory
    float3 box_min = inrBounds->min;
    float3 box_max = inrBounds->max;
    
    float t_near, t_far;
    bool hit = intersect_box(ray, box_min, box_max, t_near, t_far);
    
    if (hit) {
        // Ray hits the box - render red
        framebuffer[idx + 0] = 255; // R
        framebuffer[idx + 1] = 0;   // G
        framebuffer[idx + 2] = 0;   // B
        framebuffer[idx + 3] = 255; // A
    } else {
        // Ray misses the box - render checkerboard pattern
        int tile_size = 32;
        int tile_x = x / tile_size;
        int tile_y = y / tile_size;
        
        bool is_blue = (tile_x + tile_y) % 2 == 0;
        
        if (is_blue) {
            // Blue tile
            framebuffer[idx + 0] = 0;   // R
            framebuffer[idx + 1] = 0;   // G
            framebuffer[idx + 2] = 255; // B
            framebuffer[idx + 3] = 255; // A
        } else {
            // White tile
            framebuffer[idx + 0] = 255; // R
            framebuffer[idx + 1] = 255; // G
            framebuffer[idx + 2] = 255; // B
            framebuffer[idx + 3] = 255; // A
        }
    }
}

__global__ void scale_framebuffer_kernel(unsigned char* src, unsigned char* dst, 
                                        int src_width, int src_height, 
                                        int dst_width, int dst_height) {
    int dst_x = blockIdx.x * blockDim.x + threadIdx.x;
    int dst_y = blockIdx.y * blockDim.y + threadIdx.y;
    
    if (dst_x >= dst_width || dst_y >= dst_height) return;
    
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

extern "C" void launch_render_2D(unsigned char* framebuffer, int width, int height, 
                                 const Camera* camera, const AABox<float3>* inrBounds) {
    dim3 block_size(16, 16);
    dim3 grid_size((width + block_size.x - 1) / block_size.x, 
                   (height + block_size.y - 1) / block_size.y);
    
    render_kernel<<<grid_size, block_size>>>(framebuffer, width, height, camera, inrBounds);
}

extern "C" void launch_scale_framebuffer(unsigned char* src, unsigned char* dst, 
                                         int src_width, int src_height, 
                                         int dst_width, int dst_height) {
    dim3 block_size(16, 16);
    dim3 grid_size((dst_width + block_size.x - 1) / block_size.x, 
                   (dst_height + block_size.y - 1) / block_size.y);
    
    scale_framebuffer_kernel<<<grid_size, block_size>>>(src, dst, 
                                                        src_width, src_height, 
                                                        dst_width, dst_height);
}