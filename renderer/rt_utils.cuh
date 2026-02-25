#pragma once
#include "core/renderer.h"
#include "camera.h"
#include "ray.cuh"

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

__device__ __forceinline__ Ray generate_camera_ray(const Camera& camera, uint2 pixelID, uint2 resolution, float2 jitter)
{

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

// Ray-sphere intersection test
// Returns true if ray hits sphere, with hit distance in t_hit
__device__ __forceinline__ bool intersect_sphere(const Ray &ray, float3 center, float radius, float &t_hit)
{
    float3 oc = make_float3(
        ray.origin.x - center.x,
        ray.origin.y - center.y,
        ray.origin.z - center.z
    );

    float a = ray.direction.x * ray.direction.x +
              ray.direction.y * ray.direction.y +
              ray.direction.z * ray.direction.z;
    float b = oc.x * ray.direction.x +
              oc.y * ray.direction.y +
              oc.z * ray.direction.z;
    float c = oc.x * oc.x + oc.y * oc.y + oc.z * oc.z - radius * radius;

    float discriminant = b * b - a * c;
    if (discriminant < 0.0f)
        return false;

    float sqrt_d = sqrtf(discriminant);
    float t0 = (-b - sqrt_d) / a;
    if (t0 > 0.0f) {
        t_hit = t0;
        return true;
    }
    float t1 = (-b + sqrt_d) / a;
    if (t1 > 0.0f) {
        t_hit = t1;
        return true;
    }
    return false;
}

// Ray-box intersection test using slab method (optimized)
__device__ __forceinline__ bool intersect_box(const Ray &ray, float3 box_min, float3 box_max, float &t_near, float &t_far)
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
