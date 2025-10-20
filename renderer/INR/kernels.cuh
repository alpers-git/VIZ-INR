#pragma once

#include "fcnn_model.cuh"
#include <cuda_runtime.h>

namespace neural {

/**
 * Example kernel: Evaluate INR at a batch of coordinates
 * 
 * @param model Device model containing all weights and parameters
 * @param coords Input coordinates [batch_size, 4] (x, y, z, t)
 * @param output Output values [batch_size]
 * @param batch_size Number of coordinates to evaluate
 */
__global__ void evaluate_batch_kernel(
    const FCNNModelDevice model,
    const float* coords,
    float* output,
    int batch_size
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < batch_size) {
        // Extract coordinates
        float x = coords[idx * 4 + 0];
        float y = coords[idx * 4 + 1];
        float z = coords[idx * 4 + 2];
        float t = coords[idx * 4 + 3];
        
        // Evaluate model
        output[idx] = model.evaluate(x, y, z, t);
    }
}

/**
 * Example kernel: Render a 2D slice at a given time and z-plane
 * 
 * @param model Device model
 * @param output Output image [height * width]
 * @param width Image width
 * @param height Image height
 * @param z Z-plane coordinate
 * @param t Time coordinate
 */
__global__ void render_slice_kernel(
    const FCNNModelDevice model,
    float* output,
    int width,
    int height,
    float z,
    float t
) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    
    if (x < width && y < height) {
        int idx = y * width + x;
        output[idx] = model.evaluate(static_cast<float>(x), 
                                     static_cast<float>(y), 
                                     z, t);
    }
}

/**
 * Example kernel: Volume rendering along rays
 * Each thread handles one pixel/ray
 * 
 * @param model Device model
 * @param output Output image [height * width * 4] RGBA
 * @param width Image width
 * @param height Image height
 * @param ray_origins Ray origins [height * width * 3]
 * @param ray_directions Ray directions [height * width * 3]
 * @param t Time coordinate
 * @param num_samples Number of samples along each ray
 * @param step_size Step size along ray
 */
__global__ void volume_render_kernel(
    const FCNNModelDevice model,
    float* output,
    int width,
    int height,
    const float* ray_origins,
    const float* ray_directions,
    float t,
    int num_samples,
    float step_size
) {
    int pixel_x = blockIdx.x * blockDim.x + threadIdx.x;
    int pixel_y = blockIdx.y * blockDim.y + threadIdx.y;
    
    if (pixel_x >= width || pixel_y >= height) return;
    
    int pixel_idx = pixel_y * width + pixel_x;
    
    // Get ray for this pixel
    float3 origin = make_float3(
        ray_origins[pixel_idx * 3 + 0],
        ray_origins[pixel_idx * 3 + 1],
        ray_origins[pixel_idx * 3 + 2]
    );
    
    float3 direction = make_float3(
        ray_directions[pixel_idx * 3 + 0],
        ray_directions[pixel_idx * 3 + 1],
        ray_directions[pixel_idx * 3 + 2]
    );
    
    // Ray marching
    float accumulated_alpha = 0.0f;
    float accumulated_color = 0.0f;
    
    for (int i = 0; i < num_samples; ++i) {
        if (accumulated_alpha > 0.99f) break;  // Early termination
        
        float t_step = i * step_size;
        float3 pos = make_float3(
            origin.x + direction.x * t_step,
            origin.y + direction.y * t_step,
            origin.z + direction.z * t_step
        );
        
        // Evaluate INR at this position
        float density = model.evaluate(pos.x, pos.y, pos.z, t);
        
        // Simple opacity mapping (can be customized with transfer function)
        float alpha = 1.0f - expf(-density * step_size);
        
        // Front-to-back compositing
        float weight = alpha * (1.0f - accumulated_alpha);
        accumulated_color += density * weight;
        accumulated_alpha += weight;
    }
    
    // Write output (grayscale for now, alpha in 4th channel)
    output[pixel_idx * 4 + 0] = accumulated_color;
    output[pixel_idx * 4 + 1] = accumulated_color;
    output[pixel_idx * 4 + 2] = accumulated_color;
    output[pixel_idx * 4 + 3] = accumulated_alpha;
}

/**
 * Host function: Launch batch evaluation
 */
inline void evaluate_batch(
    const FCNNModelDevice& model,
    const float* d_coords,
    float* d_output,
    int batch_size,
    cudaStream_t stream = 0
) {
    const int block_size = 256;
    const int num_blocks = (batch_size + block_size - 1) / block_size;
    
    evaluate_batch_kernel<<<num_blocks, block_size, 0, stream>>>(
        model, d_coords, d_output, batch_size
    );
}

/**
 * Host function: Launch slice rendering
 */
inline void render_slice(
    const FCNNModelDevice& model,
    float* d_output,
    int width,
    int height,
    float z,
    float t,
    cudaStream_t stream = 0
) {
    dim3 block_size(16, 16);
    dim3 num_blocks(
        (width + block_size.x - 1) / block_size.x,
        (height + block_size.y - 1) / block_size.y
    );
    
    render_slice_kernel<<<num_blocks, block_size, 0, stream>>>(
        model, d_output, width, height, z, t
    );
}

} // namespace neural
