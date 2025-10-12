#include <cuda_runtime.h>

__global__ void render_kernel(unsigned char* framebuffer, int width, int height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    
    if (x >= width || y >= height) return;
    
    int idx = (y * width + x) * 4; // RGBA
    
    // Create checkerboard pattern with blue and white tiles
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

extern "C" void launch_render_2D(unsigned char* framebuffer, int width, int height) {
    dim3 block_size(16, 16);
    dim3 grid_size((width + block_size.x - 1) / block_size.x, 
                   (height + block_size.y - 1) / block_size.y);
    
    render_kernel<<<grid_size, block_size>>>(framebuffer, width, height);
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