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

extern "C" void launch_render_kernel(unsigned char* framebuffer, int width, int height) {
    dim3 block_size(16, 16);
    dim3 grid_size((width + block_size.x - 1) / block_size.x, 
                   (height + block_size.y - 1) / block_size.y);
    
    render_kernel<<<grid_size, block_size>>>(framebuffer, width, height);
}