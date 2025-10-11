#include "renderer.h"
#include <cuda_runtime.h>
#include <iostream>

// Forward declaration of CUDA kernel
extern "C" void launch_render_kernel(unsigned char* framebuffer, int width, int height);

struct Renderer::Impl {
    unsigned char* d_framebuffer;
    unsigned char* h_framebuffer;
    size_t framebuffer_size;
    
    Impl(int width, int height) {
        framebuffer_size = width * height * 4; // RGBA
        
        // Allocate device memory
        cudaMalloc(&d_framebuffer, framebuffer_size);
        
        // Allocate host memory
        h_framebuffer = new unsigned char[framebuffer_size];
    }
    
    ~Impl() {
        if (d_framebuffer) {
            cudaFree(d_framebuffer);
        }
        delete[] h_framebuffer;
    }
};

Renderer::Renderer(int width, int height) 
    : width_(width), height_(height), pimpl_(std::make_unique<Impl>(width, height)) {
}

Renderer::~Renderer() = default;

void Renderer::render() {
    // Launch CUDA kernel to generate blue and white tiles
    launch_render_kernel(pimpl_->d_framebuffer, width_, height_);
    
    // Copy result back to host
    cudaMemcpy(pimpl_->h_framebuffer, pimpl_->d_framebuffer, pimpl_->framebuffer_size, cudaMemcpyDeviceToHost);
    
    // Synchronize to ensure completion
    cudaDeviceSynchronize();
}

void* Renderer::getFramebuffer() const {
    return pimpl_->h_framebuffer;
}