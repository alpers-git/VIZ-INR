#include "renderer.h"
#include <cuda_runtime.h>
#include <iostream>
#include <algorithm>

// Forward declaration of CUDA kernel
extern "C" void launch_render_2D(unsigned char* framebuffer, int width, int height);
extern "C" void launch_scale_framebuffer(unsigned char* src, unsigned char* dst, 
                                         int src_width, int src_height, 
                                         int dst_width, int dst_height);

struct Renderer::Impl {
    unsigned char* d_render_framebuffer;    // Internal rendering framebuffer
    unsigned char* d_display_framebuffer;   // Scaled framebuffer for display
    unsigned char* h_display_framebuffer;   // Host copy of display framebuffer
    size_t render_framebuffer_size;
    size_t display_framebuffer_size;
    
    Impl(uint2 windowResolution, uint2 frameResolution) {
        render_framebuffer_size = frameResolution.x * frameResolution.y * 4; // RGBA
        display_framebuffer_size = windowResolution.x * windowResolution.y * 4; // RGBA

        // Allocate device memory for both framebuffers
        cudaMalloc(&d_render_framebuffer, render_framebuffer_size);
        cudaMalloc(&d_display_framebuffer, display_framebuffer_size);
        
        // Allocate host memory for display framebuffer
        h_display_framebuffer = new unsigned char[display_framebuffer_size];
    }
    
    ~Impl() {
        if (d_render_framebuffer) {
            cudaFree(d_render_framebuffer);
        }
        if (d_display_framebuffer) {
            cudaFree(d_display_framebuffer);
        }
        delete[] h_display_framebuffer;
    }
};

Renderer::Renderer(uint2 windowResolution, float renderScale) 
    : windowResolution(windowResolution) {
        const float renScaClamp = std::clamp(renderScale, 1e-6f, 1.0f); 
        frameResolution = {(unsigned)(windowResolution.x * renScaClamp), 
                           (unsigned)(windowResolution.y * renScaClamp)};
        pimpl_=std::make_unique<Impl>(windowResolution, frameResolution);
}

Renderer::~Renderer() = default;

void Renderer::render() {
    // Launch CUDA kernel to generate blue and white tiles on the render framebuffer
    launch_render_2D(pimpl_->d_render_framebuffer, frameResolution.x, frameResolution.y);
    
    // Scale the render framebuffer to the display framebuffer
    launch_scale_framebuffer(pimpl_->d_render_framebuffer, pimpl_->d_display_framebuffer,
                            frameResolution.x, frameResolution.y,
                            windowResolution.x, windowResolution.y);
    
    // Copy result back to host
    cudaMemcpy(pimpl_->h_display_framebuffer, pimpl_->d_display_framebuffer, 
               pimpl_->display_framebuffer_size, cudaMemcpyDeviceToHost);
    
    // Synchronize to ensure completion
    cudaDeviceSynchronize();
}

void* Renderer::getFramebuffer() const {
    return pimpl_->h_display_framebuffer;
}

void Renderer::setWindowResolution(uint2 newRes)
{
    windowResolution = newRes;
    pimpl_ = std::make_unique<Impl>(windowResolution, frameResolution);
}
void Renderer::setFrameResolution(uint2 newRes)
{
    frameResolution = newRes;
    pimpl_ = std::make_unique<Impl>(windowResolution, frameResolution);
}
