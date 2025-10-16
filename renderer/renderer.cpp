#include "renderer.h"
#include "launchParameters.h"
#include <cuda_runtime.h>
#include <iostream>
#include <algorithm>
#include <stdexcept>

// Macro for CUDA error checking
#define CUDA_CHECK(call) \
    do { \
        cudaError_t error = call; \
        if (error != cudaSuccess) { \
            std::cerr << "CUDA error at " << __FILE__ << ":" << __LINE__ << ": " \
                      << cudaGetErrorString(error) << std::endl; \
            throw std::runtime_error(cudaGetErrorString(error)); \
        } \
    } while(0)

// Forward declaration of CUDA kernel
extern "C" void launch_render_2D(unsigned char* framebuffer, int width, int height, 
                                 const Camera* camera, const AABox<float3>* inrBounds);
extern "C" void launch_scale_framebuffer(unsigned char* src, unsigned char* dst, 
                                         int src_width, int src_height, 
                                         int dst_width, int dst_height);

struct Renderer::Impl {
    // Device global memory pointers - accessed by multiple CUDA threads
    unsigned char* d_render_framebuffer;    // Internal rendering framebuffer (device)
    unsigned char* d_display_framebuffer;   // Scaled framebuffer for display (device)
    unsigned char* h_display_framebuffer;   // Host copy of display framebuffer (pinned for efficiency)
    
    // Launch parameters (GPU global memory)
    std::unique_ptr<LaunchParameters> launchParams;
    
    // Current allocated sizes
    uint2 current_render_resolution;
    uint2 current_display_resolution;
    size_t render_framebuffer_size;
    size_t display_framebuffer_size;
    
    Impl() : d_render_framebuffer(nullptr), 
             d_display_framebuffer(nullptr),
             h_display_framebuffer(nullptr),
             current_render_resolution({0, 0}),
             current_display_resolution({0, 0}),
             render_framebuffer_size(0),
             display_framebuffer_size(0) {
        // Initialize launch parameters
        launchParams = std::make_unique<LaunchParameters>();
    }
    
    ~Impl() {
        cleanup();
    }
    
    void cleanup() {
        if (d_render_framebuffer) {
            CUDA_CHECK(cudaFree(d_render_framebuffer));
            d_render_framebuffer = nullptr;
        }
        if (d_display_framebuffer) {
            CUDA_CHECK(cudaFree(d_display_framebuffer));
            d_display_framebuffer = nullptr;
        }
        if (h_display_framebuffer) {
            CUDA_CHECK(cudaFreeHost(h_display_framebuffer));
            h_display_framebuffer = nullptr;
        }
        
        // LaunchParameters cleanup handled by unique_ptr
        launchParams.reset();
        
        current_render_resolution = {0, 0};
        current_display_resolution = {0, 0};
        render_framebuffer_size = 0;
        display_framebuffer_size = 0;
    }
    
    // Allocate or reallocate framebuffers only if size changed
    void ensureFramebuffers(uint2 renderRes, uint2 displayRes) {
        bool render_changed = (renderRes.x != current_render_resolution.x || 
                              renderRes.y != current_render_resolution.y);
        bool display_changed = (displayRes.x != current_display_resolution.x || 
                               displayRes.y != current_display_resolution.y);
        
        // Calculate required sizes (RGBA = 4 bytes per pixel)
        size_t new_render_size = static_cast<size_t>(renderRes.x) * renderRes.y * 4;
        size_t new_display_size = static_cast<size_t>(displayRes.x) * displayRes.y * 4;
        
        // Reallocate render framebuffer if needed
        if (render_changed) {
            if (d_render_framebuffer) {
                CUDA_CHECK(cudaFree(d_render_framebuffer));
            }
            CUDA_CHECK(cudaMalloc(&d_render_framebuffer, new_render_size));
            current_render_resolution = renderRes;
            render_framebuffer_size = new_render_size;
            
            std::cout << "Allocated render framebuffer: " << renderRes.x << "x" << renderRes.y 
                      << " (" << (new_render_size / 1024.0 / 1024.0) << " MB)" << std::endl;
        }
        
        // Reallocate display framebuffer if needed
        if (display_changed) {
            if (d_display_framebuffer) {
                CUDA_CHECK(cudaFree(d_display_framebuffer));
            }
            if (h_display_framebuffer) {
                CUDA_CHECK(cudaFreeHost(h_display_framebuffer));
            }
            
            // Use cudaMalloc for device memory (global memory accessible by all threads)
            CUDA_CHECK(cudaMalloc(&d_display_framebuffer, new_display_size));
            
            // Use cudaMallocHost for pinned host memory (faster DMA transfers)
            CUDA_CHECK(cudaMallocHost(&h_display_framebuffer, new_display_size));
            
            current_display_resolution = displayRes;
            display_framebuffer_size = new_display_size;
        }
    }
};

Renderer::Renderer(uint2 viewPortResolution, float renderScale):
      viewPortResolution(viewPortResolution),
      frameResolution({
          static_cast<unsigned int>(viewPortResolution.x * std::clamp(renderScale, 1e-6f, 1.0f) + 0.5f),
          static_cast<unsigned int>(viewPortResolution.y * std::clamp(renderScale, 1e-6f, 1.0f) + 0.5f)
      }),
      camera(make_float3(0.0f, 0.0f, 50.0f),   // position
             make_float3(0.0f, 0.0f, 0.0f),    // gaze target
             make_float3(0.0f, 1.0f, 0.0f)),   // up vector
      pimpl_(std::make_unique<Impl>()) {
    
    // Initialize camera in launch parameters and upload to GPU
    pimpl_->launchParams->camera.set(camera);
    pimpl_->launchParams->camera.forceUpdateGPU();
    
    // Allocate framebuffers
    resizeFramebuffers();
}

Renderer::~Renderer() = default;

void Renderer::resizeFramebuffers() {
    pimpl_->ensureFramebuffers(frameResolution, viewPortResolution);
}

void Renderer::render() {
    // Ensure framebuffers are allocated
    if (!pimpl_->d_render_framebuffer || !pimpl_->d_display_framebuffer) {
        std::cerr << "Error: Framebuffers not allocated" << std::endl;
        return;
    }
    
    // Update camera to GPU
    pimpl_->launchParams->camera.set(camera);
    pimpl_->launchParams->uploadAll();
    
    // Launch CUDA kernel to render with camera and INR bounds
    launch_render_2D(pimpl_->d_render_framebuffer, frameResolution.x, frameResolution.y, 
                     pimpl_->launchParams->camera.getDevicePtr(),
                     pimpl_->launchParams->inrBounds.getDevicePtr());
    
    // Check if scaling is needed
    uint2 viewPortResolution = getViewPortResolution();
    if (frameResolution.x != viewPortResolution.x || 
        frameResolution.y != viewPortResolution.y) {
        // Scale the render framebuffer to the display framebuffer
        launch_scale_framebuffer(pimpl_->d_render_framebuffer, pimpl_->d_display_framebuffer,
                                frameResolution.x, frameResolution.y,
                                viewPortResolution.x, viewPortResolution.y);
    } else {
        // No scaling needed, just copy directly
        CUDA_CHECK(cudaMemcpy(pimpl_->d_display_framebuffer, pimpl_->d_render_framebuffer,
                             pimpl_->render_framebuffer_size, cudaMemcpyDeviceToDevice));
    }
    
    // Asynchronously copy result to pinned host memory for better performance
    CUDA_CHECK(cudaMemcpyAsync(pimpl_->h_display_framebuffer, pimpl_->d_display_framebuffer, 
                               pimpl_->display_framebuffer_size, cudaMemcpyDeviceToHost));
    
    // Synchronize to ensure completion
    CUDA_CHECK(cudaDeviceSynchronize());
}

void* Renderer::getFramebuffer() const {
    return pimpl_->h_display_framebuffer;
}

void Renderer::setViewPortResolution(uint2 newRes) {
    if (newRes.x == viewPortResolution.x && newRes.y == viewPortResolution.y) {
        return; // No change needed
    }

    // Calculate scale from current resolutions
    float currentScale = static_cast<float>(frameResolution.x) / viewPortResolution.x;
    
    viewPortResolution = newRes;
    
    // Update frame resolution preserving render scale
    frameResolution = {
        static_cast<unsigned int>(viewPortResolution.x * currentScale + 0.5f), 
        static_cast<unsigned int>(viewPortResolution.y * currentScale + 0.5f)
    };
    
    resizeFramebuffers();
}

void Renderer::setFrameResolution(uint2 newRes) {
    // Ensure minimum resolution
    newRes.x = std::max(1u, newRes.x);
    newRes.y = std::max(1u, newRes.y);
    
    if (newRes.x == frameResolution.x && newRes.y == frameResolution.y) {
        return; // No change needed
    }
    
    frameResolution = newRes;
    
    // Resize framebuffers (only reallocates if size actually changed)
    resizeFramebuffers();
}

void Renderer::setINRBounds(const AABox<float3>& bounds) {
    // Upload the bounding box to GPU using LaunchParameters
    pimpl_->launchParams->inrBounds.set(bounds);
    pimpl_->launchParams->inrBounds.forceUpdateGPU();
    
    std::cout << "INR bounds uploaded to GPU: min(" 
              << bounds.min.x << ", " << bounds.min.y << ", " << bounds.min.z << "), max("
              << bounds.max.x << ", " << bounds.max.y << ", " << bounds.max.z << ")" << std::endl;
}
