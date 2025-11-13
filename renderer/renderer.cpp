#include "renderer.h"
#include "launchParameters.h"
#include "transferFunction.h"
#include "inr.h"
#include "macrocellGrid.cuh"
#include <cuda_runtime.h>
#include <iostream>
#include <algorithm>
#include <stdexcept>
#include <fstream>

// External C functions from inr_loader.cu
extern "C" void* load_inr_weights_to_gpu(const char* weights_path);
extern "C" void free_inr_model(void* model_ptr);

// External C functions from macrocellGrid.cpp
extern "C" void allocate_macrocellGrid(
    MacrocellGrid* h_grid,
    uint3 dims,
    AABox<float3> bounds);

extern "C" void compute_macrocellGrid_optimized(
    MacrocellGrid* h_grid,
    neural::FCNNModelDevice* d_model,
    float time);

extern "C" void print_macrocellGrid_stats(MacrocellGrid* h_grid);

extern "C" void free_macrocellGrid(MacrocellGrid* h_grid);

extern "C" void update_macrocellGridMajorants(
    MacrocellGrid* h_grid,
    const TransferFunction& tf);

// Forward declaration for neural model
namespace neural {
    struct FCNNModelDevice;
}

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
extern "C" void launch_render_2D(unsigned char* framebuffer, int width, int height, int strategy);
extern "C" void upload_launch_params(const LaunchParamsData* params);
extern "C" void launch_scale_framebuffer(unsigned char* src, unsigned char* dst, 
                                         int src_width, int src_height, 
                                         int dst_width, int dst_height);
extern "C" void launch_visualize_macrocellGrid(unsigned char* framebuffer, int width, int height,
                                                MacrocellGrid* grid);

struct Renderer::Impl {
    // Device global memory pointers - accessed by multiple CUDA threads
    unsigned char* d_render_framebuffer;    // Internal rendering framebuffer (device)
    unsigned char* d_display_framebuffer;   // Scaled framebuffer for display (device)
    unsigned char* h_display_framebuffer;   // Host copy of display framebuffer (pinned for efficiency)
    
    // Launch parameters (GPU global memory)
    std::unique_ptr<LaunchParameters> launchParams;
    
    // Macrocell grid for delta tracking (POD struct, no builder)
    MacrocellGrid* macrocellGrid;
    bool visualizeMacrocellGrid;
    
    // Current allocated sizes
    uint2 current_render_resolution;
    uint2 current_display_resolution;
    size_t render_framebuffer_size;
    size_t display_framebuffer_size;
    
    Impl() : d_render_framebuffer(nullptr), 
             d_display_framebuffer(nullptr),
             h_display_framebuffer(nullptr),
             macrocellGrid(nullptr),
             visualizeMacrocellGrid(false),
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
        if (macrocellGrid) {
            free_macrocellGrid(macrocellGrid);
            delete macrocellGrid;
            macrocellGrid = nullptr;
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
                std::cout << "  Freeing old render framebuffer" << std::endl;
                CUDA_CHECK(cudaFree(d_render_framebuffer));
                d_render_framebuffer = nullptr;
            }
            std::cout << "  Allocating render framebuffer: " << new_render_size << " bytes" << std::endl;
            CUDA_CHECK(cudaMalloc(&d_render_framebuffer, new_render_size));
            current_render_resolution = renderRes;
            render_framebuffer_size = new_render_size;
            
            std::cout << "Allocated render framebuffer: " << renderRes.x << "x" << renderRes.y 
                      << " (" << (new_render_size / 1024.0 / 1024.0) << " MB)" << std::endl;
        }
        
        // Reallocate display framebuffer if needed
        if (display_changed) {
            if (d_display_framebuffer) {
                std::cout << "  Freeing old display framebuffer" << std::endl;
                CUDA_CHECK(cudaFree(d_display_framebuffer));
                d_display_framebuffer = nullptr;
            }
            if (h_display_framebuffer) {
                std::cout << "  Freeing old host framebuffer" << std::endl;
                CUDA_CHECK(cudaFreeHost(h_display_framebuffer));
                h_display_framebuffer = nullptr;
            }
            
            // Use cudaMalloc for device memory (global memory accessible by all threads)
            std::cout << "  Allocating display framebuffer: " << new_display_size << " bytes" << std::endl;
            CUDA_CHECK(cudaMalloc(&d_display_framebuffer, new_display_size));
            
            // Use cudaMallocHost for pinned host memory (faster DMA transfers)
            std::cout << "  Allocating host framebuffer: " << new_display_size << " bytes" << std::endl;
            CUDA_CHECK(cudaMallocHost(&h_display_framebuffer, new_display_size));
            
            current_display_resolution = displayRes;
            display_framebuffer_size = new_display_size;
        }
    }
};

Renderer::Renderer(RenderStrategy strategy, uint2 viewPortResolution, float renderScale):
      strategy_(strategy),
      viewPortResolution(viewPortResolution),
      frameResolution({
          static_cast<unsigned int>(viewPortResolution.x * std::clamp(renderScale, 1e-6f, 1.0f) + 0.5f),
          static_cast<unsigned int>(viewPortResolution.y * std::clamp(renderScale, 1e-6f, 1.0f) + 0.5f)
      }),
      camera(make_float3(0.0f, 0.0f, 10.0f),   // position
             make_float3(0.0f, 0.0f, 0.0f),    // gaze target
             make_float3(0.0f, 1.0f, 0.0f)),   // up vector
      pimpl_(std::make_unique<Impl>()) {
    
    // Log the selected strategy
    const char* strategy_name = (strategy == RenderStrategy::RAY_MARCHER) ? "RAY MARCHER" : "DELTA TRACKER";
    std::cout << "Renderer initialized with " << strategy_name << " strategy" << std::endl;
    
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
    
    // Update parameters to GPU (each variable manages its own upload)
    pimpl_->launchParams->camera.set(camera);
    pimpl_->launchParams->camera.forceUpdateGPU();
    
    pimpl_->launchParams->dt.set(dt);
    pimpl_->launchParams->dt.forceUpdateGPU();
    
    pimpl_->launchParams->backgroundColor.set(backgroundColor);
    pimpl_->launchParams->backgroundColor.forceUpdateGPU();
    
    // Build POD struct and upload to constant memory
    LaunchParamsData paramsData = pimpl_->launchParams->buildParamsData();
    upload_launch_params(&paramsData);
    
    // Visualize macrocell grid if available and enabled
    if (pimpl_->visualizeMacrocellGrid && pimpl_->macrocellGrid) {
        launch_visualize_macrocellGrid(pimpl_->d_render_framebuffer, frameResolution.x, frameResolution.y,
                                       pimpl_->macrocellGrid);
    } else {
        // Launch CUDA kernel with strategy parameter
        launch_render_2D(pimpl_->d_render_framebuffer, frameResolution.x, frameResolution.y, 
                         static_cast<int>(strategy_));
    }
    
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

void Renderer::SetTFColormap(const std::vector<float4>& colormap) {
    // Get the current transfer function from launch parameters
    TransferFunction& tf = pimpl_->launchParams->transferFunction.get();
    
    // Destroy old texture if it exists
    if (tf.colormapTexture != 0) {
        TransferFunctionManager::destroy(tf);
    }
    
    // Create new transfer function with colormap
    // Preserve the existing value range
    float2 currentRange = tf.valueRange;
    tf = TransferFunctionManager::create(colormap.data(), colormap.size(), 
                                         currentRange.x, currentRange.y);
    
    // Mark as dirty and upload to GPU
    pimpl_->launchParams->transferFunction.markDirty();
    pimpl_->launchParams->transferFunction.forceUpdateGPU();
    
    // Update majorant grid with new transfer function colormap
    if (pimpl_->macrocellGrid) {
        update_macrocellGridMajorants(pimpl_->macrocellGrid, tf);
    }
    
    // std::cout << "Transfer function colormap updated (" << colormap.size() << " entries)" << std::endl;
}

void Renderer::SetTFOpacityScale(float opacityScale) {
    // Get the current transfer function from launch parameters
    TransferFunction& tf = pimpl_->launchParams->transferFunction.get();
    
    // Update the opacity scale
    tf.opacityScale = opacityScale;
    
    // Mark as dirty so it gets uploaded to GPU
    pimpl_->launchParams->transferFunction.markDirty();
    
    // Update majorant grid with new opacity scale
    if (pimpl_->macrocellGrid) {
        update_macrocellGridMajorants(pimpl_->macrocellGrid, tf);
    }
    
    // std::cout << "Transfer function opacity scale set to: " << opacityScale << std::endl;
}

void Renderer::SetTFRange(float2 range) {
    // Get the current transfer function from launch parameters
    TransferFunction& tf = pimpl_->launchParams->transferFunction.get();
    
    // Update the value range
    TransferFunctionManager::updateRange(tf, range.x, range.y);
    
    // Mark as dirty and upload to GPU
    pimpl_->launchParams->transferFunction.markDirty();
    pimpl_->launchParams->transferFunction.forceUpdateGPU();
    
    // Update majorant grid with new value range
    if (pimpl_->macrocellGrid) {
        update_macrocellGridMajorants(pimpl_->macrocellGrid, tf);
    }
    
    // std::cout << "Transfer function range updated: [" << range.x << ", " << range.y << "]" << std::endl;
}

void Renderer::loadINRModel(const std::string& weightsPath) {
    std::cout << "Loading INR model weights from: " << weightsPath << std::endl;
    
    // Call CUDA helper function to load weights
    void* d_model = load_inr_weights_to_gpu(weightsPath.c_str());
    if (!d_model) {
        throw std::runtime_error("Failed to load INR model weights");
    }
    
    // Store device pointer in launch parameters
    pimpl_->launchParams->inrModelDevice = reinterpret_cast<void*>(d_model);
    pimpl_->launchParams->inrModelHost = nullptr;  // Not needed for now
    
    // Initialize macrocell grid if using delta tracker
    if (strategy_ == RenderStrategy::DELTA_TRACKER) {
        initializeMacrocellGrid(d_model);
    }
}

void Renderer::initializeMacrocellGrid(void* d_model) {
    std::cout << "\n=== DELTA TRACKER: Initializing macrocell grid ===" << std::endl;
    
    // Get the INR bounds (should have been set before calling loadINRModel)
    const AABox<float3>& bounds = pimpl_->launchParams->inrBounds.get();
    
    // Create macrocell grid with configurable resolution
    uint3 gridDims = make_uint3(15, 15, 15);
    
    // Allocate grid structure (POD struct)
    pimpl_->macrocellGrid = new MacrocellGrid();
    allocate_macrocellGrid(pimpl_->macrocellGrid, gridDims, bounds);
    
    // Compute min/max values
    neural::FCNNModelDevice* d_model_ptr = reinterpret_cast<neural::FCNNModelDevice*>(d_model);
    compute_macrocellGrid_optimized(pimpl_->macrocellGrid, d_model_ptr, 0.0f);
    
    // Print statistics
    print_macrocellGrid_stats(pimpl_->macrocellGrid);
    
    // Flag that we have a macrocell grid to visualize
    pimpl_->visualizeMacrocellGrid = true;
    
    std::cout << "=== Macrocell grid ready for visualization ===" << std::endl;
}
