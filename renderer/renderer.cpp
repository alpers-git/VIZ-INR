#include "renderer.h"
#include "launchParameters.h"
#include "transferFunction.h"
#include "inr.h"
#include <cuda_runtime.h>
#include <iostream>
#include <algorithm>
#include <stdexcept>
#include <fstream>
#include <ctime>

// External C functions from inr_loader.cu
extern "C" void* load_inr_weights_to_gpu(const char* weights_path);
extern "C" void free_inr_model(void* model_ptr);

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
extern "C" void launch_render_2D(unsigned char* framebuffer, int width, int height, int strategy, MacrocellGrid* macrocellGrid = nullptr);
extern "C" void upload_launch_params(const LaunchParameters* params);
extern "C" void launch_scale_framebuffer(unsigned char* src, unsigned char* dst, 
                                         int src_width, int src_height, 
                                         int dst_width, int dst_height);
extern "C" void launch_visualize_macrocellGrid(unsigned char* framebuffer, int width, int height,
                                               MacrocellGrid* grid);

struct Renderer::Impl {
    // Device global memory pointers
    unsigned char* d_render_framebuffer;    // Internal rendering framebuffer (device)
    unsigned char* d_display_framebuffer;   // Scaled framebuffer for display (device)
    unsigned char* h_display_framebuffer;   // Host copy of display framebuffer (pinned for efficiency)
    
    // Host-side transfer function (needs to be cached for texture management)
    TransferFunction* h_transferFunction;
    
    // Single source of truth for all launch parameters
    LaunchParameters launchParams;
    
    // Current allocated sizes
    uint2 current_render_resolution;
    uint2 current_display_resolution;
    size_t render_framebuffer_size;
    size_t display_framebuffer_size;
    
    // Flag to track if majorants need to be recomputed
    bool majorants_need_update = false;
    
    // Frame counter for temporal variation
    unsigned int frameID = 0;
    
    Impl() : d_render_framebuffer(nullptr), 
             d_display_framebuffer(nullptr),
             h_display_framebuffer(nullptr),
             h_transferFunction(nullptr),
             current_render_resolution({0, 0}),
             current_display_resolution({0, 0}),
             render_framebuffer_size(0),
             display_framebuffer_size(0) {
        // Allocate host-side transfer function cache
        h_transferFunction = new TransferFunction();
        
        // Allocate device memory for parameters and initialize launchParams
        CUDA_CHECK(cudaMalloc(&launchParams.camera, sizeof(Camera)));
        CUDA_CHECK(cudaMalloc(&launchParams.inrBounds, sizeof(AABox<float3>)));
        CUDA_CHECK(cudaMalloc(&launchParams.transferFunction, sizeof(TransferFunction)));
        
        // Initialize scalar values directly (no device allocation needed)
        launchParams.dt = 0.01f;
        launchParams.backgroundColor = make_float3(0.0f, 0.0f, 0.0f);
        launchParams.rngSeed = static_cast<unsigned int>(std::time(nullptr));
        launchParams.frameID = 0;
        
        launchParams.inrModel = nullptr;
        launchParams.macrocellGrid = nullptr;  // Will be set when macrocell grid is initialized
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
        
        // Free host-side transfer function cache
        delete h_transferFunction;
        h_transferFunction = nullptr;
        
        // Free device memory
        if (launchParams.camera) {
            CUDA_CHECK(cudaFree(launchParams.camera));
            launchParams.camera = nullptr;
        }
        if (launchParams.inrBounds) {
            CUDA_CHECK(cudaFree(launchParams.inrBounds));
            launchParams.inrBounds = nullptr;
        }
        if (launchParams.transferFunction) {
            CUDA_CHECK(cudaFree(launchParams.transferFunction));
            launchParams.transferFunction = nullptr;
        }
        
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
    
    void initializeMacrocellGrid(void* d_model) {
        std::cout << "Initializing macrocell grid..." << std::endl;
        
        uint3 gridDims = {16, 16, 16};
        
        // Get bounds from device (we need to copy them back to host to use locally)
        AABox<float3> h_bounds;
        CUDA_CHECK(cudaMemcpy(&h_bounds, launchParams.inrBounds, sizeof(AABox<float3>), cudaMemcpyDeviceToHost));
        
        MacrocellGrid h_grid;
        h_grid.allocate(gridDims, h_bounds);
        
        MacrocellGrid* d_grid = nullptr;
        CUDA_CHECK(cudaMalloc(&d_grid, sizeof(MacrocellGrid)));
        CUDA_CHECK(cudaMemcpy(d_grid, &h_grid, sizeof(MacrocellGrid), cudaMemcpyHostToDevice));
        
        // Store device pointer to macrocell grid in launch parameters
        launchParams.macrocellGrid = d_grid;
        
        std::cout << "Computing macrocell grid bounds..." << std::endl;
        h_grid.launchComputeMacrocells(reinterpret_cast<neural::FCNNModelDevice*>(d_model), 0.0f);
        
        CUDA_CHECK(cudaMemcpy(&h_grid, d_grid, sizeof(MacrocellGrid), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(d_grid, &h_grid, sizeof(MacrocellGrid), cudaMemcpyHostToDevice));
        
        // Mark majorants for update after transfer function is initialized
        majorants_need_update = true;
        
        std::cout << "Macrocell grid initialized successfully! (majorants will be computed after transfer function setup)" << std::endl;
    }
    
    void updateMacrocellMajorants() {
        if (!launchParams.macrocellGrid || !majorants_need_update) {
            return;
        }
        
        // Copy device grid to host
        MacrocellGrid h_grid;
        CUDA_CHECK(cudaMemcpy(&h_grid, launchParams.macrocellGrid, sizeof(MacrocellGrid), cudaMemcpyDeviceToHost));
        
        // Copy transfer function from device to host
        CUDA_CHECK(cudaMemcpy(h_transferFunction, launchParams.transferFunction, 
                             sizeof(TransferFunction), cudaMemcpyDeviceToHost));
        
        // Compute majorants on the host grid (which will call the kernel)
        h_grid.launchUpdateMajorants(*h_transferFunction);
        
        // Copy updated grid back to device
        CUDA_CHECK(cudaMemcpy(launchParams.macrocellGrid, &h_grid, sizeof(MacrocellGrid), cudaMemcpyHostToDevice));
        
        majorants_need_update = false;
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
    
    // Copy initial camera to device
    CUDA_CHECK(cudaMemcpy(pimpl_->launchParams.camera, &camera, sizeof(Camera), cudaMemcpyHostToDevice));
    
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
    
    // Copy parameters from host to device
    CUDA_CHECK(cudaMemcpy(pimpl_->launchParams.camera, &camera, sizeof(Camera), cudaMemcpyHostToDevice));
    
    // Update scalar values directly (no memcpy needed)
    pimpl_->launchParams.dt = dt;
    pimpl_->launchParams.backgroundColor = backgroundColor;
    pimpl_->launchParams.timeStep = timeStep;
    
    // Update frameID for temporal variation (GPU seed variation based on pixel ID and frameID)
    pimpl_->launchParams.frameID = pimpl_->frameID;
    
    // Upload launch parameters to constant memory
    upload_launch_params(&pimpl_->launchParams);
    
    // Render or visualize based on strategy
    if ((strategy_ == RenderStrategy::DELTA_TRACKER || strategy_ == RenderStrategy::MACROCELL_VISUALIZER) 
        && pimpl_->launchParams.macrocellGrid) {
        // Update majorants if transfer function changed
        pimpl_->updateMacrocellMajorants();
        
        // Launch CUDA rendering kernel with macrocell visualization
        launch_render_2D(pimpl_->d_render_framebuffer, frameResolution.x, frameResolution.y, 
                         static_cast<int>(strategy_), pimpl_->launchParams.macrocellGrid);
    } else {
        // Launch normal CUDA rendering kernel
        launch_render_2D(pimpl_->d_render_framebuffer, frameResolution.x, frameResolution.y, 
                         static_cast<int>(strategy_), nullptr);
    }
    
    // Increment frame counter for next frame
    pimpl_->frameID++;
    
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
    // Copy bounding box to device
    CUDA_CHECK(cudaMemcpy(pimpl_->launchParams.inrBounds, &bounds, sizeof(AABox<float3>), cudaMemcpyHostToDevice));
    
    std::cout << "INR bounds uploaded to GPU: min(" 
              << bounds.min.x << ", " << bounds.min.y << ", " << bounds.min.z << "), max("
              << bounds.max.x << ", " << bounds.max.y << ", " << bounds.max.z << ")" << std::endl;
}

void Renderer::SetTFColormap(const std::vector<float4>& colormap) {
    // Get the current transfer function from device
    CUDA_CHECK(cudaMemcpy(pimpl_->h_transferFunction, pimpl_->launchParams.transferFunction, 
                         sizeof(TransferFunction), cudaMemcpyDeviceToHost));
    
    TransferFunction& tf = *pimpl_->h_transferFunction;
    
    // Destroy old texture if it exists
    if (tf.colormapTexture != 0) {
        TransferFunctionManager::destroy(tf);
    }
    
    // Create new transfer function with colormap
    // Preserve the existing value range
    float2 currentRange = tf.valueRange;
    tf = TransferFunctionManager::create(colormap.data(), colormap.size(), 
                                         currentRange.x, currentRange.y);
    
    // Copy updated transfer function back to device
    CUDA_CHECK(cudaMemcpy(pimpl_->launchParams.transferFunction, pimpl_->h_transferFunction, 
                         sizeof(TransferFunction), cudaMemcpyHostToDevice));
    
    // Mark majorants for update
    pimpl_->majorants_need_update = true;
    
    // std::cout << "Transfer function colormap updated (" << colormap.size() << " entries)" << std::endl;
}

void Renderer::SetTFOpacityScale(float opacityScale) {
    // Get the current transfer function from device
    CUDA_CHECK(cudaMemcpy(pimpl_->h_transferFunction, pimpl_->launchParams.transferFunction, 
                         sizeof(TransferFunction), cudaMemcpyDeviceToHost));
    
    TransferFunction& tf = *pimpl_->h_transferFunction;
    
    // Update the opacity scale
    tf.opacityScale = opacityScale;
    
    // Copy updated transfer function back to device
    CUDA_CHECK(cudaMemcpy(pimpl_->launchParams.transferFunction, pimpl_->h_transferFunction, 
                         sizeof(TransferFunction), cudaMemcpyHostToDevice));
    
    // Mark majorants for update
    pimpl_->majorants_need_update = true;
}

void Renderer::SetTFRange(float2 range) {
    // Get the current transfer function from device
    CUDA_CHECK(cudaMemcpy(pimpl_->h_transferFunction, pimpl_->launchParams.transferFunction, 
                         sizeof(TransferFunction), cudaMemcpyDeviceToHost));
    
    TransferFunction& tf = *pimpl_->h_transferFunction;
    
    // Update the value range
    TransferFunctionManager::updateRange(tf, range.x, range.y);
    
    // Copy updated transfer function back to device
    CUDA_CHECK(cudaMemcpy(pimpl_->launchParams.transferFunction, pimpl_->h_transferFunction, 
                         sizeof(TransferFunction), cudaMemcpyHostToDevice));
    
    // Mark majorants for update
    pimpl_->majorants_need_update = true;
}

void Renderer::loadINRModel(const std::string& weightsPath) {
    std::cout << "Loading INR model weights from: " << weightsPath << std::endl;
    
    // Call CUDA helper function to load weights
    void* d_model = load_inr_weights_to_gpu(weightsPath.c_str());
    if (!d_model) {
        throw std::runtime_error("Failed to load INR model weights");
    }
    
    // Store device pointer in launch parameters
    pimpl_->launchParams.inrModel = reinterpret_cast<void*>(d_model);
    
    // Initialize macrocell grid with the loaded model
    pimpl_->initializeMacrocellGrid(d_model);
}

void Renderer::setTimeStep(float timeStepValue) {
    timeStep = timeStepValue;
    // Time step will be uploaded to GPU in the next render() call
}

float Renderer::getTimeStep() const {
    return timeStep;
}