#pragma once

#include "gpuVariable.h"
#include "camera.h"
#include <cuda_runtime.h>
#include <memory>
#include <iostream>

/**
 * @brief Container for all frequently updated render variables
 * 
 * This class manages GPU-synchronized variables that are updated frequently
 * during rendering (e.g., camera, transfer function, lighting parameters).
 * Uses the GPUVariable template for efficient CPU->GPU transfers.
 */
class RenderVariables {
public:
    /**
     * @brief Constructor - creates CUDA stream and initializes variables
     */
    RenderVariables() : updateStream(nullptr) {
        // Create dedicated stream for async updates
        CUDA_CHECK(cudaStreamCreate(&updateStream));
        
        // Initialize GPU variables with the update stream
        camera = std::make_unique<GPUVariable<Camera>>(updateStream);
        
        // Add more variables here as needed:
        // transferFunction = std::make_unique<GPUVariable<TransferFunction>>(updateStream);
        // lights = std::make_unique<GPUVariable<LightParameters>>(updateStream);
        
        std::cout << "RenderVariables: Initialized with dedicated CUDA stream" << std::endl;
    }
    
    /**
     * @brief Destructor - cleans up CUDA stream
     */
    ~RenderVariables() {
        if (updateStream) {
            CUDA_CHECK(cudaStreamDestroy(updateStream));
            updateStream = nullptr;
        }
    }
    
    // Disable copy construction and assignment
    RenderVariables(const RenderVariables&) = delete;
    RenderVariables& operator=(const RenderVariables&) = delete;
    
    /**
     * @brief Central update function - copies all dirty variables to GPU
     * 
     * This function checks all GPU variables and performs async copies
     * for any that have been marked as dirty.
     */
    void updateGPU() {
        bool anyUpdated = false;
        
        // Update camera if dirty
        if (camera->updateGPU()) {
            anyUpdated = true;
        }
        
        // Add more updates here as needed:
        // if (transferFunction->updateGPU()) { anyUpdated = true; }
        // if (lights->updateGPU()) { anyUpdated = true; }
        
        // Optional: synchronize if any updates were made
        // (Usually not needed as kernel launch will implicitly synchronize)
        // if (anyUpdated) {
        //     CUDA_CHECK(cudaStreamSynchronize(updateStream));
        // }
    }
    
    /**
     * @brief Set camera value
     * @param cam The camera to set
     */
    void setCamera(const Camera& cam) {
        camera->set(cam);
    }
    
    /**
     * @brief Get camera device pointer for kernel use
     * @return Device pointer to camera
     */
    Camera* getCameraDevicePtr() {
        return camera->getDevicePtr();
    }
    
    /**
     * @brief Get camera host reference
     * @return Reference to camera on host
     */
    Camera& getCamera() {
        return camera->get();
    }
    
    /**
     * @brief Synchronize all async operations
     */
    void synchronize() {
        CUDA_CHECK(cudaStreamSynchronize(updateStream));
    }
    
    /**
     * @brief Get the update stream
     * @return CUDA stream used for updates
     */
    cudaStream_t getStream() const {
        return updateStream;
    }
    
    // Public GPU variables
    std::unique_ptr<GPUVariable<Camera>> camera;
    
    // Add more variables here as needed:
    // std::unique_ptr<GPUVariable<TransferFunction>> transferFunction;
    // std::unique_ptr<GPUVariable<LightParameters>> lights;

private:
    cudaStream_t updateStream;  // Dedicated CUDA stream for async updates
};
