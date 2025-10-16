#pragma once

#include "gpuVariable.h"
#include "camera.h"
#include "mathHelpers.h"
#include <cuda_runtime.h>
#include <memory>
#include <iostream>

/**
 * @brief Template class for managing static GPU variables
 * 
 * This class handles variables that are uploaded once and rarely updated.
 * Uses regular device memory (no pinned host memory) for memory efficiency.
 * Updates are synchronous since they're infrequent.
 * 
 * @tparam T The type of variable to manage (e.g., VolumeData, Mesh)
 */
template<typename T>
class StaticGPUVariable {
public:
    /**
     * @brief Constructor - allocates device memory only
     */
    StaticGPUVariable() 
        : d_data(nullptr),
          h_data_temp(nullptr) {
        allocate();
    }
    
    /**
     * @brief Destructor - frees allocated memory
     */
    ~StaticGPUVariable() {
        cleanup();
    }
    
    // Disable copy construction and assignment
    StaticGPUVariable(const StaticGPUVariable&) = delete;
    StaticGPUVariable& operator=(const StaticGPUVariable&) = delete;
    
    // Enable move construction and assignment
    StaticGPUVariable(StaticGPUVariable&& other) noexcept 
        : d_data(other.d_data),
          h_data_temp(other.h_data_temp) {
        other.d_data = nullptr;
        other.h_data_temp = nullptr;
    }
    
    StaticGPUVariable& operator=(StaticGPUVariable&& other) noexcept {
        if (this != &other) {
            cleanup();
            d_data = other.d_data;
            h_data_temp = other.h_data_temp;
            other.d_data = nullptr;
            other.h_data_temp = nullptr;
        }
        return *this;
    }
    
    /**
     * @brief Upload data to GPU (synchronous)
     * @param value The value to upload
     */
    void upload(const T& value) {
        *h_data_temp = value;
        CUDA_CHECK(cudaMemcpy(d_data, h_data_temp, 
                              sizeof(T), 
                              cudaMemcpyHostToDevice));
    }
    
    /**
     * @brief Get the device pointer
     * @return Device memory pointer
     */
    T* getDevicePtr() {
        return d_data;
    }
    
    /**
     * @brief Get the device pointer (const version)
     * @return Const device memory pointer
     */
    const T* getDevicePtr() const {
        return d_data;
    }
    
    /**
     * @brief Get the host-side temporary value
     * @return Reference to the temporary host memory value
     */
    T& get() {
        return *h_data_temp;
    }
    
    /**
     * @brief Get the host-side temporary value (const version)
     * @return Const reference to the temporary host memory value
     */
    const T& get() const {
        return *h_data_temp;
    }

private:
    T* d_data;         // Device memory
    T* h_data_temp;    // Temporary host memory (regular, not pinned)
    
    /**
     * @brief Allocate device and temporary host memory
     */
    void allocate() {
        // Allocate regular host memory
        h_data_temp = new T();
        
        // Allocate device memory
        CUDA_CHECK(cudaMalloc(&d_data, sizeof(T)));
        
        // Initialize device memory to zero
        CUDA_CHECK(cudaMemset(d_data, 0, sizeof(T)));
    }
    
    /**
     * @brief Free allocated memory
     */
    void cleanup() {
        if (h_data_temp) {
            delete h_data_temp;
            h_data_temp = nullptr;
        }
        if (d_data) {
            CUDA_CHECK(cudaFree(d_data));
            d_data = nullptr;
        }
    }
};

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
        
        // Initialize static GPU variables
        inrBounds = std::make_unique<StaticGPUVariable<AABox<float3>>>();
        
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
    
    // Static GPU variables (uploaded once, rarely updated)
    std::unique_ptr<StaticGPUVariable<AABox<float3>>> inrBounds;

private:
    cudaStream_t updateStream;  // Dedicated CUDA stream for async updates
};
