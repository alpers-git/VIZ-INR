#pragma once

#include <cuda_runtime.h>
#include <iostream>
#include <stdexcept>
#include "camera.h"
#include "mathHelpers.h"

// Macro for CUDA error checking
#ifndef CUDA_CHECK
#define CUDA_CHECK(call) \
    do { \
        cudaError_t error = call; \
        if (error != cudaSuccess) { \
            std::cerr << "CUDA error at " << __FILE__ << ":" << __LINE__ << ": " \
                      << cudaGetErrorString(error) << std::endl; \
            throw std::runtime_error(cudaGetErrorString(error)); \
        } \
    } while(0)
#endif

/**
 * @brief Simple struct holding GPU global memory pointers for render kernel parameters
 * 
 * This struct contains naked pointers to GPU-allocated memory for all launch parameters.
 * Each parameter has host-side storage and device-side global memory.
 * Provides simple upload() methods for explicit GPU updates.
 */
struct LaunchParameters {
    // Host-side data
    Camera h_camera;
    AABox<float3> h_inrBounds;
    
    // Device-side global memory pointers (naked pointers for direct kernel access)
    Camera* d_camera;
    AABox<float3>* d_inrBounds;
    
    /**
     * @brief Constructor - allocates GPU global memory for all parameters
     */
    LaunchParameters() 
        : d_camera(nullptr),
          d_inrBounds(nullptr) {
        
        // Allocate device global memory for camera
        CUDA_CHECK(cudaMalloc(&d_camera, sizeof(Camera)));
        CUDA_CHECK(cudaMemset(d_camera, 0, sizeof(Camera)));
        
        // Allocate device global memory for INR bounds
        CUDA_CHECK(cudaMalloc(&d_inrBounds, sizeof(AABox<float3>)));
        CUDA_CHECK(cudaMemset(d_inrBounds, 0, sizeof(AABox<float3>)));
        
        std::cout << "LaunchParameters: Allocated GPU global memory" << std::endl;
    }
    
    /**
     * @brief Destructor - frees GPU memory
     */
    ~LaunchParameters() {
        if (d_camera) {
            CUDA_CHECK(cudaFree(d_camera));
            d_camera = nullptr;
        }
        if (d_inrBounds) {
            CUDA_CHECK(cudaFree(d_inrBounds));
            d_inrBounds = nullptr;
        }
    }
    
    // Disable copy construction and assignment
    LaunchParameters(const LaunchParameters&) = delete;
    LaunchParameters& operator=(const LaunchParameters&) = delete;
    
    // Enable move construction and assignment
    LaunchParameters(LaunchParameters&& other) noexcept 
        : h_camera(other.h_camera),
          h_inrBounds(other.h_inrBounds),
          d_camera(other.d_camera),
          d_inrBounds(other.d_inrBounds) {
        other.d_camera = nullptr;
        other.d_inrBounds = nullptr;
    }
    
    LaunchParameters& operator=(LaunchParameters&& other) noexcept {
        if (this != &other) {
            // Free existing resources
            if (d_camera) cudaFree(d_camera);
            if (d_inrBounds) cudaFree(d_inrBounds);
            
            // Move data
            h_camera = other.h_camera;
            h_inrBounds = other.h_inrBounds;
            d_camera = other.d_camera;
            d_inrBounds = other.d_inrBounds;
            
            // Nullify source
            other.d_camera = nullptr;
            other.d_inrBounds = nullptr;
        }
        return *this;
    }
    
    /**
     * @brief Upload camera to GPU
     */
    void uploadCamera() {
        CUDA_CHECK(cudaMemcpy(d_camera, &h_camera, sizeof(Camera), cudaMemcpyHostToDevice));
    }
    
    /**
     * @brief Upload INR bounds to GPU
     */
    void uploadINRBounds() {
        CUDA_CHECK(cudaMemcpy(d_inrBounds, &h_inrBounds, sizeof(AABox<float3>), cudaMemcpyHostToDevice));
    }
    
    /**
     * @brief Upload all parameters to GPU
     */
    void uploadAll() {
        uploadCamera();
        uploadINRBounds();
    }
};
