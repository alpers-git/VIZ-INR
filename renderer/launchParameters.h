#pragma once

#include <cuda_runtime.h>
#include "camera.h"
#include "mathHelpers.h"
#include "transferFunction.h"
#include "gpuVariable.h"

// Forward declaration for host code, full definition in CUDA files
namespace neural {
    struct FCNNModelDevice;
}

// Include full CUDA implementation only when compiled by NVCC
#ifdef __CUDACC__
#include "INR/fcnn_model.cuh"
#endif

/**
 * @brief Lightweight struct for CUDA constant memory
 * 
 * This struct contains only device pointers and is uploaded to constant memory
 * for fast access by all CUDA threads. Keep this small (< 64KB constant memory limit).
 */
struct LaunchParams {
    Camera* camera;
    AABox<float3>* inrBounds;
    TransferFunction* transferFunction;
    void* inrModel;  // Points to neural::FCNNModelDevice, cast in CUDA code
    float dt;  // Ray marching step size
    
    // Can add more parameters here as needed
    // Keep total size small for optimal constant memory performance
};

/**
 * @brief Container for GPU launch parameters using GPUVariable abstraction
 * 
 * This struct manages all render kernel parameters using GPUVariable template
 * to eliminate code duplication. Each parameter automatically handles host-device
 * synchronization with dirty tracking and pinned memory for fast transfers.
 */
struct LaunchParameters {
    // GPU-managed variables (host + device with automatic sync)
    GPUVariable<Camera> camera;
    GPUVariable<AABox<float3>> inrBounds;
    GPUVariable<TransferFunction> transferFunction;
    
    // INR model stored as raw pointer since GPUVariable needs complete type
    void* inrModelHost;  // Host-side data (neural::FCNNModelDevice*)
    void* inrModelDevice;  // Device-side pointer (neural::FCNNModelDevice*)
    
    /**
     * @brief Default constructor - variables auto-allocate on construction
     */
    LaunchParameters() : inrModelHost(nullptr), inrModelDevice(nullptr) {}
    
    /**
     * @brief Upload all parameters to GPU (only if dirty)
     * @return Number of variables that were actually updated
     */
    int uploadAll() {
        int updateCount = 0;
        if (camera.updateGPU()) updateCount++;
        if (inrBounds.updateGPU()) updateCount++;
        if (transferFunction.updateGPU()) updateCount++;
        // INR model managed separately in loadINRModel()
        return updateCount;
    }
    
    /**
     * @brief Force upload all parameters to GPU regardless of dirty flags
     */
    void forceUploadAll() {
        camera.forceUpdateGPU();
        inrBounds.forceUpdateGPU();
        transferFunction.forceUpdateGPU();
        // INR model managed separately in loadINRModel()
    }
    
    /**
     * @brief Synchronize all GPU operations
     */
    void synchronizeAll() {
        camera.synchronize();
        inrBounds.synchronize();
        transferFunction.synchronize();
    }
    
    /**
     * @brief Build LaunchParams struct with current device pointers
     * @return LaunchParams struct ready for constant memory upload
     */
    LaunchParams buildParams(float dt) {
        LaunchParams params;
        params.camera = camera.getDevicePtr();
        params.inrBounds = inrBounds.getDevicePtr();
        params.transferFunction = transferFunction.getDevicePtr();
        params.inrModel = inrModelDevice;  // Already a device pointer
        params.dt = dt;
        return params;
    }
};
