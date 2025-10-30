#pragma once

#include <cuda_runtime.h>
#include "camera.h"
#include "mathHelpers.h"
#include "transferFunction.h"
#include "gpuVariable.h"

// Forward declaration - avoid circular dependency
class Renderer;

// Forward declaration for host code, full definition in CUDA files
namespace neural {
    struct FCNNModelDevice;
}

// Include full CUDA implementation only when compiled by NVCC
#ifdef __CUDACC__
#include "INR/fcnn_model.cuh"
#endif

/**
 * @brief Simple POD struct for CUDA constant memory
 * 
 * Contains only device pointers - no constructors, no methods.
 * This is what gets uploaded to constant memory for kernel access.
 */
struct LaunchParamsData {
    Camera* camera;
    AABox<float3>* inrBounds;
    TransferFunction* transferFunction;
    void* inrModel;
    float* dt;
    float3* backgroundColor;
    
    // Rendering strategy type (stored as int to avoid enum include issues)
    int renderStrategy;
};

/**
 * @brief Container for GPU launch parameters
 * 
 * Each member is a GPUVariable that manages its own host-device synchronization.
 * Call buildParamsData() to get POD struct for constant memory upload.
 */
struct LaunchParameters {
    // GPU-managed variables (host + device with automatic sync)
    GPUVariable<Camera> camera;
    GPUVariable<AABox<float3>> inrBounds;
    GPUVariable<TransferFunction> transferFunction;
    GPUVariable<float> dt;  // Ray marching step size
    GPUVariable<float3> backgroundColor;  // Scene background color (normalized RGB 0-1)
    
    // INR model stored as raw pointer since GPUVariable needs complete type
    void* inrModelHost;  // Host-side data (neural::FCNNModelDevice*)
    void* inrModelDevice;  // Device-side pointer (neural::FCNNModelDevice*)
    
    // Rendering strategy type (stored as int)
    int renderStrategy;
    
    /**
     * @brief Default constructor - variables auto-allocate on construction
     */
    LaunchParameters() : inrModelHost(nullptr), inrModelDevice(nullptr), 
                         renderStrategy(0) {  // 0 = MARCHER by default
        dt.set(0.5f);  // Default ray marching step size
        backgroundColor.set(make_float3(0.0f, 0.0f, 0.0f));  // Default to black
    }
    
    /**
     * @brief Build POD struct with device pointers for constant memory
     */
    LaunchParamsData buildParamsData() {
        LaunchParamsData data;
        data.camera = camera.getDevicePtr();
        data.inrBounds = inrBounds.getDevicePtr();
        data.transferFunction = transferFunction.getDevicePtr();
        data.inrModel = inrModelDevice;
        data.dt = dt.getDevicePtr();
        data.backgroundColor = backgroundColor.getDevicePtr();
        data.renderStrategy = renderStrategy;
        return data;
    }
};




