#pragma once

#include <cuda_runtime.h>
#include "camera.h"
#include "mathHelpers.h"
#include "transferFunction.h"
#include "gpuVariable.h"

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
    
    /**
     * @brief Default constructor - variables auto-allocate on construction
     */
    LaunchParameters() = default;
    
    /**
     * @brief Upload all parameters to GPU (only if dirty)
     * @return Number of variables that were actually updated
     */
    int uploadAll() {
        int updateCount = 0;
        if (camera.updateGPU()) updateCount++;
        if (inrBounds.updateGPU()) updateCount++;
        if (transferFunction.updateGPU()) updateCount++;
        return updateCount;
    }
    
    /**
     * @brief Force upload all parameters to GPU regardless of dirty flags
     */
    void forceUploadAll() {
        camera.forceUpdateGPU();
        inrBounds.forceUpdateGPU();
        transferFunction.forceUpdateGPU();
    }
    
    /**
     * @brief Synchronize all GPU operations
     */
    void synchronizeAll() {
        camera.synchronize();
        inrBounds.synchronize();
        transferFunction.synchronize();
    }
};
