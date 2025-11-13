#pragma once

#include <cuda_runtime.h>
#include "camera.h"
#include "mathHelpers.h"
#include "macrocellGrid.cuh"
#include "transferFunction.h"

// Forward declaration for host code, full definition in CUDA files
namespace neural {
    struct FCNNModelDevice;
}

/**
 * @brief Pure POD struct for CUDA constant memory
 * 
 * Contains ONLY device-side pointers. The Renderer is responsible for:
 * - Managing the host-side data
 * - Allocating device memory for each parameter
 * - Copying data from host to device using memcpy at appropriate times
 * - Uploading this struct to constant memory
 * 
 * No constructors, no methods, no memory management.
 */
struct LaunchParameters {
    Camera* camera;                      // Device pointer to Camera
    AABox<float3>* inrBounds;           // Device pointer to bounding box
    TransferFunction* transferFunction;  // Device pointer to transfer function
    void* inrModel;                     // Device pointer to INR model
    float* dt;                          // Device pointer to ray marching step size
    float3* backgroundColor;            // Device pointer to background color

    MacrocellGrid* macrocellGrid;       // Device pointer to macrocell grid
};




