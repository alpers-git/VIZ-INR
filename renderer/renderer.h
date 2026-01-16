#pragma once

#include <memory>
#include <vector>
#include <string>
#include "camera.h"
#include "mathHelpers.h"
#include <vector_types.h>
#include <vector_functions.h>

#ifndef __CUDACC__
    // Only define these if not already defined by CUDA headers
    #ifndef __host__
        #define __host__
    #endif
    #ifndef __device__
        #define __device__
    #endif
#endif

//=============================================================================
// RENDERING STRATEGY ENUM
//=============================================================================

enum class RenderStrategy : int {
    RAY_MARCHER = 0,
    DELTA_TRACKER = 1,
    MAJORANT_VISUALIZER = 2,
    BATCHED_DELTA_TRACKER = 3
};

//=============================================================================
// RENDERER CLASS
//=============================================================================

class Renderer {
public:
    Renderer(RenderStrategy strategy, uint2 viewPortResolution, float renderScale = 1.0f);
    ~Renderer();
    
    RenderStrategy getStrategy() const { return strategy_; }

    void render();
    void* getFramebuffer() const;

    uint2 getViewPortResolution() const { return viewPortResolution; }
    uint2 getFrameResolution() const { return frameResolution; }

    void setViewPortResolution(uint2 newRes);
    void setFrameResolution(uint2 newRes);
    
    // Set the INR bounding box for rendering
    void setINRBounds(const AABox<float3>& bounds);
    
    // Set macrocell grid dimensions
    void setMacrocellGridDimensions(uint3 gridDims);
    
    // Set temporal macrocell grid parameters
    // numGrids: number of temporal grids (0 = disabled, builds only timestep 0)
    // timeRange: min/max time values for grids distribution (e.g., -0.5 to 1.0)
    void setTemporalMacrocellParams(unsigned int numGrids, float2 timeRange);
    
    // Load INR model weights to GPU
    void loadINRModel(const std::string& weightsPath);
    
    // Transfer function methods
    void SetTFColormap(const std::vector<float4>& colormap);
    void SetTFOpacityScale(float opacityScale);
    void SetTFRange(float2 range);
    
    // Accumulation control
    void setEnableAccumulation(bool enable);
    void resetAccumulation();

    float getAvgFrameTime() const;

    Camera camera;
    float dt = 0.5f;  // Ray marching step size
    float3 backgroundColor = make_float3(0.0f, 0.0f, 0.0f);  // Scene background color (normalized RGB 0-1)
    float timeStep = 0.0f;  // Time step parameter (0-180 degrees)

private:
    void resizeFramebuffers();
    void initializeMacrocellGrid(void* d_model);
    
    RenderStrategy strategy_;
    uint2 viewPortResolution;
    uint2 frameResolution;
    float avgFrameTimeMs = 0.0f;
    
    // Forward declaration for CUDA implementation
    struct Impl;
    std::unique_ptr<Impl> pimpl_;
};