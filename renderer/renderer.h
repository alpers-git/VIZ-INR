#pragma once

#include <memory>
#include <vector>
#include <string>
#include "camera.h"
#include "mathHelpers.h"
#include <vector_types.h>
#include <vector_functions.h>

#ifndef __CUDACC__
    #define __host__
    #define __device__
#endif

struct Ray{
    float3 origin;
    float3 direction;
    float2 range;
    float t;
    
    __host__ __device__ Ray() : origin({0.0f, 0.0f, 0.0f}), 
                                 direction({0.0f, 0.0f, 1.0f}), 
                                 range({0.0f, 1e10f}), 
                                 t(0.0f) {}
    
    __host__ __device__ Ray(float3 orig, float3 dir, float2 rng = {0.0f, 1e10f}) 
        : origin(orig), direction(dir), range(rng), t(0.0f) {}
};

class Renderer {
public:
    enum class RenderMode {
        MARCHER,
        TRACKING
    };
    
    Renderer(RenderMode mode, uint2 viewPortResolution, float renderScale = 1.0f);
    ~Renderer();

    RenderMode getRenderMode() const { return mode_; }

    void render();
    void* getFramebuffer() const;

    uint2 getViewPortResolution() const { return viewPortResolution; }
    uint2 getFrameResolution() const { return frameResolution; }

    void setViewPortResolution(uint2 newRes);
    void setFrameResolution(uint2 newRes);
    
    // Set the INR bounding box for rendering
    void setINRBounds(const AABox<float3>& bounds);
    
    // Load INR model weights to GPU
    void loadINRModel(const std::string& weightsPath);
    
    // Transfer function methods
    void SetTFColormap(const std::vector<float4>& colormap);
    void SetTFOpacityScale(float opacityScale);
    void SetTFRange(float2 range);

    Camera camera;
    float dt = 0.5f;  // Ray marching step size
    float3 backgroundColor = make_float3(0.0f, 0.0f, 0.0f);  // Scene background color (normalized RGB 0-1)

private:
    void resizeFramebuffers();
    
    uint2 viewPortResolution;
    uint2 frameResolution;
    
    // Forward declaration for CUDA implementation
    struct Impl;
    std::unique_ptr<Impl> pimpl_;

    RenderMode mode_;
};