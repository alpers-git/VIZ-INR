#pragma once

#include <memory>
#include <vector_types.h>
#include <vector_functions.h>

struct Ray{
    float3 origin;
    float3 direction;
    float2 range;
    float t;
};

class Renderer {
public:
    Renderer(uint2 viewPortResolution, float renderScale = 1.0f);
    ~Renderer();

    void render();
    void* getFramebuffer() const;

    uint2 getViewPortResolution() const { return viewPortResolution; }
    uint2 getFrameResolution() const { return frameResolution; }
    float getRenderScale() const { return renderScale; }

    void setViewPortResolution(uint2 newRes);
    void setFrameResolution(uint2 newRes);
    void setRenderScale(float scale);

private:
    void updateFrameResolutionFromScale();
    void resizeFramebuffers();
    
    uint2 viewPortResolution;
    uint2 frameResolution;
    float renderScale;
    
    // Forward declaration for CUDA implementation
    struct Impl;
    std::unique_ptr<Impl> pimpl_;
};