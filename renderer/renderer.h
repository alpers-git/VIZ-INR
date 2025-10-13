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
    Renderer(uint2 windowResolution, float renderScale = 1.0f);
    ~Renderer();

    void render();
    void* getFramebuffer() const;

    uint2 getWindowResolution() const { return windowResolution; }
    uint2 getFrameResolution() const { return frameResolution; }

    void setWindowResolution(uint2 newRes);
    void setFrameResolution(uint2 newRes);

private:
    uint2 windowResolution;
    uint2 frameResolution;
    
    // Forward declaration for CUDA implementation
    struct Impl;
    std::unique_ptr<Impl> pimpl_;
};