#pragma once

#include <memory>
#include <vector_types.h>
#include <vector_functions.h>

class Renderer {
public:
    Renderer(uint2 windowResolution, uint2 framebufferResolution);
    ~Renderer();

    void render();
    void* getFramebuffer() const;

    uint2 getWindowResolution() const { return windowResolution; }
    uint2 getFramebufferResolution() const { return framebufferResolution; }

private:
    uint2 windowResolution;
    uint2 framebufferResolution;
    
    // Forward declaration for CUDA implementation
    struct Impl;
    std::unique_ptr<Impl> pimpl_;
};