#pragma once

#include <memory>

class Renderer {
public:
    Renderer(int width, int height);
    ~Renderer();

    void render();
    void* getFramebuffer() const;

    int getWidth() const { return width_; }
    int getHeight() const { return height_; }

private:
    int width_;
    int height_;
    
    // Forward declaration for CUDA implementation
    struct Impl;
    std::unique_ptr<Impl> pimpl_;
};