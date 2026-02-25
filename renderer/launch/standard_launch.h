#pragma once

struct MacrocellGrid;

namespace renderer::launch::standard {

void launch_render_2D(
    unsigned char* framebuffer,
    int width,
    int height,
    int strategy,
    int modelType,
    int cacheStrategy,
    MacrocellGrid* macrocellGrid = nullptr);

void launch_scale_framebuffer(
    unsigned char* src,
    unsigned char* dst,
    int src_width,
    int src_height,
    int dst_width,
    int dst_height);

} // namespace renderer::launch::standard