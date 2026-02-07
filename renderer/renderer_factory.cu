#include "renderer_pipeline.h"
#include "INR/inr.h"
#include "INR/fcnn_model.cuh"
#include "wavefrontTracker.h"
#include "renderer.h"
#include <cuda_runtime.h>
#include <iostream>
#include <memory>

/**
 * @file renderer_factory.cu
 * @brief Factory and CRTP pipeline implementations
 * 
 * This file contains:
 * 1. All pipeline execute_impl() implementations
 * 2. Factory function to create pipelines
 * 3. Explicit template instantiations
 * 
 * Single place for runtime strategy/model branching.
 */

// Forward declarations of kernel launchers (defined in renderer.cu)
extern "C" void launch_render_2D(
    unsigned char *framebuffer, int width, int height, 
    int strategy, int modelType, MacrocellGrid* macrocellGrid);

extern "C" void launch_wavefront_tracking(
    unsigned char* framebuffer,
    int width, int height,
    MacrocellGrid* grid,
    WavefrontBuffers* wavefront_buffers,
    int modelType,
    int cacheStrategy,
    bool enablePointLight);

extern "C" void launch_multi_wavefront_tracking(
    unsigned char* framebuffer,
    int width, int height,
    MacrocellGrid* grid,
    WavefrontBuffers* wavefront_buffers,
    int modelType,
    int cacheStrategy,
    bool enablePointLight);

//=============================================================================
// SIMPLE PIPELINE IMPLEMENTATIONS
//=============================================================================

namespace renderer {

template<typename INRModel>
void RayMarchPipeline<INRModel>::execute_impl(const pipeline::RenderContext& ctx)
{
    launch_render_2D(ctx.framebuffer, ctx.width, ctx.height, 
                     strategy_id, ctx.modelType, ctx.macrocellGrid);
}

template<typename INRModel>
void DeltaTrackingPipeline<INRModel>::execute_impl(const pipeline::RenderContext& ctx)
{
    launch_render_2D(ctx.framebuffer, ctx.width, ctx.height, 
                     strategy_id, ctx.modelType, ctx.macrocellGrid);
}

template<typename INRModel>
void MajorantVisPipeline<INRModel>::execute_impl(const pipeline::RenderContext& ctx)
{
    launch_render_2D(ctx.framebuffer, ctx.width, ctx.height, 
                     strategy_id, ctx.modelType, ctx.macrocellGrid);
}

template<typename INRModel>
void WavefrontTrackerPipeline<INRModel>::execute_impl(const pipeline::RenderContext& ctx)
{
    if (ctx.wfBuffers) {
        ctx.wfBuffers->resetForNewFrame();
    }
    launch_wavefront_tracking(
        ctx.framebuffer, ctx.width, ctx.height,
        ctx.macrocellGrid, ctx.wfBuffers, ctx.modelType, ctx.cacheStrategy,
        ctx.enablePointLight);
}

template<typename INRModel>
void MultiWavefrontTrackerPipeline<INRModel>::execute_impl(const pipeline::RenderContext& ctx)
{
    if (ctx.wfBuffers) {
        ctx.wfBuffers->resetForNewFrame();
    }
    launch_multi_wavefront_tracking(
        ctx.framebuffer, ctx.width, ctx.height,
        ctx.macrocellGrid, ctx.wfBuffers, ctx.modelType, ctx.cacheStrategy,
        ctx.enablePointLight);
}

// Explicit template instantiations for FCNN model
template class RayMarchPipeline<neural::FCNNModelDevice>;
template class DeltaTrackingPipeline<neural::FCNNModelDevice>;
template class MajorantVisPipeline<neural::FCNNModelDevice>;
template class WavefrontTrackerPipeline<neural::FCNNModelDevice>;
template class MultiWavefrontTrackerPipeline<neural::FCNNModelDevice>;

} // namespace renderer

//=============================================================================
// FACTORY FUNCTION
//=============================================================================

/**
 * @brief Create a render pipeline based on strategy and model type
 * This is the ONLY place where runtime branching on strategy/model occurs.
 */
std::unique_ptr<renderer::pipeline::RenderPipelineBase> createRenderPipeline(
    RenderStrategy strategy,
    INR::ModelType modelType)
{
    switch (strategy) {
        case RenderStrategy::RAY_MARCHER:
            if (modelType == INR::ModelType::FCNN)
                return std::make_unique<renderer::RayMarchPipeline<neural::FCNNModelDevice>>();
            break;
            
        case RenderStrategy::DELTA_TRACKER:
            if (modelType == INR::ModelType::FCNN)
                return std::make_unique<renderer::DeltaTrackingPipeline<neural::FCNNModelDevice>>();
            break;
            
        case RenderStrategy::MAJORANT_VISUALIZER:
            if (modelType == INR::ModelType::FCNN)
                return std::make_unique<renderer::MajorantVisPipeline<neural::FCNNModelDevice>>();
            break;
            
        case RenderStrategy::WAVEFRONT_TRACKER:
            if (modelType == INR::ModelType::FCNN)
                return std::make_unique<renderer::WavefrontTrackerPipeline<neural::FCNNModelDevice>>();
            break;
            
        case RenderStrategy::MULTI_WAVEFRONT_TRACKER:
            if (modelType == INR::ModelType::FCNN)
                return std::make_unique<renderer::MultiWavefrontTrackerPipeline<neural::FCNNModelDevice>>();
            break;
    }

    std::cerr << "Error: Unsupported strategy/model combination" << std::endl;
    return nullptr;
}

/**
 * @brief Get human-readable description of a render strategy
 */
const char* renderStrategyToString(RenderStrategy strategy)
{
    switch (strategy) {
        case RenderStrategy::RAY_MARCHER:       return "Ray Marcher";
        case RenderStrategy::DELTA_TRACKER:     return "Delta Tracker";
        case RenderStrategy::MAJORANT_VISUALIZER: return "Majorant Visualizer";
        case RenderStrategy::WAVEFRONT_TRACKER: return "Wavefront Tracker";
        case RenderStrategy::MULTI_WAVEFRONT_TRACKER: return "Multi-Wavefront Tracker";
        default: return "Unknown";
    }
}
