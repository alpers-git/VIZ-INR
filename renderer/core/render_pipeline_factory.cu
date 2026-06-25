#include "core/render_pipeline.h"
#include "inr/inr.h"
#include "inr/fcnn_model.cuh"
#include "inr/siren_model.cuh"
#include "inr/coordnet_model.cuh"
#include "wavefront/wavefront_tracking_api.h"
#include "launch/standard_launch.h"
#include "launch/wavefront_launch.h"
#include "core/renderer.h"
#include <cuda_runtime.h>
#include <iostream>
#include <memory>

/**
 * @file render_pipeline_factory.cu
 * @brief Factory and CRTP pipeline implementations
 * 
 * This file contains:
 * 1. All pipeline execute_impl() implementations
 * 2. Factory function to create pipelines
 * 3. Explicit template instantiations
 * 
 * Single place for runtime strategy/model branching.
 */

//=============================================================================
// SIMPLE PIPELINE IMPLEMENTATIONS
//=============================================================================

namespace renderer {

template<typename INRModel>
void RayMarchPipeline<INRModel>::execute_impl(const pipeline::RenderContext& ctx)
{
    renderer::launch::standard::launch_render_2D(ctx.framebuffer, ctx.width, ctx.height,
                     strategy_id, ctx.modelType, ctx.cacheStrategy, ctx.macrocellGrid);
}

template<typename INRModel>
void DeltaTrackingPipeline<INRModel>::execute_impl(const pipeline::RenderContext& ctx)
{
    renderer::launch::standard::launch_render_2D(ctx.framebuffer, ctx.width, ctx.height,
                     strategy_id, ctx.modelType, ctx.cacheStrategy, ctx.macrocellGrid);
}

template<typename INRModel>
void MajorantVisPipeline<INRModel>::execute_impl(const pipeline::RenderContext& ctx)
{
    renderer::launch::standard::launch_render_2D(ctx.framebuffer, ctx.width, ctx.height,
                     strategy_id, ctx.modelType, ctx.cacheStrategy, ctx.macrocellGrid);
}

template<typename INRModel>
void WavefrontTrackerPipeline<INRModel>::execute_impl(const pipeline::RenderContext& ctx)
{
    if (ctx.wfBuffers) {
        ctx.wfBuffers->resetForNewFrame();
    }
    renderer::launch::wavefront::launch_wavefront_tracking(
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
    renderer::launch::wavefront::launch_multi_wavefront_tracking(
        ctx.framebuffer, ctx.width, ctx.height,
        ctx.macrocellGrid, ctx.wfBuffers, ctx.modelType, ctx.cacheStrategy,
        ctx.enablePointLight);
}

#ifdef ENABLE_OPTIX
#include "optix/optix_rt_tracker.h"

template<typename INRModel>
void RTWavefrontTrackerPipeline<INRModel>::execute_impl(const pipeline::RenderContext& ctx)
{
    if (ctx.wfBuffers) {
        ctx.wfBuffers->resetForNewFrame();
    }
    if (ctx.rtTracker && ctx.launchParams) {
        renderer::launch::wavefront::launch_rt_wavefront_tracking(
            ctx.framebuffer, ctx.width, ctx.height,
            ctx.macrocellGrid, ctx.wfBuffers, ctx.modelType, ctx.cacheStrategy,
            ctx.enablePointLight, ctx.rtTracker, *ctx.launchParams);
    }
}
#endif

// Explicit template instantiations for FCNN model
template class RayMarchPipeline<neural::FCNNModelDevice>;
template class DeltaTrackingPipeline<neural::FCNNModelDevice>;
template class MajorantVisPipeline<neural::FCNNModelDevice>;
template class WavefrontTrackerPipeline<neural::FCNNModelDevice>;
template class MultiWavefrontTrackerPipeline<neural::FCNNModelDevice>;
#ifdef ENABLE_OPTIX
template class RTWavefrontTrackerPipeline<neural::FCNNModelDevice>;
#endif

// Explicit template instantiations for SIREN model.
// The pipeline templates only carry the model type as a tag; the kernels read
// the actual device pointers from launchParams, so this is essentially a
// compile-time selector that lets the factory hand out SIREN-typed pipelines.
template class RayMarchPipeline<neural::SIRENModelDevice>;
template class DeltaTrackingPipeline<neural::SIRENModelDevice>;
template class MajorantVisPipeline<neural::SIRENModelDevice>;
template class WavefrontTrackerPipeline<neural::SIRENModelDevice>;
template class MultiWavefrontTrackerPipeline<neural::SIRENModelDevice>;
#ifdef ENABLE_OPTIX
template class RTWavefrontTrackerPipeline<neural::SIRENModelDevice>;
#endif

// Explicit template instantiations for CoordNet model (scalar-only tag).
template class RayMarchPipeline<neural::CoordNetModelDevice>;
template class DeltaTrackingPipeline<neural::CoordNetModelDevice>;
template class MajorantVisPipeline<neural::CoordNetModelDevice>;
template class WavefrontTrackerPipeline<neural::CoordNetModelDevice>;
template class MultiWavefrontTrackerPipeline<neural::CoordNetModelDevice>;
#ifdef ENABLE_OPTIX
template class RTWavefrontTrackerPipeline<neural::CoordNetModelDevice>;
#endif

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
            if (modelType == INR::ModelType::SIREN)
                return std::make_unique<renderer::RayMarchPipeline<neural::SIRENModelDevice>>();
            if (modelType == INR::ModelType::COORDNET)
                return std::make_unique<renderer::RayMarchPipeline<neural::CoordNetModelDevice>>();
            break;

        case RenderStrategy::DELTA_TRACKER:
            if (modelType == INR::ModelType::FCNN)
                return std::make_unique<renderer::DeltaTrackingPipeline<neural::FCNNModelDevice>>();
            if (modelType == INR::ModelType::SIREN)
                return std::make_unique<renderer::DeltaTrackingPipeline<neural::SIRENModelDevice>>();
            if (modelType == INR::ModelType::COORDNET)
                return std::make_unique<renderer::DeltaTrackingPipeline<neural::CoordNetModelDevice>>();
            break;

        case RenderStrategy::MAJORANT_VISUALIZER:
            if (modelType == INR::ModelType::FCNN)
                return std::make_unique<renderer::MajorantVisPipeline<neural::FCNNModelDevice>>();
            if (modelType == INR::ModelType::SIREN)
                return std::make_unique<renderer::MajorantVisPipeline<neural::SIRENModelDevice>>();
            if (modelType == INR::ModelType::COORDNET)
                return std::make_unique<renderer::MajorantVisPipeline<neural::CoordNetModelDevice>>();
            break;

        case RenderStrategy::WAVEFRONT_TRACKER:
            if (modelType == INR::ModelType::FCNN)
                return std::make_unique<renderer::WavefrontTrackerPipeline<neural::FCNNModelDevice>>();
            if (modelType == INR::ModelType::SIREN)
                return std::make_unique<renderer::WavefrontTrackerPipeline<neural::SIRENModelDevice>>();
            if (modelType == INR::ModelType::COORDNET)
                return std::make_unique<renderer::WavefrontTrackerPipeline<neural::CoordNetModelDevice>>();
            break;

        case RenderStrategy::MULTI_WAVEFRONT_TRACKER:
            if (modelType == INR::ModelType::FCNN)
                return std::make_unique<renderer::MultiWavefrontTrackerPipeline<neural::FCNNModelDevice>>();
            if (modelType == INR::ModelType::SIREN)
                return std::make_unique<renderer::MultiWavefrontTrackerPipeline<neural::SIRENModelDevice>>();
            if (modelType == INR::ModelType::COORDNET)
                return std::make_unique<renderer::MultiWavefrontTrackerPipeline<neural::CoordNetModelDevice>>();
            break;

#ifdef ENABLE_OPTIX
        case RenderStrategy::RT_WAVEFRONT_TRACKER:
            if (modelType == INR::ModelType::FCNN)
                return std::make_unique<renderer::RTWavefrontTrackerPipeline<neural::FCNNModelDevice>>();
            if (modelType == INR::ModelType::SIREN)
                return std::make_unique<renderer::RTWavefrontTrackerPipeline<neural::SIRENModelDevice>>();
            if (modelType == INR::ModelType::COORDNET)
                return std::make_unique<renderer::RTWavefrontTrackerPipeline<neural::CoordNetModelDevice>>();
            break;
#endif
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
        case RenderStrategy::RT_WAVEFRONT_TRACKER: return "RT Wavefront Tracker";
        default: return "Unknown";
    }
}
