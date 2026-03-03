#pragma once

#include <vector_types.h>
#include "mathHelpers.h"

/**
 * @file render_pipeline.h
 * @brief CRTP-based renderer pipeline hierarchy
 * 
 * ARCHITECTURE:
 * 
 * The Renderer class manages all state (framebuffers, camera, TF, INR model, macrocell grid).
 * Pipelines are lightweight dispatchers that encapsulate which kernel(s) to launch.
 * 
 * Pipeline Types:
 * 
 * 1. SimpleRenderPipeline<Derived>
 *    - Single kernel launch: ray_march, delta_track, majorant_vis
 *    - Derived: RayMarchPipeline, DeltaTrackingPipeline, MajorantVisPipeline
 * 
 * 2. WavefrontRenderPipeline<Derived>
 *    - Multi-kernel pipeline: init -> loop(traverse -> evaluate) -> finalize
 *    - Derived: WavefrontTrackerPipeline
 * 
 * All inherit from RenderPipelineBase for type erasure on host side.
 * GPU kernels are templated on INRModel type for compile-time specialization.
 */

// Forward declarations
struct MacrocellGrid;
struct WavefrontBuffers;
struct LaunchParameters;
class OptiXRTTracker;

namespace renderer::pipeline {

/**
 * @brief Render context passed to pipeline execute()
 * Contains all state needed by kernels
 */
struct RenderContext {
    unsigned char* framebuffer;      // Device framebuffer to render into
    int width;                       // Frame width
    int height;                      // Frame height
    int modelType;                   // INR model type enum
    int cacheStrategy;               // Cache strategy (0=none, 1=lazy, 2=TSS)
    MacrocellGrid* macrocellGrid;    // Acceleration structure (can be null)
    WavefrontBuffers* wfBuffers;     // Wavefront buffers (only for wavefront pipeline)
    bool enablePointLight;           // Whether point light shadow rays are enabled
    OptiXRTTracker* rtTracker;       // OptiX RT tracker (only for RT wavefront pipeline)
    const LaunchParameters* launchParams; // Current launch params (for RT pipeline)
};

/**
 * @brief Base class for type-erased pipeline interface
 * Renderer uses this without knowing concrete pipeline type
 */
class RenderPipelineBase {
public:
    virtual ~RenderPipelineBase() = default;
    virtual void execute(const RenderContext& ctx) = 0;
    virtual int getStrategyId() const = 0;
};

/**
 * @brief CRTP base for simple (single-kernel) render pipelines
 */
template<typename Derived>
class SimpleRenderPipeline : public RenderPipelineBase {
public:
    virtual ~SimpleRenderPipeline() = default;

    void execute(const RenderContext& ctx) override {
        static_cast<Derived*>(this)->execute_impl(ctx);
    }

    int getStrategyId() const override {
        return Derived::strategy_id;
    }
};

/**
 * @brief CRTP base for multi-kernel (wavefront) render pipelines
 */
template<typename Derived>
class WavefrontRenderPipeline : public RenderPipelineBase {
public:
    virtual ~WavefrontRenderPipeline() = default;

    void execute(const RenderContext& ctx) override {
        static_cast<Derived*>(this)->execute_impl(ctx);
    }

    int getStrategyId() const override {
        return Derived::strategy_id;
    }
};

} // namespace renderer::pipeline

//=============================================================================
// CONCRETE PIPELINE CLASSES
//=============================================================================

namespace renderer {

/**
 * @brief Ray Marcher pipeline - uniform step ray marching
 */
template<typename INRModel>
class RayMarchPipeline : public pipeline::SimpleRenderPipeline<RayMarchPipeline<INRModel>> {
public:
    static constexpr int strategy_id = 0;  // RenderStrategy::RAY_MARCHER
    void execute_impl(const pipeline::RenderContext& ctx);
};

/**
 * @brief Delta Tracking pipeline - importance sampling with majorants
 */
template<typename INRModel>
class DeltaTrackingPipeline : public pipeline::SimpleRenderPipeline<DeltaTrackingPipeline<INRModel>> {
public:
    static constexpr int strategy_id = 1;  // RenderStrategy::DELTA_TRACKER
    void execute_impl(const pipeline::RenderContext& ctx);
};

/**
 * @brief Majorant Visualization pipeline - debug view of acceleration structure
 */
template<typename INRModel>
class MajorantVisPipeline : public pipeline::SimpleRenderPipeline<MajorantVisPipeline<INRModel>> {
public:
    static constexpr int strategy_id = 2;  // RenderStrategy::MAJORANT_VISUALIZER
    void execute_impl(const pipeline::RenderContext& ctx);
};

/**
 * @brief Wavefront Tracking pipeline - multi-kernel batch evaluation
 */
template<typename INRModel>
class WavefrontTrackerPipeline : public pipeline::WavefrontRenderPipeline<WavefrontTrackerPipeline<INRModel>> {
public:
    static constexpr int strategy_id = 3;  // RenderStrategy::WAVEFRONT_TRACKER
    void execute_impl(const pipeline::RenderContext& ctx);
};

/**
 * @brief Multi-Wavefront Tracking pipeline - multi-wave look-ahead batch evaluation
 * 
 * Similar to wavefront tracking but samples multiple DDA cells ahead per ray.
 * The closest non-null collision is chosen from all sampled waves.
 */
template<typename INRModel>
class MultiWavefrontTrackerPipeline : public pipeline::WavefrontRenderPipeline<MultiWavefrontTrackerPipeline<INRModel>> {
public:
    static constexpr int strategy_id = 4;  // RenderStrategy::MULTI_WAVEFRONT_TRACKER
    void execute_impl(const pipeline::RenderContext& ctx);
};

#ifdef ENABLE_OPTIX
/**
 * @brief RT Wavefront Tracking pipeline - OptiX RT-core accelerated traversal
 *
 * Uses RT cores for BVH traversal over macrocell AABBs, freeing SM registers
 * for higher occupancy during INR evaluation. Same wavefront batching pattern.
 */
template<typename INRModel>
class RTWavefrontTrackerPipeline : public pipeline::WavefrontRenderPipeline<RTWavefrontTrackerPipeline<INRModel>> {
public:
    static constexpr int strategy_id = 5;  // RenderStrategy::RT_WAVEFRONT_TRACKER
    void execute_impl(const pipeline::RenderContext& ctx);
};
#endif

} // namespace renderer
