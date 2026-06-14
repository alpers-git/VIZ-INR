#pragma once

#include <memory>
#include <vector>
#include <string>
#include "camera.h"
#include "mathHelpers.h"
#include "inr/inr.h"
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
// MEMORY STATS STRUCTURE
//=============================================================================

struct MemoryStats {
    // INR Model Architecture
    int inrHiddenLayerCount = 0;       // Number of hidden layers
    int inrHiddenLayerSize = 0;        // Hidden layer dimension
    size_t inrModelBytes = 0;          // Total INR model memory (weights, biases, etc.)

    // Macrocell Grid
    uint3 macrocellDims = {0, 0, 0};   // Grid dimensions
    unsigned int numTemporalGrids = 0; // Number of temporal grids
    size_t macrocellMinMaxBytes = 0;   // Current working grid memory (float2 per cell)
    size_t macrocellEvBytes = 0;       // Expected value grid (float per cell)
    size_t macrocellTemporalBytes = 0; // All temporal grids memory (float2 * numGrids)
    size_t macrocellMajorantBytes = 0; // 3D texture for majorants

    // Voxel Cache
    int cacheStrategy = 0;             // 0=none, 1=lazy, 2=temporal, 3=accum, 4=restir
    uint3 cacheDims = {0, 0, 0};       // Cache grid dimensions
    size_t cacheBytes = 0;             // Total cache memory (array + struct)

    // Framebuffers
    size_t renderFramebufferBytes = 0;   // Internal render framebuffer
    size_t displayFramebufferBytes = 0;  // Display framebuffer
    size_t accumulationBufferBytes = 0;  // Monte Carlo accumulation buffer

    // Wavefront Buffers (for wavefront tracking)
    size_t wavefrontBuffersBytes = 0;

    // Totals by category
    size_t getINRTotalBytes() const { return inrModelBytes; }
    size_t getMacrocellTotalBytes() const {
        return macrocellMinMaxBytes + macrocellEvBytes + macrocellTemporalBytes + macrocellMajorantBytes;
    }
    size_t getFramebufferTotalBytes() const {
        return renderFramebufferBytes + displayFramebufferBytes + accumulationBufferBytes + wavefrontBuffersBytes;
    }

    // Total
    size_t getTotalBytes() const {
        return getINRTotalBytes() + getMacrocellTotalBytes() + cacheBytes +
               getFramebufferTotalBytes();
    }

    float getTotalMB() const { return getTotalBytes() / (1024.0f * 1024.0f); }
};

struct RayBudgetDiagnosticsStats {
    bool valid = false;
    uint2 sourceResolution = {0, 0};
    unsigned int minRayCount = 0;
    unsigned int maxRayCount = 0;
};

//=============================================================================
// RENDERING STRATEGY ENUM
//=============================================================================

enum class RenderStrategy : int {
    RAY_MARCHER = 0,
    DELTA_TRACKER = 1,
    MAJORANT_VISUALIZER = 2,
    WAVEFRONT_TRACKER = 3,
    MULTI_WAVEFRONT_TRACKER = 4,
    RT_WAVEFRONT_TRACKER = 5       // OptiX RT-core accelerated wavefront tracker
};

//=============================================================================
// RENDERER BASE CLASS (Type-Erased Interface)
//=============================================================================

/**
 * @brief Abstract base class for renderers
 * 
 * Provides a type-erased interface that the viewer uses. Concrete implementations
 * are templated on RenderStrategy and INRModel type, enabling compile-time
 * polymorphism for GPU kernels while maintaining a uniform host-side API.
 * 
 * Design Pattern: "Branch Once at Startup"
 * - Runtime parameters (strategy, model type) determine which concrete class is created
 * - All subsequent render() calls use branchless, template-specialized GPU code
 */
class RendererBase {
public:
    virtual ~RendererBase() = default;

    // Core rendering interface
    virtual void render() = 0;
    virtual void* getFramebuffer() const = 0;
    
    // Resolution management
    virtual uint2 getViewPortResolution() const = 0;
    virtual uint2 getFrameResolution() const = 0;
    virtual void setViewPortResolution(uint2 newRes) = 0;
    virtual void setFrameResolution(uint2 newRes) = 0;
    
    // INR and scene setup
    virtual void setINRBounds(const AABox<float3>& bounds) = 0;
    virtual void setMacrocellGridDimensions(uint3 gridDims) = 0;
    virtual void setTemporalMacrocellParams(unsigned int numGrids, float2 timeRange) = 0;
    virtual void setINRModel(std::unique_ptr<INR::INRModelBase> model) = 0;
    virtual void loadINRModel(const std::string& weightsPath) = 0;
    
    // Transfer function
    virtual void SetTFColormap(const std::vector<float4>& colormap) = 0;
    virtual void SetTFOpacityScale(float opacityScale) = 0;
    virtual void SetTFRange(float2 range) = 0;
    
    // Accumulation control
    virtual void setEnableAccumulation(bool enable) = 0;
    virtual void resetAccumulation() = 0;
    
    // Stats and info
    virtual float getAvgFrameTime() const = 0;
    virtual MemoryStats getMemoryStats() const = 0;
    virtual RenderStrategy getStrategy() const = 0;
    virtual INR::ModelType getModelType() const = 0;
    
    // Camera access (derived classes expose this)
    virtual Camera& getCamera() = 0;
    virtual const Camera& getCamera() const = 0;
    
    // Rendering parameters access
    virtual float& getDt() = 0;
    virtual float3& getBackgroundColor() = 0;
    virtual float& getTimeStep() = 0;
    
    // Point light control
    virtual void setPointLightEnabled(bool enabled) = 0;
    virtual void setPointLightPosition(const float3& position) = 0;
    virtual void setPointLightIntensity(const float intensity) = 0;
    virtual void setAmbientTerm(const float ambient) = 0;
    virtual bool getPointLightEnabled() const = 0;
    virtual float3 getPointLightPosition() const = 0;
    virtual float getPointLightIntensity() const = 0;
    virtual float getAmbientTerm() const = 0;
};

//=============================================================================
// RENDERER FACTORY
//=============================================================================

/**
 * @brief Factory function to create appropriate renderer based on runtime parameters
 * 
 * This is the only place where runtime branching occurs for strategy/model selection.
 * Once created, all rendering operations are branchless template-specialized code.
 * 
 * @param strategy Rendering strategy selected by user
 * @param modelType INR model type (determined from loaded model)
 * @param viewPortResolution Display resolution
 * @param renderScale Internal render scale factor
 * @return Unique pointer to concrete RendererBase implementation
 */
std::unique_ptr<RendererBase> createRenderer(
    RenderStrategy strategy,
    INR::ModelType modelType,
    uint2 viewPortResolution,
    float renderScale = 1.0f);

//=============================================================================
// BACKWARD COMPATIBILITY - Legacy Renderer class
//=============================================================================

/**
 * @brief Legacy Renderer class for backward compatibility
 * 
 * @deprecated Use createRenderer() factory instead for new code
 * 
 * This class wraps the new templated implementation but uses runtime dispatch.
 * It exists to maintain API compatibility with existing code.
 */
class Renderer : public RendererBase {
public:
    Renderer(RenderStrategy strategy, uint2 viewPortResolution, float renderScale = 1.0f);
    ~Renderer() override;
    
    RenderStrategy getStrategy() const override { return strategy_; }
    INR::ModelType getModelType() const override;

    void render() override;
    void* getFramebuffer() const override;

    uint2 getViewPortResolution() const override { return viewPortResolution; }
    uint2 getFrameResolution() const override { return frameResolution; }

    void setViewPortResolution(uint2 newRes) override;
    void setFrameResolution(uint2 newRes) override;
    
    void setINRBounds(const AABox<float3>& bounds) override;
    void setMacrocellGridDimensions(uint3 gridDims) override;
    void setTemporalMacrocellParams(unsigned int numGrids, float2 timeRange) override;
    void setINRModel(std::unique_ptr<INR::INRModelBase> model) override;
    void loadINRModel(const std::string& weightsPath) override;
    bool loadSurfaceMesh(const std::string& objPath);
    
    void SetTFColormap(const std::vector<float4>& colormap) override;
    void SetTFOpacityScale(float opacityScale) override;
    void SetTFRange(float2 range) override;
    
    void setEnableAccumulation(bool enable) override;
    void resetAccumulation() override;
    void forceFullFrameRender();  // Force all pixels to render next frame (scene changes)

    float getAvgFrameTime() const override;
    void resetFrameTime();  // Reset average frame time to start new measurement
    MemoryStats getMemoryStats() const override;
    
    // Camera and parameter access (maintaining backward compatibility)
    Camera& getCamera() override { return camera; }
    const Camera& getCamera() const override { return camera; }
    float& getDt() override { return dt; }
    float3& getBackgroundColor() override { return backgroundColor; }
    float& getTimeStep() override { return timeStep; }
    
    // Cache control
    void setCacheStrategy(int strategy);  // 0 = none, 1 = lazy, 2 = temporal_lazy, 3 = accumulation, 4 = restir
    int getCacheStrategy() const;
    bool isCacheEnabled() const;
    void setCacheSize(int sizeMB);
    int getCacheSizeMB() const;
    void clearCache();  // Reset cache to uninitialized state
    void setTemporalSensitivity(float sensitivity);  // For temporal_lazy cache
    float getTemporalSensitivity() const;
    
    void setAccumulationProbability(float probability);  // For accumulation cache
    float getAccumulationProbability() const;

    // ReSTIR reservoir cache controls (strategy 4)
    void setReservoirRefreshProbability(float prob);  // Probability of WRS update on hit (0=lazy, 1=always)
    float getReservoirRefreshProbability() const;
    void setReservoirMaxM(float maxM);                // M cap for temporal freshness (default 32)
    float getReservoirMaxM() const;

    // Ray budgeting (adaptive per-pixel update rate)
    void setEnableRayBudgeting(bool enable);
    bool isRayBudgetingEnabled() const;
    void setRayBudgetMode(int mode);                      // 0 = var-thre, 1 = stbn-thre, 2 = var-stbn, 3 = quant-stbn
    int getRayBudgetMode() const;
    void setRayBudgetMaxSkipFrames(unsigned int maxSkip);
    unsigned int getRayBudgetMaxSkipFrames() const;
    void setRayBudgetDivergencePercentile(float percentile);  // 0-1: fraction of pixels to re-render
    float getRayBudgetDivergencePercentile() const;
    void setRayBudgetDiagnosticsViewEnabled(bool enable);
    bool isRayBudgetDiagnosticsViewEnabled() const;
    RayBudgetDiagnosticsStats getRayBudgetDiagnosticsStats() const;
    std::vector<unsigned int> getRayBudgetRayCounts() const;
    uint2 getRayBudgetRayCountResolution() const;

    // STBN (Spatiotemporal Blue Noise) ray budgeting
    void setSTBNRenderFraction(float fraction);           // 0-1: fraction of pixels rendered per frame
    float getSTBNRenderFraction() const;
    void setSTBNAdaptivity(float adaptivity);             // 0-1: adaptivity strength (0=pure STBN thresholding)
    float getSTBNAdaptivity() const;
    bool loadSTBNTextures(const std::string& directory);  // Load 16 STBN PNGs from directory
    bool areSTBNTexturesLoaded() const;

    // Temporal reprojection (reduces ghosting in STBN-based modes during camera movement)
    void setEnableReprojection(bool enable);
    bool isReprojectionEnabled() const;
    
    // Macrocell homogeneity culling (0 = disabled, skip INR when cell range < threshold)
    void setMacrocellHomogeneityThreshold(float threshold);
    float getMacrocellHomogeneityThreshold() const;
    void setUseExpectedValue(bool enabled);
    bool getUseExpectedValue() const;
    void setHomogeneityStochasticFalloff(float falloff);
    float getHomogeneityStochasticFalloff() const;

    // Distance culling (skip INR for distant cells, use expected value instead)
    void setDistanceCullStart(float start);   // t_world distance where culling begins (0 = disabled)
    float getDistanceCullStart() const;
    void setDistanceCullBias(float bias);     // [0,1] bias shifting effective start closer to camera
    float getDistanceCullBias() const;

    // Multi-wavefront control
    void setNumWaves(int numWaves);  // Number of look-ahead waves (1-32)
    int getNumWaves() const;
    
    // Ghost passes (macrocell bound correction after timestep change)
    void setGhostPassesEnabled(bool enabled);
    bool getGhostPassesEnabled() const;
    void setGhostPassCount(int count);          // Number of spike pieces (default 12)
    int  getGhostPassCount() const;
    void setGhostFramesPerSpike(int frames);    // Render passes per spike (default 2)
    int  getGhostFramesPerSpike() const;

    // Point light control
    void setPointLightEnabled(bool enabled) override;
    void setPointLightPosition(const float3& position) override;
    void setPointLightIntensity(const float intensity) override;
    void setAmbientTerm(const float ambient) override;
    bool getPointLightEnabled() const override;
    float3 getPointLightPosition() const override;
    float getPointLightIntensity() const override;
    float getAmbientTerm() const override;

    // Public members for backward compatibility
    Camera camera;
    float dt = 0.5f;
    float3 backgroundColor = make_float3(0.0f, 0.0f, 0.0f);
    float timeStep = 0.0f;

private:
    void resizeFramebuffers();
    void initializeMacrocellGrid(void* d_model, bool useBatchedModel);
    
    RenderStrategy strategy_;
    uint2 viewPortResolution;
    uint2 frameResolution;
    float avgFrameTimeMs = 0.0f;
    unsigned int avgFrameTimeSampleCount = 0;
    
    struct Impl;
    std::unique_ptr<Impl> pimpl_;
};
