#pragma once

#include <cuda_runtime.h>
#include "camera.h"
#include "mathHelpers.h"
#include "transferFunction.h"

// Forward declarations - full definitions in CUDA files
struct MacrocellGrid;

namespace neural {
    struct FCNNModelDevice;
    struct FCNNModelDeviceBatched;
    struct SIRENModelDevice;
    struct SIRENModelDeviceBatched;
    struct CoordNetModelDevice;
    struct CoordNetModelDeviceBatched;

    // INR Model type enum for runtime dispatch
    enum class INRModelType : int {
        FCNN_SCALAR  = 0,   // Per-sample FCNN evaluation (default)
        FCNN_BATCHED = 1,   // Tensor-core batched FCNN evaluation
        SIREN_SCALAR  = 2,  // Per-sample SIREN evaluation
        SIREN_BATCHED = 3,  // Tensor-core batched SIREN evaluation
        COORDNET_SCALAR = 4, // Per-sample CoordNet evaluation
        COORDNET_BATCHED = 5 // Tensor-core batched CoordNet (WMMA on 16-mult layers)
    };
}

/**
 * @brief Pure POD struct for CUDA constant memory
 * 
 * Contains device-side pointers for complex objects and direct values for scalars.
 * The Renderer is responsible for:
 * - Managing the host-side data
 * - Allocating device memory for pointer members only
 * - Copying data from host to device using memcpy at appropriate times
 * - Uploading this struct to constant memory
 * 
 * No constructors, no methods, no memory management.
 */
struct LaunchParameters {
    Camera* camera;                      // Device pointer to Camera
    AABox<float3>* inrBounds;           // Device pointer to bounding box
    TransferFunction* transferFunction;  // Device pointer to transfer function
    void* inrModel;                     // Device pointer to INR model (FCNNModelDevice)
    void* inrModelBatched;              // Device pointer to batched INR model (FCNNModelDeviceBatched)
    int inrModelType;                   // INR model type (0 = scalar, 1 = batched)
    float timeStep;                     // Time step for dynamic scenes

    MacrocellGrid* macrocellGrid;       // Device pointer to macrocell grid
    
    // Accumulation buffer for Monte Carlo denoising
    float4* accumBuffer;                // Device pointer to accumulation buffer
    unsigned int accumID;               // Accumulation counter (incremented each frame, reset on changes)
    bool enableAccumulation;            // Whether to enable accumulation-based denoising
    
    // Scalar values - stored directly, not as pointers
    float dt;                           // Ray marching step size
    float3 backgroundColor;             // Background color
    unsigned int rngSeed;               // RNG seed for random sampling (updated each frame)
    unsigned int frameID;               // Current frame ID for temporal effects
    
    // Cache parameters
    int cacheStrategy;                  // 0 = none, 1 = lazy, 2 = temporal_lazy, 3 = accumulation, 4 = restir
    void* surfaceCache;                 // Device pointer to CacheMem struct (3D voxel cache)
    void* temporalCache;                // Device pointer to TemporalCacheMem struct (float2 cache)
    void* accumulationCache;            // Device pointer to AccumulationCacheMem struct
    void* reservoirCache;               // Device pointer to ReservoirCacheMem struct (float4 WRS cache)
    float temporalSensitivity;          // Controls stochastic refresh rate (higher = more aggressive)
    float accumulationProbability;      // Probability of refining cached samples (0-1, higher = more refinement)
    float reservoirRefreshProbability;  // Probability of WRS update on reservoir hit (0=lazy, 1=always)
    float reservoirMaxM;                // Reservoir stream-length cap for temporal freshness (default 32)
    
    // Ray budgeting (adaptive per-pixel update rate)
    unsigned char* rayBudgetBuffer;     // Per-pixel skip countdown (0 = render this frame, >0 = skip)
    bool enableRayBudgeting;            // Master toggle for ray budgeting
    bool forceFullFrame;                // Force ALL pixels to render next frame (scene change, not camera)
    int rayBudgetMode;                  // 0 = var-thre, 1 = stbn-thre, 2 = var-stbn, 3 = quant-stbn
    float* rayBudgetDivergenceBuffer;   // Per-pixel color divergence from accum buffer
    unsigned int* rayBudgetHistogram;   // 256-bin divergence histogram (device)
    float* rayBudgetDivergenceCDF;      // 256-bin divergence CDF (device, [0,1] rank lookup)
    float rayBudgetDivergenceThreshold; // Percentile threshold (computed by CPU from histogram)
    float rayBudgetDivergencePercentile;// Fraction of pixels to re-render (0-1, e.g. 0.2 = top 20% divergent)
    unsigned int rayBudgetMaxSkipFrames;// Maximum frames a pixel can be skipped (UI-adjustable)
    unsigned int budgetAge;              // Frames since last full budget reset (survives camera moves)
    bool budgetDivergenceReprojected;    // True on first frame after budget reprojection (accumBuffer stale)
#ifdef VIZINR_ENABLE_RAY_BUDGET_DIAGNOSTICS
    unsigned int* rayBudgetRayCountBuffer; // Per-pixel primary camera-ray launch count
#endif

    // STBN (Spatiotemporal Blue Noise) ray budgeting
    // 16 blue-noise textures (128×128 each), cycled temporally.
    // Layout: [tex_idx * 128*128 + y * 128 + x], tex_idx in [0..15].
    unsigned char* stbnData;            // All 16 STBN textures packed on device
    int stbnTextureCount;               // Number of temporal textures (16)
    int* stbnSampleCount;               // Per-pixel sample count (device)
    float stbnRenderFraction;           // Fraction of pixels to render per frame (0-1, e.g. 0.5)
    float stbnAdaptivity;               // Adaptivity strength (used by var-stbn and quant-stbn modes)
    float stbnRateHigh;                 // Two-rate STBN: render probability for high-divergence pixels (precomputed)
    float stbnRateLow;                  // Two-rate STBN: render probability for low-divergence pixels (precomputed)
    // NOTE: STBN reuses accumBuffer for pixel color storage (no separate buffer).

    // Temporal reprojection (reduces ghosting when camera moves in STBN-based modes)
    float4* reprojWorldPos;              // Per-pixel world-space hit position (xyz=pos, w=1 valid/0 miss)
    Camera* prevCamera;                  // Previous frame's camera (device pointer)
    bool enableReprojection;             // Toggle temporal reprojection

    // Multi-wavefront tracking parameters
    int numWaves;                       // Number of look-ahead waves for multi-wavefront tracking (default: 4)
    
    // Macrocell homogeneity culling (0 = disabled)
    float macrocellHomogeneityThreshold; // Skip INR if cell range < threshold
    bool  useExpectedValue;              // Use expected value E[scalar] instead of (min+max)/2
    float homogeneityStochasticFalloff;  // Soft falloff width beyond threshold for stochastic skip (0 = hard cutoff)

    // Distance culling: skip INR for distant cells, use expected value instead
    float distanceCullStart;             // t_world distance where distance culling begins (0 = disabled)
    float distanceCullBias;              // [0,1] bias shifting effective start closer to camera (higher = more aggressive)

    // Point light parameters
    bool enablePointLight;              // Whether point light is enabled
    float3 pointLightPosition;          // World space position of point light
    float pointLightIntensity;         // Intensity of point light
    float ambientTerm;                  // Ambient light contribution factor

    // ------------------------------------------------------------------
    // Surface mesh (optional, set via --obj).
    //
    // surfaceScene   : device-side `surface::SurfaceScene*`  (BVH + tris).
    //                  Null when no mesh is loaded; every fast-path read is
    //                  a uniform null check.
    // surfHitBuffer  : per-pixel `float4 (t, nx, ny, nz)` written by primary
    //                  init so finalize can draw visible mesh hits without
    //                  re-traversing the BVH. t = +inf for no surface hit.
    // ------------------------------------------------------------------
    void*  surfaceScene;
    float4* surfHitBuffer;
};
