#include "core/renderer.h"
#include "core/render_pipeline.h"
#include "core/launch_parameters.h"
#include "transferFunction.h"
#include "sampler.cuh"
#include "inr/inr.h"
#include "wavefront/wavefront_tracking_api.h"
#include "launch/core_launch.h"
#include "launch/standard_launch.h"
#include "launch/wavefront_launch.h"
#include "launch/macrocell_launch.h"
#include "launch/cache_launch.h"
#include "surface/surface_scene.h"
#ifdef ENABLE_OPTIX
#include "optix/optix_rt_tracker.h"
#endif
#include <cuda_runtime.h>
#include <iostream>
#include <algorithm>
#include <stdexcept>
#include <fstream>
#include <chrono>
#include <ctime>
#include <cmath>
#include <cstring>
#include <limits>
#include <memory>
#include <vector>

// stb_image for loading STBN textures (implementation linked from imtfn)
#include "stb_image.h"

// // DEBUG: stb_image_write for ghost pass debug snapshots (to be removed)
// #include "submodules/ImTFN/util/stb_image_write.h"

// Factory function (defined in core/render_pipeline_factory.cu)
std::unique_ptr<renderer::pipeline::RenderPipelineBase> createRenderPipeline(
    RenderStrategy strategy, INR::ModelType modelType);
const char* renderStrategyToString(RenderStrategy strategy);

// Macro for CUDA error checking
#define CUDA_CHECK(call) \
    do { \
        cudaError_t error = call; \
        if (error != cudaSuccess) { \
            std::cerr << "CUDA error at " << __FILE__ << ":" << __LINE__ << ": " \
                      << cudaGetErrorString(error) << std::endl; \
            throw std::runtime_error(cudaGetErrorString(error)); \
        } \
    } while(0)

// Quantile-STBN: update divergence histogram every N frames.
constexpr unsigned int kQuantileStbnHistUpdatePeriod = 4u;

struct Renderer::Impl {
    // CRTP Pipeline (created via factory based on strategy/model type)
    std::unique_ptr<renderer::pipeline::RenderPipelineBase> pipeline;
    
    // Device global memory pointers
    unsigned char* d_render_framebuffer;    // Internal rendering framebuffer (device)
    unsigned char* d_display_framebuffer;   // Scaled framebuffer for display (device)
    unsigned char* h_display_framebuffer;   // Host copy of display framebuffer (pinned for efficiency)
    
    // Accumulation buffer for Monte Carlo denoising
    float4* d_accumulation_buffer;          // Device accumulation buffer (float4)
    float4* d_accumulation_buffer_back;     // Back-buffer for accumBuffer reprojection (allocated when reprojection enabled)
    float4* d_surface_hit_buffer;           // Optional per-pixel mesh hit (t, nx, ny, nz)

    // Ray budgeting buffer (per-pixel skip countdown)
    unsigned char* d_ray_budget_buffer;     // Device buffer (1 byte per pixel)
    unsigned char* d_ray_budget_buffer_back; // Back-buffer for skip reprojection
    float* d_ray_budget_divergence;         // Per-pixel divergence (device float)
    float* d_ray_budget_divergence_back;    // Back-buffer for divergence reprojection
    unsigned int* d_ray_budget_histogram;   // 256-bin histogram (device)
    float* d_ray_budget_cdf;                // 256-bin divergence CDF (device float)
    unsigned int h_ray_budget_histogram[256]; // Host-side copy for percentile scan
    float h_ray_budget_cdf[256];            // Host-side CDF for rank lookup
#ifdef VIZINR_ENABLE_RAY_BUDGET_DIAGNOSTICS
    unsigned int* d_ray_budget_ray_count;   // Per-pixel primary camera-ray launches
    std::vector<unsigned int> h_ray_budget_ray_count;
    bool ray_budget_diagnostics_view_enabled;
    RayBudgetDiagnosticsStats ray_budget_diagnostics_stats;
    unsigned char turbo_lut[256][3];        // Turbo colormap LUT loaded from PNG
    bool turbo_lut_loaded = false;
#endif

    // STBN (Spatiotemporal Blue Noise) ray budgeting
    unsigned char* d_stbn_data;             // All STBN textures packed on device
    size_t stbn_data_size;                  // Total bytes allocated for STBN data
    // (STBN reuses d_accumulation_buffer for pixel colors ------------------ no separate accum buffer)
    int* d_stbn_sample_count;               // Per-pixel sample count (device)
    bool stbn_textures_loaded;              // Whether STBN textures have been loaded

    // Temporal reprojection (reduces ghosting in STBN-based modes)
    float4* d_reproj_world_pos;             // Per-pixel world-space hit position (device)
    Camera* d_prev_camera;                  // Previous frame's camera (device)
    Camera  h_prev_camera;                  // Host-side copy for camera-change detection
    
    // Host-side transfer function (needs to be cached for texture management)
    TransferFunction* h_transferFunction;
    
    // INR model (managed via interface)
    std::unique_ptr<INR::INRModelBase> inrModel;
    
    // Single source of truth for all launch parameters
    LaunchParameters launchParams;
    std::unique_ptr<SurfaceSceneHost> surfaceScene;
    std::string surfaceMeshPath;
    
    // Wavefront tracking buffers
    WavefrontBuffers* wavefrontBuffers;
    
    // Lazy 3D voxel cache
    cudaArray_t d_lazy_array;           // 3D CUDA array for lazy cache
    cudaSurfaceObject_t d_lazy_surface; // Surface object for read/write
    CacheMem* d_lazy_cache;             // Device memory for CacheMem struct
    uint3 lazy_cache_dims;              // Grid dimensions of lazy cache
    
    // Temporal 3D voxel cache (float2: value, time)
    cudaArray_t d_temporal_array;              // 3D CUDA array for temporal cache
    cudaSurfaceObject_t d_temporal_surface;    // Surface object for read/write
    TemporalCacheMem* d_temporal_cache;        // Device memory for TemporalCacheMem struct
    uint3 temporal_cache_dims;                 // Grid dimensions of temporal cache
    float temporal_sensitivity;                // Stochastic refresh sensitivity
    
    // Accumulation 3D voxel cache (float + uint: sum, count)
    cudaArray_t d_accum_value_array;           // 3D CUDA array for accumulated sums (float)
    cudaArray_t d_accum_counter_array;         // 3D CUDA array for sample counters (uint)
    cudaSurfaceObject_t d_accum_value_surface; // Surface object for value read/write
    cudaSurfaceObject_t d_accum_counter_surface; // Surface object for counter read/write
    AccumulationCacheMem* d_accumulation_cache; // Device memory for AccumulationCacheMem struct
    uint3 accum_cache_dims;                    // Grid dimensions of accumulation cache
    float accumulation_probability;            // Probability of refining cached samples

    // ReSTIR Reservoir 3D voxel cache (float4: value, W_sum, w_selected, M)
    cudaArray_t d_reservoir_array;              // 3D CUDA array for reservoir cache
    cudaSurfaceObject_t d_reservoir_surface;    // Surface object for read/write
    ReservoirCacheMem* d_reservoir_cache;       // Device memory for ReservoirCacheMem struct
    uint3 reservoir_cache_dims;                 // Grid dimensions of reservoir cache
    float reservoir_refresh_probability;        // WRS refresh probability (0=lazy, 1=always update)
    float reservoir_max_M;                      // M cap for temporal freshness (default 32)
    float reservoir_time_epsilon;               // Max |-----------t| before treating voxel as stale (default 1e-6f)

    int cache_size_mb;                  // Cache size in MB
    int cache_strategy;                 // 0 = none, 1 = lazy, 2 = temporal_lazy, 3 = accum, 4 = restir
    
    // Current allocated sizes
    uint2 current_render_resolution;
    uint2 current_display_resolution;
    size_t render_framebuffer_size;
    size_t display_framebuffer_size;
    
    // Accumulation state tracking
    unsigned int accumID = 0;
    
    // Flag to track if majorants need to be recomputed
    bool majorants_need_update = false;
    
    // Frame counter for temporal variation
    unsigned int frameID = 0;
    
    // Macrocell grid dimensions
    uint3 macrocellGridDims = {16, 16, 16};  // Default 16^3 grid
    
    // Temporal macrocell grid parameters
    unsigned int numTemporalGrids = 0;       // 0 = disabled, only build timestep 0
    float2 temporalRange = {-0.5f, 1.0f};    // Time range for temporal grids
    
    // Track time changes for grid reset
    float lastTimeStep = 0.0f;

    // Ghost passes: correctional passes after timestep change (interleaved with real frames)
    unsigned char* d_ghost_framebuffer = nullptr;
    uint2 ghost_framebuffer_resolution = {0, 0};
    TransferFunction* d_ghost_tf = nullptr;
    TransferFunction  h_ghost_tf;
    int  ghost_pass_count = 16;                    // P: number of spike pieces
    int  ghost_frames_per_spike = 2;               // Render passes per spike
    bool ghost_passes_enabled = false;             // Master toggle (off by default, enable with -gp)

    // Ghost pass interleaving state machine
    bool ghost_cycle_active = false;               // Currently stepping ghost frames
    bool ghost_burst_mode = false;                 // true = run all ghost frames in one go (startup)
    static constexpr int GHOST_INTERLEAVE_REAL_FRAMES = 4; // finish all ghost frames within N real frames
    int  ghost_current_spike = 0;
    int  ghost_current_frame = 0;
    bool ghost_debounce_waiting = false;           // Slider still being dragged — wait
    std::chrono::steady_clock::time_point ghost_last_change_time;
    static constexpr double GHOST_DEBOUNCE_SECONDS = 0.4;

#ifdef ENABLE_OPTIX
    // OptiX RT-core tracker (for RT_WAVEFRONT_TRACKER strategy)
    std::unique_ptr<OptiXRTTracker> optixTracker;
#endif

    Impl() : d_render_framebuffer(nullptr),
             d_display_framebuffer(nullptr),
             h_display_framebuffer(nullptr),
             d_accumulation_buffer(nullptr),
             d_accumulation_buffer_back(nullptr),
             d_surface_hit_buffer(nullptr),
             d_ray_budget_buffer(nullptr),
             d_ray_budget_buffer_back(nullptr),
             d_ray_budget_divergence(nullptr),
             d_ray_budget_divergence_back(nullptr),
             d_ray_budget_histogram(nullptr),
             d_ray_budget_cdf(nullptr),
#ifdef VIZINR_ENABLE_RAY_BUDGET_DIAGNOSTICS
             d_ray_budget_ray_count(nullptr),
             ray_budget_diagnostics_view_enabled(false),
#endif
             d_stbn_data(nullptr),
             stbn_data_size(0),
             d_stbn_sample_count(nullptr),
             stbn_textures_loaded(false),
             d_reproj_world_pos(nullptr),
             d_prev_camera(nullptr),
             h_transferFunction(nullptr),
             wavefrontBuffers(nullptr),
             d_lazy_array(nullptr),
             d_lazy_surface(0),
             d_lazy_cache(nullptr),
             lazy_cache_dims({0, 0, 0}),
             d_temporal_array(nullptr),
             d_temporal_surface(0),
             d_temporal_cache(nullptr),
             temporal_cache_dims({0, 0, 0}),
             temporal_sensitivity(1.0f),
             d_accum_value_array(nullptr),
             d_accum_counter_array(nullptr),
             d_accum_value_surface(0),
             d_accum_counter_surface(0),
             d_accumulation_cache(nullptr),
             accum_cache_dims({0, 0, 0}),
             accumulation_probability(0.5f),
             d_reservoir_array(nullptr),
             d_reservoir_surface(0),
             d_reservoir_cache(nullptr),
             reservoir_cache_dims({0, 0, 0}),
             reservoir_refresh_probability(0.1f),
             reservoir_max_M(32.0f),
             reservoir_time_epsilon(1e-6f),
             cache_size_mb(0),
             cache_strategy(1),  // Default to lazy cache
             current_render_resolution({0, 0}),
             current_display_resolution({0, 0}),
             render_framebuffer_size(0),
             display_framebuffer_size(0){
        // GPU memory probe helper
        auto gpuUsedMiB = []() -> float {
            size_t free_b = 0, total_b = 0;
            cudaMemGetInfo(&free_b, &total_b);
            return (total_b - free_b) / (1024.f * 1024.f);
        };
        printf("[Mem probe] Impl() start:                    %.1f MiB\n", gpuUsedMiB());

        // Allocate host-side transfer function cache
        h_transferFunction = new TransferFunction();
        
        // Allocate device memory for parameters and initialize launchParameters
        CUDA_CHECK(cudaMalloc(&launchParams.camera, sizeof(Camera)));
        CUDA_CHECK(cudaMalloc(&launchParams.inrBounds, sizeof(AABox<float3>)));
        CUDA_CHECK(cudaMalloc(&launchParams.transferFunction, sizeof(TransferFunction)));
        
        // Initialize scalar values directly (no device allocation needed)
        launchParams.dt = 0.01f;
        launchParams.backgroundColor = make_float3(0.0f, 0.0f, 0.0f);
        launchParams.rngSeed = static_cast<unsigned int>(std::time(nullptr));
        launchParams.frameID = 0;
        launchParams.accumID = 0;
        launchParams.enableAccumulation = true;  // Accumulation enabled by default
        launchParams.accumBuffer = nullptr;
        launchParams.rayBudgetBuffer = nullptr;
        launchParams.enableRayBudgeting = false;
        launchParams.forceFullFrame = false;
        launchParams.rayBudgetMode = 0;  // Default: variance thresholding mode
        launchParams.rayBudgetDivergenceBuffer = nullptr;
        launchParams.rayBudgetHistogram = nullptr;
        launchParams.rayBudgetDivergenceCDF = nullptr;
        launchParams.rayBudgetDivergenceThreshold = 0.0f;  // No threshold until first frame
        launchParams.rayBudgetDivergencePercentile = 0.2f;  // Default: re-render top 20% divergent
        launchParams.rayBudgetMaxSkipFrames = 5;            // Default max skip
        launchParams.budgetAge = 0;
        launchParams.budgetDivergenceReprojected = false;
#ifdef VIZINR_ENABLE_RAY_BUDGET_DIAGNOSTICS
        launchParams.rayBudgetRayCountBuffer = nullptr;
        ray_budget_diagnostics_stats.sourceResolution = current_render_resolution;
#endif
        launchParams.stbnData = nullptr;
        launchParams.stbnTextureCount = 0;
        launchParams.stbnSampleCount = nullptr;
        launchParams.stbnRenderFraction = 0.5f;             // Default: render 50% of pixels per frame
        launchParams.stbnAdaptivity = 0.5f;                  // Default hybrid adaptivity
        launchParams.stbnRateHigh = 0.5f;
        launchParams.stbnRateLow = 0.5f;
        launchParams.reprojWorldPos = nullptr;
        launchParams.prevCamera = nullptr;
        launchParams.enableReprojection = false;              // Off by default; auto-enabled with ray budgeting
        // Allocate persistent device memory for prevCamera
        CUDA_CHECK(cudaMalloc(&d_prev_camera, sizeof(Camera)));
        launchParams.prevCamera = d_prev_camera;
        launchParams.cacheStrategy = 1;  // Default to lazy cache
        
        launchParams.inrModel = nullptr;
        launchParams.inrModelBatched = nullptr;  // Batched/TC model pointer
        launchParams.inrModelType = 0;           // 0 = scalar only, 1 = batched available
        launchParams.macrocellGrid = nullptr;  // Will be set when macrocell grid is initialized
        
        // Cache will be allocated via setCacheSize() call from viewer (if strategy != none)
        launchParams.surfaceCache = nullptr;
        launchParams.temporalCache = nullptr;
        launchParams.accumulationCache = nullptr;
        launchParams.reservoirCache = nullptr;
        launchParams.temporalSensitivity = 1.0f;  // Default sensitivity
        launchParams.accumulationProbability = 0.5f;  // Default refinement probability
        launchParams.reservoirRefreshProbability = 0.1f;
        launchParams.reservoirMaxM = 32.0f;
        launchParams.macrocellHomogeneityThreshold = 0.0f;  // Disabled by default
        launchParams.useExpectedValue = false;
        launchParams.homogeneityStochasticFalloff = 0.0f;
        launchParams.distanceCullStart = 0.0f;  // Disabled by default
        launchParams.distanceCullBias = 0.0f;
        launchParams.numWaves = 4;  // Default number of waves for multi-wavefront tracking
        
        // Initialize point light parameters
        launchParams.enablePointLight = false;
        launchParams.pointLightPosition = make_float3(2.0f, 2.0f, 2.0f);
        launchParams.pointLightIntensity = 1.0f;
        launchParams.ambientTerm = 0.1f;  // Default ambient term
        launchParams.surfaceScene = nullptr;
        launchParams.surfHitBuffer = nullptr;

        // Default CDF: linear ramp (used until first valid histogram frame).
        for (int i = 0; i < 256; ++i) h_ray_budget_cdf[i] = (float)(i + 1) * (1.0f / 256.0f);

        // Allocate device memory for ghost pass TF struct
        CUDA_CHECK(cudaMalloc(&d_ghost_tf, sizeof(TransferFunction)));
        h_ghost_tf = TransferFunction();
        printf("[Mem probe] Impl() end:                      %.1f MiB\n", gpuUsedMiB());
    }
    
    ~Impl() {
        cleanup();
    }
    
    void cleanup() {
        if (d_render_framebuffer) {
            CUDA_CHECK(cudaFree(d_render_framebuffer));
            d_render_framebuffer = nullptr;
        }
        if (d_display_framebuffer) {
            CUDA_CHECK(cudaFree(d_display_framebuffer));
            d_display_framebuffer = nullptr;
        }
        if (h_display_framebuffer) {
            CUDA_CHECK(cudaFreeHost(h_display_framebuffer));
            h_display_framebuffer = nullptr;
        }
        if (d_accumulation_buffer) {
            CUDA_CHECK(cudaFree(d_accumulation_buffer));
            d_accumulation_buffer = nullptr;
        }
        if (d_accumulation_buffer_back) {
            CUDA_CHECK(cudaFree(d_accumulation_buffer_back));
            d_accumulation_buffer_back = nullptr;
        }
        if (d_surface_hit_buffer) {
            CUDA_CHECK(cudaFree(d_surface_hit_buffer));
            d_surface_hit_buffer = nullptr;
        }
        launchParams.surfHitBuffer = nullptr;
        launchParams.surfaceScene = nullptr;
        surfaceScene.reset();
        surfaceMeshPath.clear();
        if (d_ray_budget_buffer) {
            CUDA_CHECK(cudaFree(d_ray_budget_buffer));
            d_ray_budget_buffer = nullptr;
        }
        if (d_ray_budget_buffer_back) {
            CUDA_CHECK(cudaFree(d_ray_budget_buffer_back));
            d_ray_budget_buffer_back = nullptr;
        }
        if (d_ray_budget_divergence) {
            CUDA_CHECK(cudaFree(d_ray_budget_divergence));
            d_ray_budget_divergence = nullptr;
        }
        if (d_ray_budget_divergence_back) {
            CUDA_CHECK(cudaFree(d_ray_budget_divergence_back));
            d_ray_budget_divergence_back = nullptr;
        }
        if (d_ray_budget_histogram) {
            CUDA_CHECK(cudaFree(d_ray_budget_histogram));
            d_ray_budget_histogram = nullptr;
        }
        if (d_ray_budget_cdf) {
            CUDA_CHECK(cudaFree(d_ray_budget_cdf));
            d_ray_budget_cdf = nullptr;
        }
#ifdef VIZINR_ENABLE_RAY_BUDGET_DIAGNOSTICS
        if (d_ray_budget_ray_count) {
            CUDA_CHECK(cudaFree(d_ray_budget_ray_count));
            d_ray_budget_ray_count = nullptr;
        }
#endif
        launchParams.rayBudgetBuffer = nullptr;
        launchParams.rayBudgetDivergenceBuffer = nullptr;
        launchParams.rayBudgetHistogram = nullptr;
        launchParams.rayBudgetDivergenceCDF = nullptr;
#ifdef VIZINR_ENABLE_RAY_BUDGET_DIAGNOSTICS
        launchParams.rayBudgetRayCountBuffer = nullptr;
        h_ray_budget_ray_count.clear();
        ray_budget_diagnostics_stats = {};
#endif

        // Free STBN buffers
        if (d_stbn_data) {
            CUDA_CHECK(cudaFree(d_stbn_data));
            d_stbn_data = nullptr;
        }
        if (d_stbn_sample_count) {
            CUDA_CHECK(cudaFree(d_stbn_sample_count));
            d_stbn_sample_count = nullptr;
        }
        launchParams.stbnData = nullptr;
        launchParams.stbnSampleCount = nullptr;

        // Free temporal reprojection buffers
        if (d_reproj_world_pos) {
            CUDA_CHECK(cudaFree(d_reproj_world_pos));
            d_reproj_world_pos = nullptr;
        }
        if (d_prev_camera) {
            CUDA_CHECK(cudaFree(d_prev_camera));
            d_prev_camera = nullptr;
        }
        launchParams.reprojWorldPos = nullptr;
        launchParams.prevCamera = nullptr;

        // Free wavefront tracking buffers
        if (wavefrontBuffers) {
            delete wavefrontBuffers;
            wavefrontBuffers = nullptr;
        }
        
        // Free lazy cache
        if (d_lazy_surface) {
            CUDA_CHECK(cudaDestroySurfaceObject(d_lazy_surface));
            d_lazy_surface = 0;
        }
        if (d_lazy_array) {
            CUDA_CHECK(cudaFreeArray(d_lazy_array));
            d_lazy_array = nullptr;
        }
        if (d_lazy_cache) {
            CUDA_CHECK(cudaFree(d_lazy_cache));
            d_lazy_cache = nullptr;
        }
        launchParams.surfaceCache = nullptr;
        
        // Free temporal cache
        if (d_temporal_surface) {
            CUDA_CHECK(cudaDestroySurfaceObject(d_temporal_surface));
            d_temporal_surface = 0;
        }
        if (d_temporal_array) {
            CUDA_CHECK(cudaFreeArray(d_temporal_array));
            d_temporal_array = nullptr;
        }
        if (d_temporal_cache) {
            CUDA_CHECK(cudaFree(d_temporal_cache));
            d_temporal_cache = nullptr;
        }
        launchParams.temporalCache = nullptr;
        
        // Free accumulation cache
        if (d_accum_value_surface) {
            CUDA_CHECK(cudaDestroySurfaceObject(d_accum_value_surface));
            d_accum_value_surface = 0;
        }
        if (d_accum_counter_surface) {
            CUDA_CHECK(cudaDestroySurfaceObject(d_accum_counter_surface));
            d_accum_counter_surface = 0;
        }
        if (d_accum_value_array) {
            CUDA_CHECK(cudaFreeArray(d_accum_value_array));
            d_accum_value_array = nullptr;
        }
        if (d_accum_counter_array) {
            CUDA_CHECK(cudaFreeArray(d_accum_counter_array));
            d_accum_counter_array = nullptr;
        }
        if (d_accumulation_cache) {
            CUDA_CHECK(cudaFree(d_accumulation_cache));
            d_accumulation_cache = nullptr;
        }
        launchParams.accumulationCache = nullptr;

        // Free reservoir cache
        if (d_reservoir_surface) {
            CUDA_CHECK(cudaDestroySurfaceObject(d_reservoir_surface));
            d_reservoir_surface = 0;
        }
        if (d_reservoir_array) {
            CUDA_CHECK(cudaFreeArray(d_reservoir_array));
            d_reservoir_array = nullptr;
        }
        if (d_reservoir_cache) {
            CUDA_CHECK(cudaFree(d_reservoir_cache));
            d_reservoir_cache = nullptr;
        }
        launchParams.reservoirCache = nullptr;

        // Free ghost pass resources
        if (d_ghost_framebuffer) {
            CUDA_CHECK(cudaFree(d_ghost_framebuffer));
            d_ghost_framebuffer = nullptr;
        }
        if (h_ghost_tf.colormapTexture != 0) {
            TransferFunctionManager::destroy(h_ghost_tf);
        }
        if (d_ghost_tf) {
            CUDA_CHECK(cudaFree(d_ghost_tf));
            d_ghost_tf = nullptr;
        }

        // Free host-side transfer function cache
        delete h_transferFunction;
        h_transferFunction = nullptr;
        
        // Free device memory
        if (launchParams.camera) {
            CUDA_CHECK(cudaFree(launchParams.camera));
            launchParams.camera = nullptr;
        }
        if (launchParams.inrBounds) {
            CUDA_CHECK(cudaFree(launchParams.inrBounds));
            launchParams.inrBounds = nullptr;
        }
        if (launchParams.transferFunction) {
            CUDA_CHECK(cudaFree(launchParams.transferFunction));
            launchParams.transferFunction = nullptr;
        }
        
        // Clean up macrocell grid if allocated
        if (launchParams.macrocellGrid) {
            renderer::launch::macrocell::cleanup_macrocell_grid(launchParams.macrocellGrid);
            launchParams.macrocellGrid = nullptr;
        }
        
        current_render_resolution = {0, 0};
        current_display_resolution = {0, 0};
        render_framebuffer_size = 0;
        display_framebuffer_size = 0;
    }

    void resetRayBudgetSchedulingState(bool resetStbnSampleCounts) {
        const size_t pixel_count = static_cast<size_t>(current_render_resolution.x) * current_render_resolution.y;
        if (d_ray_budget_buffer && pixel_count > 0) {
            CUDA_CHECK(cudaMemset(d_ray_budget_buffer, 0, pixel_count));
        }
        if (d_ray_budget_divergence && pixel_count > 0) {
            CUDA_CHECK(cudaMemset(d_ray_budget_divergence, 0, pixel_count * sizeof(float)));
        }
        if (d_ray_budget_histogram) {
            CUDA_CHECK(cudaMemset(d_ray_budget_histogram, 0, 256 * sizeof(unsigned int)));
        }
        memset(h_ray_budget_histogram, 0, sizeof(h_ray_budget_histogram));
        for (int i = 0; i < 256; ++i) {
            h_ray_budget_cdf[i] = (float)(i + 1) * (1.0f / 256.0f);
        }
        if (d_ray_budget_cdf) {
            CUDA_CHECK(cudaMemcpy(d_ray_budget_cdf, h_ray_budget_cdf, 256 * sizeof(float), cudaMemcpyHostToDevice));
        }
        launchParams.rayBudgetDivergenceThreshold = 0.0f;
        launchParams.budgetAge = 0;
        launchParams.budgetDivergenceReprojected = false;

        if (resetStbnSampleCounts && d_stbn_sample_count && pixel_count > 0) {
            CUDA_CHECK(cudaMemset(d_stbn_sample_count, 0, pixel_count * sizeof(int)));
        }

#ifdef VIZINR_ENABLE_RAY_BUDGET_DIAGNOSTICS
        resetRayBudgetDiagnostics();
#endif
    }

    // Compute divergence threshold + quantile-STBN rates from the current
    // histogram contents.  Shared by the post-render path and the
    // post-reprojection bootstrap so that modes 0 and 3 have a valid
    // threshold on the very first frame after a camera change.
    void updateBudgetThresholdFromHistogram() {
        CUDA_CHECK(cudaMemcpy(h_ray_budget_histogram, d_ray_budget_histogram,
                              256 * sizeof(unsigned int), cudaMemcpyDeviceToHost));

        unsigned int observedCount = 0;
        float divergenceSum = 0.0f;
        for (int i = 0; i < 256; ++i) {
            observedCount += h_ray_budget_histogram[i];
            divergenceSum += ((float)i + 0.5f) * (float)h_ray_budget_histogram[i];
        }
        if (observedCount == 0) return;

        float meanDiv = divergenceSum / (256.0f * (float)observedCount);

        float keepFraction = 1.0f - launchParams.rayBudgetDivergencePercentile;
        unsigned int targetCount = static_cast<unsigned int>(keepFraction * observedCount);

        unsigned int cumulative = 0;
        int thresholdBin = 255;
        for (int i = 0; i < 256; ++i) {
            cumulative += h_ray_budget_histogram[i];
            h_ray_budget_cdf[i] = (float)cumulative / (float)observedCount;
            if (cumulative >= targetCount) {
                thresholdBin = i;
                break;
            }
        }
        for (int i = thresholdBin + 1; i < 256; ++i) {
            cumulative += h_ray_budget_histogram[i];
            h_ray_budget_cdf[i] = (float)cumulative / (float)observedCount;
        }
        launchParams.rayBudgetDivergenceThreshold = (thresholdBin + 0.5f) / 256.0f;

        // Precompute two-rate probabilities for quantile-STBN (mode 3).
        {
            float f = launchParams.stbnRenderFraction;
            float s = launchParams.stbnAdaptivity;
            float q = launchParams.rayBudgetDivergencePercentile;
            constexpr float pMin = 2.0f / 256.0f;
            f = std::max(pMin, std::min(1.0f, f));

            float s2 = s * s;
            float fEff = f * (1.0f - s2) + s2 * meanDiv;
            fEff = std::max(pMin, std::min(1.0f, fEff));

            float pH = std::min(1.0f, fEff + s * (1.0f - fEff));
            float pL = (q < 1.0f - 1e-6f) ? (fEff - q * pH) / (1.0f - q) : fEff;

            constexpr float minRatio = 0.3f;
            float pLFloor = fEff * minRatio;
            if (pL < pLFloor) {
                pL = pLFloor;
                pH = (q > 1e-6f) ? (fEff - (1.0f - q) * pL) / q : fEff;
            }
            pL = std::max(pMin, std::min(1.0f, pL));
            pH = std::max(pMin, std::min(1.0f, pH));

            launchParams.stbnRateHigh = pH;
            launchParams.stbnRateLow  = pL;
        }

        // Upload CDF rank lookup (needed by var-thre and weighted-STBN, NOT by quantile-STBN).
        if (d_ray_budget_cdf && launchParams.rayBudgetMode != 3) {
            CUDA_CHECK(cudaMemcpy(d_ray_budget_cdf, h_ray_budget_cdf,
                                  256 * sizeof(float), cudaMemcpyHostToDevice));
        }
    }

    // Force all pixels to render next frame (for scene parameter changes)
    void forceFullFrameRender() {
        launchParams.forceFullFrame = true;
        resetAccumulation();
    }

    // Reset accumulation buffer to start fresh accumulation
    void resetAccumulation(bool cameraChanged = false) {
        accumID = 0;
        if (cameraChanged) {
            // Camera move: reset STBN sample counts so the first fresh
            // sample fully replaces the stale (old-viewpoint) color.
            // Clear histogram so mode 3's percentile threshold recomputes
            // from the first post-move frame (stale threshold from a
            // converged scene would classify everything as "high").
            // Do NOT reset budget buffer, divergence, CDF, or budgetAge —
            // those are reprojected / carried forward.
            const size_t pixel_count = static_cast<size_t>(current_render_resolution.x) * current_render_resolution.y;
            if (d_stbn_sample_count && pixel_count > 0) {
                CUDA_CHECK(cudaMemset(d_stbn_sample_count, 0, pixel_count * sizeof(int)));
            }
            if (d_ray_budget_histogram) {
                CUDA_CHECK(cudaMemset(d_ray_budget_histogram, 0, 256 * sizeof(unsigned int)));
            }
            memset(h_ray_budget_histogram, 0, sizeof(h_ray_budget_histogram));
#ifdef VIZINR_ENABLE_RAY_BUDGET_DIAGNOSTICS
            // Zero the ray count buffer so this frame's heatmap shows ONLY
            // the current render/skip pattern (rendered=bright, reused=dark).
            // Without this, counts accumulated during convergence (~hundreds)
            // drown out the per-frame ±1 difference and the heatmap appears
            // flat.  We do NOT call the full resetRayBudgetDiagnostics()
            // because that sets valid=false and hides the overlay entirely.
            if (d_ray_budget_ray_count) {
                const size_t diag_count = static_cast<size_t>(current_render_resolution.x) * current_render_resolution.y;
                CUDA_CHECK(cudaMemset(d_ray_budget_ray_count, 0, diag_count * sizeof(unsigned int)));
            }
#endif
        } else {
            // Full reset (scene parameter changes, mode switches, etc.)
            resetRayBudgetSchedulingState(false);
        }
    }

#ifdef VIZINR_ENABLE_RAY_BUDGET_DIAGNOSTICS
    void resetRayBudgetDiagnostics() {
        ray_budget_diagnostics_stats = {};
        ray_budget_diagnostics_stats.sourceResolution = current_render_resolution;

        const size_t pixel_count = static_cast<size_t>(current_render_resolution.x) * current_render_resolution.y;
        if (d_ray_budget_ray_count && pixel_count > 0) {
            CUDA_CHECK(cudaMemset(d_ray_budget_ray_count, 0, pixel_count * sizeof(unsigned int)));
        }
        h_ray_budget_ray_count.assign(pixel_count, 0u);
    }

    void loadTurboLUT() {
        if (turbo_lut_loaded) return;
        std::string path = std::string(RENDERER_SOURCE_DIR) + "/assets/turbo_colormap.png";
        int w, h, ch;
        unsigned char* img = stbi_load(path.c_str(), &w, &h, &ch, 3);
        if (img && w == 256) {
            memcpy(turbo_lut, img, 256 * 3);
            turbo_lut_loaded = true;
            stbi_image_free(img);
        } else {
            if (img) stbi_image_free(img);
            std::cerr << "Warning: failed to load turbo colormap from " << path
                      << ", using fallback grayscale" << std::endl;
            // Fallback: grayscale ramp
            for (int i = 0; i < 256; ++i) {
                turbo_lut[i][0] = turbo_lut[i][1] = turbo_lut[i][2] = static_cast<unsigned char>(i);
            }
            turbo_lut_loaded = true;
        }
    }

    void turboColor(float t, unsigned char& r, unsigned char& g, unsigned char& b) {
        if (!turbo_lut_loaded) loadTurboLUT();
        const int idx = std::clamp(static_cast<int>(t * 255.0f), 0, 255);
        r = turbo_lut[idx][0];
        g = turbo_lut[idx][1];
        b = turbo_lut[idx][2];
    }

    bool shouldDisplayRayBudgetDiagnostics() const {
        return ray_budget_diagnostics_view_enabled &&
               launchParams.enableRayBudgeting &&
               d_ray_budget_ray_count &&
               h_display_framebuffer &&
               current_render_resolution.x > 0 &&
               current_render_resolution.y > 0 &&
               current_display_resolution.x > 0 &&
               current_display_resolution.y > 0;
    }

    void updateRayBudgetDiagnosticsDisplay() {
        if (!shouldDisplayRayBudgetDiagnostics()) {
            ray_budget_diagnostics_stats.valid = false;
            return;
        }

        const size_t pixel_count = static_cast<size_t>(current_render_resolution.x) * current_render_resolution.y;
        if (h_ray_budget_ray_count.size() != pixel_count) {
            h_ray_budget_ray_count.resize(pixel_count);
        }

        CUDA_CHECK(cudaMemcpy(h_ray_budget_ray_count.data(), d_ray_budget_ray_count,
                              pixel_count * sizeof(unsigned int), cudaMemcpyDeviceToHost));

        unsigned int min_count = std::numeric_limits<unsigned int>::max();
        unsigned int max_count = 0;
        for (unsigned int count : h_ray_budget_ray_count) {
            min_count = std::min(min_count, count);
            max_count = std::max(max_count, count);
        }
        if (min_count == std::numeric_limits<unsigned int>::max()) {
            min_count = 0;
        }

        ray_budget_diagnostics_stats.valid = true;
        ray_budget_diagnostics_stats.sourceResolution = current_render_resolution;
        ray_budget_diagnostics_stats.minRayCount = min_count;
        ray_budget_diagnostics_stats.maxRayCount = max_count;

        const unsigned int src_w = current_render_resolution.x;
        const unsigned int src_h = current_render_resolution.y;
        const unsigned int dst_w = current_display_resolution.x;
        const unsigned int dst_h = current_display_resolution.y;
        const float inv_max = (max_count > 0) ? (1.0f / static_cast<float>(max_count)) : 0.0f;

        for (unsigned int y = 0; y < dst_h; ++y) {
            const unsigned int src_y = std::min(static_cast<unsigned int>((static_cast<unsigned long long>(y) * src_h) / dst_h), src_h - 1u);
            for (unsigned int x = 0; x < dst_w; ++x) {
                const unsigned int src_x = std::min(static_cast<unsigned int>((static_cast<unsigned long long>(x) * src_w) / dst_w), src_w - 1u);
                const unsigned int count = h_ray_budget_ray_count[src_y * src_w + src_x];
                const size_t idx = (static_cast<size_t>(y) * dst_w + x) * 4u;
                turboColor(static_cast<float>(count) * inv_max,
                           h_display_framebuffer[idx + 0],
                           h_display_framebuffer[idx + 1],
                           h_display_framebuffer[idx + 2]);
                h_display_framebuffer[idx + 3] = 255u;
            }
        }
    }
#endif
    
    void ensureSurfaceHitBuffer() {
        const size_t pixel_count =
            static_cast<size_t>(current_render_resolution.x) * current_render_resolution.y;

        if (!launchParams.surfaceScene || pixel_count == 0) {
            if (d_surface_hit_buffer) {
                CUDA_CHECK(cudaFree(d_surface_hit_buffer));
                d_surface_hit_buffer = nullptr;
            }
            launchParams.surfHitBuffer = nullptr;
            return;
        }

        if (!d_surface_hit_buffer) {
            const size_t bytes = pixel_count * sizeof(float4);
            CUDA_CHECK(cudaMalloc(&d_surface_hit_buffer, bytes));
            CUDA_CHECK(cudaMemset(d_surface_hit_buffer, 0xff, bytes));
        }
        launchParams.surfHitBuffer = d_surface_hit_buffer;
    }

    // Allocate or reallocate framebuffers only if size changed
    void ensureFramebuffers(uint2 renderRes, uint2 displayRes) {
        {   size_t f=0,t=0; cudaMemGetInfo(&f,&t);
            printf("[Mem probe] ensureFramebuffers enter:        %.1f MiB\n",(t-f)/(1024.f*1024.f)); }
        bool render_changed = (renderRes.x != current_render_resolution.x || 
                              renderRes.y != current_render_resolution.y);
        bool display_changed = (displayRes.x != current_display_resolution.x || 
                               displayRes.y != current_display_resolution.y);
        
        // Calculate required sizes (RGBA = 4 bytes per pixel, or 16 bytes for float4)
        size_t new_render_size = static_cast<size_t>(renderRes.x) * renderRes.y * 4;
        size_t new_display_size = static_cast<size_t>(displayRes.x) * displayRes.y * 4;
        size_t new_accum_size = static_cast<size_t>(renderRes.x) * renderRes.y * sizeof(float4);
        
        // Reallocate render framebuffer if needed
        if (render_changed) {
            if (d_render_framebuffer) {
                std::cout << "  Freeing old render framebuffer" << std::endl;
                CUDA_CHECK(cudaFree(d_render_framebuffer));
                d_render_framebuffer = nullptr;
            }
            std::cout << "  Allocating render framebuffer: " << new_render_size << " bytes" << std::endl;
            CUDA_CHECK(cudaMalloc(&d_render_framebuffer, new_render_size));
            current_render_resolution = renderRes;
            render_framebuffer_size = new_render_size;
            
            std::cout << "Allocated render framebuffer: " << renderRes.x << "x" << renderRes.y 
                      << " (" << (new_render_size / 1024.0 / 1024.0) << " MB)" << std::endl;
        }
        
        // Reallocate accumulation buffer if render resolution changed
        if (render_changed) {
            if (d_accumulation_buffer) {
                CUDA_CHECK(cudaFree(d_accumulation_buffer));
                d_accumulation_buffer = nullptr;
            }
            CUDA_CHECK(cudaMalloc(&d_accumulation_buffer, new_accum_size));
            CUDA_CHECK(cudaMemset(d_accumulation_buffer, 0, new_accum_size));
            launchParams.accumBuffer = d_accumulation_buffer;

            // Allocate accumulation back-buffer for reprojection (only when enabled)
            if (d_accumulation_buffer_back) {
                CUDA_CHECK(cudaFree(d_accumulation_buffer_back));
                d_accumulation_buffer_back = nullptr;
            }
            if (launchParams.enableReprojection) {
                CUDA_CHECK(cudaMalloc(&d_accumulation_buffer_back, new_accum_size));
                CUDA_CHECK(cudaMemset(d_accumulation_buffer_back, 0, new_accum_size));
            }

            // Allocate ray budget buffer (1 byte per pixel)
            if (d_ray_budget_buffer) {
                CUDA_CHECK(cudaFree(d_ray_budget_buffer));
                d_ray_budget_buffer = nullptr;
            }
            size_t budget_size = static_cast<size_t>(renderRes.x) * renderRes.y;
            CUDA_CHECK(cudaMalloc(&d_ray_budget_buffer, budget_size));
            CUDA_CHECK(cudaMemset(d_ray_budget_buffer, 0, budget_size));
            launchParams.rayBudgetBuffer = d_ray_budget_buffer;

            // Back-buffer for skip reprojection (same size)
            if (d_ray_budget_buffer_back) {
                CUDA_CHECK(cudaFree(d_ray_budget_buffer_back));
                d_ray_budget_buffer_back = nullptr;
            }
            CUDA_CHECK(cudaMalloc(&d_ray_budget_buffer_back, budget_size));
            CUDA_CHECK(cudaMemset(d_ray_budget_buffer_back, 0, budget_size));

            // Allocate ray budget divergence buffer (1 float per pixel)
            if (d_ray_budget_divergence) {
                CUDA_CHECK(cudaFree(d_ray_budget_divergence));
                d_ray_budget_divergence = nullptr;
            }
            CUDA_CHECK(cudaMalloc(&d_ray_budget_divergence, budget_size * sizeof(float)));
            CUDA_CHECK(cudaMemset(d_ray_budget_divergence, 0, budget_size * sizeof(float)));
            launchParams.rayBudgetDivergenceBuffer = d_ray_budget_divergence;

            // Back-buffer for budget reprojection (same size)
            if (d_ray_budget_divergence_back) {
                CUDA_CHECK(cudaFree(d_ray_budget_divergence_back));
                d_ray_budget_divergence_back = nullptr;
            }
            CUDA_CHECK(cudaMalloc(&d_ray_budget_divergence_back, budget_size * sizeof(float)));
            CUDA_CHECK(cudaMemset(d_ray_budget_divergence_back, 0, budget_size * sizeof(float)));

            // Allocate ray budget divergence histogram (256 bins)
            if (d_ray_budget_histogram) {
                CUDA_CHECK(cudaFree(d_ray_budget_histogram));
                d_ray_budget_histogram = nullptr;
            }
            CUDA_CHECK(cudaMalloc(&d_ray_budget_histogram, 256 * sizeof(unsigned int)));
            CUDA_CHECK(cudaMemset(d_ray_budget_histogram, 0, 256 * sizeof(unsigned int)));
            launchParams.rayBudgetHistogram = d_ray_budget_histogram;
            memset(h_ray_budget_histogram, 0, sizeof(h_ray_budget_histogram));

            // Allocate divergence CDF lookup (256 floats) used by weighted/quantile STBN modes.
            if (d_ray_budget_cdf) {
                CUDA_CHECK(cudaFree(d_ray_budget_cdf));
                d_ray_budget_cdf = nullptr;
            }
            CUDA_CHECK(cudaMalloc(&d_ray_budget_cdf, 256 * sizeof(float)));
            for (int i = 0; i < 256; ++i) h_ray_budget_cdf[i] = (float)(i + 1) * (1.0f / 256.0f);
            CUDA_CHECK(cudaMemcpy(d_ray_budget_cdf, h_ray_budget_cdf, 256 * sizeof(float), cudaMemcpyHostToDevice));
            launchParams.rayBudgetDivergenceCDF = d_ray_budget_cdf;

#ifdef VIZINR_ENABLE_RAY_BUDGET_DIAGNOSTICS
            if (d_ray_budget_ray_count) {
                CUDA_CHECK(cudaFree(d_ray_budget_ray_count));
                d_ray_budget_ray_count = nullptr;
            }
            CUDA_CHECK(cudaMalloc(&d_ray_budget_ray_count, budget_size * sizeof(unsigned int)));
            CUDA_CHECK(cudaMemset(d_ray_budget_ray_count, 0, budget_size * sizeof(unsigned int)));
            launchParams.rayBudgetRayCountBuffer = d_ray_budget_ray_count;
            h_ray_budget_ray_count.assign(budget_size, 0u);
            ray_budget_diagnostics_stats = {};
            ray_budget_diagnostics_stats.sourceResolution = renderRes;
#endif

            // Allocate STBN per-pixel sample counter (colors stored in accumBuffer)
            if (d_stbn_sample_count) {
                CUDA_CHECK(cudaFree(d_stbn_sample_count));
                d_stbn_sample_count = nullptr;
            }
            size_t npix = static_cast<size_t>(renderRes.x) * renderRes.y;
            CUDA_CHECK(cudaMalloc(&d_stbn_sample_count, npix * sizeof(int)));
            CUDA_CHECK(cudaMemset(d_stbn_sample_count, 0, npix * sizeof(int)));
            launchParams.stbnSampleCount = d_stbn_sample_count;

            // Allocate temporal reprojection world-position buffer (float4 per pixel)
            if (d_reproj_world_pos) {
                CUDA_CHECK(cudaFree(d_reproj_world_pos));
                d_reproj_world_pos = nullptr;
            }
            CUDA_CHECK(cudaMalloc(&d_reproj_world_pos, npix * sizeof(float4)));
            CUDA_CHECK(cudaMemset(d_reproj_world_pos, 0, npix * sizeof(float4)));
            launchParams.reprojWorldPos = d_reproj_world_pos;

            if (d_surface_hit_buffer) {
                CUDA_CHECK(cudaFree(d_surface_hit_buffer));
                d_surface_hit_buffer = nullptr;
            }
            launchParams.surfHitBuffer = nullptr;

            // Reallocate wavefront tracking buffers
            if (wavefrontBuffers) {
                delete wavefrontBuffers;
                wavefrontBuffers = nullptr;
            }
            wavefrontBuffers = new WavefrontBuffers();
            int num_pixels = renderRes.x * renderRes.y;
            int wavefront_capacity = std::max(num_pixels, DEFAULT_BATCH_CAPACITY);
            wavefrontBuffers->allocate(num_pixels, wavefront_capacity);
            // Note: Global cache is allocated once in constructor and reused across frames
            std::cout << "Allocated wavefront tracking buffers for " << num_pixels
                      << " pixels (capacity: " << wavefront_capacity << " samples)" << std::endl;
            ensureSurfaceHitBuffer();
            {   size_t f=0,t=0; cudaMemGetInfo(&f,&t);
                printf("[Mem probe] after wavefront+reproj alloc:    %.1f MiB\n",(t-f)/(1024.f*1024.f)); }
        }
        
        // Reallocate display framebuffer if needed
        if (display_changed) {
            if (d_display_framebuffer) {
                std::cout << "  Freeing old display framebuffer" << std::endl;
                CUDA_CHECK(cudaFree(d_display_framebuffer));
                d_display_framebuffer = nullptr;
            }
            if (h_display_framebuffer) {
                std::cout << "  Freeing old host framebuffer" << std::endl;
                CUDA_CHECK(cudaFreeHost(h_display_framebuffer));
                h_display_framebuffer = nullptr;
            }
            
            // Use cudaMalloc for device memory (global memory accessible by all threads)
            std::cout << "  Allocating display framebuffer: " << new_display_size << " bytes" << std::endl;
            CUDA_CHECK(cudaMalloc(&d_display_framebuffer, new_display_size));
            
            // Use cudaMallocHost for pinned host memory (faster DMA transfers)
            std::cout << "  Allocating host framebuffer: " << new_display_size << " bytes" << std::endl;
            CUDA_CHECK(cudaMallocHost(&h_display_framebuffer, new_display_size));
            
            current_display_resolution = displayRes;
            display_framebuffer_size = new_display_size;
        }
        {   size_t f=0,t=0; cudaMemGetInfo(&f,&t);
            printf("[Mem probe] ensureFramebuffers exit:         %.1f MiB\n",(t-f)/(1024.f*1024.f)); }
    }

    void initializeMacrocellGrid(void* d_model, bool useBatchedModel, bool isSirenModel = false,
                                 bool isCoordNetModel = false) {
        {   size_t f=0,t=0; cudaMemGetInfo(&f,&t);
            printf("[Mem probe] before macrocellGrid init:       %.1f MiB\n",(t-f)/(1024.f*1024.f)); }
        // Get bounds from device
        AABox<float3> h_bounds;
        CUDA_CHECK(cudaMemcpy(&h_bounds, launchParams.inrBounds, sizeof(AABox<float3>), cudaMemcpyDeviceToHost));

        std::cout << "Initializing macrocell grid..." << std::endl;
        std::cout << "  Spatial dimensions: " << macrocellGridDims.x << " x "
                  << macrocellGridDims.y << " x " << macrocellGridDims.z << std::endl;

        if (numTemporalGrids > 1) {
            std::cout << "  Temporal grids: " << numTemporalGrids << std::endl;
            std::cout << "  Time range: [" << temporalRange.x << ", " << temporalRange.y << "]" << std::endl;
        }

        auto t_grid_start = std::chrono::steady_clock::now();

        // Allocate unified macrocell grid (handles both single and temporal modes)
        launchParams.macrocellGrid = renderer::launch::macrocell::allocate_macrocell_grid(
            macrocellGridDims, h_bounds.min, h_bounds.max,
            numTemporalGrids, temporalRange
        );

        // Compute grids (temporal or single based on numTemporalGrids)
        renderer::launch::macrocell::launch_compute_macrocells(
            launchParams.macrocellGrid, d_model, useBatchedModel, 0.0f, isSirenModel, isCoordNetModel);

        lastTimeStep = temporalRange.x;

        auto t_grid_end = std::chrono::steady_clock::now();
        std::cout << "Macrocell grid initialized successfully! ("
                  << std::chrono::duration<float, std::milli>(t_grid_end - t_grid_start).count()
                  << " ms)" << std::endl;

        {   size_t f=0,t=0; cudaMemGetInfo(&f,&t);
            printf("[Mem probe] after macrocellGrid init:        %.1f MiB\n",(t-f)/(1024.f*1024.f)); }
        // Mark majorants for update after transfer function is initialized
        majorants_need_update = true;

        // Start ghost cycle immediately on startup (burst mode — all at once)
        if (ghost_passes_enabled) {
            ghost_cycle_active = true;
            ghost_burst_mode = true;
            ghost_current_spike = 0;
            ghost_current_frame = 0;
        }
    }
    
    void updateMacrocellMajorants() {
        if (!majorants_need_update) {
            return;
        }

        if (!launchParams.macrocellGrid) {
            return;
        }

        auto t_maj_start = std::chrono::steady_clock::now();

        // Copy transfer function from device to host
        CUDA_CHECK(cudaMemcpy(h_transferFunction, launchParams.transferFunction,
                             sizeof(TransferFunction), cudaMemcpyDeviceToHost));

        // Update majorants (unified call works for both single and temporal modes)
        renderer::launch::macrocell::launch_update_majorants(launchParams.macrocellGrid, h_transferFunction);

        // Reset correction counter since majorants are now up-to-date
        renderer::launch::macrocell::launch_reset_correction_count(launchParams.macrocellGrid);

        auto t_maj_end = std::chrono::steady_clock::now();
        std::cout << "[Timing] Majorant update: "
                  << std::chrono::duration<float, std::milli>(t_maj_end - t_maj_start).count()
                  << " ms" << std::endl;

        majorants_need_update = false;
    }
    
    void allocateLazyCache(int sizeMB, float3 boundsMin, float3 boundsMax) {
        // Free existing lazy cache if any
        if (d_lazy_surface) {
            CUDA_CHECK(cudaDestroySurfaceObject(d_lazy_surface));
            d_lazy_surface = 0;
        }
        if (d_lazy_array) {
            CUDA_CHECK(cudaFreeArray(d_lazy_array));
            d_lazy_array = nullptr;
        }
        if (d_lazy_cache) {
            CUDA_CHECK(cudaFree(d_lazy_cache));
            d_lazy_cache = nullptr;
        }
        
        // Calculate total bytes available
        const size_t bytes = static_cast<size_t>(sizeMB) * 1024 * 1024;
        
        // Calculate cubic dimension that fits in the memory
        // Each voxel is a float (4 bytes)
        const size_t voxels = bytes / sizeof(float);
        const size_t dimSize = static_cast<size_t>(cbrt(static_cast<double>(voxels)));
        
        // Ensure dimension is at least 2
        const size_t finalDim = std::max(static_cast<size_t>(2), dimSize);
        lazy_cache_dims = make_uint3(
            static_cast<unsigned int>(finalDim),
            static_cast<unsigned int>(finalDim),
            static_cast<unsigned int>(finalDim)
        );
        
        // Create 3D CUDA array for surface memory
        cudaChannelFormatDesc channelDesc = cudaCreateChannelDesc<float>();
        cudaExtent extent = make_cudaExtent(lazy_cache_dims.x, lazy_cache_dims.y, lazy_cache_dims.z);
        
        CUDA_CHECK(cudaMalloc3DArray(&d_lazy_array, &channelDesc, extent, cudaArraySurfaceLoadStore));
        
        // Initialize the array with NaN values
        // We need to create a host buffer, fill with NaN, then copy
        const size_t totalVoxels = static_cast<size_t>(lazy_cache_dims.x) * 
                                    lazy_cache_dims.y * lazy_cache_dims.z;
        const size_t arrayBytes = totalVoxels * sizeof(float);
        
        float* h_init_data = new float[totalVoxels];
        const float nan_val = std::nanf("");
        for (size_t i = 0; i < totalVoxels; i++) {
            h_init_data[i] = nan_val;
        }
        
        // Copy initialization data to 3D array
        cudaMemcpy3DParms copyParams = {0};
        copyParams.srcPtr = make_cudaPitchedPtr(h_init_data, 
                                                 lazy_cache_dims.x * sizeof(float),
                                                 lazy_cache_dims.x, 
                                                 lazy_cache_dims.y);
        copyParams.dstArray = d_lazy_array;
        copyParams.extent = extent;
        copyParams.kind = cudaMemcpyHostToDevice;
        CUDA_CHECK(cudaMemcpy3D(&copyParams));
        
        delete[] h_init_data;
        
        // Create surface object
        cudaResourceDesc resDesc;
        memset(&resDesc, 0, sizeof(resDesc));
        resDesc.resType = cudaResourceTypeArray;
        resDesc.res.array.array = d_lazy_array;
        
        CUDA_CHECK(cudaCreateSurfaceObject(&d_lazy_surface, &resDesc));
        
        // Allocate and initialize the CacheMem struct on device
        CUDA_CHECK(cudaMalloc(&d_lazy_cache, sizeof(CacheMem)));
        
        // Initialize on host then copy to device
        CacheMem h_lazy_cache;
        h_lazy_cache.cache = d_lazy_surface;
        h_lazy_cache.dims = lazy_cache_dims;
        h_lazy_cache.bounds_min = boundsMin;
        h_lazy_cache.bounds_max = boundsMax;
        
        CUDA_CHECK(cudaMemcpy(d_lazy_cache, &h_lazy_cache, sizeof(CacheMem), cudaMemcpyHostToDevice));
        
        // Update launch params
        launchParams.surfaceCache = d_lazy_cache;
        cache_size_mb = sizeMB;
        
        std::cout << "Allocated lazy cache: " << lazy_cache_dims.x << "x" 
                  << lazy_cache_dims.y << "x" << lazy_cache_dims.z 
                  << " (" << sizeMB << " MB, " << totalVoxels << " voxels)" << std::endl;
    }
    
    void clearLazyCache() {
        if (!d_lazy_surface || lazy_cache_dims.x == 0) {
            return;
        }
        
        // Use GPU kernel to clear cache (much faster than host copy)
        renderer::launch::cache::launch_clear_lazy_cache(d_lazy_surface, lazy_cache_dims);
    }
    
    void allocateTemporalCache(int sizeMB, float3 boundsMin, float3 boundsMax, float sensitivity) {
        // Free existing temporal cache if any
        if (d_temporal_surface) {
            CUDA_CHECK(cudaDestroySurfaceObject(d_temporal_surface));
            d_temporal_surface = 0;
        }
        if (d_temporal_array) {
            CUDA_CHECK(cudaFreeArray(d_temporal_array));
            d_temporal_array = nullptr;
        }
        if (d_temporal_cache) {
            CUDA_CHECK(cudaFree(d_temporal_cache));
            d_temporal_cache = nullptr;
        }
        
        // Calculate total bytes available
        const size_t bytes = static_cast<size_t>(sizeMB) * 1024 * 1024;
        
        // Calculate cubic dimension that fits in the memory
        // Each voxel is a float2 (8 bytes): value + time
        const size_t voxels = bytes / sizeof(float2);
        const size_t dimSize = static_cast<size_t>(cbrt(static_cast<double>(voxels)));
        
        // Ensure dimension is at least 2
        const size_t finalDim = std::max(static_cast<size_t>(2), dimSize);
        temporal_cache_dims = make_uint3(
            static_cast<unsigned int>(finalDim),
            static_cast<unsigned int>(finalDim),
            static_cast<unsigned int>(finalDim)
        );
        
        // Create 3D CUDA array for surface memory (float2 format)
        cudaChannelFormatDesc channelDesc = cudaCreateChannelDesc<float2>();
        cudaExtent extent = make_cudaExtent(temporal_cache_dims.x, temporal_cache_dims.y, temporal_cache_dims.z);
        
        CUDA_CHECK(cudaMalloc3DArray(&d_temporal_array, &channelDesc, extent, cudaArraySurfaceLoadStore));
        
        // Initialize the array with NaN values (NaN in x = uncached)
        const size_t totalVoxels = static_cast<size_t>(temporal_cache_dims.x) * 
                                    temporal_cache_dims.y * temporal_cache_dims.z;
        
        float2* h_init_data = new float2[totalVoxels];
        const float nan_val = std::nanf("");
        for (size_t i = 0; i < totalVoxels; i++) {
            h_init_data[i] = make_float2(nan_val, 0.0f);
        }
        
        // Copy initialization data to 3D array
        cudaMemcpy3DParms copyParams = {0};
        copyParams.srcPtr = make_cudaPitchedPtr(h_init_data, 
                                                 temporal_cache_dims.x * sizeof(float2),
                                                 temporal_cache_dims.x, 
                                                 temporal_cache_dims.y);
        copyParams.dstArray = d_temporal_array;
        copyParams.extent = extent;
        copyParams.kind = cudaMemcpyHostToDevice;
        CUDA_CHECK(cudaMemcpy3D(&copyParams));
        
        delete[] h_init_data;
        
        // Create surface object
        cudaResourceDesc resDesc;
        memset(&resDesc, 0, sizeof(resDesc));
        resDesc.resType = cudaResourceTypeArray;
        resDesc.res.array.array = d_temporal_array;
        
        CUDA_CHECK(cudaCreateSurfaceObject(&d_temporal_surface, &resDesc));
        
        // Allocate and initialize the TemporalCacheMem struct on device
        CUDA_CHECK(cudaMalloc(&d_temporal_cache, sizeof(TemporalCacheMem)));
        
        // Initialize on host then copy to device
        TemporalCacheMem h_temporal_cache;
        h_temporal_cache.cache = d_temporal_surface;
        h_temporal_cache.dims = temporal_cache_dims;
        h_temporal_cache.bounds_min = boundsMin;
        h_temporal_cache.bounds_max = boundsMax;
        h_temporal_cache.temporal_sensitivity = sensitivity;
        
        CUDA_CHECK(cudaMemcpy(d_temporal_cache, &h_temporal_cache, sizeof(TemporalCacheMem), cudaMemcpyHostToDevice));
        
        // Update launch params
        launchParams.temporalCache = d_temporal_cache;
        launchParams.temporalSensitivity = sensitivity;
        temporal_sensitivity = sensitivity;
        cache_size_mb = sizeMB;
        
        std::cout << "Allocated temporal cache: " << temporal_cache_dims.x << "x" 
                  << temporal_cache_dims.y << "x" << temporal_cache_dims.z 
                  << " (" << sizeMB << " MB, " << totalVoxels << " voxels)"
                  << " sensitivity=" << sensitivity << std::endl;
    }
    
    void clearTemporalCache() {
        if (!d_temporal_surface || temporal_cache_dims.x == 0) {
            return;
        }
        
        // Use GPU kernel to clear cache
        renderer::launch::cache::launch_clear_temporal_cache(d_temporal_surface, temporal_cache_dims);
    }
    
    void allocateAccumulationCache(int sizeMB, float3 boundsMin, float3 boundsMax, float accum_prob) {
        // Free existing accumulation cache if any
        if (d_accum_value_surface) {
            CUDA_CHECK(cudaDestroySurfaceObject(d_accum_value_surface));
            d_accum_value_surface = 0;
        }
        if (d_accum_counter_surface) {
            CUDA_CHECK(cudaDestroySurfaceObject(d_accum_counter_surface));
            d_accum_counter_surface = 0;
        }
        if (d_accum_value_array) {
            CUDA_CHECK(cudaFreeArray(d_accum_value_array));
            d_accum_value_array = nullptr;
        }
        if (d_accum_counter_array) {
            CUDA_CHECK(cudaFreeArray(d_accum_counter_array));
            d_accum_counter_array = nullptr;
        }
        if (d_accumulation_cache) {
            CUDA_CHECK(cudaFree(d_accumulation_cache));
            d_accumulation_cache = nullptr;
        }
        
        // Calculate total bytes available (split between two surfaces)
        const size_t bytes_total = static_cast<size_t>(sizeMB) * 1024 * 1024;
        
        // Split memory: 50% for values (float), 50% for counters (uint)
        const size_t bytes_per_surface = bytes_total / 2;
        
        // Calculate cubic dimension that fits in the memory
        // Value surface: each voxel is a float (4 bytes)
        const size_t value_voxels = bytes_per_surface / sizeof(float);
        const size_t dimSize = static_cast<size_t>(cbrt(static_cast<double>(value_voxels)));
        
        // Ensure dimension is at least 2
        const size_t finalDim = std::max(static_cast<size_t>(2), dimSize);
        accum_cache_dims = make_uint3(
            static_cast<unsigned int>(finalDim),
            static_cast<unsigned int>(finalDim),
            static_cast<unsigned int>(finalDim)
        );
        
        // Create 3D CUDA arrays for surface memory
        cudaChannelFormatDesc float_desc = cudaCreateChannelDesc<float>();
        cudaChannelFormatDesc uint_desc = cudaCreateChannelDesc<unsigned int>();
        cudaExtent extent = make_cudaExtent(accum_cache_dims.x, accum_cache_dims.y, accum_cache_dims.z);
        
        CUDA_CHECK(cudaMalloc3DArray(&d_accum_value_array, &float_desc, extent, cudaArraySurfaceLoadStore));
        CUDA_CHECK(cudaMalloc3DArray(&d_accum_counter_array, &uint_desc, extent, cudaArraySurfaceLoadStore));
        
        // Initialize value array with 0.0f (no accumulation yet)
        const size_t totalVoxels = static_cast<size_t>(accum_cache_dims.x) * 
                                    accum_cache_dims.y * accum_cache_dims.z;
        
        float* h_init_values = new float[totalVoxels];
        for (size_t i = 0; i < totalVoxels; i++) {
            h_init_values[i] = 0.0f;
        }
        
        cudaMemcpy3DParms valueParams = {0};
        valueParams.srcPtr = make_cudaPitchedPtr(h_init_values, 
                                                 accum_cache_dims.x * sizeof(float),
                                                 accum_cache_dims.x, 
                                                 accum_cache_dims.y);
        valueParams.dstArray = d_accum_value_array;
        valueParams.extent = extent;
        valueParams.kind = cudaMemcpyHostToDevice;
        CUDA_CHECK(cudaMemcpy3D(&valueParams));
        
        delete[] h_init_values;
        
        // Initialize counter array with 0u
        unsigned int* h_init_counters = new unsigned int[totalVoxels];
        for (size_t i = 0; i < totalVoxels; i++) {
            h_init_counters[i] = 0u;
        }
        
        cudaMemcpy3DParms counterParams = {0};
        counterParams.srcPtr = make_cudaPitchedPtr(h_init_counters, 
                                                   accum_cache_dims.x * sizeof(unsigned int),
                                                   accum_cache_dims.x, 
                                                   accum_cache_dims.y);
        counterParams.dstArray = d_accum_counter_array;
        counterParams.extent = extent;
        counterParams.kind = cudaMemcpyHostToDevice;
        CUDA_CHECK(cudaMemcpy3D(&counterParams));
        
        delete[] h_init_counters;
        
        // Create surface objects
        cudaResourceDesc valueResDesc;
        memset(&valueResDesc, 0, sizeof(valueResDesc));
        valueResDesc.resType = cudaResourceTypeArray;
        valueResDesc.res.array.array = d_accum_value_array;
        
        cudaResourceDesc counterResDesc;
        memset(&counterResDesc, 0, sizeof(counterResDesc));
        counterResDesc.resType = cudaResourceTypeArray;
        counterResDesc.res.array.array = d_accum_counter_array;
        
        CUDA_CHECK(cudaCreateSurfaceObject(&d_accum_value_surface, &valueResDesc));
        CUDA_CHECK(cudaCreateSurfaceObject(&d_accum_counter_surface, &counterResDesc));
        
        // Allocate and initialize the AccumulationCacheMem struct on device
        CUDA_CHECK(cudaMalloc(&d_accumulation_cache, sizeof(AccumulationCacheMem)));
        
        // Initialize on host then copy to device
        AccumulationCacheMem h_accum_cache;
        h_accum_cache.value_cache = d_accum_value_surface;
        h_accum_cache.counter_cache = d_accum_counter_surface;
        h_accum_cache.dims = accum_cache_dims;
        h_accum_cache.bounds_min = boundsMin;
        h_accum_cache.bounds_max = boundsMax;
        h_accum_cache.accumulation_probability = accum_prob;
        
        CUDA_CHECK(cudaMemcpy(d_accumulation_cache, &h_accum_cache, sizeof(AccumulationCacheMem), cudaMemcpyHostToDevice));
        
        // Update launch params
        launchParams.accumulationCache = d_accumulation_cache;
        launchParams.accumulationProbability = accum_prob;
        accumulation_probability = accum_prob;
        cache_size_mb = sizeMB;
        
        std::cout << "Allocated accumulation cache: " << accum_cache_dims.x << "x" 
                  << accum_cache_dims.y << "x" << accum_cache_dims.z 
                  << " (" << sizeMB << " MB, " << totalVoxels << " voxels)"
                  << " probability=" << accum_prob << std::endl;
    }
    
    void clearAccumulationCache() {
        if (!d_accum_value_surface || !d_accum_counter_surface || accum_cache_dims.x == 0) {
            return;
        }

        // Reinitialize both surfaces to 0 using GPU kernels
        renderer::launch::cache::launch_clear_accumulation_cache(d_accum_value_surface, d_accum_counter_surface, accum_cache_dims);
    }

    void allocateReservoirCache(int sizeMB, float3 boundsMin, float3 boundsMax,
                                float refresh_prob, float max_m)
    {
        // Free existing reservoir cache if any
        if (d_reservoir_surface) {
            CUDA_CHECK(cudaDestroySurfaceObject(d_reservoir_surface));
            d_reservoir_surface = 0;
        }
        if (d_reservoir_array) {
            CUDA_CHECK(cudaFreeArray(d_reservoir_array));
            d_reservoir_array = nullptr;
        }
        if (d_reservoir_cache) {
            CUDA_CHECK(cudaFree(d_reservoir_cache));
            d_reservoir_cache = nullptr;
        }

        // Each voxel is float4 = 16 bytes
        const size_t bytes   = static_cast<size_t>(sizeMB) * 1024 * 1024;
        const size_t voxels  = bytes / sizeof(float4);
        const size_t dimSize = static_cast<size_t>(cbrt(static_cast<double>(voxels)));
        const size_t finalDim = std::max(static_cast<size_t>(2), dimSize);

        reservoir_cache_dims = make_uint3(
            static_cast<unsigned int>(finalDim),
            static_cast<unsigned int>(finalDim),
            static_cast<unsigned int>(finalDim)
        );

        // Create float4 3D CUDA array
        cudaChannelFormatDesc channelDesc = cudaCreateChannelDesc(32, 32, 32, 32, cudaChannelFormatKindFloat);
        cudaExtent extent = make_cudaExtent(reservoir_cache_dims.x, reservoir_cache_dims.y, reservoir_cache_dims.z);
        CUDA_CHECK(cudaMalloc3DArray(&d_reservoir_array, &channelDesc, extent, cudaArraySurfaceLoadStore));

        // Initialize to zero (M == 0 ------------------- empty reservoirs)
        const size_t totalVoxels = static_cast<size_t>(reservoir_cache_dims.x) *
                                    reservoir_cache_dims.y * reservoir_cache_dims.z;
        std::vector<float4> h_init(totalVoxels, make_float4(0.f, 0.f, 0.f, 0.f));

        cudaMemcpy3DParms copyParams = {0};
        copyParams.srcPtr  = make_cudaPitchedPtr(h_init.data(),
                                                  reservoir_cache_dims.x * sizeof(float4),
                                                  reservoir_cache_dims.x,
                                                  reservoir_cache_dims.y);
        copyParams.dstArray = d_reservoir_array;
        copyParams.extent   = extent;
        copyParams.kind     = cudaMemcpyHostToDevice;
        CUDA_CHECK(cudaMemcpy3D(&copyParams));

        // Create surface object
        cudaResourceDesc resDesc;
        memset(&resDesc, 0, sizeof(resDesc));
        resDesc.resType = cudaResourceTypeArray;
        resDesc.res.array.array = d_reservoir_array;
        CUDA_CHECK(cudaCreateSurfaceObject(&d_reservoir_surface, &resDesc));

        // Allocate and fill the ReservoirCacheMem descriptor on device
        CUDA_CHECK(cudaMalloc(&d_reservoir_cache, sizeof(ReservoirCacheMem)));

        ReservoirCacheMem h_res_cache;
        h_res_cache.cache                = d_reservoir_surface;
        h_res_cache.dims                 = reservoir_cache_dims;
        h_res_cache.bounds_min           = boundsMin;
        h_res_cache.bounds_max           = boundsMax;
        h_res_cache.refresh_probability  = refresh_prob;
        h_res_cache.max_M                = max_m;
        h_res_cache.time_epsilon         = reservoir_time_epsilon;
        CUDA_CHECK(cudaMemcpy(d_reservoir_cache, &h_res_cache, sizeof(ReservoirCacheMem), cudaMemcpyHostToDevice));

        // Update launch params
        launchParams.reservoirCache             = d_reservoir_cache;
        launchParams.reservoirRefreshProbability = refresh_prob;
        launchParams.reservoirMaxM               = max_m;
        cache_size_mb = sizeMB;

        std::cout << "Allocated ReSTIR reservoir cache: " << reservoir_cache_dims.x << "x"
                  << reservoir_cache_dims.y << "x" << reservoir_cache_dims.z
                  << " (" << sizeMB << " MB, " << totalVoxels << " voxels, "
                  << "refresh_prob=" << refresh_prob << ", max_M=" << max_m << ")" << std::endl;
    }

    void clearReservoirCache() {
        if (!d_reservoir_surface || reservoir_cache_dims.x == 0) return;
        renderer::launch::cache::launch_clear_reservoir_cache(d_reservoir_surface, reservoir_cache_dims);
    }

    void checkTimeStepChange(float currentTimeStep) {
        if (!launchParams.macrocellGrid) {
            return;
        }

        // Check if time changed significantly
        if (std::abs(currentTimeStep - lastTimeStep) > 1e-6f) {
            // printf("[GhostPass] timestep changed %.6f -> %.6f (numTemporalGrids=%u, ghostEnabled=%d)\n",
            //        lastTimeStep, currentTimeStep, numTemporalGrids, (int)ghost_passes_enabled);
            // Reset current grid to interpolated state at new time (only meaningful for temporal grids)
            if (numTemporalGrids > 1) {
                auto t_reset_start = std::chrono::steady_clock::now();
                renderer::launch::macrocell::launch_reset_to_time(launchParams.macrocellGrid, currentTimeStep);
                auto t_reset_end = std::chrono::steady_clock::now();
                std::cout << "[Timing] Grid reset-to-time (t=" << currentTimeStep << "): "
                          << std::chrono::duration<float, std::milli>(t_reset_end - t_reset_start).count()
                          << " ms" << std::endl;
            }
            lastTimeStep = currentTimeStep;
            majorants_need_update = true;
            if (ghost_passes_enabled) {
                // Cancel any active cycle and (re)start debounce timer
                ghost_cycle_active = false;
                ghost_debounce_waiting = true;
                ghost_last_change_time = std::chrono::steady_clock::now();
            }
        }
    }

    void checkGhostDebounce() {
        if (!ghost_debounce_waiting) return;
        double elapsed = std::chrono::duration<double>(
            std::chrono::steady_clock::now() - ghost_last_change_time).count();
        if (elapsed >= GHOST_DEBOUNCE_SECONDS) {
            ghost_debounce_waiting = false;
            ghost_cycle_active = true;
            ghost_current_spike = 0;
            ghost_current_frame = 0;
        }
    }

    // // ── DEBUG: save ghost frame + spike TF bar as PNG (to be removed) ──
    // void saveGhostDebugFrame(unsigned char* d_framebuffer, int w, int h,
    //                          const std::vector<float4>& spikeMap, int spike, int frame)
    // {
    //     size_t fbBytes = static_cast<size_t>(w) * h * 4;
    //     std::vector<unsigned char> fb(fbBytes);
    //     cudaMemcpy(fb.data(), d_framebuffer, fbBytes, cudaMemcpyDeviceToHost);
    //     constexpr int BAR_H = 32;
    //     int totalH = h + BAR_H;
    //     std::vector<unsigned char> img(static_cast<size_t>(w) * totalH * 4);
    //     memcpy(img.data(), fb.data(), fbBytes);
    //     int tfWidth = static_cast<int>(spikeMap.size());
    //     for (int y = 0; y < BAR_H; ++y) {
    //         for (int x = 0; x < w; ++x) {
    //             int bin = x * tfWidth / w;
    //             bin = std::min(bin, tfWidth - 1);
    //             float4 c = spikeMap[bin];
    //             bool checker = ((x / 4) + (y / 4)) & 1;
    //             float bg = checker ? 0.3f : 0.15f;
    //             float a = c.w;
    //             unsigned char r = static_cast<unsigned char>(std::min(255.0f, (c.x * a + bg * (1.0f - a)) * 255.0f));
    //             unsigned char g = static_cast<unsigned char>(std::min(255.0f, (c.y * a + bg * (1.0f - a)) * 255.0f));
    //             unsigned char b = static_cast<unsigned char>(std::min(255.0f, (c.z * a + bg * (1.0f - a)) * 255.0f));
    //             size_t off = (static_cast<size_t>(h + y) * w + x) * 4;
    //             img[off + 0] = r; img[off + 1] = g; img[off + 2] = b; img[off + 3] = 255;
    //         }
    //     }
    //     char filename[256];
    //     snprintf(filename, sizeof(filename), "ghost_spike%02d_f%d.png", spike, frame);
    //     stbi_write_png(filename, w, totalH, 4, img.data(), w * 4);
    //     printf("  [GhostDebug] saved %s (%dx%d)\n", filename, w, totalH);
    // }

    /**
     * @brief Step one ghost frame per call (interleaved with real renders).
     *
     * Each call renders a single ghost frame with the current spike TF,
     * then advances the (spike, frame) cursor.  When all spikes are done
     * the cycle ends.  The real TF majorants are restored before returning
     * so the subsequent real render uses correct extinction coefficients.
     */
    void stepGhostFrame(int renderWidth, int renderHeight, int modelType,
                        RenderStrategy strategy, WavefrontBuffers* wfBufs)
    {
        if (!ghost_cycle_active || !launchParams.macrocellGrid) return;

        // 75% resolution
        int ghostW = renderWidth  * 3 / 4;
        int ghostH = renderHeight * 3 / 4;
        size_t ghostFBSize = static_cast<size_t>(ghostW) * ghostH * 4;

        // Ensure ghost framebuffer
        if (!d_ghost_framebuffer ||
            ghost_framebuffer_resolution.x != (unsigned)ghostW ||
            ghost_framebuffer_resolution.y != (unsigned)ghostH)
        {
            if (d_ghost_framebuffer) CUDA_CHECK(cudaFree(d_ghost_framebuffer));
            CUDA_CHECK(cudaMalloc(&d_ghost_framebuffer, ghostFBSize));
            ghost_framebuffer_resolution = {(unsigned)ghostW, (unsigned)ghostH};
        }

        // ── Build spike TF when starting a new spike ──
        if (ghost_current_frame == 0) {
            TransferFunction realTF;
            CUDA_CHECK(cudaMemcpy(&realTF, launchParams.transferFunction,
                                  sizeof(TransferFunction), cudaMemcpyDeviceToHost));

            constexpr int TF_WIDTH = 256;
            float4 spikeMap[TF_WIDTH];
            const int P = ghost_pass_count;
            float center = (static_cast<float>(ghost_current_spike) + 0.5f) / static_cast<float>(P);
            float halfWidth = 1.0f / static_cast<float>(P);

            for (int i = 0; i < TF_WIDTH; ++i) {
                float t = (static_cast<float>(i) + 0.5f) / static_cast<float>(TF_WIDTH);
                float dist = std::abs(t - center);
                float alpha = (dist < halfWidth)
                    ? 0.5f * (1.0f + std::cos(3.14159265f * dist / halfWidth))
                    : 0.0f;
                spikeMap[i] = make_float4(1.0f, 1.0f, 1.0f, alpha);
            }

            TransferFunctionManager::update(h_ghost_tf, spikeMap, TF_WIDTH);
            h_ghost_tf.valueRange   = realTF.valueRange;
            h_ghost_tf.opacityScale = realTF.opacityScale;
            CUDA_CHECK(cudaMemcpy(d_ghost_tf, &h_ghost_tf,
                                  sizeof(TransferFunction), cudaMemcpyHostToDevice));
        }

        // ── Save & neutralize launchParams ──
        float4*         saved_accumBuffer     = launchParams.accumBuffer;
        bool            saved_enableAccum     = launchParams.enableAccumulation;
        unsigned char*  saved_budgetBuffer    = launchParams.rayBudgetBuffer;
        bool            saved_enableBudget    = launchParams.enableRayBudgeting;
        bool            saved_forceFullFrame  = launchParams.forceFullFrame;
        int             saved_cacheStrategy   = launchParams.cacheStrategy;
        float4*         saved_reprojWorldPos  = launchParams.reprojWorldPos;
        int*            saved_stbnSampleCount = launchParams.stbnSampleCount;
        unsigned char*  saved_stbnData        = launchParams.stbnData;
        TransferFunction* saved_tf            = launchParams.transferFunction;
        unsigned int    saved_accumID         = launchParams.accumID;
        unsigned int    saved_frameID         = launchParams.frameID;
        unsigned int    saved_rngSeed         = launchParams.rngSeed;
        float*          saved_divBuffer       = launchParams.rayBudgetDivergenceBuffer;
        bool            saved_pointLight      = launchParams.enablePointLight;
#ifdef VIZINR_ENABLE_RAY_BUDGET_DIAGNOSTICS
        unsigned int*   saved_rayCountBuffer  = launchParams.rayBudgetRayCountBuffer;
        launchParams.rayBudgetRayCountBuffer  = nullptr;
#endif

        launchParams.accumBuffer              = nullptr;
        launchParams.enableAccumulation       = false;
        launchParams.accumID                  = 0;
        launchParams.rayBudgetBuffer          = nullptr;
        launchParams.enableRayBudgeting       = false;
        launchParams.forceFullFrame           = true;
        launchParams.cacheStrategy            = 0;
        launchParams.reprojWorldPos           = nullptr;
        launchParams.stbnSampleCount          = nullptr;
        launchParams.stbnData                 = nullptr;
        launchParams.rayBudgetDivergenceBuffer = nullptr;
        launchParams.enablePointLight         = false;
        launchParams.transferFunction         = d_ghost_tf;

        // Majorants from spike TF
        renderer::launch::macrocell::launch_update_majorants(
            launchParams.macrocellGrid, &h_ghost_tf);

        // Unique frameID for this (spike, frame) pair
        constexpr unsigned int GHOST_FRAME_STRIDE = 7919u;
        unsigned int ghostFrameBase = saved_frameID + 100000u;
        launchParams.frameID = ghostFrameBase
            + static_cast<unsigned int>(ghost_current_spike) * GHOST_FRAME_STRIDE * ghost_frames_per_spike
            + static_cast<unsigned int>(ghost_current_frame) * GHOST_FRAME_STRIDE;
        launchParams.rngSeed = saved_rngSeed ^ (launchParams.frameID * 2654435761u);

        renderer::launch::core::upload_launch_params(&launchParams);

        // ── Dispatch one ghost render ──
        if ((strategy == RenderStrategy::WAVEFRONT_TRACKER ||
             strategy == RenderStrategy::MULTI_WAVEFRONT_TRACKER ||
             strategy == RenderStrategy::RT_WAVEFRONT_TRACKER) && wfBufs)
        {
            wfBufs->resetForNewFrame();
            if (strategy == RenderStrategy::MULTI_WAVEFRONT_TRACKER) {
                renderer::launch::wavefront::launch_multi_wavefront_tracking(
                    d_ghost_framebuffer, ghostW, ghostH,
                    launchParams.macrocellGrid, wfBufs, modelType, 0, false);
            } else {
                renderer::launch::wavefront::launch_wavefront_tracking(
                    d_ghost_framebuffer, ghostW, ghostH,
                    launchParams.macrocellGrid, wfBufs, modelType, 0, false);
            }
        } else {
            renderer::launch::standard::launch_render_2D(
                d_ghost_framebuffer, ghostW, ghostH,
                static_cast<int>(strategy), modelType, 0,
                launchParams.macrocellGrid);
        }

        // ── Restore launchParams ──
        launchParams.accumBuffer              = saved_accumBuffer;
        launchParams.enableAccumulation       = saved_enableAccum;
        launchParams.accumID                  = saved_accumID;
        launchParams.frameID                  = saved_frameID;
        launchParams.rngSeed                  = saved_rngSeed;
        launchParams.rayBudgetBuffer          = saved_budgetBuffer;
        launchParams.enableRayBudgeting       = saved_enableBudget;
        launchParams.forceFullFrame           = saved_forceFullFrame;
        launchParams.cacheStrategy            = saved_cacheStrategy;
        launchParams.reprojWorldPos           = saved_reprojWorldPos;
        launchParams.stbnSampleCount          = saved_stbnSampleCount;
        launchParams.stbnData                 = saved_stbnData;
        launchParams.transferFunction         = saved_tf;
        launchParams.rayBudgetDivergenceBuffer = saved_divBuffer;
        launchParams.enablePointLight         = saved_pointLight;
#ifdef VIZINR_ENABLE_RAY_BUDGET_DIAGNOSTICS
        launchParams.rayBudgetRayCountBuffer  = saved_rayCountBuffer;
#endif

        // Restore real TF majorants so the real render uses correct extinction
        renderer::launch::macrocell::launch_update_majorants(
            launchParams.macrocellGrid, h_transferFunction);
        renderer::launch::macrocell::launch_reset_correction_count(
            launchParams.macrocellGrid);

        // ── Advance state ──
        ghost_current_frame++;
        if (ghost_current_frame >= ghost_frames_per_spike) {
            ghost_current_frame = 0;
            ghost_current_spike++;
            if (ghost_current_spike >= ghost_pass_count) {
                ghost_cycle_active = false;
            }
        }
    }

    /**
     * @brief Load STBN textures from PNG files and upload to device memory.
     *
     * Each PNG is a single 128------------128 blue-noise texture (1 channel).
     * The textures provide temporal variation: the kernel cycles through
     * them using (tile_hash + frameID) % NUM_TEXTURES so that every pixel sees all NUM_TEXTURES
     * patterns over NUM_TEXTURES consecutive frames.
     *
     * Device layout: [tex_idx * 128*128 + y * 128 + x], tex_idx in [0..15].
     *
     * @param directory Path to the directory containing the STBN PNGs
     * @return true on success
     */
    bool loadSTBNTextures(const std::string& directory) {
        if (stbn_textures_loaded) return true;

        constexpr int NUM_TEXTURES = 32;
        constexpr int SPATIAL_RES = 128;
        constexpr size_t PER_TEX = SPATIAL_RES * SPATIAL_RES;  
        constexpr size_t TOTAL_SIZE = NUM_TEXTURES * PER_TEX;

        std::vector<unsigned char> h_stbn(TOTAL_SIZE);

        for (int t = 0; t < NUM_TEXTURES; ++t) {
            std::string path = directory + "/stbn_scalar_2Dx1Dx1D_128x128x64x1_" + std::to_string(t) + ".png";
            int w, h, ch;
            unsigned char* img = stbi_load(path.c_str(), &w, &h, &ch, 1);  // force 1 channel
            if (!img) {
                std::cerr << "STBN: failed to load texture " << t << ": " << path << std::endl;
                return false;
            }
            if (w != SPATIAL_RES || h != SPATIAL_RES) {
                std::cerr << "STBN: texture " << t << " size " << w << "x" << h
                          << " (expected " << SPATIAL_RES << "x" << SPATIAL_RES << ")" << std::endl;
                stbi_image_free(img);
                return false;
            }
            std::memcpy(h_stbn.data() + t * PER_TEX, img, PER_TEX);
            stbi_image_free(img);
        }

        // Upload to device
        if (d_stbn_data) {
            CUDA_CHECK(cudaFree(d_stbn_data));
            d_stbn_data = nullptr;
        }
        stbn_data_size = TOTAL_SIZE;
        CUDA_CHECK(cudaMalloc(&d_stbn_data, TOTAL_SIZE));
        CUDA_CHECK(cudaMemcpy(d_stbn_data, h_stbn.data(), TOTAL_SIZE, cudaMemcpyHostToDevice));

        launchParams.stbnData = d_stbn_data;
        launchParams.stbnTextureCount = NUM_TEXTURES;
        stbn_textures_loaded = true;

        std::cout << "STBN: loaded " << NUM_TEXTURES << " textures ("
                  << SPATIAL_RES << "x" << SPATIAL_RES
                  << "), " << (TOTAL_SIZE / 1024) << " KB" << std::endl;
        return true;
    }
};

Renderer::Renderer(RenderStrategy strategy, uint2 viewPortResolution, float renderScale):
      strategy_(strategy),
      viewPortResolution(viewPortResolution),
      frameResolution({
          static_cast<unsigned int>(viewPortResolution.x * std::clamp(renderScale, 1e-6f, 1.0f) + 0.5f),
          static_cast<unsigned int>(viewPortResolution.y * std::clamp(renderScale, 1e-6f, 1.0f) + 0.5f)
      }),
      camera(make_float3(0.0f, 0.0f, 5.0f),   // position
             make_float3(0.0f, 0.0f, 0.0f),    // gaze target
             make_float3(0.0f, 1.0f, 0.0f)),   // up vector
      pimpl_(std::make_unique<Impl>()) {
    
    // Log the selected strategy
    const char* strategy_name = "UNKNOWN";
    switch (strategy) {
        case RenderStrategy::RAY_MARCHER: strategy_name = "RAY MARCHER"; break;
        case RenderStrategy::DELTA_TRACKER: strategy_name = "DELTA TRACKER"; break;
        case RenderStrategy::MAJORANT_VISUALIZER: strategy_name = "MACROCELL VISUALIZER"; break;
        case RenderStrategy::WAVEFRONT_TRACKER: strategy_name = "WAVEFRONT D. TRACKING"; break;
        case RenderStrategy::MULTI_WAVEFRONT_TRACKER: strategy_name = "MULTI-WAVEFRONT D. TRACKING"; break;
        case RenderStrategy::RT_WAVEFRONT_TRACKER: strategy_name = "RT WAVEFRONT TRACKER"; break;
    }
    std::cout << "Renderer initialized with " << strategy_name << " strategy" << std::endl;

#ifdef ENABLE_OPTIX
    if (strategy == RenderStrategy::RT_WAVEFRONT_TRACKER) {
        pimpl_->optixTracker = std::make_unique<OptiXRTTracker>();
        pimpl_->optixTracker->initialize();
    }
#endif
    
    // Copy initial camera to device
    CUDA_CHECK(cudaMemcpy(pimpl_->launchParams.camera, &camera, sizeof(Camera), cudaMemcpyHostToDevice));
    // Initialize prevCamera to the same so first frame has no motion
    if (pimpl_->d_prev_camera) {
        CUDA_CHECK(cudaMemcpy(pimpl_->d_prev_camera, &camera, sizeof(Camera), cudaMemcpyHostToDevice));
    }
    
    // Allocate framebuffers
    resizeFramebuffers();
}

Renderer::~Renderer() = default;

void Renderer::resizeFramebuffers() {
    pimpl_->ensureFramebuffers(frameResolution, viewPortResolution);
}

void Renderer::render() {
    // Ensure framebuffers are allocated
    if (!pimpl_->d_render_framebuffer || !pimpl_->d_display_framebuffer) {
        std::cerr << "Error: Framebuffers not allocated" << std::endl;
        return;
    }
    
    // Copy parameters from host to device
    // Save current camera as prevCamera BEFORE uploading the new camera
    if (pimpl_->d_prev_camera) {
        CUDA_CHECK(cudaMemcpy(pimpl_->d_prev_camera, pimpl_->launchParams.camera,
                              sizeof(Camera), cudaMemcpyDeviceToDevice));
    }

    // Detect camera change — reset STBN sample counts so fresh samples
    // replace stale accumulated colors immediately (not diluted by old count).
    if (memcmp(&camera, &pimpl_->h_prev_camera, sizeof(Camera)) != 0) {
        pimpl_->resetAccumulation(/*cameraChanged=*/true);

        // Reproject the divergence buffer so variance-based budget modes
        // (0: var-thre, 2: var-stbn, 3: quant-stbn) keep valid priority
        // data during camera interaction instead of falling back to
        // uniform/zero.  A histogram is computed from the reprojected
        // divergence to bootstrap the threshold + quantile-STBN rates.
        // Upload the NEW camera first so the kernel can read it from constant memory.
        CUDA_CHECK(cudaMemcpy(pimpl_->launchParams.camera, &camera, sizeof(Camera), cudaMemcpyHostToDevice));
        renderer::launch::core::upload_launch_params(&pimpl_->launchParams);

        if (pimpl_->launchParams.enableRayBudgeting &&
            pimpl_->launchParams.enableReprojection &&
            pimpl_->d_reproj_world_pos &&
            pimpl_->d_ray_budget_divergence &&
            pimpl_->d_ray_budget_divergence_back &&
            pimpl_->d_ray_budget_buffer &&
            pimpl_->d_ray_budget_buffer_back)
        {
            int w = pimpl_->current_render_resolution.x;
            int h = pimpl_->current_render_resolution.y;
            renderer::launch::core::launch_reproj_budget(
                pimpl_->d_reproj_world_pos,
                pimpl_->d_ray_budget_divergence,
                pimpl_->d_ray_budget_divergence_back,
                pimpl_->d_ray_budget_buffer,
                pimpl_->d_ray_budget_buffer_back,
                w, h);

            // Swap front/back so the reprojected data is live
            std::swap(pimpl_->d_ray_budget_divergence,
                      pimpl_->d_ray_budget_divergence_back);
            pimpl_->launchParams.rayBudgetDivergenceBuffer = pimpl_->d_ray_budget_divergence;

            std::swap(pimpl_->d_ray_budget_buffer,
                      pimpl_->d_ray_budget_buffer_back);
            pimpl_->launchParams.rayBudgetBuffer = pimpl_->d_ray_budget_buffer;

            // Reproject the accumulation buffer so skipped pixels show
            // correctly warped colors instead of ghosted old-viewpoint data.
            if (pimpl_->d_accumulation_buffer && pimpl_->d_accumulation_buffer_back) {
                renderer::launch::core::launch_reproj_accum_buffer(
                    pimpl_->d_reproj_world_pos,
                    pimpl_->d_accumulation_buffer,
                    pimpl_->d_accumulation_buffer_back,
                    pimpl_->launchParams.backgroundColor,
                    w, h);

                std::swap(pimpl_->d_accumulation_buffer,
                          pimpl_->d_accumulation_buffer_back);
                pimpl_->launchParams.accumBuffer = pimpl_->d_accumulation_buffer;
            }

            // Do NOT restore accumID here.  resetAccumulation zeroed it, so
            // the first frame gets accumID=0 → 100% weight on fresh colors,
            // no blending with stale pre-camera-change accumBuffer.
            // The GPU divergence guards (modes 2, 3) now check the
            // budgetDivergenceReprojected flag instead of accumID.

            // Signal finalize kernel: reprojected divergence is valid and
            // accumBuffer is stale — skip the divergence overwrite.
            pimpl_->launchParams.budgetDivergenceReprojected = true;

            // Bootstrap threshold + rates from reprojected divergence.
            // Without this, modes 0 (var-thre) and 3 (quant-stbn) use a stale
            // threshold from the converged scene, making every pixel appear
            // equally divergent → flat/uniform budget → no spatial adaptation.
            // Mode 2 is immune because it uses divergence as a continuous weight.
            if (pimpl_->d_ray_budget_histogram &&
                pimpl_->launchParams.enableRayBudgeting)
            {
                // Histogram was already cleared by resetAccumulation(cameraChanged)
                renderer::launch::core::launch_histogram_from_divergence(
                    pimpl_->d_ray_budget_divergence,
                    pimpl_->d_reproj_world_pos,
                    pimpl_->d_ray_budget_histogram,
                    w * h);

                pimpl_->updateBudgetThresholdFromHistogram();

                // Clear histogram so the upcoming frame's finalize starts fresh
                CUDA_CHECK(cudaMemset(pimpl_->d_ray_budget_histogram, 0,
                                      256 * sizeof(unsigned int)));
            }
        }

        pimpl_->h_prev_camera = camera;
    } else {
        CUDA_CHECK(cudaMemcpy(pimpl_->launchParams.camera, &camera, sizeof(Camera), cudaMemcpyHostToDevice));
    }
    
    // Update scalar values directly (no memcpy needed)
    pimpl_->launchParams.dt = dt;
    pimpl_->launchParams.backgroundColor = backgroundColor;
    pimpl_->launchParams.timeStep = timeStep;
    
    // Update frameID for temporal variation (GPU seed variation based on pixel ID and frameID)
    pimpl_->launchParams.frameID = pimpl_->frameID;
    pimpl_->launchParams.accumID = pimpl_->accumID;
    
    // Check if time step changed (for temporal macrocell grids)
    pimpl_->checkTimeStepChange(timeStep);
    
    auto start = std::chrono::high_resolution_clock::now();

    // Create pipeline on first render (after INR model is loaded)
    if (!pimpl_->pipeline && pimpl_->inrModel) {
        INR::ModelType modelTypeForPipeline = pimpl_->inrModel->getModelType();
        pimpl_->pipeline = createRenderPipeline(strategy_, modelTypeForPipeline);
        if (pimpl_->pipeline) {
            std::cout << "Created CRTP pipeline for strategy "
                      << renderStrategyToString(strategy_) << std::endl;
        }
    }

    // Build a small dispatch helper for the visible render path.
    int modelType = pimpl_->launchParams.inrModelType;
    auto dispatchRenderPass = [&](unsigned char* framebuffer, int width, int height) {
        renderer::pipeline::RenderContext ctx;
        ctx.framebuffer = framebuffer;
        ctx.width = width;
        ctx.height = height;
        ctx.modelType = modelType;
        ctx.cacheStrategy = pimpl_->cache_strategy;
        ctx.macrocellGrid = pimpl_->launchParams.macrocellGrid;
        ctx.wfBuffers = pimpl_->wavefrontBuffers;
        ctx.enablePointLight = pimpl_->launchParams.enablePointLight;
        ctx.launchParams = &pimpl_->launchParams;
#ifdef ENABLE_OPTIX
        ctx.rtTracker = pimpl_->optixTracker.get();
#else
        ctx.rtTracker = nullptr;
#endif

        if (pimpl_->pipeline) {
            pimpl_->pipeline->execute(ctx);
            return;
        }

        // Fallback: direct dispatch for when pipeline not yet created.
        if ((strategy_ == RenderStrategy::WAVEFRONT_TRACKER ||
             strategy_ == RenderStrategy::MULTI_WAVEFRONT_TRACKER ||
             strategy_ == RenderStrategy::RT_WAVEFRONT_TRACKER) && ctx.macrocellGrid) {
            if (pimpl_->wavefrontBuffers) {
                pimpl_->wavefrontBuffers->resetForNewFrame();
            }
            if (strategy_ == RenderStrategy::MULTI_WAVEFRONT_TRACKER) {
                renderer::launch::wavefront::launch_multi_wavefront_tracking(
                    ctx.framebuffer, ctx.width, ctx.height,
                    ctx.macrocellGrid, pimpl_->wavefrontBuffers, modelType, pimpl_->cache_strategy,
                    pimpl_->launchParams.enablePointLight);
            } else {
                renderer::launch::wavefront::launch_wavefront_tracking(
                    ctx.framebuffer, ctx.width, ctx.height,
                    ctx.macrocellGrid, pimpl_->wavefrontBuffers, modelType, pimpl_->cache_strategy,
                    pimpl_->launchParams.enablePointLight);
            }
        } else {
            renderer::launch::standard::launch_render_2D(ctx.framebuffer, ctx.width, ctx.height,
                             static_cast<int>(strategy_), modelType,
                             static_cast<int>(pimpl_->cache_strategy), ctx.macrocellGrid);
        }
    };

    // Update majorants if transfer function changed (for strategies that use macrocells)
    if ((strategy_ == RenderStrategy::DELTA_TRACKER ||
         strategy_ == RenderStrategy::MAJORANT_VISUALIZER ||
         strategy_ == RenderStrategy::WAVEFRONT_TRACKER ||
         strategy_ == RenderStrategy::MULTI_WAVEFRONT_TRACKER ||
         strategy_ == RenderStrategy::RT_WAVEFRONT_TRACKER) && pimpl_->launchParams.macrocellGrid) {
#ifdef ENABLE_OPTIX
        // Snapshot flag BEFORE updateMacrocellMajorants clears it
        bool need_bvh_rebuild = pimpl_->majorants_need_update;
#endif
        pimpl_->updateMacrocellMajorants();
#ifdef ENABLE_OPTIX
        // Rebuild OptiX BVH when majorants change (or on first use)
        if (strategy_ == RenderStrategy::RT_WAVEFRONT_TRACKER && pimpl_->optixTracker) {
            if (!pimpl_->optixTracker->isReady() || need_bvh_rebuild) {
                auto t_bvh_start = std::chrono::steady_clock::now();
                pimpl_->optixTracker->buildAccelStructure(pimpl_->launchParams.macrocellGrid);
                auto t_bvh_end = std::chrono::steady_clock::now();
                std::cout << "[Timing] OptiX BVH build: "
                          << std::chrono::duration<float, std::milli>(t_bvh_end - t_bvh_start).count()
                          << " ms" << std::endl;
            }
        }
#endif
    }
    
    // Check ghost pass debounce timer and step one ghost frame if cycle is active.
    // Interleaved: one ghost frame per real frame, so the cost is spread out.
    pimpl_->checkGhostDebounce();
    if (pimpl_->ghost_cycle_active &&
        (strategy_ == RenderStrategy::WAVEFRONT_TRACKER ||
         strategy_ == RenderStrategy::MULTI_WAVEFRONT_TRACKER ||
         strategy_ == RenderStrategy::DELTA_TRACKER ||
         strategy_ == RenderStrategy::RT_WAVEFRONT_TRACKER))
    {
        if (pimpl_->ghost_burst_mode) {
            // Startup: run ALL ghost frames in one burst before the first real frame
            while (pimpl_->ghost_cycle_active) {
                pimpl_->stepGhostFrame(
                    static_cast<int>(frameResolution.x),
                    static_cast<int>(frameResolution.y),
                    modelType,
                    strategy_,
                    pimpl_->wavefrontBuffers);
            }
            pimpl_->ghost_burst_mode = false;
            pimpl_->majorants_need_update = true;
            pimpl_->resetAccumulation();
        } else {
            // Interactive: spread ghost frames across GHOST_INTERLEAVE_REAL_FRAMES real frames
            int total_ghost = pimpl_->ghost_pass_count * pimpl_->ghost_frames_per_spike;
            int per_real = (total_ghost + pimpl_->GHOST_INTERLEAVE_REAL_FRAMES - 1)
                         / pimpl_->GHOST_INTERLEAVE_REAL_FRAMES;
            for (int i = 0; i < per_real && pimpl_->ghost_cycle_active; ++i) {
                pimpl_->stepGhostFrame(
                    static_cast<int>(frameResolution.x),
                    static_cast<int>(frameResolution.y),
                    modelType,
                    strategy_,
                    pimpl_->wavefrontBuffers);
            }
            // Reset accumulation when ghost cycle just finished
            if (!pimpl_->ghost_cycle_active) {
                pimpl_->majorants_need_update = true;
                pimpl_->resetAccumulation();
            }
        }
    }

    // Upload launch params for the visible frame and render normally.
    renderer::launch::core::upload_launch_params(&pimpl_->launchParams);
    dispatchRenderPass(pimpl_->d_render_framebuffer,
                       static_cast<int>(frameResolution.x),
                       static_cast<int>(frameResolution.y));
    
    // --- Majorant refresh: accumulate d_minmax corrections, check every N frames ---
    if (pimpl_->launchParams.macrocellGrid) {
        constexpr unsigned int CHECK_INTERVAL = 20;   // only poll GPU counter every N frames
        constexpr unsigned int MIN_CORRECTIONS = 50;  // absolute minimum corrections to bother
        if (pimpl_->frameID % CHECK_INTERVAL == 0) {
            unsigned int corrections = renderer::launch::macrocell::launch_read_correction_count(
                pimpl_->launchParams.macrocellGrid);
            size_t totalCells = (size_t)pimpl_->macrocellGridDims.x * pimpl_->macrocellGridDims.y * pimpl_->macrocellGridDims.z;
            // Refresh when corrections exceed 5% of total cells AND at least MIN_CORRECTIONS
            if (totalCells > 0 && corrections >= MIN_CORRECTIONS && corrections > totalCells / 20) {
                pimpl_->majorants_need_update = true;
                renderer::launch::macrocell::launch_reset_correction_count(
                    pimpl_->launchParams.macrocellGrid);
            }
        }
    }

    auto end = std::chrono::high_resolution_clock::now();
    std::chrono::duration<float, std::milli> duration = end - start;
    avgFrameTimeMs = ((avgFrameTimeMs * static_cast<float>(avgFrameTimeSampleCount)) + duration.count())
        / static_cast<float>(avgFrameTimeSampleCount + 1u);
    avgFrameTimeSampleCount++;

    pimpl_->accumID++;
    pimpl_->launchParams.budgetAge++;
    // Increment frame counter for next frame
    pimpl_->frameID++;
    // Auto-clear forceFullFrame after the frame has rendered
    pimpl_->launchParams.forceFullFrame = false;
    // Clear reprojection flag so next frame computes divergence normally
    pimpl_->launchParams.budgetDivergenceReprojected = false;
    
    // Check if scaling is needed
    uint2 viewPortResolution = getViewPortResolution();
    if (frameResolution.x != viewPortResolution.x || 
        frameResolution.y != viewPortResolution.y) {
        // Scale the render framebuffer to the display framebuffer
        renderer::launch::standard::launch_scale_framebuffer(pimpl_->d_render_framebuffer, pimpl_->d_display_framebuffer,
                                frameResolution.x, frameResolution.y,
                                viewPortResolution.x, viewPortResolution.y);
    } else {
        // No scaling needed, just copy directly
        CUDA_CHECK(cudaMemcpy(pimpl_->d_display_framebuffer, pimpl_->d_render_framebuffer,
                             pimpl_->render_framebuffer_size, cudaMemcpyDeviceToDevice));
    }
    
    // Asynchronously copy result to pinned host memory for better performance
    CUDA_CHECK(cudaMemcpyAsync(pimpl_->h_display_framebuffer, pimpl_->d_display_framebuffer, 
                               pimpl_->display_framebuffer_size, cudaMemcpyDeviceToHost));
    
    // Synchronize to ensure completion
    CUDA_CHECK(cudaDeviceSynchronize());

    // Post-render: compute divergence-based ray budget threshold for next frame.
    // The histogram was populated by the finalize kernel during this frame.
    // Used by var-thre (0), weighted-STBN (2) and quantile-STBN (3) since all compute divergence.
    bool rankWarpUpdateFrame =
        (pimpl_->launchParams.rayBudgetMode == 3) &&
        (pimpl_->launchParams.stbnAdaptivity > 1e-6f) &&
        ((pimpl_->launchParams.frameID & (kQuantileStbnHistUpdatePeriod - 1u)) == 0u);
    if (pimpl_->launchParams.enableRayBudgeting &&
        (pimpl_->launchParams.rayBudgetMode == 0 ||
         pimpl_->launchParams.rayBudgetMode == 2 ||
         rankWarpUpdateFrame) &&
        pimpl_->d_ray_budget_histogram &&
        (pimpl_->launchParams.accumID > 0 || pimpl_->launchParams.budgetDivergenceReprojected))
    {
        pimpl_->updateBudgetThresholdFromHistogram();

        // Clear histogram for next frame
        CUDA_CHECK(cudaMemsetAsync(pimpl_->d_ray_budget_histogram, 0, 256 * sizeof(unsigned int)));
    }

#ifdef VIZINR_ENABLE_RAY_BUDGET_DIAGNOSTICS
    pimpl_->updateRayBudgetDiagnosticsDisplay();
#endif
}

void* Renderer::getFramebuffer() const {
    return pimpl_->h_display_framebuffer;
}

void Renderer::setViewPortResolution(uint2 newRes) {
    if (newRes.x == viewPortResolution.x && newRes.y == viewPortResolution.y) {
        return; // No change needed
    }

    // Calculate scale from current resolutions
    float currentScale = static_cast<float>(frameResolution.x) / viewPortResolution.x;
    
    viewPortResolution = newRes;
    
    // Update frame resolution preserving render scale
    frameResolution = {
        static_cast<unsigned int>(viewPortResolution.x * currentScale + 0.5f), 
        static_cast<unsigned int>(viewPortResolution.y * currentScale + 0.5f)
    };
    
    resizeFramebuffers();
    resetAccumulation();
}

void Renderer::setFrameResolution(uint2 newRes) {
    // Ensure minimum resolution
    newRes.x = std::max(1u, newRes.x);
    newRes.y = std::max(1u, newRes.y);
    
    if (newRes.x == frameResolution.x && newRes.y == frameResolution.y) {
        return; // No change needed
    }
    
    frameResolution = newRes;
    
    // Resize framebuffers (only reallocates if size actually changed)
    resizeFramebuffers();
    resetAccumulation();
}

void Renderer::setINRBounds(const AABox<float3>& bounds) {
    // Copy bounding box to device
    CUDA_CHECK(cudaMemcpy(pimpl_->launchParams.inrBounds, &bounds, sizeof(AABox<float3>), cudaMemcpyHostToDevice));
    
    std::cout << "INR bounds uploaded to GPU: min(" 
              << bounds.min.x << ", " << bounds.min.y << ", " << bounds.min.z << "), max("
              << bounds.max.x << ", " << bounds.max.y << ", " << bounds.max.z << ")" << std::endl;
}

void Renderer::setMacrocellGridDimensions(uint3 gridDims) {
    pimpl_->macrocellGridDims = gridDims;
    std::cout << "Macrocell grid dimensions set to: " 
              << gridDims.x << " x " << gridDims.y << " x " << gridDims.z << std::endl;
}

void Renderer::setTemporalMacrocellParams(unsigned int numGrids, float2 timeRange) {
    pimpl_->numTemporalGrids = numGrids;
    pimpl_->temporalRange = timeRange;
    
    if (numGrids > 0) {
        std::cout << "Temporal macrocell grids enabled: " << numGrids << " grids"
                  << " over time range [" << timeRange.x << ", " << timeRange.y << "]" << std::endl;
    } else {
        std::cout << "Temporal macrocell grids disabled (single grid at timestep 0)" << std::endl;
    }
}

void Renderer::SetTFColormap(const std::vector<float4>& colormap) {
    // Get the current transfer function from device
    CUDA_CHECK(cudaMemcpy(pimpl_->h_transferFunction, pimpl_->launchParams.transferFunction, 
                         sizeof(TransferFunction), cudaMemcpyDeviceToHost));
    
    TransferFunction& tf = *pimpl_->h_transferFunction;
    
    // Destroy old texture if it exists
    if (tf.colormapTexture != 0) {
        TransferFunctionManager::destroy(tf);
    }
    
    // Create new transfer function with colormap
    // Preserve the existing value range
    float2 currentRange = tf.valueRange;
    tf = TransferFunctionManager::create(colormap.data(), colormap.size(), 
                                         currentRange.x, currentRange.y);
    
    // Copy updated transfer function back to device
    CUDA_CHECK(cudaMemcpy(pimpl_->launchParams.transferFunction, pimpl_->h_transferFunction, 
                         sizeof(TransferFunction), cudaMemcpyHostToDevice));
    
    // Mark majorants for update
    pimpl_->majorants_need_update = true;
    pimpl_->forceFullFrameRender();
    
    // std::cout << "Transfer function colormap updated (" << colormap.size() << " entries)" << std::endl;
}

void Renderer::SetTFOpacityScale(float opacityScale) {
    // Get the current transfer function from device
    CUDA_CHECK(cudaMemcpy(pimpl_->h_transferFunction, pimpl_->launchParams.transferFunction, 
                         sizeof(TransferFunction), cudaMemcpyDeviceToHost));
    
    TransferFunction& tf = *pimpl_->h_transferFunction;
    
    // Update the opacity scale
    tf.opacityScale = opacityScale;
    
    // Copy updated transfer function back to device
    CUDA_CHECK(cudaMemcpy(pimpl_->launchParams.transferFunction, pimpl_->h_transferFunction, 
                         sizeof(TransferFunction), cudaMemcpyHostToDevice));
    
    // Mark majorants for update
    pimpl_->majorants_need_update = true;
    pimpl_->forceFullFrameRender();
}

void Renderer::SetTFRange(float2 range) {
    // Get the current transfer function from device
    CUDA_CHECK(cudaMemcpy(pimpl_->h_transferFunction, pimpl_->launchParams.transferFunction, 
                         sizeof(TransferFunction), cudaMemcpyDeviceToHost));
    
    TransferFunction& tf = *pimpl_->h_transferFunction;
    
    // Update the value range
    TransferFunctionManager::updateRange(tf, range.x, range.y);
    
    // Copy updated transfer function back to device
    CUDA_CHECK(cudaMemcpy(pimpl_->launchParams.transferFunction, pimpl_->h_transferFunction, 
                         sizeof(TransferFunction), cudaMemcpyHostToDevice));
    
    // Mark majorants for update
    pimpl_->majorants_need_update = true;
    pimpl_->forceFullFrameRender();
}

void Renderer::setEnableAccumulation(bool enable) {
    if (!enable && pimpl_->launchParams.enableRayBudgeting) {
        std::cout << "Accumulation cannot be disabled while ray budgeting is enabled. Keeping accumulation ON." << std::endl;
        pimpl_->launchParams.enableAccumulation = true;
        return;
    }
    pimpl_->launchParams.enableAccumulation = enable;
    pimpl_->resetAccumulation();
}

void Renderer::resetAccumulation() {
    pimpl_->resetAccumulation();
    resetFrameTime();
}

void Renderer::forceFullFrameRender() {
    pimpl_->forceFullFrameRender();
    resetFrameTime();
}

void Renderer::resetFrameTime() {
    avgFrameTimeMs = 0.0f;
    avgFrameTimeSampleCount = 0;
}


float Renderer::getAvgFrameTime() const {
    return avgFrameTimeMs;
}

MemoryStats Renderer::getMemoryStats() const {
    MemoryStats stats;
    
    // INR Model — FP32 only
    // Architecture: 4 inputs → 128 Gaussian cols → cos+sin encoding (256) →
    //               5 hidden Linear(256,256) + Swish → 1 output Linear(256,1)
    //               = 6 total Linear layers (5 hidden + 1 output)
    constexpr int kInputDim = 4;
    constexpr int kGaussCols = 128;
    constexpr int kHiddenDim = 256;
    constexpr int kNumHiddenLayers = 5;
    constexpr int kOutputDim = 1;
    constexpr int kEncodedDim = kGaussCols * 2;  // cos + sin

    // Store architecture info
    stats.inrHiddenLayerCount = kNumHiddenLayers;
    stats.inrHiddenLayerSize = kHiddenDim;

    // Gaussian encoding matrix: [kInputDim × kGaussCols]
    constexpr size_t gaussParams = kInputDim * kGaussCols;
    // Layer 0 (encoded→hidden): weight [kEncodedDim × kHiddenDim] + bias [kHiddenDim]
    constexpr size_t layer0Params = kEncodedDim * kHiddenDim + kHiddenDim;
    // Layers 1‥4 (hidden→hidden): weight [kHiddenDim × kHiddenDim] + bias [kHiddenDim] each
    constexpr size_t hiddenParams = (kNumHiddenLayers - 1) * (kHiddenDim * kHiddenDim + kHiddenDim);
    // Layer 5 (hidden→output): weight [kHiddenDim × kOutputDim] + bias [kOutputDim]
    constexpr size_t outputParams = kHiddenDim * kOutputDim + kOutputDim;
    constexpr size_t totalParams = gaussParams + layer0Params + hiddenParams + outputParams;
    stats.inrModelBytes = totalParams * sizeof(float);  // FP32 only, excludes FP16 TC copies
    
    // Macrocell Grid
    stats.macrocellDims = pimpl_->macrocellGridDims;
    stats.numTemporalGrids = pimpl_->numTemporalGrids;

    size_t gridCells = static_cast<size_t>(pimpl_->macrocellGridDims.x) *
                       pimpl_->macrocellGridDims.y * pimpl_->macrocellGridDims.z;

    // Working grid: float2 per cell (min/max)
    stats.macrocellMinMaxBytes = gridCells * sizeof(float2);

    // Expected value grid: float per cell (on current grid only)
    stats.macrocellEvBytes = gridCells * sizeof(float);

    // Temporal grids: float2 per cell per temporal slice (no EV per slice)
    if (pimpl_->numTemporalGrids > 1) {
        stats.macrocellTemporalBytes = gridCells * sizeof(float2) * pimpl_->numTemporalGrids;
    }

    // Majorant 3D texture (float per cell)
    stats.macrocellMajorantBytes = gridCells * sizeof(float);

    // Voxel Cache
    stats.cacheStrategy = pimpl_->cache_strategy;
    switch (pimpl_->cache_strategy) {
        case 1: { // Lazy cache (float per voxel)
            stats.cacheDims = pimpl_->lazy_cache_dims;
            size_t voxels = (size_t)pimpl_->lazy_cache_dims.x * pimpl_->lazy_cache_dims.y * pimpl_->lazy_cache_dims.z;
            stats.cacheBytes = voxels * sizeof(float);
            break;
        }
        case 2: { // Temporal cache (float2 per voxel: value + time)
            stats.cacheDims = pimpl_->temporal_cache_dims;
            size_t voxels = (size_t)pimpl_->temporal_cache_dims.x * pimpl_->temporal_cache_dims.y * pimpl_->temporal_cache_dims.z;
            stats.cacheBytes = voxels * sizeof(float2);
            break;
        }
        case 3: { // Accumulation cache (float + uint per voxel)
            stats.cacheDims = pimpl_->accum_cache_dims;
            size_t voxels = (size_t)pimpl_->accum_cache_dims.x * pimpl_->accum_cache_dims.y * pimpl_->accum_cache_dims.z;
            stats.cacheBytes = voxels * (sizeof(float) + sizeof(unsigned int));
            break;
        }
        case 4: { // ReSTIR reservoir cache (float4 per voxel)
            stats.cacheDims = pimpl_->reservoir_cache_dims;
            size_t voxels = (size_t)pimpl_->reservoir_cache_dims.x * pimpl_->reservoir_cache_dims.y * pimpl_->reservoir_cache_dims.z;
            stats.cacheBytes = voxels * sizeof(float4);
            break;
        }
        default:
            break;
    }
    
    // Framebuffers
    stats.renderFramebufferBytes = pimpl_->render_framebuffer_size;
    stats.displayFramebufferBytes = pimpl_->display_framebuffer_size;
    
    // Accumulation buffer (float4 per pixel at render resolution)
    size_t renderPixels = static_cast<size_t>(pimpl_->current_render_resolution.x) * 
                          pimpl_->current_render_resolution.y;
    stats.accumulationBufferBytes = renderPixels * sizeof(float4);
    
    // Wavefront buffers (if allocated, for wavefront tracking)
    if (pimpl_->wavefrontBuffers) {
        // Estimate wavefront buffer memory:
        // - sample_coords: wavefront_capacity * sizeof(float4)
        // - sample_values: wavefront_capacity * sizeof(float)
        // - sample_ray_indices: wavefront_capacity * sizeof(int)
        // - sample_count: sizeof(int)
        // - ray_states: num_pixels * (approx 32 bytes per RayState)
        // - active_ray_count: sizeof(int)
        size_t wavefrontCapacity = pimpl_->wavefrontBuffers->wavefront_capacity;
        size_t numPixels = pimpl_->wavefrontBuffers->num_pixels;
        stats.wavefrontBuffersBytes = wavefrontCapacity * (sizeof(float4) + sizeof(float) + sizeof(int)) +
                                     numPixels * 32 + 2 * sizeof(int);
    }
    
    return stats;
}

void Renderer::setINRModel(std::unique_ptr<INR::INRModelBase> model) {
    if (!model) {
        throw std::runtime_error("Cannot set null INR model");
    }
    
    // Ensure the model is initialized
    if (!model->isReady()) {
        if (!model->initialize()) {
            throw std::runtime_error("Failed to initialize INR model");
        }
    }
    
    // Store the model
    pimpl_->inrModel = std::move(model);
    
    // Get the device pointer from the interface
    void* d_model = pimpl_->inrModel->getDeviceModel();
    if (!d_model) {
        throw std::runtime_error("INR model device pointer is null after initialization");
    }
    
    // Store device pointer in launch parameters for GPU kernels
    pimpl_->launchParams.inrModel = d_model;
    
    // Also set batched model pointer for tensor core rendering
    void* d_model_batched = pimpl_->inrModel->getDeviceModelBatched();
    pimpl_->launchParams.inrModelBatched = d_model_batched;
    // 0 = FCNN scalar, 1 = FCNN batched, 2 = SIREN scalar, 3 = SIREN batched.
    // The wavefront kernels use this to pick the right __noinline__ wrapper
    // and reinterpret the inrModel / inrModelBatched pointer accordingly.
    {
        const INR::ModelType mt = pimpl_->inrModel->getModelType();
        if (mt == INR::ModelType::SIREN) {
            pimpl_->launchParams.inrModelType = (d_model_batched != nullptr)
                ? (int)neural::INRModelType::SIREN_BATCHED
                : (int)neural::INRModelType::SIREN_SCALAR;
        } else if (mt == INR::ModelType::COORDNET) {
            pimpl_->launchParams.inrModelType = (d_model_batched != nullptr)
                ? (int)neural::INRModelType::COORDNET_BATCHED
                : (int)neural::INRModelType::COORDNET_SCALAR;
        } else {
            pimpl_->launchParams.inrModelType = (d_model_batched != nullptr)
                ? (int)neural::INRModelType::FCNN_BATCHED
                : (int)neural::INRModelType::FCNN_SCALAR;
        }
    }
    
    std::cout << "INR model set: " << pimpl_->inrModel->getModelInfo() << std::endl;
    if (d_model_batched) {
        std::cout << "Batched (tensor core) INR model also available" << std::endl;
    }
    
    // Prefer the batched/tensor-core model for macrocell construction when available.
    bool is_siren_macrocell_model    = (pimpl_->inrModel->getModelType() == INR::ModelType::SIREN);
    bool is_coordnet_macrocell_model = (pimpl_->inrModel->getModelType() == INR::ModelType::COORDNET);
    // CoordNet's batched model needs a larger shared-memory workspace than the
    // macrocell kernel provisions, so build the (one-shot) macrocell grid with
    // the scalar CoordNet model instead.  Per-frame rendering still uses the TC path.
    void* d_model_for_macrocell = (d_model_batched && !is_coordnet_macrocell_model) ? d_model_batched : d_model;
    bool use_batched_macrocell_model = (d_model_batched != nullptr) && !is_coordnet_macrocell_model;

    // Initialize macrocell grid with the loaded model
    pimpl_->initializeMacrocellGrid(d_model_for_macrocell, use_batched_macrocell_model,
                                    is_siren_macrocell_model, is_coordnet_macrocell_model);
}

void Renderer::loadINRModel(const std::string& weightsPath) {
    std::cout << "Loading INR model weights from: " << weightsPath << std::endl;
    {   size_t f=0,t=0; cudaMemGetInfo(&f,&t);
        printf("[Mem probe] before loadINRModel:             %.1f MiB\n",(t-f)/(1024.f*1024.f)); }

    // Get bounds from device to create the model with proper bounding box
    AABox<float3> h_bounds;
    CUDA_CHECK(cudaMemcpy(&h_bounds, pimpl_->launchParams.inrBounds, sizeof(AABox<float3>), cudaMemcpyDeviceToHost));

    // Create and initialize the INR model using the interface
    auto model = INR::createINRModel(weightsPath, h_bounds);
    if (!model) {
        throw std::runtime_error("Failed to create INR model from: " + weightsPath);
    }

    // Use the new interface method
    setINRModel(std::move(model));
    {   size_t f=0,t=0; cudaMemGetInfo(&f,&t);
        printf("[Mem probe] after loadINRModel:              %.1f MiB\n",(t-f)/(1024.f*1024.f)); }
}

bool Renderer::loadSurfaceMesh(const std::string& objPath) {
    auto scene = std::make_unique<SurfaceSceneHost>();
    if (!scene->loadFromObj(objPath)) {
        return false;
    }
    if (!scene->uploadToDevice()) {
        return false;
    }

    pimpl_->surfaceScene = std::move(scene);
    pimpl_->surfaceMeshPath = objPath;
    pimpl_->launchParams.surfaceScene = pimpl_->surfaceScene->deviceScene();
    pimpl_->ensureSurfaceHitBuffer();

    std::cout << "[surface] enabled mesh clipping/shadows from: "
              << objPath << std::endl;
    forceFullFrameRender();
    return true;
}

INR::ModelType Renderer::getModelType() const {
    if (pimpl_->inrModel) {
        return pimpl_->inrModel->getModelType();
    }
    return INR::ModelType::FCNN;  // Default
}

void Renderer::setCacheStrategy(int strategy) {
    // Support NONE (0), LAZY (1), TEMPORAL_LAZY (2), ACCUMULATION (3), RESTIR (4)
    if (strategy < 0 || strategy > 4) {
        std::cout << "Invalid cache strategy " << strategy << ". Using NONE." << std::endl;
        strategy = 0;
    }
    
    int oldStrategy = pimpl_->cache_strategy;
    pimpl_->cache_strategy = strategy;
    pimpl_->launchParams.cacheStrategy = strategy;
    
    // If switching TO lazy cache and it's not allocated, allocate it
    if (strategy == 1 && oldStrategy != 1 && pimpl_->cache_size_mb > 0 && !pimpl_->d_lazy_cache) {
        AABox<float3> h_bounds;
        CUDA_CHECK(cudaMemcpy(&h_bounds, pimpl_->launchParams.inrBounds, sizeof(AABox<float3>), cudaMemcpyDeviceToHost));
        pimpl_->allocateLazyCache(pimpl_->cache_size_mb, h_bounds.min, h_bounds.max);
    }
    
    // If switching TO temporal lazy cache and it's not allocated, allocate it
    if (strategy == 2 && oldStrategy != 2 && pimpl_->cache_size_mb > 0 && !pimpl_->d_temporal_cache) {
        AABox<float3> h_bounds;
        CUDA_CHECK(cudaMemcpy(&h_bounds, pimpl_->launchParams.inrBounds, sizeof(AABox<float3>), cudaMemcpyDeviceToHost));
        pimpl_->allocateTemporalCache(pimpl_->cache_size_mb, h_bounds.min, h_bounds.max, pimpl_->temporal_sensitivity);
    }
    
    // If switching TO accumulation cache and it's not allocated, allocate it
    if (strategy == 3 && oldStrategy != 3 && pimpl_->cache_size_mb > 0 && !pimpl_->d_accumulation_cache) {
        AABox<float3> h_bounds;
        CUDA_CHECK(cudaMemcpy(&h_bounds, pimpl_->launchParams.inrBounds, sizeof(AABox<float3>), cudaMemcpyDeviceToHost));
        pimpl_->allocateAccumulationCache(pimpl_->cache_size_mb, h_bounds.min, h_bounds.max, pimpl_->accumulation_probability);
    }

    // If switching TO ReSTIR reservoir cache and it's not allocated, allocate it
    if (strategy == 4 && oldStrategy != 4 && pimpl_->cache_size_mb > 0 && !pimpl_->d_reservoir_cache) {
        AABox<float3> h_bounds;
        CUDA_CHECK(cudaMemcpy(&h_bounds, pimpl_->launchParams.inrBounds, sizeof(AABox<float3>), cudaMemcpyDeviceToHost));
        pimpl_->allocateReservoirCache(pimpl_->cache_size_mb, h_bounds.min, h_bounds.max,
                                       pimpl_->reservoir_refresh_probability, pimpl_->reservoir_max_M);
    }

    resetAccumulation();
}

int Renderer::getCacheStrategy() const {
    return pimpl_->cache_strategy;
}

bool Renderer::isCacheEnabled() const {
    return pimpl_->cache_strategy != 0;
}

void Renderer::setCacheSize(int sizeMB) {
    if (sizeMB <= 0) {
        return;
    }
    {   size_t f=0,t=0; cudaMemGetInfo(&f,&t);
        printf("[Mem probe] before setCacheSize(%d MB):       %.1f MiB\n",sizeMB,(t-f)/(1024.f*1024.f)); }

    AABox<float3> h_bounds;
    CUDA_CHECK(cudaMemcpy(&h_bounds, pimpl_->launchParams.inrBounds, sizeof(AABox<float3>), cudaMemcpyDeviceToHost));

    if (pimpl_->cache_strategy == 1) {
        // Lazy cache
        pimpl_->allocateLazyCache(sizeMB, h_bounds.min, h_bounds.max);
    } else if (pimpl_->cache_strategy == 2) {
        // Temporal lazy cache
        pimpl_->allocateTemporalCache(sizeMB, h_bounds.min, h_bounds.max, pimpl_->temporal_sensitivity);
    } else if (pimpl_->cache_strategy == 3) {
        // Accumulation cache
        pimpl_->allocateAccumulationCache(sizeMB, h_bounds.min, h_bounds.max, pimpl_->accumulation_probability);
    } else if (pimpl_->cache_strategy == 4) {
        // ReSTIR reservoir cache
        pimpl_->allocateReservoirCache(sizeMB, h_bounds.min, h_bounds.max,
                                       pimpl_->reservoir_refresh_probability, pimpl_->reservoir_max_M);
    }
    {   size_t f=0,t=0; cudaMemGetInfo(&f,&t);
        printf("[Mem probe] after setCacheSize:               %.1f MiB\n",(t-f)/(1024.f*1024.f)); }
}

void Renderer::setTemporalSensitivity(float sensitivity) {
    pimpl_->temporal_sensitivity = sensitivity;
    pimpl_->launchParams.temporalSensitivity = sensitivity;
    
    // Update in device struct if allocated
    if (pimpl_->d_temporal_cache) {
        // Read, modify, write back
        TemporalCacheMem h_cache;
        CUDA_CHECK(cudaMemcpy(&h_cache, pimpl_->d_temporal_cache, sizeof(TemporalCacheMem), cudaMemcpyDeviceToHost));
        h_cache.temporal_sensitivity = sensitivity;
        CUDA_CHECK(cudaMemcpy(pimpl_->d_temporal_cache, &h_cache, sizeof(TemporalCacheMem), cudaMemcpyHostToDevice));
    }
}

float Renderer::getTemporalSensitivity() const {
    return pimpl_->temporal_sensitivity;
}

void Renderer::setAccumulationProbability(float probability) {
    probability = std::max(0.0f, std::min(1.0f, probability));  // Clamp to [0, 1]
    pimpl_->accumulation_probability = probability;
    pimpl_->launchParams.accumulationProbability = probability;
    
    // Update in device struct if allocated
    if (pimpl_->d_accumulation_cache) {
        // Read, modify, write back
        AccumulationCacheMem h_cache;
        CUDA_CHECK(cudaMemcpy(&h_cache, pimpl_->d_accumulation_cache, sizeof(AccumulationCacheMem), cudaMemcpyDeviceToHost));
        h_cache.accumulation_probability = probability;
        CUDA_CHECK(cudaMemcpy(pimpl_->d_accumulation_cache, &h_cache, sizeof(AccumulationCacheMem), cudaMemcpyHostToDevice));
    }
}

float Renderer::getAccumulationProbability() const {
    return pimpl_->accumulation_probability;
}

void Renderer::setReservoirRefreshProbability(float prob) {
    prob = std::max(0.0f, std::min(1.0f, prob));
    pimpl_->reservoir_refresh_probability = prob;
    pimpl_->launchParams.reservoirRefreshProbability = prob;

    if (pimpl_->d_reservoir_cache) {
        ReservoirCacheMem h_cache;
        CUDA_CHECK(cudaMemcpy(&h_cache, pimpl_->d_reservoir_cache, sizeof(ReservoirCacheMem), cudaMemcpyDeviceToHost));
        h_cache.refresh_probability = prob;
        CUDA_CHECK(cudaMemcpy(pimpl_->d_reservoir_cache, &h_cache, sizeof(ReservoirCacheMem), cudaMemcpyHostToDevice));
    }
}

float Renderer::getReservoirRefreshProbability() const {
    return pimpl_->reservoir_refresh_probability;
}

void Renderer::setReservoirMaxM(float maxM) {
    maxM = std::max(2.0f, maxM);
    pimpl_->reservoir_max_M = maxM;
    pimpl_->launchParams.reservoirMaxM = maxM;

    if (pimpl_->d_reservoir_cache) {
        ReservoirCacheMem h_cache;
        CUDA_CHECK(cudaMemcpy(&h_cache, pimpl_->d_reservoir_cache, sizeof(ReservoirCacheMem), cudaMemcpyDeviceToHost));
        h_cache.max_M = maxM;
        CUDA_CHECK(cudaMemcpy(pimpl_->d_reservoir_cache, &h_cache, sizeof(ReservoirCacheMem), cudaMemcpyHostToDevice));
    }
}

float Renderer::getReservoirMaxM() const {
    return pimpl_->reservoir_max_M;
}

void Renderer::setEnableRayBudgeting(bool enable) {
    if (enable && !pimpl_->launchParams.enableAccumulation) {
        std::cout << "Ray budgeting requires accumulation. Enabling accumulation automatically." << std::endl;
        pimpl_->launchParams.enableAccumulation = true;
        pimpl_->resetAccumulation();
    }
    pimpl_->launchParams.enableRayBudgeting = enable;
    // Auto-toggle temporal reprojection with budgeting — reprojection is only
    // useful for preserving budget state during camera moves.  When budgeting
    // is off, reprojection just causes accumID restoration artifacts.
    pimpl_->launchParams.enableReprojection = enable;
    // Allocate / free accumulation back-buffer alongside reprojection toggle
    if (enable && !pimpl_->d_accumulation_buffer_back && pimpl_->d_accumulation_buffer) {
        size_t npix = static_cast<size_t>(pimpl_->current_render_resolution.x) * pimpl_->current_render_resolution.y;
        if (npix > 0) {
            CUDA_CHECK(cudaMalloc(&pimpl_->d_accumulation_buffer_back, npix * sizeof(float4)));
            CUDA_CHECK(cudaMemset(pimpl_->d_accumulation_buffer_back, 0, npix * sizeof(float4)));
        }
    } else if (!enable && pimpl_->d_accumulation_buffer_back) {
        CUDA_CHECK(cudaFree(pimpl_->d_accumulation_buffer_back));
        pimpl_->d_accumulation_buffer_back = nullptr;
    }
    pimpl_->resetRayBudgetSchedulingState(true);
#ifdef VIZINR_ENABLE_RAY_BUDGET_DIAGNOSTICS
    if (!enable) {
        pimpl_->ray_budget_diagnostics_view_enabled = false;
    }
#endif
    resetFrameTime();
}

bool Renderer::isRayBudgetingEnabled() const {
    return pimpl_->launchParams.enableRayBudgeting;
}

void Renderer::setRayBudgetMaxSkipFrames(unsigned int maxSkip) {
    pimpl_->launchParams.rayBudgetMaxSkipFrames = maxSkip;
    pimpl_->resetRayBudgetSchedulingState(false);
    resetFrameTime();
}

unsigned int Renderer::getRayBudgetMaxSkipFrames() const {
    return pimpl_->launchParams.rayBudgetMaxSkipFrames;
}

void Renderer::setRayBudgetDivergencePercentile(float percentile) {
    percentile = std::max(0.0f, std::min(1.0f, percentile));
    pimpl_->launchParams.rayBudgetDivergencePercentile = percentile;
    pimpl_->resetRayBudgetSchedulingState(false);
    resetFrameTime();
}

float Renderer::getRayBudgetDivergencePercentile() const {
    return pimpl_->launchParams.rayBudgetDivergencePercentile;
}

void Renderer::setRayBudgetMode(int mode) {
    mode = std::max(0, std::min(3, mode));  // 0 = var-thre, 1 = stbn-thre, 2 = var-stbn, 3 = quant-stbn
    if (mode == pimpl_->launchParams.rayBudgetMode) return;
    pimpl_->launchParams.rayBudgetMode = mode;
    pimpl_->resetRayBudgetSchedulingState(true);
    resetFrameTime();
}

int Renderer::getRayBudgetMode() const {
    return pimpl_->launchParams.rayBudgetMode;
}

void Renderer::setSTBNRenderFraction(float fraction) {
    fraction = std::max(0.01f, std::min(1.0f, fraction));
    pimpl_->launchParams.stbnRenderFraction = fraction;
    pimpl_->resetRayBudgetSchedulingState(false);
    resetFrameTime();
}

float Renderer::getSTBNRenderFraction() const {
    return pimpl_->launchParams.stbnRenderFraction;
}

void Renderer::setSTBNAdaptivity(float adaptivity) {
    adaptivity = std::max(0.0f, std::min(1.0f, adaptivity));
    pimpl_->launchParams.stbnAdaptivity = adaptivity;
    pimpl_->resetRayBudgetSchedulingState(false);
    resetFrameTime();
}

float Renderer::getSTBNAdaptivity() const {
    return pimpl_->launchParams.stbnAdaptivity;
}

void Renderer::setEnableReprojection(bool enable) {
    pimpl_->launchParams.enableReprojection = enable;
    // Allocate / free accumulation back-buffer on toggle
    if (enable && !pimpl_->d_accumulation_buffer_back && pimpl_->d_accumulation_buffer) {
        size_t npix = static_cast<size_t>(pimpl_->current_render_resolution.x) * pimpl_->current_render_resolution.y;
        CUDA_CHECK(cudaMalloc(&pimpl_->d_accumulation_buffer_back, npix * sizeof(float4)));
        CUDA_CHECK(cudaMemset(pimpl_->d_accumulation_buffer_back, 0, npix * sizeof(float4)));
    } else if (!enable && pimpl_->d_accumulation_buffer_back) {
        CUDA_CHECK(cudaFree(pimpl_->d_accumulation_buffer_back));
        pimpl_->d_accumulation_buffer_back = nullptr;
    }
    pimpl_->resetRayBudgetSchedulingState(false);
    resetFrameTime();
}

void Renderer::setRayBudgetDiagnosticsViewEnabled(bool enable) {
#ifdef VIZINR_ENABLE_RAY_BUDGET_DIAGNOSTICS
    pimpl_->ray_budget_diagnostics_view_enabled = enable && pimpl_->launchParams.enableRayBudgeting;
    if (!pimpl_->ray_budget_diagnostics_view_enabled) {
        pimpl_->ray_budget_diagnostics_stats.valid = false;
    }
#else
    (void)enable;
#endif
}

bool Renderer::isRayBudgetDiagnosticsViewEnabled() const {
#ifdef VIZINR_ENABLE_RAY_BUDGET_DIAGNOSTICS
    return pimpl_->ray_budget_diagnostics_view_enabled && pimpl_->launchParams.enableRayBudgeting;
#else
    return false;
#endif
}

RayBudgetDiagnosticsStats Renderer::getRayBudgetDiagnosticsStats() const {
#ifdef VIZINR_ENABLE_RAY_BUDGET_DIAGNOSTICS
    return pimpl_->ray_budget_diagnostics_stats;
#else
    return {};
#endif
}

std::vector<unsigned int> Renderer::getRayBudgetRayCounts() const {
#ifdef VIZINR_ENABLE_RAY_BUDGET_DIAGNOSTICS
    return pimpl_->h_ray_budget_ray_count;
#else
    return {};
#endif
}

uint2 Renderer::getRayBudgetRayCountResolution() const {
#ifdef VIZINR_ENABLE_RAY_BUDGET_DIAGNOSTICS
    return pimpl_->ray_budget_diagnostics_stats.sourceResolution;
#else
    return {0, 0};
#endif
}

bool Renderer::isReprojectionEnabled() const {
    return pimpl_->launchParams.enableReprojection;
}

bool Renderer::loadSTBNTextures(const std::string& directory) {
    return pimpl_->loadSTBNTextures(directory);
}

bool Renderer::areSTBNTexturesLoaded() const {
    return pimpl_->stbn_textures_loaded;
}

void Renderer::setNumWaves(int numWaves) {
    // Clamp to valid range
    numWaves = std::max(1, std::min(32, numWaves));
    pimpl_->launchParams.numWaves = numWaves;
}

int Renderer::getNumWaves() const {
    return pimpl_->launchParams.numWaves;
}

// Point light control methods
void Renderer::setPointLightEnabled(bool enabled) {
    pimpl_->launchParams.enablePointLight = enabled;
}

void Renderer::setPointLightPosition(const float3& position) {
    pimpl_->launchParams.pointLightPosition = position;
}

void Renderer::setPointLightIntensity(const float intensity) {
    pimpl_->launchParams.pointLightIntensity = intensity;
}

void Renderer::setAmbientTerm(const float ambient) {
    pimpl_->launchParams.ambientTerm = ambient;
}

bool Renderer::getPointLightEnabled() const {
    return pimpl_->launchParams.enablePointLight;
}

float3 Renderer::getPointLightPosition() const {
    return pimpl_->launchParams.pointLightPosition;
}

float Renderer::getPointLightIntensity() const {
    return pimpl_->launchParams.pointLightIntensity;
}

float Renderer::getAmbientTerm() const {
    return pimpl_->launchParams.ambientTerm;
}

void Renderer::setMacrocellHomogeneityThreshold(float threshold) {
    pimpl_->launchParams.macrocellHomogeneityThreshold = std::max(0.0f, std::min(0.25f, threshold));
}

float Renderer::getMacrocellHomogeneityThreshold() const {
    return pimpl_->launchParams.macrocellHomogeneityThreshold;
}

void Renderer::setUseExpectedValue(bool enabled) {
    pimpl_->launchParams.useExpectedValue = enabled;
}

bool Renderer::getUseExpectedValue() const {
    return pimpl_->launchParams.useExpectedValue;
}

void Renderer::setHomogeneityStochasticFalloff(float falloff) {
    pimpl_->launchParams.homogeneityStochasticFalloff = fmaxf(0.0f, fminf(0.5f, falloff));
}

float Renderer::getHomogeneityStochasticFalloff() const {
    return pimpl_->launchParams.homogeneityStochasticFalloff;
}

void Renderer::setDistanceCullStart(float start) {
    pimpl_->launchParams.distanceCullStart = fmaxf(0.0f, start);
}

float Renderer::getDistanceCullStart() const {
    return pimpl_->launchParams.distanceCullStart;
}

void Renderer::setDistanceCullBias(float bias) {
    pimpl_->launchParams.distanceCullBias = fmaxf(0.0f, fminf(1.0f, bias));
}

float Renderer::getDistanceCullBias() const {
    return pimpl_->launchParams.distanceCullBias;
}

void Renderer::setGhostPassesEnabled(bool enabled) {
    pimpl_->ghost_passes_enabled = enabled;
    if (!enabled) {
        pimpl_->ghost_cycle_active = false;
        pimpl_->ghost_debounce_waiting = false;
    }
}

bool Renderer::getGhostPassesEnabled() const {
    return pimpl_->ghost_passes_enabled;
}

void Renderer::setGhostPassCount(int count) {
    pimpl_->ghost_pass_count = std::max(1, std::min(64, count));
}

int Renderer::getGhostPassCount() const {
    return pimpl_->ghost_pass_count;
}

void Renderer::setGhostFramesPerSpike(int frames) {
    pimpl_->ghost_frames_per_spike = std::max(1, std::min(8, frames));
}

int Renderer::getGhostFramesPerSpike() const {
    return pimpl_->ghost_frames_per_spike;
}

int Renderer::getCacheSizeMB() const {
    return pimpl_->cache_size_mb;
}

void Renderer::clearCache() {
    if (pimpl_->cache_strategy == 1) {
        pimpl_->clearLazyCache();
    } else if (pimpl_->cache_strategy == 2) {
        pimpl_->clearTemporalCache();
    } else if (pimpl_->cache_strategy == 3) {
        pimpl_->clearAccumulationCache();
    } else if (pimpl_->cache_strategy == 4) {
        pimpl_->clearReservoirCache();
    }
    resetAccumulation();
}

//=============================================================================
// RENDERER FACTORY IMPLEMENTATION
//=============================================================================

std::unique_ptr<RendererBase> createRenderer(
    RenderStrategy strategy,
    INR::ModelType modelType,
    uint2 viewPortResolution,
    float renderScale)
{
    // Runtime dispatch - this is the ONLY place branching happens
    // All subsequent render() calls are branchless
    
    // Supported model types: FCNN, SIREN.
    if (modelType != INR::ModelType::FCNN && modelType != INR::ModelType::SIREN) {
        std::cerr << "Warning: Unsupported model type, falling back to FCNN" << std::endl;
    }
    
    // Create the legacy Renderer which handles all strategies
    // In the future, this could be expanded to create fully templated renderers
    return std::make_unique<Renderer>(strategy, viewPortResolution, renderScale);
}
