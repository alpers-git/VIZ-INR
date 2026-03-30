/**
 * @file optix_rt_tracker.cu
 * @brief Host-side implementation of the OptiX RT-core wavefront tracker.
 *
 * Optimizations:
 *  - Sparse BVH: only non-empty macrocells become primitives (~10% of grid).
 *  - BVH compaction: reduces AS memory by ~50%, better cache behaviour.
 *  - No per-primitive majorant buffer: intersection program reads the 3D
 *    majorant texture directly (eliminating a per-frame kernel + buffer).
 *  - RTLaunchParams carries the cudaTextureObject_t majorants_texture handle.
 */

#include "optix_rt_tracker.h"
#include "optix_rt_types.h"

#include <optix.h>
#include <optix_stubs.h>
#include <optix_function_table_definition.h>
#include <optix_stack_size.h>

#include <cuda_runtime.h>
#include <cuda.h>

#include "core/launch_parameters.h"
#include "accel/macrocell_grid.cuh"
#include "wavefront/wavefront_types.cuh"

#include <cstdio>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>
#include <stdexcept>
#ifdef VIZINR_PROFILE
#include <chrono>
#endif

// ─────────────────────────────────────────────────────────────────────────────
// Error-checking macros
// ─────────────────────────────────────────────────────────────────────────────

#define OPTIX_CHECK(call) do {                                              \
    OptixResult res = call;                                                 \
    if (res != OPTIX_SUCCESS)                                               \
        fprintf(stderr, "OptiX '%s' failed: %d (%s:%d)\n",                 \
                #call, (int)res, __FILE__, __LINE__);                       \
} while (0)

#define CUDA_CHECK(call) do {                                               \
    cudaError_t err = call;                                                 \
    if (err != cudaSuccess)                                                 \
        fprintf(stderr, "CUDA '%s' failed: %s (%s:%d)\n",                  \
                #call, cudaGetErrorString(err), __FILE__, __LINE__);        \
} while (0)

#define CU_CHECK(call) do {                                                 \
    CUresult err = call;                                                    \
    if (err != CUDA_SUCCESS) {                                              \
        const char* s; cuGetErrorString(err, &s);                           \
        fprintf(stderr, "CU '%s' failed: %s (%s:%d)\n",                    \
                #call, s ? s : "?", __FILE__, __LINE__);                    \
    }                                                                       \
} while (0)

static void optixLogCB(unsigned int level, const char* tag,
                        const char* msg, void*)
{
    if (level <= 2) fprintf(stderr, "[OptiX][%s] %s\n", tag, msg);
}

static std::string loadPtxFile(const char* path)
{
    std::ifstream f(path, std::ios::binary);
    if (!f.is_open()) return "";
    std::stringstream ss; ss << f.rdbuf();
    return ss.str();
}

// ─────────────────────────────────────────────────────────────────────────────
// Helper kernel: read TF-modulated majorants from 3D texture into a linear
// host-downloadable buffer (used during BVH build to decide which cells are
// non-empty).
// ─────────────────────────────────────────────────────────────────────────────
static __global__ void read_majorants_kernel(
    float* out,
    cudaTextureObject_t tex,
    uint3 dims,
    int total)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    int x = idx % dims.x;
    int y = (idx / dims.x) % dims.y;
    int z = idx / (dims.x * dims.y);
    out[idx] = tex3D<float>(tex, (x+0.5f)/dims.x, (y+0.5f)/dims.y, (z+0.5f)/dims.z);
}

// ─────────────────────────────────────────────────────────────────────────────
// Ctor / Dtor
// ─────────────────────────────────────────────────────────────────────────────

OptiXRTTracker::OptiXRTTracker() = default;
OptiXRTTracker::~OptiXRTTracker() { cleanup(); }

// ─────────────────────────────────────────────────────────────────────────────
// Initialize
// ─────────────────────────────────────────────────────────────────────────────

static void printGpuMemUsage(const char* label) {
    size_t free_bytes = 0, total_bytes = 0;
    cudaMemGetInfo(&free_bytes, &total_bytes);
    float used_MiB = (total_bytes - free_bytes) / (1024.f * 1024.f);
    printf("[OptiX mem] %-30s  GPU used: %.1f MiB\n", label, used_MiB);
}

void OptiXRTTracker::initialize()
{
    if (initialized_) return;
    printGpuMemUsage("before optixInit");
    OPTIX_CHECK(optixInit());
    printGpuMemUsage("after optixInit");
    createContext();
    printGpuMemUsage("after createContext");
    createModule();
    printGpuMemUsage("after createModule");
    createPipeline();
    printGpuMemUsage("after createPipeline");
    buildSBT();
    printGpuMemUsage("after buildSBT");
    CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&d_launch_params_),
                          sizeof(RTLaunchParams)));
    initialized_ = true;
    printGpuMemUsage("after full init");
    printf("[OptiXRTTracker] Initialized successfully\n");
}

void OptiXRTTracker::createContext()
{
    CUcontext cuCtx = nullptr;
    CU_CHECK(cuCtxGetCurrent(&cuCtx));
    OptixDeviceContextOptions opts = {};
    opts.logCallbackFunction = optixLogCB;
    opts.logCallbackLevel    = 3;
    OPTIX_CHECK(optixDeviceContextCreate(cuCtx, &opts, &context_));
}

void OptiXRTTracker::createModule()
{
    OptixModuleCompileOptions mco = {};
    mco.maxRegisterCount = OPTIX_COMPILE_DEFAULT_MAX_REGISTER_COUNT;
#ifdef NDEBUG
    mco.optLevel   = OPTIX_COMPILE_OPTIMIZATION_DEFAULT;
    mco.debugLevel = OPTIX_COMPILE_DEBUG_LEVEL_NONE;
#else
    mco.optLevel   = OPTIX_COMPILE_OPTIMIZATION_LEVEL_0;
    mco.debugLevel = OPTIX_COMPILE_DEBUG_LEVEL_FULL;
#endif

    OptixPipelineCompileOptions pco = {};
    pco.usesMotionBlur                  = false;
    pco.traversableGraphFlags           = OPTIX_TRAVERSABLE_GRAPH_FLAG_ALLOW_SINGLE_GAS;
    pco.numPayloadValues                = 4;
    pco.numAttributeValues              = 2;
    pco.exceptionFlags                  = OPTIX_EXCEPTION_FLAG_NONE;
    pco.pipelineLaunchParamsVariableName = "params";
    pco.usesPrimitiveTypeFlags          = OPTIX_PRIMITIVE_TYPE_FLAGS_CUSTOM;

    std::string ptx;
    const char* paths[] = {
        "optix_rt_programs.ptx",
        "../optix_rt_programs.ptx",
        RENDERER_SOURCE_DIR "/optix/optix_rt_programs.ptx",
    };
    for (auto p : paths) { ptx = loadPtxFile(p); if (!ptx.empty()) { printf("[OptiXRTTracker] Loaded PTX from: %s\n", p); break; } }
    if (ptx.empty()) { fprintf(stderr, "[OptiXRTTracker] ERROR: PTX not found\n"); return; }

    char log[2048]; size_t lsz = sizeof(log);
    OPTIX_CHECK(optixModuleCreate(context_, &mco, &pco, ptx.c_str(), ptx.size(), log, &lsz, &module_));
    if (lsz > 1) printf("[OptiX module] %s\n", log);
}

void OptiXRTTracker::createPipeline()
{
    OptixPipelineCompileOptions pco = {};
    pco.usesMotionBlur                  = false;
    pco.traversableGraphFlags           = OPTIX_TRAVERSABLE_GRAPH_FLAG_ALLOW_SINGLE_GAS;
    pco.numPayloadValues                = 4;
    pco.numAttributeValues              = 2;
    pco.exceptionFlags                  = OPTIX_EXCEPTION_FLAG_NONE;
    pco.pipelineLaunchParamsVariableName = "params";
    pco.usesPrimitiveTypeFlags          = OPTIX_PRIMITIVE_TYPE_FLAGS_CUSTOM;

    char log[2048]; size_t lsz;

    // Raygen
    { OptixProgramGroupDesc d = {}; d.kind = OPTIX_PROGRAM_GROUP_KIND_RAYGEN;
      d.raygen.module = module_; d.raygen.entryFunctionName = "__raygen__rt_traverse";
      OptixProgramGroupOptions o = {}; lsz = sizeof(log);
      OPTIX_CHECK(optixProgramGroupCreate(context_, &d, 1, &o, log, &lsz, &raygen_pg_)); }

    // Miss
    { OptixProgramGroupDesc d = {}; d.kind = OPTIX_PROGRAM_GROUP_KIND_MISS;
      d.miss.module = module_; d.miss.entryFunctionName = "__miss__exit_volume";
      OptixProgramGroupOptions o = {}; lsz = sizeof(log);
      OPTIX_CHECK(optixProgramGroupCreate(context_, &d, 1, &o, log, &lsz, &miss_pg_)); }

    // Hit group (intersection + closest-hit, no any-hit)
    { OptixProgramGroupDesc d = {}; d.kind = OPTIX_PROGRAM_GROUP_KIND_HITGROUP;
      d.hitgroup.moduleIS = module_; d.hitgroup.entryFunctionNameIS = "__intersection__delta_track";
      d.hitgroup.moduleCH = module_; d.hitgroup.entryFunctionNameCH = "__closesthit__store_sample";
      d.hitgroup.moduleAH = nullptr; d.hitgroup.entryFunctionNameAH = nullptr;
      OptixProgramGroupOptions o = {}; lsz = sizeof(log);
      OPTIX_CHECK(optixProgramGroupCreate(context_, &d, 1, &o, log, &lsz, &hitgroup_pg_)); }

    // Link
    OptixProgramGroup pgs[] = { raygen_pg_, miss_pg_, hitgroup_pg_ };
    OptixPipelineLinkOptions lo = {}; lo.maxTraceDepth = 1;
    lsz = sizeof(log);
    OPTIX_CHECK(optixPipelineCreate(context_, &pco, &lo, pgs, 3, log, &lsz, &pipeline_));
    if (lsz > 1) printf("[OptiX pipeline] %s\n", log);

    // Stack sizes
    OptixStackSizes ss = {};
    for (auto& pg : pgs) OPTIX_CHECK(optixUtilAccumulateStackSizes(pg, &ss, pipeline_));
    OPTIX_CHECK(optixPipelineSetStackSize(pipeline_, 0, 0, ss.cssIS + ss.cssCH, 1));
}

void OptiXRTTracker::buildSBT()
{
    auto upload = [](auto& pg, CUdeviceptr& dst, auto& rec) {
        OPTIX_CHECK(optixSbtRecordPackHeader(pg, &rec.header));
        CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&dst), sizeof(rec)));
        CUDA_CHECK(cudaMemcpy(reinterpret_cast<void*>(dst), &rec, sizeof(rec), cudaMemcpyHostToDevice));
    };
    RaygenRecord   rg = {}; upload(raygen_pg_,   d_raygen_record_,   rg);
    MissRecord     ms = {}; upload(miss_pg_,     d_miss_record_,     ms);
    HitGroupRecord hg = {}; upload(hitgroup_pg_, d_hitgroup_record_, hg);

    sbt_.raygenRecord                = d_raygen_record_;
    sbt_.missRecordBase              = d_miss_record_;
    sbt_.missRecordStrideInBytes     = sizeof(MissRecord);
    sbt_.missRecordCount             = 1;
    sbt_.hitgroupRecordBase          = d_hitgroup_record_;
    sbt_.hitgroupRecordStrideInBytes = sizeof(HitGroupRecord);
    sbt_.hitgroupRecordCount         = 1;
}

// ─────────────────────────────────────────────────────────────────────────────
// Build SPARSE + COMPACTED acceleration structure
// ─────────────────────────────────────────────────────────────────────────────

void OptiXRTTracker::buildAccelStructure(MacrocellGrid* d_grid)
{
    if (!initialized_ || !d_grid) return;
    printGpuMemUsage("before buildAccelStructure");
#ifdef VIZINR_PROFILE
    auto bvh_t0 = std::chrono::high_resolution_clock::now();
#endif

    MacrocellGrid grid;
    CUDA_CHECK(cudaMemcpy(&grid, d_grid, sizeof(MacrocellGrid), cudaMemcpyDeviceToHost));

    const uint3& dims = grid.dims;
    const int total_cells = dims.x * dims.y * dims.z;
    const float3 extent = grid.bounds.max - grid.bounds.min;
    const float3 cs = make_float3(extent.x/dims.x, extent.y/dims.y, extent.z/dims.z);

    float* d_maj_linear = nullptr;
    CUDA_CHECK(cudaMalloc(&d_maj_linear, total_cells * sizeof(float)));
    {
        int blk = 256, grd = (total_cells + blk - 1) / blk;
        read_majorants_kernel<<<grd, blk>>>(
            d_maj_linear, grid.d_majorants_texture, dims, total_cells);
        CUDA_CHECK(cudaDeviceSynchronize());
    }
    std::vector<float> h_majorants(total_cells);
    CUDA_CHECK(cudaMemcpy(h_majorants.data(), d_maj_linear,
                          total_cells * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaFree(d_maj_linear));

    struct OptixAabb { float minX,minY,minZ, maxX,maxY,maxZ; };

    std::vector<OptixAabb> h_aabbs;
    std::vector<int3>      h_cell_idx;
    h_aabbs.reserve(total_cells / 4);
    h_cell_idx.reserve(total_cells / 4);

    for (int z = 0; z < (int)dims.z; ++z)
    for (int y = 0; y < (int)dims.y; ++y)
    for (int x = 0; x < (int)dims.x; ++x) {
        int idx = z * dims.x * dims.y + y * dims.x + x;
        if (h_majorants[idx] < 1e-6f) continue;

        OptixAabb a;
        a.minX = grid.bounds.min.x + x * cs.x;
        a.minY = grid.bounds.min.y + y * cs.y;
        a.minZ = grid.bounds.min.z + z * cs.z;
        a.maxX = a.minX + cs.x;
        a.maxY = a.minY + cs.y;
        a.maxZ = a.minZ + cs.z;
        h_aabbs.push_back(a);
        h_cell_idx.push_back(make_int3(x, y, z));
    }

    num_primitives_ = (int)h_aabbs.size();
    printf("[OptiXRTTracker] Sparse BVH: %d / %d cells (%.1f%% culled)\n",
           num_primitives_, total_cells,
           100.0f * (1.0f - (float)num_primitives_ / total_cells));

    if (num_primitives_ == 0) {
        gas_handle_ = 0;
        needs_rebuild_ = false;
#ifdef VIZINR_PROFILE
        auto bvh_t1 = std::chrono::high_resolution_clock::now();
        double bvh_ms = std::chrono::duration<double, std::milli>(bvh_t1 - bvh_t0).count();
        printf("[PROFILE] GAS rebuild (empty): %.2f ms\n", bvh_ms);
#endif
        return;
    }

    if (d_aabb_buffer_)     cudaFree(reinterpret_cast<void*>(d_aabb_buffer_));
    if (d_cell_idx_buffer_) cudaFree(reinterpret_cast<void*>(d_cell_idx_buffer_));

    CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&d_aabb_buffer_),
                          num_primitives_ * sizeof(OptixAabb)));
    CUDA_CHECK(cudaMemcpy(reinterpret_cast<void*>(d_aabb_buffer_), h_aabbs.data(),
                          num_primitives_ * sizeof(OptixAabb), cudaMemcpyHostToDevice));

    CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&d_cell_idx_buffer_),
                          num_primitives_ * sizeof(int3)));
    CUDA_CHECK(cudaMemcpy(reinterpret_cast<void*>(d_cell_idx_buffer_), h_cell_idx.data(),
                          num_primitives_ * sizeof(int3), cudaMemcpyHostToDevice));

    OptixAccelBuildOptions accel_opts = {};
    accel_opts.buildFlags = OPTIX_BUILD_FLAG_PREFER_FAST_TRACE
                          | OPTIX_BUILD_FLAG_ALLOW_COMPACTION;
    accel_opts.operation  = OPTIX_BUILD_OPERATION_BUILD;

    unsigned int geom_flags[] = { OPTIX_GEOMETRY_FLAG_DISABLE_ANYHIT };
    OptixBuildInput bi = {};
    bi.type = OPTIX_BUILD_INPUT_TYPE_CUSTOM_PRIMITIVES;
    bi.customPrimitiveArray.aabbBuffers   = &d_aabb_buffer_;
    bi.customPrimitiveArray.numPrimitives = num_primitives_;
    bi.customPrimitiveArray.strideInBytes = sizeof(OptixAabb);
    bi.customPrimitiveArray.flags         = geom_flags;
    bi.customPrimitiveArray.numSbtRecords = 1;

    OptixAccelBufferSizes buf_sizes;
    OPTIX_CHECK(optixAccelComputeMemoryUsage(context_, &accel_opts, &bi, 1, &buf_sizes));

    CUdeviceptr d_temp = 0, d_uncompacted = 0;
    CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&d_temp), buf_sizes.tempSizeInBytes));
    CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&d_uncompacted), buf_sizes.outputSizeInBytes));

    OptixAccelEmitDesc emit = {};
    CUdeviceptr d_compacted_size = 0;
    CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&d_compacted_size), sizeof(size_t)));
    emit.type   = OPTIX_PROPERTY_TYPE_COMPACTED_SIZE;
    emit.result = d_compacted_size;

    OPTIX_CHECK(optixAccelBuild(
        context_, 0, &accel_opts, &bi, 1,
        d_temp, buf_sizes.tempSizeInBytes,
        d_uncompacted, buf_sizes.outputSizeInBytes,
        &gas_handle_, &emit, 1));

    CUDA_CHECK(cudaDeviceSynchronize());
    cudaFree(reinterpret_cast<void*>(d_temp));

    size_t compacted_size = 0;
    CUDA_CHECK(cudaMemcpy(&compacted_size, reinterpret_cast<void*>(d_compacted_size),
                          sizeof(size_t), cudaMemcpyDeviceToHost));
    cudaFree(reinterpret_cast<void*>(d_compacted_size));

    if (d_gas_output_) cudaFree(reinterpret_cast<void*>(d_gas_output_));

    if (compacted_size < buf_sizes.outputSizeInBytes) {
        CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&d_gas_output_), compacted_size));
        OPTIX_CHECK(optixAccelCompact(context_, 0, gas_handle_,
                                      d_gas_output_, compacted_size, &gas_handle_));
        CUDA_CHECK(cudaDeviceSynchronize());
        cudaFree(reinterpret_cast<void*>(d_uncompacted));
        gas_output_size_ = compacted_size;
    } else {
        d_gas_output_   = d_uncompacted;
        gas_output_size_ = buf_sizes.outputSizeInBytes;
    }

    needs_rebuild_ = false;
    printf("[OptiXRTTracker] BVH: %.2f MB (compacted from %.2f MB)\n",
           gas_output_size_ / (1024.f*1024.f),
           buf_sizes.outputSizeInBytes / (1024.f*1024.f));
    printGpuMemUsage("after buildAccelStructure");
#ifdef VIZINR_PROFILE
    auto bvh_t1 = std::chrono::high_resolution_clock::now();
    double bvh_ms = std::chrono::duration<double, std::milli>(bvh_t1 - bvh_t0).count();
    printf("[PROFILE] GAS rebuild: %.2f ms\n", bvh_ms);
#endif
}

// ─────────────────────────────────────────────────────────────────────────────
// Trace
// ─────────────────────────────────────────────────────────────────────────────

void OptiXRTTracker::trace(
    TraversalStateRT* ray_states,
    float4* sample_coords,
    int* sample_ray_indices,
    int* sample_count,
    int batch_capacity,
    int width, int height,
    const LaunchParameters& lp,
    MacrocellGrid* d_grid)
{
    if (!initialized_ || !gas_handle_ || !d_grid) return;

    MacrocellGrid h_grid;
    CUDA_CHECK(cudaMemcpy(&h_grid, d_grid, sizeof(MacrocellGrid), cudaMemcpyDeviceToHost));

    RTLaunchParams rp = {};
    rp.ray_states         = ray_states;
    rp.sample_coords      = sample_coords;
    rp.sample_ray_indices = sample_ray_indices;
    rp.sample_count       = sample_count;
    rp.batch_capacity     = batch_capacity;
    rp.width              = width;
    rp.height             = height;
    rp.traversable        = (unsigned long long)gas_handle_;

    rp.camera             = lp.camera;
    rp.inrBounds          = lp.inrBounds;
    rp.transferFunction   = lp.transferFunction;
    rp.dt                 = lp.dt;
    rp.timeStep           = lp.timeStep;
    rp.frameID            = lp.frameID;
    rp.macrocellHomogeneityThreshold = lp.macrocellHomogeneityThreshold;
    rp.useExpectedValue   = lp.useExpectedValue;
    rp.homogeneityStochasticFalloff  = lp.homogeneityStochasticFalloff;
    rp.distanceCullStart   = lp.distanceCullStart;
    rp.distanceCullBias    = lp.distanceCullBias;

    rp.grid_bounds_min    = h_grid.bounds.min;
    rp.grid_bounds_max    = h_grid.bounds.max;
    rp.grid_dims          = h_grid.dims;
    rp.d_minmax           = h_grid.d_minmax;
    rp.d_ev               = h_grid.d_ev;
    rp.d_correction_count = h_grid.d_correction_count;
    rp.majorants_texture  = h_grid.d_majorants_texture;
    rp.d_prim_cell_idx    = reinterpret_cast<int3*>(d_cell_idx_buffer_);

    rp.enablePointLight   = lp.enablePointLight;
    rp.pointLightPosition = lp.pointLightPosition;
    rp.enableRayBudgeting = lp.enableRayBudgeting;
    rp.forceFullFrame     = lp.forceFullFrame;
    rp.rayBudgetMode      = lp.rayBudgetMode;
    rp.rayBudgetBuffer    = lp.rayBudgetBuffer;
    rp.accumID            = lp.accumID;

    CUDA_CHECK(cudaMemcpy(reinterpret_cast<void*>(d_launch_params_), &rp,
                          sizeof(RTLaunchParams), cudaMemcpyHostToDevice));

    OPTIX_CHECK(optixLaunch(pipeline_, 0, d_launch_params_,
                            sizeof(RTLaunchParams), &sbt_,
                            width, height, 1));
}

// ─────────────────────────────────────────────────────────────────────────────
// Cleanup
// ─────────────────────────────────────────────────────────────────────────────

void OptiXRTTracker::cleanup()
{
    auto cfree = [](CUdeviceptr& p) { if (p) { cudaFree(reinterpret_cast<void*>(p)); p = 0; } };
    cfree(d_launch_params_);
    cfree(d_gas_output_);
    cfree(d_aabb_buffer_);
    cfree(d_cell_idx_buffer_);
    cfree(d_raygen_record_);
    cfree(d_miss_record_);
    cfree(d_hitgroup_record_);

    if (hitgroup_pg_) { optixProgramGroupDestroy(hitgroup_pg_); hitgroup_pg_ = nullptr; }
    if (miss_pg_)     { optixProgramGroupDestroy(miss_pg_);     miss_pg_ = nullptr; }
    if (raygen_pg_)   { optixProgramGroupDestroy(raygen_pg_);   raygen_pg_ = nullptr; }
    if (pipeline_)    { optixPipelineDestroy(pipeline_);        pipeline_ = nullptr; }
    if (module_)      { optixModuleDestroy(module_);            module_ = nullptr; }
    if (context_)     { optixDeviceContextDestroy(context_);    context_ = nullptr; }

    gas_handle_ = 0;
    initialized_ = false;
}
