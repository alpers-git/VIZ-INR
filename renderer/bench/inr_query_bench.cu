/**
 * @file inr_query_bench.cu
 * @brief Micro-benchmark: cost of one INR query vs. one fetch from a presampled
 *        volume in texture memory.
 *
 * The INR is first presampled (at the voxel centres of an R^3 grid, at a fixed
 * timestep) into a 3D cudaArray bound as a texture object.  Every trial then
 * draws N fresh uniform-random (x,y,z) positions inside the volume domain and
 * times each method on exactly the same queries:
 *
 *   scalar_inr     one thread per sample, per-thread MLP (no batching, no tensor
 *                  cores) -- the "no enhancements" baseline.
 *   tc_inr         the renderer's warp-batched WMMA path: sample_batch_warp*<NoCacheTag>
 *                  with the same launch config as batched_inr_eval_fused_kernel
 *                  (16 samples/warp, 2 warps/block, per-warp smem workspace).
 *   texture_fetch  one thread per sample, tex3D() from the presampled volume
 *                  (hardware trilinear filtering by default).
 *
 * Only kernel time is measured (cudaEvent around each launch); coordinate
 * generation happens outside the timed region.  Raw per-trial timings go to CSV.
 *
 * Usage:
 *   inr_query_bench --inr <model> [--samples 1048576] [--trials 1000]
 *                   [--volume-res 512] [--filter linear|point] [--t -1]
 *                   [--bounds xmin ymin zmin xmax ymax zmax] [--tr tmin tmax]
 *                   [--csv inr_query_bench.csv] [--seed 1]
 */

#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

#include "inr/inr.h"
#define BATCHED_SAMPLER_SKIP_KERNEL   // no launchParams dependency
#include "batched_sampler.cuh"

#define CK(call)                                                               \
    do {                                                                       \
        cudaError_t e_ = (call);                                               \
        if (e_ != cudaSuccess) {                                               \
            std::fprintf(stderr, "CUDA error %s at %s:%d\n",                   \
                         cudaGetErrorString(e_), __FILE__, __LINE__);          \
            std::exit(1);                                                      \
        }                                                                      \
    } while (0)

using namespace batched_sampler;
using namespace neural;

// ---------------------------------------------------------------------------
// Model-type traits: map the scalar/batched device structs to the renderer's
// warp sampler entry points and smem workspace.
// ---------------------------------------------------------------------------
struct FCNNTraits {
    using Scalar = FCNNModelDevice;
    using Batched = FCNNModelDeviceBatched;
    using Workspace = BatchEvalWorkspace;
    __device__ static void sample(const float4* c, float* v, int n, const Batched* m,
                                  Workspace& ws, int lane, unsigned seed) {
        sample_batch_warp<NoCacheTag>(c, v, n, m, nullptr, ws, lane, seed);
    }
};
struct SIRENTraits {
    using Scalar = SIRENModelDevice;
    using Batched = SIRENModelDeviceBatched;
    using Workspace = BatchEvalWorkspace;
    __device__ static void sample(const float4* c, float* v, int n, const Batched* m,
                                  Workspace& ws, int lane, unsigned seed) {
        sample_batch_warp_siren<NoCacheTag>(c, v, n, m, nullptr, ws, lane, seed);
    }
};
struct CoordNetTraits {
    using Scalar = CoordNetModelDevice;
    using Batched = CoordNetModelDeviceBatched;
    using Workspace = CoordNetBatchEvalWorkspace;
    __device__ static void sample(const float4* c, float* v, int n, const Batched* m,
                                  Workspace& ws, int lane, unsigned seed) {
        sample_batch_warp_coordnet<NoCacheTag>(c, v, n, m, nullptr, ws, lane, seed);
    }
};

// ---------------------------------------------------------------------------
// Kernels
// ---------------------------------------------------------------------------
__device__ __forceinline__ unsigned int pcg_hash(unsigned int v) {
    unsigned int state = v * 747796405u + 2891336453u;
    unsigned int word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}
__device__ __forceinline__ float u01(unsigned int h) { return (h >> 8) * (1.0f / 16777216.0f); }

__global__ void gen_uniform_coords(float4* out, int n, unsigned int seed,
                                   float3 bmin, float3 bmax, float t) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    unsigned int h = pcg_hash(i ^ pcg_hash(seed));
    unsigned int h1 = pcg_hash(h), h2 = pcg_hash(h1), h3 = pcg_hash(h2);
    out[i] = make_float4(bmin.x + u01(h1) * (bmax.x - bmin.x),
                         bmin.y + u01(h2) * (bmax.y - bmin.y),
                         bmin.z + u01(h3) * (bmax.z - bmin.z), t);
}

// Voxel-centre world coordinates of one z-slice of an R^3 grid.
__global__ void gen_slice_coords(float4* out, int R, int z, float3 bmin, float3 bmax, float t) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= R * R) return;
    int x = i % R, y = i / R;
    out[i] = make_float4(bmin.x + (x + 0.5f) / R * (bmax.x - bmin.x),
                         bmin.y + (y + 0.5f) / R * (bmax.y - bmin.y),
                         bmin.z + (z + 0.5f) / R * (bmax.z - bmin.z), t);
}

// (1) Baseline: one thread = one sample, per-thread MLP.
template<typename T>
__global__ void scalar_inr_kernel(const float4* __restrict__ coords, float* __restrict__ out,
                                  int n, const typename T::Scalar* __restrict__ model) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = model->evaluate(coords[i]);
}

// (2) Renderer's warp-batched WMMA sampler (mirrors batched_inr_eval_fused_kernel).
template<typename T>
__global__ __launch_bounds__(64, 2)
void tc_inr_kernel(const float4* __restrict__ coords, float* __restrict__ out, int n,
                   const typename T::Batched* __restrict__ model) {
    extern __shared__ char shared_mem[];
    int warp_id = threadIdx.x / WARP_SIZE;
    int lane = threadIdx.x % WARP_SIZE;
    int warp_global_id = blockIdx.x * (blockDim.x / WARP_SIZE) + warp_id;
    int batch_start = warp_global_id * batched_sampler::TC_BATCH_SIZE;
    if (batch_start >= n) return;
    int batch_size = min(batched_sampler::TC_BATCH_SIZE, n - batch_start);
    auto* ws = reinterpret_cast<typename T::Workspace*>(shared_mem) + warp_id;
    T::sample(coords + batch_start, out + batch_start, batch_size, model, *ws, lane,
              0x9E3779B9u ^ warp_global_id);
}

// (3) Presampled volume: one thread = one sample, tex3D().
__global__ void texture_fetch_kernel(const float4* __restrict__ coords, float* __restrict__ out,
                                     int n, cudaTextureObject_t tex, float3 bmin, float3 inv_ext) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float4 c = coords[i];
    out[i] = tex3D<float>(tex, (c.x - bmin.x) * inv_ext.x,
                               (c.y - bmin.y) * inv_ext.y,
                               (c.z - bmin.z) * inv_ext.z);
}

// ---------------------------------------------------------------------------
// Host side
// ---------------------------------------------------------------------------
struct Stats { double mean, stdev, median, p5, p95, mn, mx; };

static Stats compute_stats(std::vector<float> v) {
    std::sort(v.begin(), v.end());
    double sum = 0, sq = 0;
    for (float x : v) { sum += x; sq += double(x) * x; }
    const double n = double(v.size());
    const double mean = sum / n;
    auto pct = [&](double p) { return double(v[std::min(v.size() - 1, size_t(p * (v.size() - 1) + 0.5))]); };
    return { mean, std::sqrt(std::max(0.0, sq / n - mean * mean)), pct(0.5), pct(0.05), pct(0.95), v.front(), v.back() };
}

struct Method {
    const char* name;
    std::vector<float> ms;
    float* d_out = nullptr;
};

static void compare(const char* label, const float* d_ref, const float* d_test, int N) {
    std::vector<float> a(N), b(N);
    CK(cudaMemcpy(a.data(), d_ref, N * sizeof(float), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(b.data(), d_test, N * sizeof(float), cudaMemcpyDeviceToHost));
    double maxErr = 0, meanErr = 0;
    for (int i = 0; i < N; ++i) { double d = std::fabs(double(a[i]) - b[i]); maxErr = std::max(maxErr, d); meanErr += d; }
    std::printf("Sanity: |scalar_inr - %-13s| mean %.3e  max %.3e\n", label, meanErr / N, maxErr);
}

template<typename T>
static int run(const INR::INRModelBase& inr, int N, int trials, int warmup, int R, bool linear,
               float3 bmin, float3 bmax, float t, unsigned int seed, const std::string& csvPath) {
    auto* d_scalar = reinterpret_cast<const typename T::Scalar*>(inr.getDeviceModel());
    auto* d_batched = reinterpret_cast<const typename T::Batched*>(inr.getDeviceModelBatched());
    if (!d_scalar || !d_batched) {
        std::cerr << "Model is missing a scalar or batched device representation\n";
        return 1;
    }

    // --- Launch configs -----------------------------------------------------
    constexpr int WARPS_PER_BLOCK = 2;
    constexpr int TPB_TC = WARPS_PER_BLOCK * WARP_SIZE;
    constexpr int SAMPLES_PER_TC_BLOCK = WARPS_PER_BLOCK * batched_sampler::TC_BATCH_SIZE;
    const size_t smem = WARPS_PER_BLOCK * sizeof(typename T::Workspace);
    CK(cudaFuncSetAttribute(tc_inr_kernel<T>, cudaFuncAttributeMaxDynamicSharedMemorySize, int(smem)));
    auto launch_tc = [&](const float4* c, float* o, int n) {
        tc_inr_kernel<T><<<(n + SAMPLES_PER_TC_BLOCK - 1) / SAMPLES_PER_TC_BLOCK, TPB_TC, smem>>>(c, o, n, d_batched);
    };
    constexpr int TPB = 128;
    const int blocks = (N + TPB - 1) / TPB;

    // --- Presample the INR into an R^3 volume (TC path, slice by slice) -----
    std::printf("Presampling INR into %d^3 volume (%.0f MB) at t=%.4f ...\n",
                R, double(R) * R * R * sizeof(float) / (1024.0 * 1024.0), t);
    float* d_vol;
    float4* d_slice;
    CK(cudaMalloc(&d_vol, size_t(R) * R * R * sizeof(float)));
    CK(cudaMalloc(&d_slice, size_t(R) * R * sizeof(float4)));
    cudaEvent_t e0, e1;
    CK(cudaEventCreate(&e0));
    CK(cudaEventCreate(&e1));
    CK(cudaEventRecord(e0));
    for (int z = 0; z < R; ++z) {
        gen_slice_coords<<<(R * R + 255) / 256, 256>>>(d_slice, R, z, bmin, bmax, t);
        launch_tc(d_slice, d_vol + size_t(z) * R * R, R * R);
    }
    CK(cudaEventRecord(e1));
    CK(cudaEventSynchronize(e1));
    float presampleMs;
    CK(cudaEventElapsedTime(&presampleMs, e0, e1));
    std::printf("Presampling took %.1f ms\n", presampleMs);

    cudaArray_t volArray;
    cudaChannelFormatDesc fmt = cudaCreateChannelDesc<float>();
    const cudaExtent extent = make_cudaExtent(R, R, R);
    CK(cudaMalloc3DArray(&volArray, &fmt, extent));
    cudaMemcpy3DParms cp{};
    cp.srcPtr = make_cudaPitchedPtr(d_vol, R * sizeof(float), R, R);
    cp.dstArray = volArray;
    cp.extent = extent;
    cp.kind = cudaMemcpyDeviceToDevice;
    CK(cudaMemcpy3D(&cp));
    CK(cudaFree(d_vol));
    CK(cudaFree(d_slice));

    cudaResourceDesc rd{};
    rd.resType = cudaResourceTypeArray;
    rd.res.array.array = volArray;
    cudaTextureDesc td{};
    td.addressMode[0] = td.addressMode[1] = td.addressMode[2] = cudaAddressModeClamp;
    td.filterMode = linear ? cudaFilterModeLinear : cudaFilterModePoint;
    td.readMode = cudaReadModeElementType;
    td.normalizedCoords = 1;
    cudaTextureObject_t tex;
    CK(cudaCreateTextureObject(&tex, &rd, &td, nullptr));
    const float3 inv_ext = make_float3(1.f / (bmax.x - bmin.x), 1.f / (bmax.y - bmin.y), 1.f / (bmax.z - bmin.z));

    // --- Buffers ------------------------------------------------------------
    float4* d_coords;
    CK(cudaMalloc(&d_coords, size_t(N) * sizeof(float4)));
    std::vector<Method> methods = { {"scalar_inr"}, {"tc_inr"}, {"texture_fetch"} };
    for (auto& m : methods) CK(cudaMalloc(&m.d_out, size_t(N) * sizeof(float)));

    auto launch = [&](int idx) {
        switch (idx) {
            case 0: scalar_inr_kernel<T><<<blocks, TPB>>>(d_coords, methods[0].d_out, N, d_scalar); break;
            case 1: launch_tc(d_coords, methods[1].d_out, N); break;
            case 2: texture_fetch_kernel<<<blocks, TPB>>>(d_coords, methods[2].d_out, N, tex, bmin, inv_ext); break;
        }
    };
    auto gen = [&](unsigned int s) {
        gen_uniform_coords<<<(N + 255) / 256, 256>>>(d_coords, N, s, bmin, bmax, t);
    };

    // --- Warmup + sanity check (all methods vs scalar reference) ------------
    gen(seed ^ 0xABCDEFu);
    for (int w = 0; w < warmup; ++w)
        for (int i = 0; i < (int)methods.size(); ++i) launch(i);
    CK(cudaDeviceSynchronize());
    compare("tc_inr", methods[0].d_out, methods[1].d_out, N);
    compare("texture_fetch", methods[0].d_out, methods[2].d_out, N);

    // --- Timed trials: fresh random coords per trial, methods interleaved ---
    for (auto& m : methods) m.ms.reserve(trials);
    for (int tr = 0; tr < trials; ++tr) {
        gen(seed + 7919u * tr);
        CK(cudaDeviceSynchronize());
        for (int i = 0; i < (int)methods.size(); ++i) {
            CK(cudaEventRecord(e0));
            launch(i);
            CK(cudaEventRecord(e1));
            CK(cudaEventSynchronize(e1));
            float ms;
            CK(cudaEventElapsedTime(&ms, e0, e1));
            methods[i].ms.push_back(ms);
        }
        if ((tr + 1) % 100 == 0) std::fprintf(stderr, "  trial %d/%d\n", tr + 1, trials);
    }
    CK(cudaGetLastError());

    // --- Report -------------------------------------------------------------
    std::printf("\nSamples/trial: %d   Trials: %d   Volume: %d^3 float, %s filtering\n",
                N, trials, R, linear ? "trilinear" : "nearest");
    std::printf("%-14s %10s %9s %10s %10s %10s %12s %13s %10s\n",
                "method", "mean_ms", "std_ms", "median_ms", "p5_ms", "p95_ms",
                "ns/sample", "Msamples/s", "speedup");
    const double baseline = compute_stats(methods[0].ms).mean;
    for (auto& m : methods) {
        Stats s = compute_stats(m.ms);
        std::printf("%-14s %10.4f %9.4f %10.4f %10.4f %10.4f %12.4f %13.1f %9.1fx\n",
                    m.name, s.mean, s.stdev, s.median, s.p5, s.p95,
                    s.mean * 1e6 / N, N / (s.mean * 1e3), baseline / s.mean);
    }
    std::printf("\ntexture_fetch vs tc_inr: %.1fx faster\n",
                compute_stats(methods[1].ms).mean / compute_stats(methods[2].ms).mean);

    if (!csvPath.empty()) {
        std::ofstream csv(csvPath);
        csv << "trial,method,ms,ns_per_sample\n";
        for (auto& m : methods)
            for (int tr = 0; tr < trials; ++tr)
                csv << tr << ',' << m.name << ',' << m.ms[tr] << ',' << m.ms[tr] * 1e6 / N << '\n';
        std::printf("Raw per-trial timings written to %s\n", csvPath.c_str());
    }

    for (auto& m : methods) cudaFree(m.d_out);
    cudaFree(d_coords);
    cudaDestroyTextureObject(tex);
    cudaFreeArray(volArray);
    cudaEventDestroy(e0);
    cudaEventDestroy(e1);
    return 0;
}

int main(int argc, char** argv) {
    std::string inrPath, csvPath = "inr_query_bench.csv";
    int N = 1 << 20, trials = 1000, warmup = 10, R = 512;
    bool linear = true;
    unsigned int seed = 1;
    float bounds[6] = { -1, -1, -1, 1, 1, 1 };
    float tr[2] = { -1, 1 };
    float t = -1.0f;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() -> const char* {
            if (i + 1 >= argc) { std::cerr << "Missing value for " << a << "\n"; std::exit(1); }
            return argv[++i];
        };
        if (a == "--inr" || a == "-i") inrPath = next();
        else if (a == "--samples" || a == "-n") N = std::atoi(next());
        else if (a == "--trials") trials = std::atoi(next());
        else if (a == "--warmup") warmup = std::atoi(next());
        else if (a == "--volume-res") R = std::atoi(next());
        else if (a == "--filter") linear = std::string(next()) != "point";
        else if (a == "--t" || a == "-t") t = float(std::atof(next()));
        else if (a == "--seed") seed = unsigned(std::atoi(next()));
        else if (a == "--csv") csvPath = next();
        else if (a == "--bounds") for (float& b : bounds) b = float(std::atof(next()));
        else if (a == "--tr") for (float& v : tr) v = float(std::atof(next()));
        else { std::cerr << "Unknown argument: " << a << "\n"; return 1; }
    }
    if (inrPath.empty()) {
        std::cerr << "Usage: inr_query_bench --inr <model> [--samples N] [--trials T] [--warmup W]\n"
                     "       [--volume-res R] [--filter linear|point] [--t timestep]\n"
                     "       [--bounds xmin ymin zmin xmax ymax zmax] [--tr tmin tmax]\n"
                     "       [--seed S] [--csv path]\n";
        return 1;
    }

    const float3 bmin = make_float3(bounds[0], bounds[1], bounds[2]);
    const float3 bmax = make_float3(bounds[3], bounds[4], bounds[5]);
    auto inr = INR::createINRModel(inrPath, AABox<float3>{ bmin, bmax });
    if (!inr) return 1;
    // Same default input domain as the viewer (--bounds + -tr).
    inr->setInputDomain(make_float4(bmin.x, bmin.y, bmin.z, tr[0]), make_float4(bmax.x, bmax.y, bmax.z, tr[1]));
    if (!inr->initialize() || !inr->isReady()) { std::cerr << "Model initialization failed\n"; return 1; }

    cudaDeviceProp prop;
    CK(cudaGetDeviceProperties(&prop, 0));
    std::printf("GPU: %s (SM %d.%d, %d SMs, L2 %d MB)\n", prop.name, prop.major, prop.minor,
                prop.multiProcessorCount, prop.l2CacheSize >> 20);
    std::printf("Model: %s\n", inr->getModelInfo().c_str());

    switch (inr->getModelType()) {
        case INR::ModelType::FCNN:     return run<FCNNTraits>(*inr, N, trials, warmup, R, linear, bmin, bmax, t, seed, csvPath);
        case INR::ModelType::SIREN:    return run<SIRENTraits>(*inr, N, trials, warmup, R, linear, bmin, bmax, t, seed, csvPath);
        case INR::ModelType::COORDNET: return run<CoordNetTraits>(*inr, N, trials, warmup, R, linear, bmin, bmax, t, seed, csvPath);
    }
    return 1;
}
