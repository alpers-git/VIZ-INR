#pragma once

#include <cuda_runtime.h>
#include <mma.h>
#include <cuda_fp16.h>
#include <cuda_pipeline_primitives.h>  // For __pipeline_memcpy_async, __pipeline_commit, __pipeline_wait_prior
#include "common.cuh"

/**
 * @file wmma_linear.cuh
 * @brief WMMA (Tensor Core) based linear layer for batched neural network inference
 * 
 * This file implements batched linear layers using NVIDIA's WMMA (Warp Matrix 
 * Multiply-Accumulate) interface to leverage tensor cores. Each warp cooperatively
 * processes a batch of samples through matrix multiplication.
 * 
 * Key Design Decisions:
 * - Uses FP16 for weights and activations in tensor core operations
 * - Uses FP32 accumulators for numerical stability  
 * - Batch size of 16 samples per warp (WMMA_N = 16)
 * - Hidden dimension 256 = 16 tiles × 16 elements each
 * - Shared memory used for weight tile staging
 * 
 * Architecture Requirements: SM 7.0+ (Volta) with tensor cores
 * Tested on: SM 8.9 (Ada Lovelace / RTX 4070)
 */

namespace neural {
namespace wmma_impl {

using namespace nvcuda::wmma;

// WMMA tile dimensions for FP16 operations
constexpr int WMMA_M = 16;  // Output rows per tile
constexpr int WMMA_N = 16;  // Batch size (columns) per tile
constexpr int WMMA_K = 16;  // Input reduction dimension per tile

// Standard dimensions for our INR model
constexpr int HIDDEN_DIM = 256;           // Hidden layer width
constexpr int ENCODED_DIM = 256;          // Input after encoding (128 * 2)
constexpr int NUM_HIDDEN_TILES = HIDDEN_DIM / WMMA_M;  // = 16 tiles

// Bank-conflict-free padding for shared memory buffers.
// Shared memory has 32 banks × 4 bytes = 128-byte cycle.  A stride that is
// an exact multiple of 64 halfs (128 bytes) causes all 16 WMMA lanes to
// map to the same bank → 16-way conflict.
// WMMA constraint: ldm must be a multiple of 8 for half types, so pad by 8.
// B_TILE_STRIDE 24: gcd(12 words, 32 banks) = 4 → reduces 8-way → 4-way load conflict
// ACCUM_STRIDE 264: gcd(132 words, 32 banks) = 4 → reduces 16-way → 4-way store conflict
constexpr int B_TILE_PAD    = 8;                                  // B-tile row padding  (must be mult of 8 for WMMA)
constexpr int B_TILE_STRIDE = WMMA_K + B_TILE_PAD;               // 24: padded stride for tiled col-major input buffers
constexpr int ACCUM_PAD     = 8;                                  // Accum col padding   (must be mult of 8 for WMMA)
constexpr int ACCUM_STRIDE  = HIDDEN_DIM + ACCUM_PAD;            // 264: padded col-major stride for accumulator output

/**
 * @brief Convert FP32 array to FP16 in shared memory
 * 
 * Each thread in a warp handles a subset of elements.
 * 
 * @param fp32_src Source FP32 data (global or shared memory)
 * @param fp16_dst Destination FP16 data (shared memory)
 * @param count Number of elements to convert
 * @param lane Lane ID within warp (0-31)
 */
__device__ __forceinline__ void fp32_to_fp16_warp(
    const float* __restrict__ fp32_src,
    half* __restrict__ fp16_dst,
    int count,
    int lane)
{
    for (int i = lane; i < count; i += 32) {
        fp16_dst[i] = __float2half(fp32_src[i]);
    }
}

/**
 * @brief Convert FP16 array to FP32 in shared memory
 */
__device__ __forceinline__ void fp16_to_fp32_warp(
    const half* __restrict__ fp16_src,
    float* __restrict__ fp32_dst,
    int count,
    int lane)
{
    for (int i = lane; i < count; i += 32) {
        fp32_dst[i] = __half2float(fp16_src[i]);
    }
}

/**
 * @brief Load a weight tile from global memory (FP16) to shared memory — vectorized
 * 
 * Weights in global memory are pre-converted FP16, stored row-major: [out_features, in_features]
 * We load a WMMA_M × WMMA_K tile starting at (tile_row * WMMA_M, tile_col * WMMA_K)
 * Uses half2 vectorized loads to double throughput per memory transaction.
 * 
 * @param weights_fp16 Global FP16 weight matrix (pre-converted on upload)
 * @param smem_tile Shared memory FP16 tile destination [WMMA_M × WMMA_K]
 * @param tile_row Output tile row index
 * @param tile_col Input tile column index
 * @param in_features Total input features (stride for row access)
 * @param lane Lane ID within warp
 */
__device__ __forceinline__ void load_weight_tile_fp16(
    const half* __restrict__ weights_fp16,
    half* __restrict__ smem_tile,
    int tile_row,
    int tile_col,
    int in_features,
    int lane)
{
    const int start_row = tile_row * WMMA_M;
    const int start_col = tile_col * WMMA_K;
    
    // Vectorized: 256 halfs / 32 threads = 8 halfs per thread = 4 half2 per thread
    // Each half2 load reads 2 consecutive halfs (4 bytes) in one transaction.
    // Within each row, consecutive columns are contiguous in memory (row-major),
    // and WMMA_K=16 is even, so all loads are naturally half2-aligned.
    constexpr int HALF2_PER_THREAD = (WMMA_M * WMMA_K) / (32 * 2);  // = 4
    
    const half2* __restrict__ src_h2 = reinterpret_cast<const half2*>(weights_fp16);
    half2* dst_h2 = reinterpret_cast<half2*>(smem_tile);
    
    #pragma unroll
    for (int i = 0; i < HALF2_PER_THREAD; ++i) {
        int h2_idx = lane * HALF2_PER_THREAD + i;
        int elem_idx = h2_idx * 2;  // First half element of this half2
        int local_row = elem_idx / WMMA_K;
        int local_col = elem_idx % WMMA_K;
        int global_row = start_row + local_row;
        int global_col = start_col + local_col;
        
        // Vectorized 4-byte load from global → shared
        dst_h2[h2_idx] = __ldg(reinterpret_cast<const half2*>(
            &weights_fp16[global_row * in_features + global_col]));
    }
}

/**
 * @brief Asynchronously load a weight tile from global to shared memory via cp.async
 * 
 * Uses __pipeline_memcpy_async (cp.async hardware instruction on SM 8.0+) to copy
 * weight data from global memory directly to shared memory without going through
 * registers. This frees the warp to execute other instructions (e.g., mma_sync)
 * while the copy is in flight.
 * 
 * Each thread issues one 16-byte async copy (8 halfs) for maximum throughput.
 * Caller must __pipeline_commit() after this call and __pipeline_wait_prior()
 * before using the data (argument depends on pipeline depth).
 * 
 * @param weights_fp16 Global FP16 weight matrix (pre-converted on upload)
 * @param smem_tile Shared memory FP16 tile destination [WMMA_M × WMMA_K]
 * @param tile_row Output tile row index
 * @param tile_col Input tile column index
 * @param in_features Total input features (stride for row access)
 * @param lane Lane ID within warp
 */
__device__ __forceinline__ void async_load_weight_tile_fp16(
    const half* __restrict__ weights_fp16,
    half* __restrict__ smem_tile,
    int tile_row,
    int tile_col,
    int in_features,
    int lane)
{
    const int start_row = tile_row * WMMA_M;
    const int start_col = tile_col * WMMA_K;
    
    // 256 halfs / 32 threads = 8 halfs per thread = 16 bytes per thread.
    // Each thread's 8 halfs are contiguous in the same row (row-major layout),
    // so one 16-byte cp.async per thread achieves full coalescing.
    constexpr int HALFS_PER_THREAD = (WMMA_M * WMMA_K) / 32;  // = 8
    
    int elem_start = lane * HALFS_PER_THREAD;
    int local_row = elem_start / WMMA_K;
    int local_col = elem_start % WMMA_K;
    int global_row = start_row + local_row;
    int global_col = start_col + local_col;
    
    // Single 16-byte async copy: global → shared, bypassing registers
    __pipeline_memcpy_async(
        &smem_tile[elem_start],
        &weights_fp16[global_row * in_features + global_col],
        16);  // 16 bytes = 8 halfs
}

/**
 * @brief Load input batch tile to shared memory as FP16
 * 
 * Inputs are stored as batch of vectors: samples[batch_idx] contains coordinates
 * We need to form a column-major matrix [in_features, batch_size] for WMMA
 * 
 * @param inputs Batch of input vectors in shared memory (already FP16)
 * @param smem_tile Shared memory tile destination [WMMA_K × WMMA_N]
 * @param tile_row Input feature tile index
 * @param in_features Total input features
 * @param batch_size Actual batch size (may be < WMMA_N for padding)
 * @param lane Lane ID within warp
 */
__device__ __forceinline__ void load_input_tile_transposed(
    const half* __restrict__ inputs,  // [batch_size, in_features] row-major
    half* __restrict__ smem_tile,     // [WMMA_K, WMMA_N] col-major for WMMA
    int tile_row,
    int in_features,
    int batch_size,
    int lane)
{
    const int start_feat = tile_row * WMMA_K;
    
    constexpr int ELEMENTS_PER_THREAD = (WMMA_K * WMMA_N) / 32;
    
    #pragma unroll
    for (int i = 0; i < ELEMENTS_PER_THREAD; ++i) {
        int idx = lane * ELEMENTS_PER_THREAD + i;
        int local_k = idx / WMMA_N;  // Feature within tile
        int local_n = idx % WMMA_N;  // Batch index
        
        half val = __float2half(0.0f);
        if (local_n < batch_size && (start_feat + local_k) < in_features) {
            // Input is row-major [batch, features]
            val = inputs[local_n * in_features + (start_feat + local_k)];
        }
        // Output col-major for WMMA B fragment: element (k, n) at offset n * K + k
        smem_tile[local_n * WMMA_K + local_k] = val;
    }
}

/**
 * @brief Store output tile from accumulators to shared memory
 * 
 * @param frag_c Accumulator fragment containing results
 * @param smem_out Shared memory destination [WMMA_M × WMMA_N]
 * @param tile_row Output feature tile index
 * @param out_features Total output features
 */
template<typename AccFragmentType>
__device__ __forceinline__ void store_output_tile(
    const AccFragmentType& frag_c,
    half* __restrict__ smem_out,
    int tile_row,
    int out_features,
    int batch_size)
{
    const int start_row = tile_row * WMMA_M;

    // Store accumulator to shared memory (row-major)
    // Note: WMMA stores in a specific layout, use store_matrix_sync
    store_matrix_sync(smem_out + start_row * WMMA_N, frag_c, WMMA_N, mem_row_major);
}

/**
 * @brief Batched linear layer using WMMA tensor cores
 * 
 * Computes Y = W @ X + B for a batch of inputs
 * 
 * @tparam InFeatures Input dimension (must be multiple of 16)
 * @tparam OutFeatures Output dimension (must be multiple of 16)
 */
template<int InFeatures, int OutFeatures>
struct WMMALinear {
    static_assert(InFeatures % WMMA_K == 0, "InFeatures must be multiple of WMMA_K (16)");
    static_assert(OutFeatures % WMMA_M == 0, "OutFeatures must be multiple of WMMA_M (16)");
    
    static constexpr int NUM_K_TILES = InFeatures / WMMA_K;
    static constexpr int NUM_M_TILES = OutFeatures / WMMA_M;
    
    const half* weight;   // [OutFeatures, InFeatures] row-major, pre-converted FP16
    const float* bias;    // [OutFeatures] FP32 for accumulator precision
    
    __device__ WMMALinear(const half* w, const float* b) : weight(w), bias(b) {}
    
    /**
     * @brief Forward pass for a batch of samples with 3-stage cp.async pipeline
     * 
     * The warp cooperatively computes the linear transformation using tensor cores.
     * Input and output are in shared memory as FP16.
     * 
     * Uses triple-buffered weight tiles with a 3-stage cp.async pipeline:
     * 1 tile being computed + up to 2 tiles in-flight from global memory.
     * This hides the ~400-800 cycle global memory latency behind ~8-cycle
     * mma_sync operations far more effectively than a 2-stage pipeline.
     * 
     * @param smem_input Input batch in tiled col-major format [NUM_K_TILES][WMMA_N][WMMA_K] (FP16).
     *                   Each k_tile is a contiguous 16x16 col-major block that load_matrix_sync
     *                   can consume directly, eliminating per-tile transposition overhead.
     * @param smem_output Output batch [WMMA_N, OutFeatures] in shared memory (FP16, col-major via store_matrix_sync)
     * @param smem_weight_tile_tb Triple-buffered weight tiles [3 * WMMA_M * WMMA_K] (FP16)
     * @param batch_size Actual number of samples in batch (for boundary handling)
     * @param lane Lane ID within warp [0-31]
     */
    //
    // @tparam ColMajorInput  When true, smem_input is a plain padded col-major
    //         buffer [batch][feature] with leading dim ACCUM_STRIDE (the same
    //         layout store_matrix_sync produces), so element (k,n) lives at
    //         smem_input[n*ACCUM_STRIDE + k].  This lets a producer's accumulator
    //         output feed directly into the next matmul without re-tiling into the
    //         B_TILE_STRIDE layout — used by CoordNet to drop a 12KB tiled buffer.
    //         When false (default), smem_input is the tiled col-major layout
    //         [NUM_K_TILES][WMMA_N][B_TILE_STRIDE] (FCNN / SIREN path, unchanged).
    template<bool ColMajorInput = false>
    __device__ void forward_batch(
        const half* __restrict__ smem_input,
        half* __restrict__ smem_output,
        half* __restrict__ smem_weight_tile_tb,
        int batch_size,
        int lane) const
    {
        constexpr int WT_SIZE = WMMA_M * WMMA_K;  // 256 halfs per weight tile buffer
        constexpr int STAGES = 3;                  // Pipeline depth (triple-buffered)

        // Process each output tile row (M dimension = output features)
        #pragma unroll 1
        for (int m_tile = 0; m_tile < NUM_M_TILES; ++m_tile) {
            // Declare WMMA fragments — half accumulator saves 8 KB/warp vs float
            fragment<matrix_a, WMMA_M, WMMA_N, WMMA_K, half, row_major> frag_a;
            fragment<matrix_b, WMMA_M, WMMA_N, WMMA_K, half, col_major> frag_b;
            fragment<accumulator, WMMA_M, WMMA_N, WMMA_K, half> frag_c;

            // Initialize accumulator to zero
            fill_fragment(frag_c, (half)0.0f);
            
            // Prologue: fill the pipeline with up to STAGES weight tiles
            constexpr int PREFETCH_COUNT = STAGES < NUM_K_TILES ? STAGES : NUM_K_TILES;
            #pragma unroll
            for (int s = 0; s < PREFETCH_COUNT; ++s) {
                async_load_weight_tile_fp16(
                    weight, smem_weight_tile_tb + (s % STAGES) * WT_SIZE,
                    m_tile, s, InFeatures, lane);
                __pipeline_commit();
            }
            
            // Main loop: 3-stage pipeline keeps up to 2 copies in-flight
            // while mma_sync executes on the current tile.
            #pragma unroll 1
            for (int k_tile = 0; k_tile < NUM_K_TILES; ++k_tile) {
                // Drain just enough so tile k_tile is ready.
                // Steady state (STAGES tiles in pipeline): wait_prior(STAGES-1).
                // Near the tail, fewer tiles remain so we lower the limit.
                if (k_tile + (STAGES - 1) < NUM_K_TILES)
                    __pipeline_wait_prior(STAGES - 1);   // steady: keep 2 in-flight
                else if (k_tile + 1 < NUM_K_TILES)
                    __pipeline_wait_prior(1);             // tail: keep 1 in-flight
                else
                    __pipeline_wait_prior(0);             // last tile: drain all
                __syncwarp();
                
                half* cur_wt = smem_weight_tile_tb + (k_tile % STAGES) * WT_SIZE;
                
                // Load WMMA fragments directly from pre-tiled shared memory
                load_matrix_sync(frag_a, cur_wt, WMMA_K);
                if constexpr (ColMajorInput) {
                    // Plain padded col-major [batch][feature]: B(k,n) at n*ACCUM_STRIDE+k.
                    // Tile k starts at column feature k_tile*WMMA_K; ldm = ACCUM_STRIDE.
                    load_matrix_sync(frag_b, smem_input + k_tile * WMMA_K, ACCUM_STRIDE);
                } else {
                    // Input is tiled col-major with padding: tile k at smem_input + k*(B_TILE_STRIDE*N)
                    // B_TILE_STRIDE breaks the 4-way bank conflict of stride-16 loads.
                    load_matrix_sync(frag_b, smem_input + k_tile * (B_TILE_STRIDE * WMMA_N), B_TILE_STRIDE);
                }
                
                // Issue async prefetch for tile k_tile + STAGES into freed buffer.
                // (k_tile + STAGES) % STAGES == k_tile % STAGES, so we reuse the
                // buffer we just consumed — safe because load_matrix_sync already
                // captured the data into register fragments.
                if (k_tile + STAGES < NUM_K_TILES) {
                    async_load_weight_tile_fp16(
                        weight,
                        smem_weight_tile_tb + ((k_tile + STAGES) % STAGES) * WT_SIZE,
                        m_tile, k_tile + STAGES, InFeatures, lane);
                    __pipeline_commit();
                }
                
                // Tensor core: C[M,N] += A[M,K] @ B[K,N]
                mma_sync(frag_c, frag_a, frag_b, frag_c);
            }
            
            __syncwarp();
            
            // Store directly to output in [batch, features] layout.
            // Col-major store with stride=ACCUM_STRIDE (258) places C[m,n] at
            // smem_output[start_out_row + n*ACCUM_STRIDE + m], i.e.
            // accum[sample_n * ACCUM_STRIDE + feature_start + m].
            // Padding of +2 breaks the 16-way bank conflict that occurred with
            // stride=256 (exact multiple of 64 halfs per bank cycle).
            int start_out_row = m_tile * WMMA_M;
            store_matrix_sync(smem_output + start_out_row, frag_c, ACCUM_STRIDE, mem_col_major);
        }

        __syncwarp();
        // NOTE: Bias is NOT applied here — callers fuse bias into
        // their activation/conversion pass to avoid a separate read-modify-write
        // over the full accum buffer.
    }
};

/**
 * @brief Apply Swish activation in-place on FP32 data
 * 
 * Swish(x) = x * sigmoid(x) = x / (1 + exp(-x))
 */
__device__ __forceinline__ void apply_swish_warp(
    float* __restrict__ data,
    int count,
    int lane)
{
    for (int i = lane; i < count; i += 32) {
        float x = data[i];
        data[i] = x * __frcp_rn(1.0f + __expf(-x));
    }
}

/**
 * @brief Apply ReLU activation in-place on FP32 data
 */
__device__ __forceinline__ void apply_relu_warp(
    float* __restrict__ data,
    int count,
    int lane)
{
    for (int i = lane; i < count; i += 32) {
        data[i] = fmaxf(data[i], 0.0f);
    }
}

/**
 * @brief Convert FP32 output to FP16 input for next layer
 * 
 * Data is in [batch, features] row-major format
 */
__device__ __forceinline__ void convert_output_to_input(
    const float* __restrict__ fp32_out,  // [batch, out_features] 
    half* __restrict__ fp16_in,          // [batch, out_features]
    int batch_size,
    int features,
    int lane)
{
    int total = batch_size * features;
    for (int i = lane; i < total; i += 32) {
        fp16_in[i] = __float2half(fp32_out[i]);
    }
}

/**
 * @brief Linear layer with Swish activation using tensor cores
 */
template<int InFeatures, int OutFeatures>
struct WMMALinearSwish {
    WMMALinear<InFeatures, OutFeatures> linear;
    
    __device__ WMMALinearSwish(const half* w, const float* b) : linear(w, b) {}
    
    /**
     * @brief Forward pass with Swish activation
     *
     * Uses half accumulator (saves 8 KB/warp vs FP32). Swish is computed in FP32
     * registers via __half2float for precision, then stored back as FP16.
     *
     * @param smem_input   FP16 input in tiled col-major [NUM_K_TILES][WMMA_N][WMMA_K]
     * @param smem_output  FP16 output scratch [WMMA_N, OutFeatures] (half accum + result)
     * @param smem_weight_tile Triple-buffered weight tile scratch [3 * WMMA_M x WMMA_K]
     * @param batch_size   Actual batch size
     * @param lane         Warp lane ID
     */
    __device__ void forward_batch(
        const half* __restrict__ smem_input,
        half* __restrict__ smem_output,
        half* __restrict__ smem_weight_tile,
        int batch_size,
        int lane) const
    {
        // Linear transformation via tensor cores → half output in smem_output
        linear.forward_batch(smem_input, smem_output, smem_weight_tile, batch_size, lane);

        __syncwarp();

        // Apply Swish in FP32 registers, write back as FP16 in-place.
        // Accum uses padded col-major stride (ACCUM_STRIDE=258) so we
        // compute the real address from (sample, feat).
        int total = batch_size * OutFeatures;
        for (int i = lane; i < total; i += 32) {
            int sample = i / OutFeatures;
            int feat   = i % OutFeatures;
            int idx    = sample * ACCUM_STRIDE + feat;
            float x = __half2float(smem_output[idx]);
            smem_output[idx] = __float2half(x * __frcp_rn(1.0f + __expf(-x)));
        }

        __syncwarp();
    }
};

} // namespace wmma_impl
} // namespace neural
