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
 * Caller must __pipeline_commit() after this call and __pipeline_wait_prior(0)
 * before using the data.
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
    float* __restrict__ smem_out,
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
     * @brief Forward pass for a batch of samples with cp.async weight prefetching
     * 
     * The warp cooperatively computes the linear transformation using tensor cores.
     * Input and output are in shared memory as FP16.
     * 
     * Uses double-buffered weight tiles with cp.async to overlap global memory
     * loads with tensor core computation. While mma_sync executes on the current
     * weight tile, the next tile is asynchronously loaded via the hardware copy
     * engine (cp.async on SM 8.0+), hiding memory latency.
     * 
     * @param smem_input Input batch [WMMA_N, InFeatures] in shared memory (FP16, row-major)
     * @param smem_output Output batch [WMMA_N, OutFeatures] in shared memory (FP32, row-major)
     * @param smem_weight_tile_db Double-buffered weight tiles [2 * WMMA_M * WMMA_K] (FP16)
     * @param smem_input_tile Scratch space for input tile [WMMA_K × WMMA_N] (FP16)
     * @param smem_wmma_scratch Scratch space for WMMA store [WMMA_M × WMMA_N] (FP32, shared memory required)
     * @param batch_size Actual number of samples in batch (for boundary handling)
     * @param lane Lane ID within warp [0-31]
     */
    __device__ void forward_batch(
        const half* __restrict__ smem_input,
        float* __restrict__ smem_output,
        half* __restrict__ smem_weight_tile_db,
        half* __restrict__ smem_input_tile,
        float* __restrict__ smem_wmma_scratch,
        int batch_size,
        int lane) const
    {
        constexpr int WT_SIZE = WMMA_M * WMMA_K;  // 256 halfs per weight tile buffer
        
        // Output is [OutFeatures, BatchSize] but we store it [BatchSize, OutFeatures] row-major
        // Process each output tile row (M dimension = output features)
        #pragma unroll 1
        for (int m_tile = 0; m_tile < NUM_M_TILES; ++m_tile) {
            // Declare WMMA fragments
            fragment<matrix_a, WMMA_M, WMMA_N, WMMA_K, half, row_major> frag_a;
            fragment<matrix_b, WMMA_M, WMMA_N, WMMA_K, half, col_major> frag_b;
            fragment<accumulator, WMMA_M, WMMA_N, WMMA_K, float> frag_c;
            
            // Initialize accumulator to zero
            fill_fragment(frag_c, 0.0f);
            
            // Prefetch first weight tile asynchronously into buffer 0
            async_load_weight_tile_fp16(
                weight, smem_weight_tile_db, m_tile, 0, InFeatures, lane);
            __pipeline_commit();
            
            // Accumulate over input tiles (K dimension = input features)
            // cp.async pipeline: while mma_sync executes on buffer[k&1],
            // we prefetch the next weight tile into buffer[1-(k&1)].
            #pragma unroll 1
            for (int k_tile = 0; k_tile < NUM_K_TILES; ++k_tile) {
                half* cur_wt = smem_weight_tile_db + (k_tile & 1) * WT_SIZE;
                half* nxt_wt = smem_weight_tile_db + (1 - (k_tile & 1)) * WT_SIZE;
                
                // Wait for current weight tile's async copy to complete
                __pipeline_wait_prior(0);
                __syncwarp();
                
                // Load input tile synchronously (shared → shared, fast)
                load_input_tile_transposed(
                    smem_input, smem_input_tile, k_tile, InFeatures, batch_size, lane);
                __syncwarp();
                
                // Load WMMA fragments from shared memory into registers
                load_matrix_sync(frag_a, cur_wt, WMMA_K);          // Row-major [M, K]
                load_matrix_sync(frag_b, smem_input_tile, WMMA_N); // Col-major [K, N]
                
                // Start async prefetch of next weight tile (overlaps with mma_sync)
                if (k_tile + 1 < NUM_K_TILES) {
                    async_load_weight_tile_fp16(
                        weight, nxt_wt, m_tile, k_tile + 1, InFeatures, lane);
                    __pipeline_commit();
                }
                
                // Tensor core: C[M,N] += A[M,K] @ B[K,N]
                // Overlaps with the async weight prefetch above
                mma_sync(frag_c, frag_a, frag_b, frag_c);
            }
            
            __syncwarp();
            
            // Store result to shared memory scratch (not local memory - WMMA requirement)
            // WMMA stores C in row-major [M, N] = [output_features, batch_size]
            store_matrix_sync(smem_wmma_scratch, frag_c, WMMA_N, mem_row_major);
            
            __syncwarp();
            
            // Transpose from [M, N] to [N, M] and add bias
            // Each thread handles its share of the transposition
            int start_out_row = m_tile * WMMA_M;
            for (int i = lane; i < WMMA_M * WMMA_N; i += 32) {
                int m = i / WMMA_N;  // Output feature within tile
                int n = i % WMMA_N;  // Batch index
                
                if (n < batch_size) {
                    // smem_wmma_scratch[m, n] -> smem_output[n, start_out_row + m]
                    float val = smem_wmma_scratch[m * WMMA_N + n];
                    val += bias[start_out_row + m];  // Add bias for this output feature
                    smem_output[n * OutFeatures + start_out_row + m] = val;
                }
            }
        }
        
        __syncwarp();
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
        data[i] = x / (1.0f + expf(-x));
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
     * Output is converted back to FP16 for chaining to next layer.
     * 
     * @param smem_input FP16 input [WMMA_N, InFeatures]
     * @param smem_output_fp32 FP32 output scratch [WMMA_N, OutFeatures]
     * @param smem_output_fp16 FP16 output for next layer [WMMA_N, OutFeatures]
     * @param smem_weight_tile Double-buffered weight tile scratch [2 * WMMA_M × WMMA_K]
     * @param smem_input_tile Input tile scratch [WMMA_K × WMMA_N]
     * @param smem_wmma_scratch WMMA store scratch [WMMA_M × WMMA_N] (shared memory required)
     * @param batch_size Actual batch size
     * @param lane Warp lane ID
     */
    __device__ void forward_batch(
        const half* __restrict__ smem_input,
        float* __restrict__ smem_output_fp32,
        half* __restrict__ smem_output_fp16,
        half* __restrict__ smem_weight_tile,
        half* __restrict__ smem_input_tile,
        float* __restrict__ smem_wmma_scratch,
        int batch_size,
        int lane) const
    {
        // Linear transformation via tensor cores
        linear.forward_batch(smem_input, smem_output_fp32, smem_weight_tile, smem_input_tile, smem_wmma_scratch, batch_size, lane);
        
        __syncwarp();
        
        // Apply Swish activation
        apply_swish_warp(smem_output_fp32, batch_size * OutFeatures, lane);
        
        __syncwarp();
        
        // Convert to FP16 for next layer
        convert_output_to_input(smem_output_fp32, smem_output_fp16, batch_size, OutFeatures, lane);
        
        __syncwarp();
    }
};

} // namespace wmma_impl
} // namespace neural
