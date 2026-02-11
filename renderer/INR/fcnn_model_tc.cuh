#pragma once

#include "common.cuh"
#include "wmma_linear.cuh"
#include "fcnn_model.cuh"  // For FCNNModel fallback path and INRModelBase
#include <cuda_runtime.h>
#include <mma.h>
#include <cuda_fp16.h>

/**
 * @file fcnn_model_tc.cuh
 * @brief Tensor Core optimized FCNN Model for batched INR inference
 * 
 * This implementation processes batches of 16 samples per warp using NVIDIA's
 * WMMA (Warp Matrix Multiply-Accumulate) tensor core instructions.
 * 
 * Architecture:
 * 1. Gaussian Fourier Features encoding (4 -> 256) - computed per-thread then batched
 * 2. 5 Linear layers with Swish activation (256 -> 256) - tensor cores
 * 3. Final linear layer (256 -> 1) - tensor cores
 * 4. Scale by scale_lac
 * 
 * Memory Layout:
 * - Each warp processes 16 samples cooperatively
 * - Shared memory buffers for layer inputs/outputs
 * - Weights loaded tile-by-tile from global memory
 * 
 * Model Selection:
 * - Wavefront and Multi-Wavefront trackers should use FCNNModelDeviceBatched
 * - Ray marcher, delta tracker, and macrocell visualizer use FCNNModelDevice (scalar)
 * 
 * Requirements:
 * - CUDA SM 7.0+ (Volta) for WMMA support
 * - Batch size multiple of 16 for optimal performance
 */

namespace neural {

using namespace wmma_impl;

// Batch size for tensor core processing (WMMA_N)
constexpr int TC_BATCH_SIZE = 16;

/**
 * @brief Shared memory layout for tensor core FCNN inference
 * 
 * This structure organizes shared memory for one warp's inference workload.
 * Uses double-buffering to overlap computation with data conversion.
 */
struct TCSharedMemory {
    // Layer input/output buffers (double-buffered as FP16)
    half buffer_a[TC_BATCH_SIZE * HIDDEN_DIM];    // 8KB
    half buffer_b[TC_BATCH_SIZE * HIDDEN_DIM];    // 8KB
    
    // UNION: projections is only used during Gaussian encoding;
    // accum is only used during linear layers. They never overlap in time.
    // Saves 8KB/warp by aliasing the 16KB accum with the 8KB projections buffer.
    union {
        float accum[TC_BATCH_SIZE * HIDDEN_DIM];       // 16KB — linear layer FP32 output
        float projections[TC_BATCH_SIZE * 128];         // 8KB  — Gaussian encoding scratch
    };
    
    // Double-buffered weight tiles for cp.async prefetching.
    // While mma_sync executes on buffer[k&1], the next weight tile
    // is asynchronously loaded into buffer[1-(k&1)] via the hardware
    // copy engine, hiding global memory latency.
    half weight_tile[2 * WMMA_M * WMMA_K];             // 1KB  (2 × 512 bytes)
    half input_tile[WMMA_K * WMMA_N];                   // 512 bytes
    
    // WMMA output scratch buffer (must be in shared memory for store_matrix_sync)
    float wmma_scratch[WMMA_M * WMMA_N];                // 1KB
    
    // Final outputs (one float per sample)
    float outputs[TC_BATCH_SIZE];                        // 64 bytes
    
    // Total per warp: 8 + 8 + 16 + 1 + 0.5 + 1 + 0.0625 ≈ 34.6KB
    // (Down from ~42KB before union + double-buffer. Frees ~15KB for L1 cache at 2 warps/block.)
};

/**
 * @brief Compute Gaussian Fourier Features for a batch of samples
 * 
 * Each thread handles one sample, computing:
 *   projection[j] = sum_i(B[i,j] * x[i]) for j in [0, NumFeatures)
 *   encoded[j] = cos(2π * projection[j])
 *   encoded[j + NumFeatures] = sin(2π * projection[j])
 * 
 * @param coords Batch of 4D coordinates [batch_size]
 * @param gaussian_matrix Gaussian random matrix [NumInputs, NumFeatures]
 * @param smem_encoded Output buffer [batch_size, EncodedDim] in shared memory
 * @param batch_size Number of samples in batch
 * @param lane Warp lane ID
 */
template<int NumInputs = 4, int NumFeatures = 128>
__device__ void batch_gaussian_encoding(
    const float4* __restrict__ coords,
    const float* __restrict__ gaussian_matrix,
    half* __restrict__ smem_encoded,
    int batch_size,
    int lane)
{
    constexpr float TWO_PI = 6.28318530718f;
    constexpr int EncodedDim = NumFeatures * 2;
    
    // Each thread processes one sample if lane < batch_size
    if (lane < batch_size) {
        float4 coord = coords[lane];
        float input[NumInputs] = {coord.w, coord.z, coord.y, coord.x};  // t, z, y, x ordering
        
        // Compute Gaussian projections and encode
        #pragma unroll 8
        for (int j = 0; j < NumFeatures; ++j) {
            float projection = 0.0f;
            #pragma unroll
            for (int i = 0; i < NumInputs; ++i) {
                projection += gaussian_matrix[i * NumFeatures + j] * input[i];
            }
            projection *= TWO_PI;
            
            float s, c;
            sincosf(projection, &s, &c);
            
            // Store in row-major: encoded[lane, j] = c, encoded[lane, j + NumFeatures] = s
            smem_encoded[lane * EncodedDim + j] = __float2half(c);
            smem_encoded[lane * EncodedDim + j + NumFeatures] = __float2half(s);
        }
    }
    
    __syncwarp();
}

/**
 * @brief Alternative batch encoding where all lanes collaborate
 * 
 * More efficient for larger batches by having all 32 threads
 * work on encodings cooperatively.
 */
template<int NumInputs = 4, int NumFeatures = 128>
__device__ void batch_gaussian_encoding_cooperative(
    const float4* __restrict__ coords,
    const float* __restrict__ gaussian_matrix,
    half* __restrict__ smem_encoded,
    float* __restrict__ smem_projections,  // Scratch [batch_size * NumFeatures]
    int batch_size,
    int lane)
{
    constexpr float TWO_PI = 6.28318530718f;
    constexpr int EncodedDim = NumFeatures * 2;
    
    // First pass: compute all projections cooperatively
    // Total work: batch_size * NumFeatures projections
    // Each warp lane processes projections strided by 32
    int total_projections = batch_size * NumFeatures;
    for (int idx = lane; idx < total_projections; idx += 32) {
        int sample_idx = idx / NumFeatures;
        int feat_idx = idx % NumFeatures;
        
        // Load coordinate directly (coalesced for sequential sample_idx)
        float4 coord = coords[sample_idx];
        float input[NumInputs] = {coord.w, coord.z, coord.y, coord.x};
        
        float projection = 0.0f;
        #pragma unroll
        for (int i = 0; i < NumInputs; ++i) {
            projection += gaussian_matrix[i * NumFeatures + feat_idx] * input[i];
        }
        smem_projections[idx] = projection * TWO_PI;
    }
    
    __syncwarp();
    
    // Second pass: apply sin/cos and store as FP16
    int total_encoded = batch_size * EncodedDim;
    for (int idx = lane; idx < total_encoded; idx += 32) {
        int sample_idx = idx / EncodedDim;
        int enc_idx = idx % EncodedDim;
        int proj_idx = enc_idx < NumFeatures ? enc_idx : enc_idx - NumFeatures;
        
        float proj = smem_projections[sample_idx * NumFeatures + proj_idx];
        float val = enc_idx < NumFeatures ? cosf(proj) : sinf(proj);
        
        smem_encoded[idx] = __float2half(val);
    }
    
    __syncwarp();
}

/**
 * @brief Tensor Core batched FCNN Model
 * 
 * Processes 16 samples per warp using tensor cores.
 * All 32 threads in a warp collaborate on the matrix operations.
 */
struct FCNNModelTC {
    // Model parameters (pointers to GPU memory)
    const float* gaussian_matrix;      // [4, 128] FP32 for encoding
    const half* layer_weights_fp16[5]; // Hidden layers 0-4 [256,256] pre-converted FP16
    const float* layer_biases[6];      // All biases remain FP32 for accumulator precision
    const float* output_weight;        // Layer 5 weight [1,256] FP32 for dot product
    float scale_lac;
    
    __device__ FCNNModelTC(
        const float* gauss,
        const half* l0_w, const float* l0_b,
        const half* l1_w, const float* l1_b,
        const half* l2_w, const float* l2_b,
        const half* l3_w, const float* l3_b,
        const half* l4_w, const float* l4_b,
        const float* l5_w, const float* l5_b,
        float scale)
        : gaussian_matrix(gauss), output_weight(l5_w), scale_lac(scale)
    {
        layer_weights_fp16[0] = l0_w; layer_biases[0] = l0_b;
        layer_weights_fp16[1] = l1_w; layer_biases[1] = l1_b;
        layer_weights_fp16[2] = l2_w; layer_biases[2] = l2_b;
        layer_weights_fp16[3] = l3_w; layer_biases[3] = l3_b;
        layer_weights_fp16[4] = l4_w; layer_biases[4] = l4_b;
        layer_biases[5] = l5_b;
    }
    
    /**
     * @brief Forward pass for a batch of samples using tensor cores
     * 
     * @param coords Input coordinates [batch_size] in global memory
     * @param outputs Output values [batch_size] in global memory
     * @param smem Shared memory workspace
     * @param batch_size Number of samples (should be 16 for optimal TC usage)
     * @param lane Warp lane ID [0-31]
     */
    __device__ void forward_batch(
        const float4* __restrict__ coords,
        float* __restrict__ outputs,
        TCSharedMemory& smem,
        int batch_size,
        int lane) const
    {
        // Clamp batch size to TC_BATCH_SIZE
        batch_size = min(batch_size, TC_BATCH_SIZE);
        
        // Step 1: Gaussian Fourier Feature encoding
        // Output: smem.buffer_a contains encoded inputs [batch_size, 256]
        batch_gaussian_encoding_cooperative<4, 128>(
            coords, gaussian_matrix, 
            smem.buffer_a, smem.projections,
            batch_size, lane);
        
        // Current input is in buffer_a, current output goes to buffer_b
        half* current_input = smem.buffer_a;
        half* next_input = smem.buffer_b;
        
        // Step 2: Hidden layers 0-4 (256 -> 256 with Swish)
        // Weights are pre-converted FP16 — halves global memory bandwidth
        #pragma unroll 1
        for (int layer = 0; layer < 5; ++layer) {
            WMMALinear<HIDDEN_DIM, HIDDEN_DIM> linear(layer_weights_fp16[layer], layer_biases[layer]);
            
            // Compute linear transformation via tensor cores
            linear.forward_batch(
                current_input,
                smem.accum,
                smem.weight_tile,
                smem.input_tile,
                smem.wmma_scratch,  // Shared memory scratch for WMMA store
                batch_size,
                lane);
            
            __syncwarp();
            
            // Apply Swish activation and convert to FP16
            int total_elements = batch_size * HIDDEN_DIM;
            for (int i = lane; i < total_elements; i += 32) {
                float x = smem.accum[i];
                float swish = x / (1.0f + expf(-x));
                next_input[i] = __float2half(swish);
            }
            
            __syncwarp();
            
            // Swap buffers
            half* temp = current_input;
            current_input = next_input;
            next_input = temp;
        }
        
        // Step 3: Output layer (256 -> 1, no activation)
        // For 256->1, we can't use standard WMMA tiles efficiently
        // Fall back to warp-parallel dot product
        compute_output_layer(current_input, outputs, smem, batch_size, lane);
    }
    
private:
    /**
     * @brief Compute final 256->1 linear layer
     * 
     * Since output dimension is 1, tensor cores aren't beneficial.
     * Use warp-parallel reduction instead.
     */
    __device__ void compute_output_layer(
        const half* __restrict__ input,  // [batch_size, 256]
        float* __restrict__ outputs,     // [batch_size]
        TCSharedMemory& smem,
        int batch_size,
        int lane) const
    {
        const float* w = output_weight;     // [1, 256] FP32 for dot product precision
        const float* b = layer_biases[5];   // [1]
        
        // Each sample's output: y = sum(w[i] * x[i]) + b
        // With 32 threads and 256 elements, each thread handles 8 elements
        for (int sample = 0; sample < batch_size; ++sample) {
            float partial_sum = 0.0f;
            
            // Each thread accumulates 8 elements
            #pragma unroll 8
            for (int i = lane; i < HIDDEN_DIM; i += 32) {
                float x_val = __half2float(input[sample * HIDDEN_DIM + i]);
                partial_sum += w[i] * x_val;
            }
            
            // Warp reduction
            #pragma unroll
            for (int offset = 16; offset > 0; offset /= 2) {
                partial_sum += __shfl_down_sync(0xFFFFFFFF, partial_sum, offset);
            }
            
            // Lane 0 writes output
            if (lane == 0) {
                float result = (partial_sum + b[0]) * scale_lac;
                outputs[sample] = result;
            }
        }
        
        __syncwarp();
    }
};

/**
 * @brief Device model wrapper compatible with existing FCNNModelDevice interface
 * 
 * This struct provides the same evaluate() interface as FCNNModelDevice for
 * single-sample evaluation via samplers, plus batched evaluation via tensor cores.
 * 
 * Uses CRTP to inherit from BatchedINRModelBase for compile-time polymorphism.
 */
struct FCNNModelDeviceBatched : public BatchedINRModelBase<FCNNModelDeviceBatched> {
    // Batch size constant for CRTP interface
    static constexpr int BATCH_SIZE = TC_BATCH_SIZE;
    
    // Model parameters on device (same as FCNNModelDevice)
    float* d_gaussian_matrix;
    float* d_weights[6];       // FP32 weights (used by scalar fallback + output layer)
    half* d_weights_fp16[5];   // FP16 pre-converted weights for hidden layers 0-4 (TC path)
    float* d_biases[6];
    float scale_lac;
    
    // Geometry parameters for coordinate normalization
    int nangles;
    int nrows;
    int ncols;
    
    /**
     * @brief Normalize coordinates from world space to [-1, 1]
     */
    __device__ void normalize_coordinates(float t, float x, float y, float z, float* normalized) const {
        normalized[0] = -1.0f + (t / nangles) * 2.0f;
        normalized[1] = -1.0f + (z / nrows) * 2.0f;
        normalized[2] = -1.0f + (y / ncols) * 2.0f;
        normalized[3] = -1.0f + (x / ncols) * 2.0f;
    }
    
    /**
     * @brief CRTP implementation for single sample evaluation
     * 
     * Used by samplers for non-batched paths. Falls back to scalar FCNN.
     */
    __device__ float evaluate_impl(float4 coord) const {
        // Create scalar model instance for single evaluation
        FCNNModel<4, 128, 256, 5> model(
            d_gaussian_matrix,
            d_weights[0], d_biases[0],
            d_weights[1], d_biases[1],
            d_weights[2], d_biases[2],
            d_weights[3], d_biases[3],
            d_weights[4], d_biases[4],
            d_weights[5], d_biases[5],
            scale_lac
        );
        return model.evaluate(coord);
    }
    
    /**
     * @brief CRTP implementation for batched evaluation using tensor cores
     * 
     * All 32 threads in a warp must call this cooperatively.
     * 
     * @param coords Input coordinates [batch_size] in global memory
     * @param outputs Output values [batch_size] in global memory
     * @param smem Shared memory workspace for this warp
     * @param batch_size Number of samples to process
     * @param lane Warp lane ID [0-31]
     */
    __device__ void evaluate_batch_impl(
        const float4* __restrict__ coords,
        float* __restrict__ outputs,
        TCSharedMemory& smem,
        int batch_size,
        int lane) const
    {
        // Create TC model with FP16 pre-converted hidden weights + FP32 output weight
        FCNNModelTC tc_model(
            d_gaussian_matrix,
            d_weights_fp16[0], d_biases[0],
            d_weights_fp16[1], d_biases[1],
            d_weights_fp16[2], d_biases[2],
            d_weights_fp16[3], d_biases[3],
            d_weights_fp16[4], d_biases[4],
            d_weights[5], d_biases[5],
            scale_lac
        );
        tc_model.forward_batch(coords, outputs, smem, batch_size, lane);
    }
    
    /**
     * @brief Legacy evaluate method - calls CRTP interface
     */
    __device__ float evaluate(float4 coord) const {
        return evaluate_impl(coord);
    }
};

// Type alias for backward compatibility
using FCNNModelDeviceTC = FCNNModelDeviceBatched;

// NOTE: The tc_inr_evaluate_kernel and launch_tc_inr_evaluate are defined in
// renderer.cu to use launchParams directly. This avoids duplicate symbol issues
// when the header is included in multiple translation units.

} // namespace neural
