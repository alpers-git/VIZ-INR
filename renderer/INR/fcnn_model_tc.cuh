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
    // Single FP16 activation buffer — used in-place (no ping-pong needed).
    // Gaussian encoding writes here; each linear layer reads then overwrites it.
    // Tiled col-major: [NUM_HIDDEN_TILES][WMMA_N][B_TILE_STRIDE].  B_TILE_STRIDE=24
    // (WMMA_K + 8 pad) reduces load bank conflicts from 8-way → 4-way.
    // Pad must be multiple of 8 for WMMA ldm alignment requirement.
    half buffer_a[NUM_HIDDEN_TILES * WMMA_N * B_TILE_STRIDE];  // 12KB (was 8KB)

    // UNION: projections is only used during Gaussian encoding;
    // accum is only used during linear layers. They never overlap in time.
    // Accum uses col-major stride ACCUM_STRIDE=264 (HIDDEN_DIM + 8 pad) to reduce
    // the 16-way store bank conflict → 4-way (ldm must be mult of 8 for WMMA).
    union {
        half  accum[TC_BATCH_SIZE * ACCUM_STRIDE]; // ~8.25KB — padded WMMA half-accumulator
        float projections[TC_BATCH_SIZE * 128];    // 8KB — Gaussian encoding FP32 scratch
    };

    // Triple-buffered weight tiles for 3-stage cp.async prefetching.
    // While mma_sync executes on buffer[k%3], up to 2 future tiles
    // are asynchronously in-flight via the hardware copy engine,
    // hiding the ~400–800 cycle global memory latency.
    half weight_tile[3 * WMMA_M * WMMA_K];        // 1.5KB (3 × 512 bytes)

    // Final outputs (one float per sample)
    float outputs[TC_BATCH_SIZE];                  // 64 bytes

    // Total per warp: 12 + 8.25 + 1.5 + 0.0625 ≈ 21.8KB
    // At WARPS_PER_BLOCK=1: ~22KB/block → 4 blocks/SM on Ada (100KB smem).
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
                projection += __ldg(&gaussian_matrix[i * NumFeatures + j]) * input[i];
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
        
        // Load coordinate (may be shared memory via BatchEvalWorkspace::miss_coords)
        float4 coord = coords[sample_idx];
        float input[NumInputs] = {coord.w, coord.z, coord.y, coord.x};
        
        float projection = 0.0f;
        #pragma unroll
        for (int i = 0; i < NumInputs; ++i) {
            projection += __ldg(&gaussian_matrix[i * NumFeatures + feat_idx]) * input[i];
        }
        smem_projections[idx] = projection * TWO_PI;
    }
    
    __syncwarp();
    
    // Second pass: apply sin/cos with sincosf and store as FP16 in tiled col-major
    // Tiled format: [NUM_K_TILES][WMMA_N][WMMA_K] for direct load_matrix_sync.
    // Each iteration computes both cos and sin, halving the loop count.
    int total = batch_size * NumFeatures;
    for (int idx = lane; idx < total; idx += 32) {
        int sample = idx / NumFeatures;
        int feat   = idx % NumFeatures;

        float proj = smem_projections[idx];
        float s, c;
        sincosf(proj, &s, &c);

        // cos → feature index feat;  sin → feature index feat + NumFeatures
        int k_tile_c = feat / WMMA_K;
        int local_c  = feat % WMMA_K;
        int k_tile_s = (feat + NumFeatures) / WMMA_K;
        int local_s  = (feat + NumFeatures) % WMMA_K;

        smem_encoded[k_tile_c * (B_TILE_STRIDE * WMMA_N) + sample * B_TILE_STRIDE + local_c] = __float2half(c);
        smem_encoded[k_tile_s * (B_TILE_STRIDE * WMMA_N) + sample * B_TILE_STRIDE + local_s] = __float2half(s);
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
        // Output: smem.buffer_a in tiled col-major [NUM_K_TILES][WMMA_N][WMMA_K]
        batch_gaussian_encoding_cooperative<4, 128>(
            coords, gaussian_matrix, 
            smem.buffer_a, smem.projections,
            batch_size, lane);
        
        // Step 2: Hidden layers 0-4 (256 -> 256 with Swish)
        // buffer_a is the sole activation buffer — used in-place each layer.
        // Safety: WMMALinear fully consumes buffer_a into accum before the
        // bias+Swish pass starts writing back to buffer_a. No swap needed.
        #pragma unroll 1
        for (int layer = 0; layer < 5; ++layer) {
            WMMALinear<HIDDEN_DIM, HIDDEN_DIM> linear(layer_weights_fp16[layer], layer_biases[layer]);

            // Compute linear transformation via tensor cores.
            // Input (buffer_a) is tiled col-major — load_matrix_sync reads B
            // fragments directly. Output goes to accum as FP16 half values.
            linear.forward_batch(
                smem.buffer_a,
                smem.accum,
                smem.weight_tile,
                batch_size,
                lane);

            __syncwarp();

            // Fused bias + Swish + FP16 conversion + tiled col-major write back
            // to buffer_a (safe: buffer_a fully consumed by WMMA above).
            // Bias is register-cached: each thread owns 8 of the 256 bias values
            // (same 8 features it processes every sample), eliminating the separate
            // per-m_tile bias pass that WMMALinear previously performed.
            const float* layer_bias = layer_biases[layer];
            float bias_reg[8];
            #pragma unroll
            for (int b = 0; b < 8; ++b) {
                bias_reg[b] = __ldg(&layer_bias[lane + b * 32]);
            }

            constexpr int total_elements = TC_BATCH_SIZE * HIDDEN_DIM;
            for (int i = lane; i < total_elements; i += 32) {
                int sample = i / HIDDEN_DIM;
                int feat   = i % HIDDEN_DIM;
                int k_tile  = feat >> 4;    // feat / WMMA_K  (power-of-2)
                int local_k = feat & 0xF;   // feat % WMMA_K

                // accum uses padded stride ACCUM_STRIDE (258) to avoid bank conflicts
                float x = __half2float(smem.accum[sample * ACCUM_STRIDE + feat]) + bias_reg[(i >> 5) & 7];
                float swish = x * __frcp_rn(1.0f + __expf(-x));
                smem.buffer_a[k_tile * (B_TILE_STRIDE * WMMA_N) + sample * B_TILE_STRIDE + local_k] = __float2half(swish);
            }

            __syncwarp();
        }

        // Step 3: Output layer (256 -> 1, no activation)
        // buffer_a holds the final hidden layer's FP16 activations.
        compute_output_layer(smem.buffer_a, outputs, smem, batch_size, lane);
    }
    
private:
    /**
     * @brief Compute final 256->1 linear layer — batch-parallel
     * 
     * Preloads the 256 output weights into registers once, then each thread
     * accumulates partial dot products for ALL 16 samples simultaneously
     * before reducing.  This eliminates 15 redundant weight loads from global
     * memory (L1 hits at best) and gives the compiler ILP across samples.
     */
    __device__ void compute_output_layer(
        const half* __restrict__ input,  // tiled col-major [NUM_K_TILES][WMMA_N][WMMA_K]
        float* __restrict__ outputs,     // [batch_size]
        TCSharedMemory& smem,
        int batch_size,
        int lane) const
    {
        const float* w = output_weight;     // [1, 256] FP32
        const float* b = layer_biases[5];   // [1]
        
        // ---- Preload weights into registers (each thread owns 8 of 256) ----
        float w_reg[8];
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            w_reg[k] = __ldg(&w[lane + k * 32]);
        }
        
        // ---- Accumulate partial sums for ALL samples simultaneously ----
        float partial[TC_BATCH_SIZE];
        #pragma unroll
        for (int s = 0; s < TC_BATCH_SIZE; ++s) {
            partial[s] = 0.0f;
        }
        
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            int feat    = lane + k * 32;
            int k_tile  = feat >> 4;    // feat / WMMA_K
            int local_k = feat & 0xF;   // feat % WMMA_K
            float wk = w_reg[k];
            #pragma unroll
            for (int s = 0; s < TC_BATCH_SIZE; ++s) {
                // Input is tiled col-major: [NUM_K_TILES][WMMA_N][B_TILE_STRIDE].
                // B_TILE_STRIDE=18 padding eliminates 4-way bank conflicts.
                // Consecutive samples are only 18 halfs apart, improving cache reuse.
                partial[s] += wk * __half2float(input[k_tile * (B_TILE_STRIDE * WMMA_N) + s * B_TILE_STRIDE + local_k]);
            }
        }
        
        // ---- Warp-reduce every sample ----
        float bias_val = __ldg(&b[0]);
        #pragma unroll
        for (int s = 0; s < TC_BATCH_SIZE; ++s) {
            #pragma unroll
            for (int offset = 16; offset > 0; offset /= 2) {
                partial[s] += __shfl_down_sync(0xFFFFFFFF, partial[s], offset);
            }
        }
        
        // Lane 0 writes all valid outputs
        if (lane == 0) {
            #pragma unroll
            for (int s = 0; s < TC_BATCH_SIZE; ++s) {
                if (s < batch_size) {
                    outputs[s] = (partial[s] + bias_val) * scale_lac;
                }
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
