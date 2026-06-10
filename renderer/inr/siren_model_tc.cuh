#pragma once

#include "common.cuh"
#include "wmma_linear.cuh"
#include "siren_model.cuh"        // For scalar fallback path and SIRENModelDevice
#include "fcnn_model_tc.cuh"      // For TCSharedMemory (reused unchanged)
#include <cuda_runtime.h>
#include <mma.h>
#include <cuda_fp16.h>

/**
 * @file siren_model_tc.cuh
 * @brief Tensor-Core optimised SIREN inference (warp-cooperative, 16 samples/warp).
 *
 * Architecture (matches the PyTorch reference in `D:/Data/INR/tangaroa/query.py`,
 * with HiddenDim = 256, NumHidden = 5):
 *   - net[0]      : Linear(4   -> 256) + sin(omega_0 * .)   [per-lane scalar]
 *   - net[1..4]   : Linear(256 -> 256) + sin(omega_0 * .)   [WMMA tensor cores]
 *   - net[5]      : Linear(256 -> 1)                         [register reduction]
 *
 * The first layer is small (input dim = 4) so a full 16x16 WMMA tile is wasteful
 * -- each warp lane computes 8 of the 256 outputs and writes directly into
 * `TCSharedMemory::buffer_a` using the tiled col-major layout expected by the
 * WMMA path that follows.
 *
 * The 4 hidden 256->256 layers reuse `WMMALinear<256,256>` from
 * `wmma_linear.cuh` verbatim -- the only difference vs FCNN is the fused
 * bias + activation pass (sin(omega_0 * x) instead of Swish).
 *
 * The output layer is the same per-lane register-accumulation reduction the
 * FCNN model uses; only the final denormalisation differs (SIREN maps
 * `out in [-1,1]` to physical `u` via `(out+1)/2 * (u_max - u_min) + u_min`).
 *
 * Shared memory: reuses `TCSharedMemory` from `fcnn_model_tc.cuh` unchanged
 * (~22 KB / warp).  The `projections` union member is unused on the SIREN
 * path but costs no extra space because it overlaps `accum`.
 */

namespace neural {

using namespace wmma_impl;

/**
 * @brief Warp-cooperative SIREN forward pass.
 *
 * All 32 threads in a warp call this together; `lane` is the warp lane id.
 * Only the lanes with `lane < batch_size` produce a result, but every lane
 * participates in the cooperative WMMA / encoding pipeline.
 */
struct SIRENModelTC {
    // Hidden-layer FP16 weights (256x256 row-major) for net[1..4].
    // d_weights_fp16[0] backs the *first* hidden 256->256 layer (i.e. net[1]).
    const half*  hidden_weights_fp16[4];
    const float* hidden_biases      [4];

    // First layer net[0] is 4x256 -- kept in FP32 because the dim is tiny.
    // Stored row-major as [out_features=256, in_features=4].
    const float* first_weight;     // [256 * 4]
    const float* first_bias;       // [256]

    // Output layer net[5] is 1x256, FP32.
    const float* output_weight;    // [256]
    const float* output_bias;      // [1]

    float omega_0;
    float u_min;
    float u_max;

    // World->INR affine remap (per-axis, identity by default).
    float4 input_scale;
    float4 input_offset;

    __device__ SIRENModelTC(
        const float* w0,  const float* b0,
        const half*  w1,  const float* b1,
        const half*  w2,  const float* b2,
        const half*  w3,  const float* b3,
        const half*  w4,  const float* b4,
        const float* w5,  const float* b5,
        float omega, float umin, float umax,
        float4 in_scale, float4 in_offset)
        : first_weight(w0), first_bias(b0),
          output_weight(w5), output_bias(b5),
          omega_0(omega), u_min(umin), u_max(umax),
          input_scale(in_scale), input_offset(in_offset)
    {
        hidden_weights_fp16[0] = w1; hidden_biases[0] = b1;
        hidden_weights_fp16[1] = w2; hidden_biases[1] = b2;
        hidden_weights_fp16[2] = w3; hidden_biases[2] = b3;
        hidden_weights_fp16[3] = w4; hidden_biases[3] = b4;
    }

    /**
     * @brief Step 1: encode 4D inputs into the 256-wide first hidden activation.
     *
     * For each output o in [0, 256):
     *     a_o = sin(omega_0 * (b_o + sum_i W_oi * coord_i))
     *
     * Workload is striped over 32 warp lanes (each lane owns 8 outputs).
     * Writes into `buffer_a` using the tiled col-major layout the WMMA path
     * consumes:
     *     buffer_a[k_tile * (B_TILE_STRIDE * WMMA_N) + sample * B_TILE_STRIDE + local_k]
     */
    __device__ void encode_first_layer(
        const float4* __restrict__ coords,
        half* __restrict__ smem_buffer_a,
        int batch_size,
        int lane) const
    {
        constexpr int OUTS_PER_LANE = HIDDEN_DIM / 32;  // 256 / 32 = 8

        // Each lane preloads its 8 owned (weight, bias) rows once and reuses
        // them across all 16 samples in the batch -- 8 reads from L1 instead
        // of 8 * 16 = 128.
        float w_row[OUTS_PER_LANE][4];
        float b_row[OUTS_PER_LANE];
        #pragma unroll
        for (int k = 0; k < OUTS_PER_LANE; ++k) {
            int o = lane + k * 32;
            const float* w = first_weight + o * 4;
            w_row[k][0] = __ldg(&w[0]);
            w_row[k][1] = __ldg(&w[1]);
            w_row[k][2] = __ldg(&w[2]);
            w_row[k][3] = __ldg(&w[3]);
            b_row[k]    = __ldg(&first_bias[o]);
        }

        // Now iterate samples; for each sample compute this lane's 8 outputs
        // and scatter them into the tiled col-major buffer.
        // Apply the world->INR affine remap inline (1 FMA per axis; identity
        // when scale=(1,1,1,1), offset=(0,0,0,0)).
        #pragma unroll
        for (int s = 0; s < TC_BATCH_SIZE; ++s) {
            if (s >= batch_size) break;
            float4 cw = coords[s];
            float i0 = cw.w * input_scale.w + input_offset.w;   // t
            float i1 = cw.z * input_scale.z + input_offset.z;   // z
            float i2 = cw.y * input_scale.y + input_offset.y;   // y
            float i3 = cw.x * input_scale.x + input_offset.x;   // x

            #pragma unroll
            for (int k = 0; k < OUTS_PER_LANE; ++k) {
                int o = lane + k * 32;
                float acc = b_row[k]
                          + w_row[k][0] * i0
                          + w_row[k][1] * i1
                          + w_row[k][2] * i2
                          + w_row[k][3] * i3;
                float v = __sinf(omega_0 * acc);

                int k_tile  = o >> 4;     // o / WMMA_K
                int local_k = o & 0xF;    // o % WMMA_K
                smem_buffer_a[k_tile * (B_TILE_STRIDE * WMMA_N)
                              + s * B_TILE_STRIDE
                              + local_k] = __float2half(v);
            }
        }

        __syncwarp();
    }

    /**
     * @brief Full forward pass for one warp's batch of 16 samples.
     */
    __device__ void forward_batch(
        const float4* __restrict__ coords,
        float* __restrict__ outputs,
        TCSharedMemory& smem,
        int batch_size,
        int lane) const
    {
        batch_size = min(batch_size, TC_BATCH_SIZE);

        // ---- Step 1: first layer 4 -> 256, sin(omega_0 * .) ----------------
        encode_first_layer(coords, smem.buffer_a, batch_size, lane);

        // ---- Step 2: 4 hidden 256 -> 256 layers via WMMA, sin(omega_0 * .)
        // Identical schedule to FCNNModelTC's hidden-layer loop (the activation
        // is the only change).
        #pragma unroll 1
        for (int layer = 0; layer < 4; ++layer) {
            WMMALinear<HIDDEN_DIM, HIDDEN_DIM> linear(hidden_weights_fp16[layer],
                                                      hidden_biases[layer]);
            linear.forward_batch(
                smem.buffer_a,
                smem.accum,
                smem.weight_tile,
                batch_size,
                lane);

            __syncwarp();

            // Fused bias + sin(omega_0 * .) + FP16 conversion + tiled col-major
            // write back to buffer_a.  Bias is register-cached (8 of 256 per lane).
            const float* layer_bias = hidden_biases[layer];
            float bias_reg[8];
            #pragma unroll
            for (int b = 0; b < 8; ++b) {
                bias_reg[b] = __ldg(&layer_bias[lane + b * 32]);
            }

            constexpr int total_elements = TC_BATCH_SIZE * HIDDEN_DIM;
            for (int i = lane; i < total_elements; i += 32) {
                int sample = i / HIDDEN_DIM;
                int feat   = i % HIDDEN_DIM;
                int k_tile  = feat >> 4;
                int local_k = feat & 0xF;

                float x = __half2float(smem.accum[sample * ACCUM_STRIDE + feat])
                        + bias_reg[(i >> 5) & 7];
                float act = __sinf(omega_0 * x);
                smem.buffer_a[k_tile * (B_TILE_STRIDE * WMMA_N)
                              + sample * B_TILE_STRIDE
                              + local_k] = __float2half(act);
            }

            __syncwarp();
        }

        // ---- Step 3: output layer 256 -> 1, denormalise --------------------
        compute_output_layer(smem.buffer_a, outputs, smem, batch_size, lane);
    }

private:
    /**
     * @brief Final 256->1 reduction; mirrors `FCNNModelTC::compute_output_layer`
     * but applies the SIREN denormalisation instead of `scale_lac`.
     */
    __device__ void compute_output_layer(
        const half* __restrict__ input,
        float* __restrict__ outputs,
        TCSharedMemory& smem,
        int batch_size,
        int lane) const
    {
        const float* w = output_weight;
        const float* b = output_bias;

        float w_reg[8];
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            w_reg[k] = __ldg(&w[lane + k * 32]);
        }

        float partial[TC_BATCH_SIZE];
        #pragma unroll
        for (int s = 0; s < TC_BATCH_SIZE; ++s) partial[s] = 0.0f;

        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            int feat    = lane + k * 32;
            int k_tile  = feat >> 4;
            int local_k = feat & 0xF;
            float wk = w_reg[k];
            #pragma unroll
            for (int s = 0; s < TC_BATCH_SIZE; ++s) {
                partial[s] += wk * __half2float(
                    input[k_tile * (B_TILE_STRIDE * WMMA_N) + s * B_TILE_STRIDE + local_k]);
            }
        }

        float bias_val = __ldg(&b[0]);
        #pragma unroll
        for (int s = 0; s < TC_BATCH_SIZE; ++s) {
            #pragma unroll
            for (int offset = 16; offset > 0; offset /= 2) {
                partial[s] += __shfl_down_sync(0xFFFFFFFF, partial[s], offset);
            }
        }

        // u = (raw+1) * 0.5 * (umax-umin) + umin = raw*scale + offset
        const float scale  = 0.5f * (u_max - u_min);
        const float offset = 0.5f * (u_max + u_min);

        if (lane == 0) {
            #pragma unroll
            for (int s = 0; s < TC_BATCH_SIZE; ++s) {
                if (s < batch_size) {
                    float raw = partial[s] + bias_val;
                    outputs[s] = raw * scale + offset;
                }
            }
        }

        __syncwarp();
    }
};

/**
 * @brief Device-side batched SIREN wrapper (CRTP, batched eval tag).
 *
 * Layout mirrors `FCNNModelDeviceBatched` so the wavefront kernels can
 * dispatch on it via `launchParams.inrModelBatched` + `inrModelType`.
 */
struct SIRENModelDeviceBatched : public BatchedINRModelBase<SIRENModelDeviceBatched> {
    static constexpr int BATCH_SIZE = TC_BATCH_SIZE;

    // FP32 layer storage (also used by the scalar fallback path).
    //   index 0       : first layer 4x256
    //   indices 1..4  : hidden 256x256
    //   index 5       : output 1x256
    float* d_weights[6];
    float* d_biases [6];

    // Pre-converted FP16 hidden weights for the WMMA path
    //   indices 0..3 correspond to net[1..4] hidden layers.
    half*  d_hidden_weights_fp16[4];

    float omega_0;
    float u_min;
    float u_max;

    // Volume shape (for voxel-index normalisation parity with FCNN).
    int nframes;
    int nslices;
    int nrows;
    int ncols;

    // World->INR affine remap (per-axis, identity by default).
    float4 input_scale;
    float4 input_offset;

    __device__ void normalize_coordinates(float t, float x, float y, float z, float* n) const {
        auto norm = [](float i, int dim) {
            return (dim <= 1) ? 0.0f : (i * (2.0f / float(dim - 1))) - 1.0f;
        };
        n[0] = norm(t, nframes);
        n[1] = norm(z, nslices);
        n[2] = norm(y, nrows);
        n[3] = norm(x, ncols);
    }

    __device__ __forceinline__ float4 world_to_inr(float4 c) const {
        return make_float4(
            c.x * input_scale.x + input_offset.x,
            c.y * input_scale.y + input_offset.y,
            c.z * input_scale.z + input_offset.z,
            c.w * input_scale.w + input_offset.w);
    }

    __device__ float evaluate_impl(float4 coord) const {
        SIRENModel<4, 256, 5> m;
        #pragma unroll
        for (int i = 0; i < 6; ++i) {
            m.layer_weight[i] = d_weights[i];
            m.layer_bias  [i] = d_biases [i];
        }
        m.omega_0 = omega_0;
        m.u_min   = u_min;
        m.u_max   = u_max;
        return m.evaluate(world_to_inr(coord));
    }

    __device__ void evaluate_batch_impl(
        const float4* __restrict__ coords,
        float* __restrict__ outputs,
        TCSharedMemory& smem,
        int batch_size,
        int lane) const
    {
        SIRENModelTC tc(
            d_weights[0], d_biases[0],
            d_hidden_weights_fp16[0], d_biases[1],
            d_hidden_weights_fp16[1], d_biases[2],
            d_hidden_weights_fp16[2], d_biases[3],
            d_hidden_weights_fp16[3], d_biases[4],
            d_weights[5], d_biases[5],
            omega_0, u_min, u_max,
            input_scale, input_offset);
        tc.forward_batch(coords, outputs, smem, batch_size, lane);
    }

    __device__ float evaluate(float4 coord) const { return evaluate_impl(coord); }
};

} // namespace neural
