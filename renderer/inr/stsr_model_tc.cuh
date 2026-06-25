#pragma once

#include "common.cuh"
#include "wmma_linear.cuh"
#include "stsr_model.cuh"        // scalar fallback path + STSRScalarCore
#include "fcnn_model_tc.cuh"     // TC_BATCH_SIZE
#include <cuda_runtime.h>
#include <mma.h>
#include <cuda_fp16.h>

/**
 * @file stsr_model_tc.cuh
 * @brief Tensor-core STSR-INR inference (16 samples/warp).
 *
 * The shared Synthesis_Net trunk (4->64 per-lane, then 64->128->256 and 5
 * 256x256 ResBlocks via WMMA) is evaluated once for the warp's 16 samples.
 * Each sample then selects its octant head.  Lanes in a warp may straddle
 * octants, so when the warp is head-uniform we run a single head (fast path),
 * otherwise we run all NUM_HEADS heads through WMMA and keep, per lane, the
 * output of its own head.  The body output C7*L7 is kept in `headin` so each
 * head can re-read it.
 *
 * Buffer layout mirrors the SIREN/FCNN TC path: activations live in `buffer_a`
 * in tiled col-major [k_tile][sample][feat] with stride B_TILE_STRIDE, WMMA
 * writes to `accum` with stride ACCUM_STRIDE, and the caller fuses bias + sin.
 */

namespace neural {

using namespace wmma_impl;

constexpr int STSR_BUF_HALFS = NUM_HIDDEN_TILES * WMMA_N * B_TILE_STRIDE;  // 6144

struct STSRTCSharedMemory {
    half  buffer_a[STSR_BUF_HALFS];               // current activation (tiled col-major)
    half  residual[STSR_BUF_HALFS];               // ResBlock residual
    half  accum[TC_BATCH_SIZE * ACCUM_STRIDE];    // WMMA output
    half  weight_tile[3 * WMMA_M * WMMA_K];       // triple-buffered weight tiles
    half  headin[TC_BATCH_SIZE * STSR_HID];       // C7*L7 (compact), persists across heads
    float coords4[TC_BATCH_SIZE * 4];             // per-sample model coords (t,c0,c1,c2)
    int   head_idx[TC_BATCH_SIZE];                // per-sample octant head
    float outputs[TC_BATCH_SIZE];
};

__device__ __forceinline__ int stsr_tidx(int f, int s) {
    return (f >> 4) * (B_TILE_STRIDE * WMMA_N) + s * B_TILE_STRIDE + (f & 15);
}

// WMMA linear (In->Out) + fused bias + sin(omega*.) back into buffer_a.
template<int In, int Out>
__device__ __forceinline__ void stsr_linear_sin(
    const half* W, const float* bias, STSRTCSharedMemory& sm, int bs, int lane, float omega)
{
    WMMALinear<In, Out>(W, bias).forward_batch(sm.buffer_a, sm.accum, sm.weight_tile, bs, lane);
    __syncwarp();
    for (int i = lane; i < TC_BATCH_SIZE * Out; i += 32) {
        int s = i / Out, f = i % Out;
        float x = __half2float(sm.accum[s * ACCUM_STRIDE + f]) + __ldg(&bias[f]);
        sm.buffer_a[stsr_tidx(f, s)] = __float2half(__sinf(omega * x));
    }
    __syncwarp();
}

// buffer_a[f,s] *= latent[f]  (latent broadcast across samples)
template<int Dim>
__device__ __forceinline__ void stsr_mod(const float* lat, STSRTCSharedMemory& sm, int lane)
{
    for (int i = lane; i < TC_BATCH_SIZE * Dim; i += 32) {
        int s = i / Dim, f = i % Dim, idx = stsr_tidx(f, s);
        sm.buffer_a[idx] = __float2half(__half2float(sm.buffer_a[idx]) * __ldg(&lat[f]));
    }
    __syncwarp();
}

__device__ __forceinline__ void stsr_save_residual(STSRTCSharedMemory& sm, int lane) {
    for (int i = lane; i < STSR_BUF_HALFS; i += 32) sm.residual[i] = sm.buffer_a[i];
    __syncwarp();
}

// out = 0.5*(buffer_a + residual)  (whole buffer; padding lanes harmless)
__device__ __forceinline__ void stsr_add_residual(STSRTCSharedMemory& sm, int lane) {
    for (int i = lane; i < STSR_BUF_HALFS; i += 32)
        sm.buffer_a[i] = __float2half(0.5f * (__half2float(sm.buffer_a[i]) + __half2float(sm.residual[i])));
    __syncwarp();
}

/**
 * @brief Tensor-core STSR forward.  Pointers come from STSRModelDeviceBatched.
 */
struct STSRModelTC {
    const STSRScalarCore* core;                          // FP32 weights + latents + dims + affine
    const half* body_w16[STSR_BODY_LIN];                 // FP16 body weights ([1..12] used)
    const half* head_w16[STSR_NUM_HEADS][STSR_HEAD_LIN]; // FP16 head weights ([0..3] used)

    // 4->64 first layer per-lane (each lane owns 2 of 64 outputs), writes buffer_a.
    __device__ void first_layer(STSRTCSharedMemory& sm, int bs, int lane, float omega) const {
        const float* W0 = core->body_w[0];
        const float* b0 = core->body_b[0];
        #pragma unroll
        for (int k = 0; k < 2; ++k) {
            int o = lane + k * 32;
            float w0 = __ldg(&W0[o * 4 + 0]), w1 = __ldg(&W0[o * 4 + 1]);
            float w2 = __ldg(&W0[o * 4 + 2]), w3 = __ldg(&W0[o * 4 + 3]);
            float bb = __ldg(&b0[o]);
            #pragma unroll
            for (int s = 0; s < TC_BATCH_SIZE; ++s) {
                if (s >= bs) break;
                const float* c = &sm.coords4[s * 4];
                float acc = bb + w0 * c[0] + w1 * c[1] + w2 * c[2] + w3 * c[3];
                sm.buffer_a[stsr_tidx(o, s)] = __float2half(__sinf(omega * acc));
            }
        }
        __syncwarp();
    }

    // One octant head: reload C7*L7 from headin, run head, write outputs for the
    // samples whose head == h (or all active samples when !masked, fast path).
    __device__ void run_head(int h, STSRTCSharedMemory& sm, int bs, int lane, float omega, bool masked) const {
        for (int i = lane; i < TC_BATCH_SIZE * STSR_HID; i += 32) {
            int s = i / STSR_HID, f = i % STSR_HID;
            half v = sm.headin[i];
            sm.buffer_a[stsr_tidx(f, s)] = v;
            sm.residual[stsr_tidx(f, s)] = v;
        }
        __syncwarp();
        stsr_linear_sin<STSR_HID, STSR_HID>(head_w16[h][0], core->head_b[h][0], sm, bs, lane, omega);
        stsr_linear_sin<STSR_HID, STSR_HID>(head_w16[h][1], core->head_b[h][1], sm, bs, lane, omega);
        stsr_add_residual(sm, lane);                                            // f0
        stsr_mod<STSR_HID>(core->Mh[h][0], sm, lane);                           // *M0
        stsr_linear_sin<STSR_HID, 2 * STSR_INIT>(head_w16[h][2], core->head_b[h][2], sm, bs, lane, omega); // 256->128
        stsr_mod<2 * STSR_INIT>(core->Mh[h][1], sm, lane);                      // *M1
        stsr_linear_sin<2 * STSR_INIT, STSR_INIT>(head_w16[h][3], core->head_b[h][3], sm, bs, lane, omega); // 128->64
        stsr_mod<STSR_INIT>(core->Mh[h][2], sm, lane);                          // *M2

        // final 64->1 per-lane reduction (lane owns features {lane, lane+32}).
        const float* w = core->head_w[h][4];
        float wr0 = __ldg(&w[lane]), wr1 = __ldg(&w[lane + 32]);
        float partial[TC_BATCH_SIZE];
        #pragma unroll
        for (int s = 0; s < TC_BATCH_SIZE; ++s)
            partial[s] = wr0 * __half2float(sm.buffer_a[stsr_tidx(lane, s)])
                       + wr1 * __half2float(sm.buffer_a[stsr_tidx(lane + 32, s)]);
        #pragma unroll
        for (int s = 0; s < TC_BATCH_SIZE; ++s)
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1)
                partial[s] += __shfl_down_sync(0xFFFFFFFF, partial[s], off);

        float bias  = __ldg(&core->head_b[h][4][0]);
        float scale = 0.5f * (core->u_max - core->u_min);
        float offs  = 0.5f * (core->u_max + core->u_min);
        if (lane == 0) {
            #pragma unroll
            for (int s = 0; s < TC_BATCH_SIZE; ++s) {
                if (s < bs && (!masked || sm.head_idx[s] == h)) {
                    float raw = tanhf(partial[s] + bias);
                    sm.outputs[s] = raw * scale + offs;
                }
            }
        }
        __syncwarp();
    }

    __device__ void forward_batch(
        const float4* __restrict__ coords, float* __restrict__ outputs,
        STSRTCSharedMemory& sm, int bs, int lane) const
    {
        bs = min(bs, TC_BATCH_SIZE);
        const float omega = core->omega_0;

        // Clear activation buffer so inactive lanes (s>=bs) stay finite.
        for (int i = lane; i < STSR_BUF_HALFS; i += 32) sm.buffer_a[i] = (half)0.0f;
        __syncwarp();

        // Resolve octant head + local model coords per sample.
        if (lane < TC_BATCH_SIZE) {
            float in4[4] = {0, 0, 0, 0};
            int h = 0;
            if (lane < bs) h = core->resolve(coords[lane], in4);
            sm.coords4[lane * 4 + 0] = in4[0]; sm.coords4[lane * 4 + 1] = in4[1];
            sm.coords4[lane * 4 + 2] = in4[2]; sm.coords4[lane * 4 + 3] = in4[3];
            sm.head_idx[lane] = h;
        }
        __syncwarp();

        // ---- body trunk -------------------------------------------------
        first_layer(sm, bs, lane, omega);                                       // 4->64
        stsr_mod<STSR_INIT>(core->Lb[0], sm, lane);                             // *L0
        stsr_linear_sin<STSR_INIT, 2 * STSR_INIT>(body_w16[1], core->body_b[1], sm, bs, lane, omega);  // 64->128
        stsr_mod<2 * STSR_INIT>(core->Lb[1], sm, lane);                         // *L1
        stsr_linear_sin<2 * STSR_INIT, STSR_HID>(body_w16[2], core->body_b[2], sm, bs, lane, omega);   // 128->256
        #pragma unroll 1
        for (int r = 0; r < STSR_NUM_RES; ++r) {
            stsr_mod<STSR_HID>(core->Lb[2 + r], sm, lane);                      // *L(2+r)
            stsr_save_residual(sm, lane);
            stsr_linear_sin<STSR_HID, STSR_HID>(body_w16[3 + 2 * r], core->body_b[3 + 2 * r], sm, bs, lane, omega);
            stsr_linear_sin<STSR_HID, STSR_HID>(body_w16[4 + 2 * r], core->body_b[4 + 2 * r], sm, bs, lane, omega);
            stsr_add_residual(sm, lane);
        }

        // C7*L7 -> headin (compact, persists across heads).
        stsr_mod<STSR_HID>(core->Lb[STSR_NUM_RES + 2], sm, lane);               // *L7
        for (int i = lane; i < TC_BATCH_SIZE * STSR_HID; i += 32) {
            int s = i / STSR_HID, f = i % STSR_HID;
            sm.headin[i] = sm.buffer_a[stsr_tidx(f, s)];
        }
        __syncwarp();

        // ---- heads (uniform fast path, else all heads + per-lane select) ----
        int h0 = sm.head_idx[0];
        unsigned eqmask = __ballot_sync(0xFFFFFFFF, (lane >= bs) || (sm.head_idx[(lane < bs) ? lane : 0] == h0));
        if (eqmask == 0xFFFFFFFFu) {
            run_head(h0, sm, bs, lane, omega, /*masked=*/false);
        } else {
            #pragma unroll 1
            for (int h = 0; h < STSR_NUM_HEADS; ++h)
                run_head(h, sm, bs, lane, omega, /*masked=*/true);
        }

        if (lane < bs) outputs[lane] = sm.outputs[lane];
    }
};

/**
 * @brief Device-side batched STSR wrapper (CRTP, batched eval tag).
 */
struct STSRModelDeviceBatched : public BatchedINRModelBase<STSRModelDeviceBatched> {
    static constexpr int BATCH_SIZE = TC_BATCH_SIZE;

    STSRScalarCore core;                                 // FP32 + latents + dims (scalar fallback)
    half* body_w16[STSR_BODY_LIN];                       // FP16 body weights ([1..12])
    half* head_w16[STSR_NUM_HEADS][STSR_HEAD_LIN];       // FP16 head weights ([0..3])

    __device__ float evaluate_impl(float4 coord) const { return core.eval(coord); }
    __device__ float evaluate(float4 coord) const { return core.eval(coord); }

    __device__ void evaluate_batch_impl(
        const float4* __restrict__ coords, float* __restrict__ outputs,
        STSRTCSharedMemory& smem, int batch_size, int lane) const
    {
        STSRModelTC tc;
        tc.core = &core;
        #pragma unroll
        for (int i = 0; i < STSR_BODY_LIN; ++i) tc.body_w16[i] = body_w16[i];
        #pragma unroll
        for (int h = 0; h < STSR_NUM_HEADS; ++h)
            #pragma unroll
            for (int j = 0; j < STSR_HEAD_LIN; ++j) tc.head_w16[h][j] = head_w16[h][j];
        tc.forward_batch(coords, outputs, smem, batch_size, lane);
    }
};

} // namespace neural
