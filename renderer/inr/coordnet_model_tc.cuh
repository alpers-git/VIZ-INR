#pragma once

#include "common.cuh"
#include "wmma_linear.cuh"
#include "coordnet_model.cuh"   // scalar fallback path + CoordNetModelDevice
#include "fcnn_model_tc.cuh"    // TC_BATCH_SIZE + (we define our own smem struct)
#include <cuda_runtime.h>
#include <mma.h>
#include <cuda_fp16.h>

/**
 * @file coordnet_model_tc.cuh
 * @brief Tensor-Core optimised CoordNet inference (warp-cooperative, 16 samples/warp).
 *
 * CoordNet is a residual sine-MLP:  (4->64)(64->128)(128->256)[256->256]xR(256->1).
 * WMMALinear<In,Out> needs both dims as multiples of 16, so:
 *   - blocks 0,1   (4->64, 64->128):  per-lane scalar (each active lane owns 1 sample,
 *                                      builds cur up to 128-wide in registers). ~2.5% FLOPs.
 *   - block 2      (128->256, transform-skip): WMMA (net0,transform: <128,256>; net1: <256,256>)
 *   - blocks 3..R+2(256->256, identity-skip):  WMMA (<256,256> x2)              ~96% FLOPs.
 *   - last block   (256->1, transform-skip):   per-lane scalar.                  ~tiny.
 *
 * Activation buffers (tiled col-major, the layout WMMALinear consumes/produces):
 *   buffer_a    : current residual activation `cur`
 *   buffer_h0   : first SineLayer output `h0`, then reused to hold `h1`
 *   accum       : WMMA output (padded col-major, ACCUM_STRIDE)
 * For identity-skip blocks the skip IS `cur`, still resident in buffer_a (net0 reads it
 * but never overwrites it), so the combine is a read-modify-write of buffer_a.  For the
 * transform-skip block, h1 is parked in buffer_h0 so the transform can reuse `accum`,
 * avoiding a third activation buffer.
 *
 * Output denormalised: u = (raw+1)*0.5*(u_max-u_min)+u_min.
 */

namespace neural {

using namespace wmma_impl;

// Shared-memory workspace for one warp's CoordNet TC inference (~26.3 KB).
// All three activation buffers share the padded col-major layout that
// store_matrix_sync produces ([batch][feature], leading dim ACCUM_STRIDE), so
// WMMALinear::forward_batch<ColMajorInput=true> reads them directly without a
// re-tiling pass.  This shrinks each input buffer from 12 KB (tiled B_TILE_STRIDE)
// to 8.25 KB, letting a 3rd block stay resident per SM (occupancy 2 -> 3 warps).
//   buffer_a : residual `cur` (net0 input + skip)
//   buffer_h0: first SineLayer output h0 (net1 input), then h1 for transform skip
//   accum    : WMMA output
struct CoordNetTCSharedMemory {
    half buffer_a   [TC_BATCH_SIZE * ACCUM_STRIDE];  // 8.25 KB (cur)
    half buffer_h0  [TC_BATCH_SIZE * ACCUM_STRIDE];  // 8.25 KB (h0 then h1)
    half accum      [TC_BATCH_SIZE * ACCUM_STRIDE];  // 8.25 KB (WMMA output)
    half weight_tile[3 * WMMA_M * WMMA_K];           // 1.5 KB (triple-buffered)
    float outputs   [TC_BATCH_SIZE];                 // 64 B
};

namespace coordnet_tc {

// Padded col-major index: sample s, feature o.  Matches store_matrix_sync output
// and WMMALinear<ColMajorInput=true>'s input expectation, so producer accum and
// consumer buffer use one identical addressing scheme.
__device__ __forceinline__ int col_idx(int o, int s) {
    return s * ACCUM_STRIDE + o;
}

// sin(omega*(accum + bias)) -> dst (col-major).  out_f-wide, `batch` samples.
__device__ __forceinline__ void sin_writeback(
    half* __restrict__ dst, const half* __restrict__ accum,
    const float* __restrict__ bias, float omega, int out_f, int batch, int lane)
{
    int total = batch * out_f;
    for (int i = lane; i < total; i += 32) {
        int s = i / out_f, o = i % out_f;
        int t = s * ACCUM_STRIDE + o;
        float x = __half2float(accum[t]) + __ldg(&bias[o]);
        dst[t] = __float2half(__sinf(omega * x));
    }
    __syncwarp();
}

// Fused net1-activation + identity combine:
//   buffer_a = 0.5*(sin(omega*(accum + bias_1)) + buffer_a[cur])
// Used for identity-skip blocks, where no transform matmul follows net1, so h1
// never needs to be materialised in buffer_h0 — saves one full smem pass and one
// __syncwarp per block (10 inner blocks dominate CoordNet's cost).
__device__ __forceinline__ void combine_identity_fused(
    half* __restrict__ buf_a, const half* __restrict__ accum,
    const float* __restrict__ bias_1, float omega, int out_f, int batch, int lane)
{
    int total = batch * out_f;
    for (int i = lane; i < total; i += 32) {
        int s = i / out_f, o = i % out_f;
        int t = s * ACCUM_STRIDE + o;
        float h1 = __sinf(omega * (__half2float(accum[t]) + __ldg(&bias_1[o])));
        buf_a[t] = __float2half(0.5f * (h1 + __half2float(buf_a[t])));
    }
    __syncwarp();
}

// buffer_a = 0.5*(buf_h0[h1] + sin(omega*(accum + bias_t)))   [transform skip]
__device__ __forceinline__ void combine_transform(
    half* __restrict__ buf_a, const half* __restrict__ buf_h0, const half* __restrict__ accum,
    const float* __restrict__ bias_t, float omega, int out_f, int batch, int lane)
{
    int total = batch * out_f;
    for (int i = lane; i < total; i += 32) {
        int s = i / out_f, o = i % out_f;
        int t = s * ACCUM_STRIDE + o;
        float skip = __sinf(omega * (__half2float(accum[t]) + __ldg(&bias_t[o])));
        buf_a[t] = __float2half(0.5f * (__half2float(buf_h0[t]) + skip));
    }
    __syncwarp();
}

} // namespace coordnet_tc

/**
 * @brief Device-side batched CoordNet wrapper (CRTP, batched eval tag).
 *
 * Mirrors SIRENModelDeviceBatched.  Holds the scalar fp32 weights (front/back
 * blocks + fallback evaluate) plus fp16 mirrors of the WMMA-eligible block
 * weights (blocks whose in & out are both multiples of 16).
 */
struct CoordNetModelDeviceBatched : public BatchedINRModelBase<CoordNetModelDeviceBatched> {
    static constexpr int BATCH_SIZE  = TC_BATCH_SIZE;
    static constexpr int MAX_BLOCKS  = CoordNetModelDevice::MAX_BLOCKS;
    static constexpr int MAX_WIDTH   = CoordNetModelDevice::MAX_WIDTH;

    // --- scalar fp32 weights (mirror CoordNetModelDevice; used by front/back
    //     scalar blocks and the per-sample evaluate() fallback) ---
    int num_blocks;
    int blk_in [MAX_BLOCKS];
    int blk_out[MAX_BLOCKS];
    int blk_flag[MAX_BLOCKS];
    const float* w0[MAX_BLOCKS]; const float* b0[MAX_BLOCKS];
    const float* w1[MAX_BLOCKS]; const float* b1[MAX_BLOCKS];
    const float* wt[MAX_BLOCKS]; const float* bt[MAX_BLOCKS];

    // --- fp16 WMMA weights (null for non-WMMA blocks) ---
    const half* w0_h[MAX_BLOCKS];
    const half* w1_h[MAX_BLOCKS];
    const half* wt_h[MAX_BLOCKS];
    int blk_wmma[MAX_BLOCKS];   // 1 => process this block on tensor cores

    float omega_0, u_min, u_max;
    int nframes, nslices, nrows, ncols;
    float4 input_scale, input_offset;

    __device__ __forceinline__ float4 world_to_inr(float4 c) const {
        return make_float4(
            c.x * input_scale.x + input_offset.x,
            c.y * input_scale.y + input_offset.y,
            c.z * input_scale.z + input_offset.z,
            c.w * input_scale.w + input_offset.w);
    }

    // Per-sample fallback (identical math to CoordNetModelDevice::evaluate_impl).
    __device__ float evaluate_impl(float4 coord) const {
        const float4 c = world_to_inr(coord);
        float cur[MAX_WIDTH], h0[MAX_WIDTH], h1[MAX_WIDTH];
        cur[0] = c.w; cur[1] = c.z; cur[2] = c.y; cur[3] = c.x;
        const float w = omega_0;
        for (int k = 0; k < num_blocks; ++k) {
            const int in = blk_in[k], out = blk_out[k];
            const float* W0 = w0[k]; const float* B0 = b0[k];
            const float* W1 = w1[k]; const float* B1 = b1[k];
            for (int o = 0; o < out; ++o) {
                float acc = B0[o]; const float* r = W0 + o * in;
                for (int i = 0; i < in; ++i) acc += r[i] * cur[i];
                h0[o] = __sinf(w * acc);
            }
            for (int o = 0; o < out; ++o) {
                float acc = B1[o]; const float* r = W1 + o * out;
                for (int i = 0; i < out; ++i) acc += r[i] * h0[i];
                h1[o] = __sinf(w * acc);
            }
            if (blk_flag[k]) {
                const float* WT = wt[k]; const float* BT = bt[k];
                for (int o = 0; o < out; ++o) {
                    float acc = BT[o]; const float* r = WT + o * in;
                    for (int i = 0; i < in; ++i) acc += r[i] * cur[i];
                    h0[o] = __sinf(w * acc);
                }
                for (int o = 0; o < out; ++o) cur[o] = 0.5f * (h1[o] + h0[o]);
            } else {
                for (int o = 0; o < out; ++o) cur[o] = 0.5f * (h1[o] + cur[o]);
            }
        }
        return (cur[0] + 1.0f) * 0.5f * (u_max - u_min) + u_min;
    }
    __device__ float evaluate(float4 coord) const { return evaluate_impl(coord); }

    // ---- per-lane scalar ResBlock for a single sample (front/back blocks) ----
    // Reads `in_vec` (length in_f), writes `out_vec` (length out_f). All fp32.
    __device__ __forceinline__ void scalar_block_sample(
        int k, const float* __restrict__ in_vec, float* __restrict__ out_vec) const
    {
        const int in = blk_in[k], out = blk_out[k];
        const float w = omega_0;
        float h0v[MAX_WIDTH];
        const float* W0 = w0[k]; const float* B0 = b0[k];
        for (int o = 0; o < out; ++o) {
            float acc = B0[o]; const float* r = W0 + o * in;
            for (int i = 0; i < in; ++i) acc += r[i] * in_vec[i];
            h0v[o] = __sinf(w * acc);
        }
        const float* W1 = w1[k]; const float* B1 = b1[k];
        if (blk_flag[k]) {
            const float* WT = wt[k]; const float* BT = bt[k];
            for (int o = 0; o < out; ++o) {
                float a1 = B1[o]; const float* r1 = W1 + o * out;
                for (int i = 0; i < out; ++i) a1 += r1[i] * h0v[i];
                float h1 = __sinf(w * a1);
                float as = BT[o]; const float* rs = WT + o * in;
                for (int i = 0; i < in; ++i) as += rs[i] * in_vec[i];
                out_vec[o] = 0.5f * (h1 + __sinf(w * as));
            }
        } else {
            for (int o = 0; o < out; ++o) {
                float a1 = B1[o]; const float* r1 = W1 + o * out;
                for (int i = 0; i < out; ++i) a1 += r1[i] * h0v[i];
                out_vec[o] = 0.5f * (__sinf(w * a1) + in_vec[o]);
            }
        }
    }

    // ---- WMMA forward for one warp's batch of 16 samples ----
    __device__ void evaluate_batch_impl(
        const float4* __restrict__ coords,
        float* __restrict__ outputs,
        TCSharedMemory& smem_in,   // backing storage is >= sizeof(CoordNetTCSharedMemory)
        int batch_size,
        int lane) const
    {
        using namespace coordnet_tc;
        auto& smem = reinterpret_cast<CoordNetTCSharedMemory&>(smem_in);
        batch_size = min(batch_size, TC_BATCH_SIZE);

        // ---- Front scalar blocks 0..(first WMMA block - 1): each active lane
        //      owns one sample, builds `cur` (up to 128-wide) in registers,
        //      then scatters into buffer_a (tiled col-major). ----
        int first_wmma = 0;
        while (first_wmma < num_blocks && !blk_wmma[first_wmma]) ++first_wmma;

        if (lane < batch_size) {
            float4 cw = coords[lane];
            float bufA[MAX_WIDTH], bufB[MAX_WIDTH];
            float* cur = bufA; float* nxt = bufB;
            cur[0] = cw.w * input_scale.w + input_offset.w;  // t
            cur[1] = cw.z * input_scale.z + input_offset.z;  // z
            cur[2] = cw.y * input_scale.y + input_offset.y;  // y
            cur[3] = cw.x * input_scale.x + input_offset.x;  // x
            for (int k = 0; k < first_wmma; ++k) {
                scalar_block_sample(k, cur, nxt);
                float* tmp = cur; cur = nxt; nxt = tmp;
            }
            // cur now has width blk_out[first_wmma-1]; scatter to buffer_a (col-major).
            int wpre = (first_wmma > 0) ? blk_out[first_wmma - 1] : 4;
            for (int o = 0; o < wpre; ++o)
                smem.buffer_a[col_idx(o, lane)] = __float2half(cur[o]);
        }
        __syncwarp();

        // ---- WMMA blocks ----
        for (int k = first_wmma; k < num_blocks; ++k) {
            if (!blk_wmma[k]) break;  // trailing scalar blocks handled below
            const int in = blk_in[k], out = blk_out[k];

            // net0: WMMA(buffer_a[in] -> accum) ; sin+b0 -> buffer_h0[out]
            wmma_forward(w0_h[k], in, out, smem.buffer_a, smem.accum, smem.weight_tile, batch_size, lane);
            sin_writeback(smem.buffer_h0, smem.accum, b0[k], omega_0, out, batch_size, lane);

            if (blk_flag[k]) {
                // net1: WMMA(buffer_h0[out] -> accum) ; sin+b1 -> buffer_h0 (now holds h1).
                // h1 must be materialised because the transform matmul below reuses accum.
                wmma_forward(w1_h[k], out, out, smem.buffer_h0, smem.accum, smem.weight_tile, batch_size, lane);
                sin_writeback(smem.buffer_h0, smem.accum, b1[k], omega_0, out, batch_size, lane);
                // transform: WMMA(buffer_a[in] -> accum) ; combine 0.5*(h1 + sin(accum+bt)) -> buffer_a
                wmma_forward(wt_h[k], in, out, smem.buffer_a, smem.accum, smem.weight_tile, batch_size, lane);
                combine_transform(smem.buffer_a, smem.buffer_h0, smem.accum, bt[k], omega_0, out, batch_size, lane);
            } else {
                // identity skip: cur still resident in buffer_a. Fuse net1's sin into the
                // combine (no transform follows) -> one pass instead of two.
                wmma_forward(w1_h[k], out, out, smem.buffer_h0, smem.accum, smem.weight_tile, batch_size, lane);
                combine_identity_fused(smem.buffer_a, smem.accum, b1[k], omega_0, out, batch_size, lane);
            }
        }

        // ---- Trailing scalar blocks (e.g. 256->1 output block) ----
        int last_wmma = num_blocks - 1;
        while (last_wmma >= 0 && !blk_wmma[last_wmma]) --last_wmma;
        int first_tail = last_wmma + 1;

        if (lane < batch_size) {
            float cur[MAX_WIDTH], nxt[MAX_WIDTH];
            int wpre = blk_out[last_wmma];   // 256
            for (int o = 0; o < wpre; ++o)
                cur[o] = __half2float(smem.buffer_a[col_idx(o, lane)]);
            float* c = cur; float* n = nxt;
            for (int k = first_tail; k < num_blocks; ++k) {
                scalar_block_sample(k, c, n);
                float* t = c; c = n; n = t;
            }
            float raw = c[0];
            outputs[lane] = (raw + 1.0f) * 0.5f * (u_max - u_min) + u_min;
        }
        __syncwarp();
    }

private:
    // Dispatch a runtime (in,out) onto the compile-time WMMALinear<In,Out> template.
    //
    // CoordNet(4,1,init,R) hidden widths are init, 2*init, 4*init, so every
    // WMMA-eligible block uses one of the combos (init->2init), (2init->2init),
    // (2init->4init), (4init->4init).  We enumerate these for the tensor-core-clean
    // inits {32,48,64} (hidden widths {128,192,256}); each init contributes at most
    // four combos and several are shared.  To support another init, add its combos.
    //
    // All activation buffers are padded col-major (ACCUM_STRIDE), so we use the
    // ColMajorInput=true overload (reads them without a re-tiling pass).  Bias is
    // applied by the caller, so weight bias is nullptr.  Unmatched (in,out) is a
    // no-op — the host only sets blk_wmma for ÷16 blocks, so keep this list in sync
    // with the supported inits or the block silently produces garbage.
    __device__ __forceinline__ void wmma_forward(
        const half* weight, int in_f, int out_f,
        const half* smem_input, half* smem_accum, half* smem_wt,
        int batch_size, int lane) const
    {
        #define COORDNET_WMMA(IN, OUT)                                                 \
            if (in_f == (IN) && out_f == (OUT)) {                                      \
                WMMALinear<IN, OUT>(weight, nullptr)                                   \
                    .forward_batch<true>(smem_input, smem_accum, smem_wt,             \
                                         batch_size, lane);                            \
                return;                                                                \
            }
        // init = 64  (hidden 256)
        COORDNET_WMMA(256, 256) COORDNET_WMMA(128, 256)
        COORDNET_WMMA(128, 128) COORDNET_WMMA(64, 128)
        // init = 48  (hidden 192)
        COORDNET_WMMA(192, 192) COORDNET_WMMA(96, 192)
        COORDNET_WMMA(96,  96)  COORDNET_WMMA(48, 96)
        // init = 32  (hidden 128) — adds two combos beyond the init=64 set
        COORDNET_WMMA(64,  64)  COORDNET_WMMA(32, 64)
        #undef COORDNET_WMMA
    }
};

} // namespace neural
