#pragma once

#include "common.cuh"
#include "inr_model_interface.cuh"
#include <cuda_runtime.h>

namespace neural {

// STSR-INR architecture constants (TouKaienn/STSR-INR ionization model).
// A shared Synthesis_Net trunk (sin-modulated by precomputed per-variable latents)
// feeds NUM_HEADS octant heads.  Head order follows the checkpoint's
// reverseBuffer.split_axis_order; ionization uses [2,1,0], i.e. z, then y,
// then x, so x is the fastest-changing head index.
constexpr int STSR_HID       = 256;
constexpr int STSR_INIT      = 64;
constexpr int STSR_NUM_RES   = 5;                     // body ResBlocks (layer_num = NUM_RES + 3)
constexpr int STSR_NUM_HEADS = 8;
constexpr int STSR_BODY_LIN  = 3 + 2 * STSR_NUM_RES;  // 13 body synthesis linears
constexpr int STSR_HEAD_LIN  = 5;                     // per head: rb(0,1), 256->128, 128->64, 64->1

// out[o] = act ? sin(omega*(b[o] + W[o,:].in)) : (b[o] + W[o,:].in)
__device__ __forceinline__ void stsr_dense(
    const float* __restrict__ W, const float* __restrict__ b,
    const float* __restrict__ in, int nin, int nout, float omega, bool act,
    float* __restrict__ out)
{
    for (int o = 0; o < nout; ++o) {
        const float* w = W + o * nin;
        float acc = b[o];
        for (int i = 0; i < nin; ++i) acc += w[i] * in[i];
        out[o] = act ? __sinf(omega * acc) : acc;
    }
}

// ResBlock (256->256, no transform): out = 0.5*(sin(W1.sin(W0.x)) + x).  x preserved.
__device__ __forceinline__ void stsr_resblock(
    const float* W0, const float* b0, const float* W1, const float* b1,
    const float* __restrict__ x, float omega,
    float* __restrict__ out, float* __restrict__ scratch)
{
    stsr_dense(W0, b0, x, STSR_HID, STSR_HID, omega, true, scratch);
    stsr_dense(W1, b1, scratch, STSR_HID, STSR_HID, omega, true, out);
    #pragma unroll 8
    for (int i = 0; i < STSR_HID; ++i) out[i] = 0.5f * (out[i] + x[i]);
}

/**
 * @brief Shared FP32 weights + geometry for STSR.  Holds the scalar forward used
 *        directly by the scalar device model and as the fallback path of the
 *        batched (tensor-core) model.
 */
struct STSRScalarCore {
    // body_w[0]:64x4  [1]:128x64  [2]:256x128  [3..12]: ResBlock pairs 256x256
    float* body_w[STSR_BODY_LIN];
    float* body_b[STSR_BODY_LIN];
    // head_w[h][0,1]:256x256 (RB)  [2]:128x256  [3]:64x128  [4]:1x64
    float* head_w[STSR_NUM_HEADS][STSR_HEAD_LIN];
    float* head_b[STSR_NUM_HEADS][STSR_HEAD_LIN];
    // precomputed modulation latents (per baked variable)
    float* Lb[STSR_NUM_RES + 3];          // L0..L7
    float* Mh[STSR_NUM_HEADS][3];         // per head: 256,128,64

    float omega_0, u_min, u_max;
    int Nx, Ny, Nz;   // full volume dims (X fastest in .raw)
    int Bx, By, Bz;   // HR octant block dims
    int nbx, nby, nbz;
    int split_axis0, split_axis1, split_axis2; // axis order used when checkpoint split blocks (0=x,1=y,2=z)
    float4 input_scale, input_offset;  // world -> global [-1,1]^3 (xyz) + time (w)

    __device__ __forceinline__ float4 world_to_inr(float4 c) const {
        return make_float4(c.x * input_scale.x + input_offset.x,
                           c.y * input_scale.y + input_offset.y,
                           c.z * input_scale.z + input_offset.z,
                           c.w * input_scale.w + input_offset.w);
    }

    // global normalized g in [-1,1] -> (block index, local coord in [-1,1]) for one axis.
    __device__ __forceinline__ float axis_split(float g, int N, int B, int nb, int& blk) const {
        float gv = (g + 1.0f) * 0.5f * float(N - 1);
        int k = (int)floorf(gv / float(B));
        k = max(0, min(k, nb - 1));
        blk = k;
        float l = fminf(fmaxf(gv - float(k * B), 0.0f), float(B - 1));
        return l / float(B - 1) * 2.0f - 1.0f;
    }

    __device__ __forceinline__ int block_for_axis(int axis, int bx, int by, int bz) const {
        return axis == 0 ? bx : (axis == 1 ? by : bz);
    }

    __device__ __forceinline__ int nblocks_for_axis(int axis) const {
        return axis == 0 ? nbx : (axis == 1 ? nby : nbz);
    }

    // split_axis* stores the checkpoint's reverseBuffer split_axis_order, which is
    // the REVERSED reassembly order.  The forward split order (most-significant
    // block axis first) is therefore split_axis2, split_axis1, split_axis0.
    // For the ionization checkpoint this yields head = bx*4 + by*2 + bz.
    __device__ __forceinline__ int head_index(int bx, int by, int bz) const {
        int h = 0;
        int a = split_axis2;
        h = h * nblocks_for_axis(a) + block_for_axis(a, bx, by, bz);
        a = split_axis1;
        h = h * nblocks_for_axis(a) + block_for_axis(a, bx, by, bz);
        a = split_axis0;
        h = h * nblocks_for_axis(a) + block_for_axis(a, bx, by, bz);
        return h;
    }

    // Resolve the octant head index + per-block local model coords (t,c0,c1,c2).
    __device__ __forceinline__ int resolve(float4 coord, float in4[4]) const {
        float4 g = world_to_inr(coord);
        int bx, by, bz;
        float c2 = axis_split(g.x, Nx, Bx, nbx, bx);   // X axis -> col2
        float c1 = axis_split(g.y, Ny, By, nby, by);   // Y axis -> col1
        float c0 = axis_split(g.z, Nz, Bz, nbz, bz);   // Z axis -> col0
        in4[0] = g.w; in4[1] = c0; in4[2] = c1; in4[3] = c2;
        return head_index(bx, by, bz);
    }

    __device__ float eval(float4 coord) const {
        float in4[4];
        int h = resolve(coord, in4);

        float cur[STSR_HID], tmp[STSR_HID], res[STSR_HID];

        // ---- body trunk -------------------------------------------------
        stsr_dense(body_w[0], body_b[0], in4, 4, STSR_INIT, omega_0, true, cur);                 // 4->64
        #pragma unroll 8
        for (int i = 0; i < STSR_INIT; ++i) cur[i] *= Lb[0][i];
        stsr_dense(body_w[1], body_b[1], cur, STSR_INIT, 2 * STSR_INIT, omega_0, true, tmp);     // 64->128
        #pragma unroll 8
        for (int i = 0; i < 2 * STSR_INIT; ++i) tmp[i] *= Lb[1][i];
        stsr_dense(body_w[2], body_b[2], tmp, 2 * STSR_INIT, STSR_HID, omega_0, true, cur);      // 128->256
        #pragma unroll 1
        for (int r = 0; r < STSR_NUM_RES; ++r) {
            #pragma unroll 8
            for (int i = 0; i < STSR_HID; ++i) res[i] = cur[i] * Lb[2 + r][i];
            stsr_resblock(body_w[3 + 2 * r], body_b[3 + 2 * r],
                          body_w[4 + 2 * r], body_b[4 + 2 * r], res, omega_0, cur, tmp);
        }

        // ---- head h -----------------------------------------------------
        #pragma unroll 8
        for (int i = 0; i < STSR_HID; ++i) res[i] = cur[i] * Lb[STSR_NUM_RES + 2][i];            // *L7
        stsr_resblock(head_w[h][0], head_b[h][0], head_w[h][1], head_b[h][1], res, omega_0, cur, tmp);
        #pragma unroll 8
        for (int i = 0; i < STSR_HID; ++i) cur[i] *= Mh[h][0][i];
        stsr_dense(head_w[h][2], head_b[h][2], cur, STSR_HID, 2 * STSR_INIT, omega_0, true, tmp); // 256->128
        #pragma unroll 8
        for (int i = 0; i < 2 * STSR_INIT; ++i) tmp[i] *= Mh[h][1][i];
        stsr_dense(head_w[h][3], head_b[h][3], tmp, 2 * STSR_INIT, STSR_INIT, omega_0, true, cur); // 128->64
        float acc = head_b[h][4][0];
        #pragma unroll 8
        for (int i = 0; i < STSR_INIT; ++i) acc += head_w[h][4][i] * (cur[i] * Mh[h][2][i]);
        float out = tanhf(acc);
        return (out + 1.0f) * 0.5f * (u_max - u_min) + u_min;
    }
};

/**
 * @brief STSR-INR scalar (per-thread) device model.  Used by the ray marcher,
 *        plain/delta tracker and macrocell min/max passes.
 */
struct STSRModelDevice : public INRModelBase<STSRModelDevice> {
    using EvalTag = ScalarEvalTag;
    STSRScalarCore core;

    __device__ float evaluate_impl(float4 coord) const { return core.eval(coord); }
    __device__ float evaluate(float4 coord) const { return core.eval(coord); }
};

} // namespace neural
