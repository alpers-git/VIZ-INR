#pragma once

#include "common.cuh"
#include "inr_model_interface.cuh"

namespace neural {

/**
 * @brief CoordNet (TVCG'23, Han & Wang) — scalar (per-thread) evaluation.
 *
 * CoordNet is a *residual* sine-MLP.  The 4D scalar variant is a stack of
 * ResBlocks of varying width:
 *
 *     (4->64)(64->128)(128->256) [256->256]*num_res (256->1)
 *
 * Each ResBlock(in,out) computes
 *     h0   = sin(omega_0 * (W0 @ x  + b0))         // SineLayer(in,  out)
 *     h1   = sin(omega_0 * (W1 @ h0 + b1))         // SineLayer(out, out)
 *     skip = x                       if in==out    // identity skip
 *            sin(omega_0*(Wt@x+bt))  if in!=out    // SineLayer(in, out) "transform"
 *     y    = 0.5 * (h1 + skip)
 * with omega_0 = 30 throughout.  Blocks where in!=out (the first three and the
 * last) carry a transform; the inner 256->256 blocks don't.
 *
 * Inputs are voxel-index-normalised coordinates in [-1,1]^4 ordered as
 * (t, z, y, x) == (coord.w, coord.z, coord.y, coord.x), identical to the SIREN
 * model.  The output is denormalised via u = (out+1)*0.5*(u_max-u_min)+u_min
 * (identity for vorts, which is baked as u in [-1,1]).
 *
 * This is the per-sample path used by every renderer pipeline; CoordNet has no
 * tensor-core batched variant (the residual, variable-width topology doesn't
 * map onto the fixed 256-wide WMMA pipeline), so getDeviceModelBatched() is
 * null and all dispatch sites route CoordNet through the scalar branch.
 */
struct CoordNetModelDevice : public INRModelBase<CoordNetModelDevice> {
    using EvalTag = ScalarEvalTag;

    static constexpr int MAX_BLOCKS = 16;  // 3 + num_res(=10) + 1 = 14 used
    static constexpr int MAX_WIDTH  = 256; // widest hidden layer (4*init_features)

    int num_blocks;
    int blk_in [MAX_BLOCKS];
    int blk_out[MAX_BLOCKS];
    int blk_flag[MAX_BLOCKS];               // 1 => transform skip present
    const float* w0[MAX_BLOCKS];            // net.0.linear  [out x in]
    const float* b0[MAX_BLOCKS];
    const float* w1[MAX_BLOCKS];            // net.1.linear  [out x out]
    const float* b1[MAX_BLOCKS];
    const float* wt[MAX_BLOCKS];            // transform.linear [out x in] (if flag)
    const float* bt[MAX_BLOCKS];

    float omega_0;
    float u_min;
    float u_max;

    // Volume shape (T,Z,Y,X) — kept to mirror the FCNN/SIREN fields so the same
    // call sites work; normalisation itself is done by the affine below.
    int nframes;   // T
    int nslices;   // Z
    int nrows;     // Y
    int ncols;     // X

    // World->INR input-space affine map (per-axis): inr = world*scale + offset.
    // Layout (x, y, z, t).  Defaults to identity (world coord IS INR coord).
    float4 input_scale;
    float4 input_offset;

    __device__ __forceinline__ float4 world_to_inr(float4 c) const {
        return make_float4(
            c.x * input_scale.x + input_offset.x,
            c.y * input_scale.y + input_offset.y,
            c.z * input_scale.z + input_offset.z,
            c.w * input_scale.w + input_offset.w);
    }

    __device__ float evaluate_impl(float4 coord) const {
        const float4 c = world_to_inr(coord);

        float cur[MAX_WIDTH];
        float h0 [MAX_WIDTH];
        float h1 [MAX_WIDTH];

        // Block 0 input vector is (t, z, y, x), length 4.
        cur[0] = c.w;  // t
        cur[1] = c.z;  // z
        cur[2] = c.y;  // y
        cur[3] = c.x;  // x

        const float w0_ = omega_0;
        for (int k = 0; k < num_blocks; ++k) {
            const int in  = blk_in [k];
            const int out = blk_out[k];
            const float* W0 = w0[k]; const float* B0 = b0[k];
            const float* W1 = w1[k]; const float* B1 = b1[k];

            // h0 = sin(omega * (W0 . cur + b0))      (W0 is out x in)
            for (int o = 0; o < out; ++o) {
                float acc = B0[o];
                const float* wrow = W0 + o * in;
                for (int i = 0; i < in; ++i) acc += wrow[i] * cur[i];
                h0[o] = __sinf(w0_ * acc);
            }
            // h1 = sin(omega * (W1 . h0 + b1))       (W1 is out x out)
            for (int o = 0; o < out; ++o) {
                float acc = B1[o];
                const float* wrow = W1 + o * out;
                for (int i = 0; i < out; ++i) acc += wrow[i] * h0[i];
                h1[o] = __sinf(w0_ * acc);
            }
            // skip + combine.  h0 is free now, reuse it as the skip buffer so we
            // never clobber `cur` while the transform still reads it.
            if (blk_flag[k]) {
                const float* WT = wt[k]; const float* BT = bt[k];
                for (int o = 0; o < out; ++o) {
                    float acc = BT[o];
                    const float* wrow = WT + o * in;
                    for (int i = 0; i < in; ++i) acc += wrow[i] * cur[i];
                    h0[o] = __sinf(w0_ * acc);
                }
                for (int o = 0; o < out; ++o) cur[o] = 0.5f * (h1[o] + h0[o]);
            } else {
                // in == out here, identity skip.
                for (int o = 0; o < out; ++o) cur[o] = 0.5f * (h1[o] + cur[o]);
            }
        }

        const float raw = cur[0];
        return (raw + 1.0f) * 0.5f * (u_max - u_min) + u_min;
    }

    __device__ float evaluate(float4 coord) const { return evaluate_impl(coord); }
};

} // namespace neural
