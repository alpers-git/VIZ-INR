#pragma once

#include "common.cuh"
#include "linear.cuh"
#include "inr_model_interface.cuh"

namespace neural {

/**
 * @brief Sinusoidal Representation Network (SIREN) — scalar (per-thread) evaluation
 *
 * Architecture (matches the PyTorch reference in `D:/Data/INR/tangaroa/query.py`):
 *   net[0]      : Linear(4   -> H) + sin(omega_0 * .)
 *   net[1..L-1] : Linear(H   -> H) + sin(omega_0 * .)        (L-1 hidden sine layers)
 *   net[L]      : Linear(H   -> 1)                            (no activation)
 *
 * Inputs are voxel-index-normalised coordinates in [-1,1]^4 ordered as
 * (t, z, y, x).  The network output is in [-1,1] and is denormalised to the
 * physical scalar via   u = (out + 1) * 0.5 * (u_max - u_min) + u_min.
 *
 * For the renderer this scalar model is used as a fallback / debug path; the
 * tensor-core wavefront path uses `SIRENModelDeviceBatched` in
 * `siren_model_tc.cuh` which compiles 16 samples per warp through WMMA.
 */
template<int NumInputs = 4, int HiddenDim = 256, int NumHidden = 5>
struct SIRENModel {
    // net[0..NumHidden-1]   : sine layers (first is 4->H, rest are H->H)
    // net[NumHidden]        : final linear H->1
    const float* layer_weight[NumHidden + 1];
    const float* layer_bias  [NumHidden + 1];

    float omega_0;
    float u_min;
    float u_max;

    __device__ float evaluate(float4 coords) const {
        // Input ordering matches the FCNN model and the reference query.py:
        //     (t, z, y, x)   ==  (coords.w, coords.z, coords.y, coords.x)
        float h0[HiddenDim];

        // ---- net[0]:  4 -> HiddenDim, sin(omega_0 * .) ---------------------
        {
            const float in0 = coords.w;  // t
            const float in1 = coords.z;  // z
            const float in2 = coords.y;  // y
            const float in3 = coords.x;  // x
            const float* w = layer_weight[0];
            const float* b = layer_bias[0];
            #pragma unroll 8
            for (int o = 0; o < HiddenDim; ++o) {
                float acc = b[o];
                acc += w[o * NumInputs + 0] * in0;
                acc += w[o * NumInputs + 1] * in1;
                acc += w[o * NumInputs + 2] * in2;
                acc += w[o * NumInputs + 3] * in3;
                h0[o] = __sinf(omega_0 * acc);
            }
        }

        // ---- net[1..NumHidden-1]:  H -> H, sin(omega_0 * .) ---------------
        float h1[HiddenDim];
        float* in_buf  = h0;
        float* out_buf = h1;
        for (int layer = 1; layer < NumHidden; ++layer) {
            const float* w = layer_weight[layer];
            const float* b = layer_bias[layer];
            #pragma unroll 8
            for (int o = 0; o < HiddenDim; ++o) {
                float acc = b[o];
                #pragma unroll
                for (int i = 0; i < HiddenDim; ++i) {
                    acc += w[o * HiddenDim + i] * in_buf[i];
                }
                out_buf[o] = __sinf(omega_0 * acc);
            }
            // Swap buffers
            float* tmp = in_buf; in_buf = out_buf; out_buf = tmp;
        }

        // ---- net[NumHidden]:  H -> 1, no activation -----------------------
        float raw;
        {
            const float* w = layer_weight[NumHidden];
            const float* b = layer_bias[NumHidden];
            float acc = b[0];
            #pragma unroll
            for (int i = 0; i < HiddenDim; ++i) {
                acc += w[i] * in_buf[i];
            }
            raw = acc;
        }

        // ---- Denormalise to physical scalar -------------------------------
        return (raw + 1.0f) * 0.5f * (u_max - u_min) + u_min;
    }
};

/**
 * @brief Device-side SIREN wrapper (CRTP, scalar evaluation tag).
 *
 * Mirrors the FCNNModelDevice layout / interface so that samplers can
 * dispatch on the CRTP `evaluate()` entry point identically.
 */
struct SIRENModelDevice : public INRModelBase<SIRENModelDevice> {
    using EvalTag = ScalarEvalTag;

    // 6 layers total for default tangaroa (NumHidden=5):
    //   indices 0..4 are sine layers, index 5 is the output linear.
    float* d_weights[6];
    float* d_biases [6];

    float omega_0;
    float u_min;
    float u_max;

    // Volume shape for voxel-index -> [-1,1] normalisation (mirrors FCNN
    // fields so the same call sites work).
    int nframes;   // T
    int nslices;   // Z
    int nrows;     // Y
    int ncols;     // X

    // World->INR input-space affine map (per-axis, applied in evaluate):
    //     inr_p = world_p * input_scale + input_offset
    // Defaults to (1, 0) which is identity.  Set by SIRENModel host wrapper
    // from --bounds + -tr (or --inr-domain) at load time.
    // input_scale/offset layout: (x, y, z, t).
    float4 input_scale;
    float4 input_offset;

    __device__ void normalize_coordinates(float t, float x, float y, float z, float* n) const {
        // Match query.py:  _norm_index(i, n)  ->  i * 2/(n-1) - 1   (or 0 if n==1)
        auto norm = [](float i, int n) {
            return (n <= 1) ? 0.0f : (i * (2.0f / float(n - 1))) - 1.0f;
        };
        n[0] = norm(t, nframes);
        n[1] = norm(z, nslices);
        n[2] = norm(y, nrows);
        n[3] = norm(x, ncols);
    }

    /// World->INR affine remap of (x, y, z, t).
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

    __device__ float evaluate(float4 coord) const { return evaluate_impl(coord); }
};

} // namespace neural
