#pragma once

#include <cuda_runtime.h>
#include <cfloat>
#include "mathHelpers.h"

// ═══════════════════════════════════════════════════════════════════════════════
// CROWN-IBP Hybrid Macrocell Bound Propagation with Sub-cell Subdivision
// (MACROCELL_CONSTRUCTION_MODE == 3)
//
// Each macrocell is subdivided into DEEPPOLY_SUBDIV^3 sub-cells.  DeepPoly +
// IBP bounds are propagated through the FCNN for each sub-cell independently,
// then the union (min-of-mins, max-of-maxes) gives the final guaranteed range.
//
// Halving the sub-cell size halves the GFF projection intervals, moving many
// more features into the "narrow" regime where Taylor-based sin/cos relaxations
// are tight.  SUBDIV=2 (default, 8 sub-cells) is a good cost/quality trade-off.
//
// Architecture:
//   GaussianFourierFeatures(4→256) → 5×[Linear(256→256)+Swish] → Linear(256→1)
// ═══════════════════════════════════════════════════════════════════════════════

// Sub-cell subdivision factor per spatial dimension.
// Total sub-cells = SUBDIV^3.  Override via CMake: -DDEEPPOLY_SUBDIV=4
#ifndef DEEPPOLY_SUBDIV
#define DEEPPOLY_SUBDIV 2
#endif

namespace deeppoly {

// Network architecture constants
constexpr int INPUT_DIM     = 4;
constexpr int NUM_FEATURES  = 128;
constexpr int ENCODED_DIM   = NUM_FEATURES * 2;  // 256
constexpr int HIDDEN_DIM    = 256;
constexpr int NUM_HIDDEN    = 5;
constexpr int SUBDIV        = DEEPPOLY_SUBDIV;

// Math constants
constexpr float TWO_PI_F  = 6.28318530718f;
constexpr float PI_F       = 3.14159265359f;
constexpr float HALF_PI_F  = 1.57079632679f;
constexpr float RELAX_EPS  = 1e-6f;

// ─── Kernel parameter struct (passed by value) ───────────────────────────────
struct Params {
    const float* gaussian_matrix;   // [INPUT_DIM * NUM_FEATURES] device ptr
    const float* weights[6];        // device ptrs to weight matrices
    const float* biases[6];         // device ptrs to bias vectors
    float scale_lac;
};

// ═══════════════════════════════════════════════════════════════════════════════
// Device helper functions
// ═══════════════════════════════════════════════════════════════════════════════

__device__ __forceinline__ float swish_fn(float x) {
    return x / (1.0f + expf(-x));
}

__device__ __forceinline__ float swish_deriv(float x) {
    float s = 1.0f / (1.0f + expf(-x));
    return s * (1.0f + x * (1.0f - s));
}

// ─── Interval functions (for IBP propagation) ────────────────────────────────

__device__ inline void sin_interval(float l, float u, float& smin, float& smax) {
    float fl = sinf(l), fu = sinf(u);
    smin = fminf(fl, fu);
    smax = fmaxf(fl, fu);
    float k0 = ceilf((l - HALF_PI_F) / (2.0f * PI_F));
    float k1 = floorf((u - HALF_PI_F) / (2.0f * PI_F));
    if (k0 <= k1) smax = 1.0f;
    k0 = ceilf((l + HALF_PI_F) / (2.0f * PI_F));
    k1 = floorf((u + HALF_PI_F) / (2.0f * PI_F));
    if (k0 <= k1) smin = -1.0f;
}

__device__ inline void cos_interval(float l, float u, float& cmin, float& cmax) {
    float fl = cosf(l), fu = cosf(u);
    cmin = fminf(fl, fu);
    cmax = fmaxf(fl, fu);
    float k0 = ceilf(l / (2.0f * PI_F));
    float k1 = floorf(u / (2.0f * PI_F));
    if (k0 <= k1) cmax = 1.0f;
    k0 = ceilf((l - PI_F) / (2.0f * PI_F));
    k1 = floorf((u - PI_F) / (2.0f * PI_F));
    if (k0 <= k1) cmin = -1.0f;
}

__device__ inline void swish_interval(float l, float u, float& out_l, float& out_u) {
    float fl = swish_fn(l), fu = swish_fn(u);
    out_l = fminf(fl, fu);
    out_u = fmaxf(fl, fu);
    constexpr float SWISH_MIN_X = -1.2784f;
    constexpr float SWISH_MIN_Y = -0.2784f;
    if (l < SWISH_MIN_X && SWISH_MIN_X < u)
        out_l = fminf(out_l, SWISH_MIN_Y);
}

// ─── Swish linear relaxation on [l, u] ──────────────────────────────────────
__device__ inline void swish_relax(
    float l, float u,
    float& aL, float& bL,
    float& aU, float& bU)
{
    if (u - l < RELAX_EPS) {
        float v = swish_fn(0.5f * (l + u));
        aL = aU = 0.0f;
        bL = bU = v;
        return;
    }

    float fl = swish_fn(l);
    float fu = swish_fn(u);
    float sec = (fu - fl) / (u - l);
    float sec_b = fl - sec * l;
    float dl = swish_deriv(l);
    float du = swish_deriv(u);

    // Sample interior + endpoints for validation
    constexpr int NS = 8;
    float sx[NS + 2], sy[NS + 2];
    sx[0] = l; sy[0] = fl;
    sx[NS + 1] = u; sy[NS + 1] = fu;
    float fmin = fminf(fl, fu), fmax = fmaxf(fl, fu);
    for (int i = 0; i < NS; i++) {
        float t = (i + 1.0f) / (NS + 1.0f);
        sx[i + 1] = l + t * (u - l);
        sy[i + 1] = swish_fn(sx[i + 1]);
        fmin = fminf(fmin, sy[i + 1]);
        fmax = fmaxf(fmax, sy[i + 1]);
    }
    constexpr float SWISH_MIN_X = -1.2784f;
    if (l < SWISH_MIN_X && SWISH_MIN_X < u)
        fmin = fminf(fmin, swish_fn(SWISH_MIN_X));
    int N = NS + 2;

    // Helper: check if line a*x+b is everywhere >= sy[i]
    auto valid_upper = [&](float a, float b_) -> bool {
        for (int i = 0; i < N; i++)
            if (a * sx[i] + b_ < sy[i] - RELAX_EPS) return false;
        return true;
    };
    auto valid_lower = [&](float a, float b_) -> bool {
        for (int i = 0; i < N; i++)
            if (a * sx[i] + b_ > sy[i] + RELAX_EPS) return false;
        if (l < SWISH_MIN_X && SWISH_MIN_X < u)
            if (a * SWISH_MIN_X + b_ > swish_fn(SWISH_MIN_X) + RELAX_EPS) return false;
        return true;
    };

    // Upper bound
    if (valid_upper(sec, sec_b)) { aU = sec; bU = sec_b; }
    else {
        float tb = fu - du * u;
        if (valid_upper(du, tb)) { aU = du; bU = tb; }
        else {
            tb = fl - dl * l;
            if (valid_upper(dl, tb)) { aU = dl; bU = tb; }
            else { aU = 0.0f; bU = fmax; }
        }
    }

    // Lower bound
    if (valid_lower(sec, sec_b)) { aL = sec; bL = sec_b; }
    else {
        float tb = fl - dl * l;
        if (valid_lower(dl, tb)) { aL = dl; bL = tb; }
        else {
            tb = fu - du * u;
            if (valid_lower(du, tb)) { aL = du; bL = tb; }
            else {
                if (l < SWISH_MIN_X && SWISH_MIN_X < u) {
                    float fm = swish_fn(SWISH_MIN_X);
                    float dm = swish_deriv(SWISH_MIN_X);
                    tb = fm - dm * SWISH_MIN_X;
                    if (valid_lower(dm, tb)) { aL = dm; bL = tb; }
                    else { aL = 0.0f; bL = fmin; }
                } else { aL = 0.0f; bL = fmin; }
            }
        }
    }
}

// ─── Sin linear relaxation on [l, u] ────────────────────────────────────────
__device__ inline void sin_relax(
    float l, float u,
    float& aL, float& bL,
    float& aU, float& bU)
{
    if (u - l < RELAX_EPS) {
        float v = sinf(0.5f * (l + u));
        aL = aU = 0.0f; bL = bU = v;
        return;
    }

    float fl = sinf(l), fu = sinf(u);
    float smin, smax;
    sin_interval(l, u, smin, smax);

    float r = (u - l) * 0.5f;
    if (r * r < 1.0f) {
        float c = (l + u) * 0.5f;
        float sc = sinf(c), cc = cosf(c);
        float rem = r * r * 0.5f;
        aL = cc; bL = sc - cc * c - rem;
        aU = cc; bU = sc - cc * c + rem;

        if (aL * l + bL > fl + RELAX_EPS || aL * u + bL > fu + RELAX_EPS)
            bL = fminf(fl - aL * l, fu - aL * u);
        if (aU * l + bU < fl - RELAX_EPS || aU * u + bU < fu - RELAX_EPS)
            bU = fmaxf(fl - aU * l, fu - aU * u);
        if (fminf(aL * l + bL, aL * u + bL) > smin + RELAX_EPS)
            { aL = 0.0f; bL = smin; }
        if (fmaxf(aU * l + bU, aU * u + bU) < smax - RELAX_EPS)
            { aU = 0.0f; bU = smax; }
    } else {
        aL = 0.0f; bL = smin;
        aU = 0.0f; bU = smax;
    }
}

// ─── Cos linear relaxation on [l, u] ────────────────────────────────────────
__device__ inline void cos_relax(
    float l, float u,
    float& aL, float& bL,
    float& aU, float& bU)
{
    if (u - l < RELAX_EPS) {
        float v = cosf(0.5f * (l + u));
        aL = aU = 0.0f; bL = bU = v;
        return;
    }

    float fl = cosf(l), fu = cosf(u);
    float cmin, cmax;
    cos_interval(l, u, cmin, cmax);

    float r = (u - l) * 0.5f;
    if (r * r < 1.0f) {
        float c = (l + u) * 0.5f;
        float sc = sinf(c), cc = cosf(c);
        float rem = r * r * 0.5f;
        aL = -sc; bL = cc + sc * c - rem;
        aU = -sc; bU = cc + sc * c + rem;

        if (aL * l + bL > fl + RELAX_EPS || aL * u + bL > fu + RELAX_EPS)
            bL = fminf(fl - aL * l, fu - aL * u);
        if (aU * l + bU < fl - RELAX_EPS || aU * u + bU < fu - RELAX_EPS)
            bU = fmaxf(fl - aU * l, fu - aU * u);
        if (fminf(aL * l + bL, aL * u + bL) > cmin + RELAX_EPS)
            { aL = 0.0f; bL = cmin; }
        if (fmaxf(aU * l + bU, aU * u + bU) < cmax - RELAX_EPS)
            { aU = 0.0f; bU = cmax; }
    } else {
        aL = 0.0f; bL = cmin;
        aU = 0.0f; bU = cmax;
    }
}

// ═══════════════════════════════════════════════════════════════════════════════
// DeepPoly forward pass for one sub-cell — called from within the kernel.
// Returns the guaranteed [min_val, max_val] for this sub-cell via thread 0.
// All 256 threads must participate (for __syncthreads).
// ═══════════════════════════════════════════════════════════════════════════════
__device__ inline void deeppoly_forward(
    const Params& params,
    const float lo[INPUT_DIM],
    const float hi[INPUT_DIM],
    int tid,
    float s_aL[][INPUT_DIM],   // [HIDDEN_DIM][INPUT_DIM]  — buffer A
    float* s_bL,                // [HIDDEN_DIM]
    float s_aU[][INPUT_DIM],
    float* s_bU,
    float* s_zl,                // [HIDDEN_DIM]  IBP lower
    float* s_zu,                // [HIDDEN_DIM]  IBP upper
    float s_aL2[][INPUT_DIM],  // buffer B
    float* s_bL2,
    float s_aU2[][INPUT_DIM],
    float* s_bU2,
    float* s_zl2,
    float* s_zu2,
    float& out_min,
    float& out_max)
{
    // Pointers to ping-pong buffers
    float (*cur_aL)[INPUT_DIM] = s_aL;
    float  *cur_bL             = s_bL;
    float (*cur_aU)[INPUT_DIM] = s_aU;
    float  *cur_bU             = s_bU;
    float  *cur_zl             = s_zl;
    float  *cur_zu             = s_zu;

    float (*nxt_aL)[INPUT_DIM] = s_aL2;
    float  *nxt_bL             = s_bL2;
    float (*nxt_aU)[INPUT_DIM] = s_aU2;
    float  *nxt_bU             = s_bU2;
    float  *nxt_zl             = s_zl2;
    float  *nxt_zu             = s_zu2;

    // ─── Encoding: Gaussian Fourier Features ─────────────────────────
    {
        const int feat = tid < NUM_FEATURES ? tid : tid - NUM_FEATURES;
        const bool is_sin = (tid >= NUM_FEATURES);

        float a_p[INPUT_DIM];
        #pragma unroll
        for (int k = 0; k < INPUT_DIM; k++)
            a_p[k] = TWO_PI_F * __ldg(&params.gaussian_matrix[k * NUM_FEATURES + feat]);

        float p_l = 0.0f, p_u = 0.0f;
        #pragma unroll
        for (int k = 0; k < INPUT_DIM; k++) {
            if (a_p[k] >= 0.0f) { p_l += a_p[k] * lo[k]; p_u += a_p[k] * hi[k]; }
            else                 { p_l += a_p[k] * hi[k]; p_u += a_p[k] * lo[k]; }
        }

        float rL_a, rL_b, rU_a, rU_b;
        if (is_sin) sin_relax(p_l, p_u, rL_a, rL_b, rU_a, rU_b);
        else        cos_relax(p_l, p_u, rL_a, rL_b, rU_a, rU_b);

        float tight_zl, tight_zu;
        if (is_sin) sin_interval(p_l, p_u, tight_zl, tight_zu);
        else        cos_interval(p_l, p_u, tight_zl, tight_zu);

        #pragma unroll
        for (int k = 0; k < INPUT_DIM; k++) {
            cur_aL[tid][k] = rL_a * a_p[k];
            cur_aU[tid][k] = rU_a * a_p[k];
        }
        cur_bL[tid] = rL_b;
        cur_bU[tid] = rU_b;
        cur_zl[tid] = tight_zl;
        cur_zu[tid] = tight_zu;
    }
    __syncthreads();

    // ─── Hidden layers 0–4 ───────────────────────────────────────────
    for (int layer = 0; layer < NUM_HIDDEN; layer++) {
        const float* W = params.weights[layer];
        const float* b = params.biases[layer];
        float bias_val = __ldg(&b[tid]);

        float pre_aL[INPUT_DIM] = {0, 0, 0, 0};
        float pre_aU[INPUT_DIM] = {0, 0, 0, 0};
        float pre_bL = bias_val, pre_bU = bias_val;
        float ibp_zl = bias_val, ibp_zu = bias_val;

        for (int i = 0; i < HIDDEN_DIM; i++) {
            float w = __ldg(&W[tid * HIDDEN_DIM + i]);
            float in_zl = cur_zl[i];
            float in_zu = cur_zu[i];

            if (w >= 0.0f) {
                #pragma unroll
                for (int k = 0; k < INPUT_DIM; k++) {
                    pre_aL[k] += w * cur_aL[i][k];
                    pre_aU[k] += w * cur_aU[i][k];
                }
                pre_bL += w * cur_bL[i];
                pre_bU += w * cur_bU[i];
                ibp_zl += w * in_zl;
                ibp_zu += w * in_zu;
            } else {
                #pragma unroll
                for (int k = 0; k < INPUT_DIM; k++) {
                    pre_aL[k] += w * cur_aU[i][k];
                    pre_aU[k] += w * cur_aL[i][k];
                }
                pre_bL += w * cur_bU[i];
                pre_bU += w * cur_bL[i];
                ibp_zl += w * in_zu;
                ibp_zu += w * in_zl;
            }
        }

        // Affine-derived interval
        float aff_zl = pre_bL, aff_zu = pre_bU;
        #pragma unroll
        for (int k = 0; k < INPUT_DIM; k++) {
            aff_zl += (pre_aL[k] >= 0.0f) ? pre_aL[k] * lo[k] : pre_aL[k] * hi[k];
            aff_zu += (pre_aU[k] >= 0.0f) ? pre_aU[k] * hi[k] : pre_aU[k] * lo[k];
        }

        // CROWN-IBP intersection
        float z_l = fmaxf(aff_zl, ibp_zl);
        float z_u = fminf(aff_zu, ibp_zu);
        z_u = fmaxf(z_u, z_l);

        // Swish relaxation
        float sw_aL, sw_bL, sw_aU, sw_bU;
        swish_relax(z_l, z_u, sw_aL, sw_bL, sw_aU, sw_bU);

        float post_zl, post_zu;
        swish_interval(z_l, z_u, post_zl, post_zu);

        // Activation back-substitution
        float post_aL[INPUT_DIM], post_aU[INPUT_DIM];
        float post_bL, post_bU;

        if (sw_aL >= 0.0f) {
            #pragma unroll
            for (int k = 0; k < INPUT_DIM; k++) post_aL[k] = sw_aL * pre_aL[k];
            post_bL = sw_aL * pre_bL + sw_bL;
        } else {
            #pragma unroll
            for (int k = 0; k < INPUT_DIM; k++) post_aL[k] = sw_aL * pre_aU[k];
            post_bL = sw_aL * pre_bU + sw_bL;
        }
        if (sw_aU >= 0.0f) {
            #pragma unroll
            for (int k = 0; k < INPUT_DIM; k++) post_aU[k] = sw_aU * pre_aU[k];
            post_bU = sw_aU * pre_bU + sw_bU;
        } else {
            #pragma unroll
            for (int k = 0; k < INPUT_DIM; k++) post_aU[k] = sw_aU * pre_aL[k];
            post_bU = sw_aU * pre_bL + sw_bU;
        }

        #pragma unroll
        for (int k = 0; k < INPUT_DIM; k++) {
            nxt_aL[tid][k] = post_aL[k];
            nxt_aU[tid][k] = post_aU[k];
        }
        nxt_bL[tid] = post_bL;
        nxt_bU[tid] = post_bU;
        nxt_zl[tid] = post_zl;
        nxt_zu[tid] = post_zu;

        __syncthreads();

        // Swap pointers
        { auto t = cur_aL; cur_aL = nxt_aL; nxt_aL = t; }
        { auto t = cur_bL; cur_bL = nxt_bL; nxt_bL = t; }
        { auto t = cur_aU; cur_aU = nxt_aU; nxt_aU = t; }
        { auto t = cur_bU; cur_bU = nxt_bU; nxt_bU = t; }
        { auto t = cur_zl; cur_zl = nxt_zl; nxt_zl = t; }
        { auto t = cur_zu; cur_zu = nxt_zu; nxt_zu = t; }
    }

    // ─── Output layer (256 → 1) + scale ─────────────────────────────
    if (tid == 0) {
        const float* W5 = params.weights[5];
        const float* b5 = params.biases[5];
        float bias5 = __ldg(&b5[0]);

        float o_aL[INPUT_DIM] = {0,0,0,0}, o_aU[INPUT_DIM] = {0,0,0,0};
        float o_bL = bias5, o_bU = bias5;
        float o_ibp_zl = bias5, o_ibp_zu = bias5;

        for (int i = 0; i < HIDDEN_DIM; i++) {
            float w = __ldg(&W5[i]);
            float in_zl = cur_zl[i], in_zu = cur_zu[i];
            if (w >= 0.0f) {
                #pragma unroll
                for (int k = 0; k < INPUT_DIM; k++) {
                    o_aL[k] += w * cur_aL[i][k]; o_aU[k] += w * cur_aU[i][k];
                }
                o_bL += w * cur_bL[i]; o_bU += w * cur_bU[i];
                o_ibp_zl += w * in_zl; o_ibp_zu += w * in_zu;
            } else {
                #pragma unroll
                for (int k = 0; k < INPUT_DIM; k++) {
                    o_aL[k] += w * cur_aU[i][k]; o_aU[k] += w * cur_aL[i][k];
                }
                o_bL += w * cur_bU[i]; o_bU += w * cur_bL[i];
                o_ibp_zl += w * in_zu; o_ibp_zu += w * in_zl;
            }
        }

        float sc = params.scale_lac;
        if (sc >= 0.0f) {
            #pragma unroll
            for (int k = 0; k < INPUT_DIM; k++) { o_aL[k] *= sc; o_aU[k] *= sc; }
            o_bL *= sc; o_bU *= sc; o_ibp_zl *= sc; o_ibp_zu *= sc;
        } else {
            #pragma unroll
            for (int k = 0; k < INPUT_DIM; k++) {
                float t = o_aL[k]*sc; o_aL[k] = o_aU[k]*sc; o_aU[k] = t;
            }
            float t = o_bL*sc; o_bL = o_bU*sc; o_bU = t;
            t = o_ibp_zl*sc; o_ibp_zl = o_ibp_zu*sc; o_ibp_zu = t;
        }

        float aff_min = o_bL, aff_max = o_bU;
        #pragma unroll
        for (int k = 0; k < INPUT_DIM; k++) {
            aff_min += (o_aL[k] >= 0.0f) ? o_aL[k]*lo[k] : o_aL[k]*hi[k];
            aff_max += (o_aU[k] >= 0.0f) ? o_aU[k]*hi[k] : o_aU[k]*lo[k];
        }

        out_min = fmaxf(aff_min, o_ibp_zl);
        out_max = fminf(aff_max, o_ibp_zu);
        if (out_max < out_min) { float m = (out_min+out_max)*0.5f; out_min = out_max = m; }
    }
    __syncthreads();
}

} // namespace deeppoly

// ═══════════════════════════════════════════════════════════════════════════════
// Main kernel — one thread-block (256 threads) per macrocell.
// Iterates over SUBDIV^3 sub-cells, running the full CROWN-IBP DeepPoly
// forward pass on each, then writes the union of all sub-cell bounds.
// ═══════════════════════════════════════════════════════════════════════════════

__global__ void computeMacrocellDeepPolyKernel(
    float2* __restrict__ d_output,
    float*  __restrict__ d_ev_output,
    uint3   dims,
    AABox<float3> bounds,
    float3  cellSize,
    deeppoly::Params params,
    float   time)
{
    using namespace deeppoly;

    const int cx = blockIdx.x;
    const int cy = blockIdx.y;
    const int cz = blockIdx.z;
    if (cx >= (int)dims.x || cy >= (int)dims.y || cz >= (int)dims.z) return;

    const int tid = threadIdx.x;  // 0..255

    // Shared memory: two ping-pong sets (A and B) for DeepPoly forward pass
    __shared__ float sA_aL[HIDDEN_DIM][INPUT_DIM];
    __shared__ float sA_bL[HIDDEN_DIM];
    __shared__ float sA_aU[HIDDEN_DIM][INPUT_DIM];
    __shared__ float sA_bU[HIDDEN_DIM];
    __shared__ float sA_zl[HIDDEN_DIM];
    __shared__ float sA_zu[HIDDEN_DIM];

    __shared__ float sB_aL[HIDDEN_DIM][INPUT_DIM];
    __shared__ float sB_bL[HIDDEN_DIM];
    __shared__ float sB_aU[HIDDEN_DIM][INPUT_DIM];
    __shared__ float sB_bU[HIDDEN_DIM];
    __shared__ float sB_zl[HIDDEN_DIM];
    __shared__ float sB_zu[HIDDEN_DIM];

    // Full macrocell bounds in model input space (t, z, y, x)
    float cell_lo[INPUT_DIM], cell_hi[INPUT_DIM];
    cell_lo[0] = cell_hi[0] = time;
    cell_lo[1] = bounds.min.z + cz * cellSize.z;
    cell_hi[1] = fminf(cell_lo[1] + cellSize.z, bounds.max.z);
    cell_lo[2] = bounds.min.y + cy * cellSize.y;
    cell_hi[2] = fminf(cell_lo[2] + cellSize.y, bounds.max.y);
    cell_lo[3] = bounds.min.x + cx * cellSize.x;
    cell_hi[3] = fminf(cell_lo[3] + cellSize.x, bounds.max.x);

    // Sub-cell widths (spatial dims only; time is a point)
    float sub_w1 = (cell_hi[1] - cell_lo[1]) / SUBDIV;
    float sub_w2 = (cell_hi[2] - cell_lo[2]) / SUBDIV;
    float sub_w3 = (cell_hi[3] - cell_lo[3]) / SUBDIV;

    float global_min = FLT_MAX;
    float global_max = -FLT_MAX;

    // ── Iterate over sub-cells ───────────────────────────────────────
    for (int sz = 0; sz < SUBDIV; sz++)
    for (int sy = 0; sy < SUBDIV; sy++)
    for (int sx = 0; sx < SUBDIV; sx++) {

        float lo[INPUT_DIM], hi[INPUT_DIM];
        lo[0] = hi[0] = time;
        lo[1] = cell_lo[1] + sz * sub_w1;
        hi[1] = lo[1] + sub_w1;
        lo[2] = cell_lo[2] + sy * sub_w2;
        hi[2] = lo[2] + sub_w2;
        lo[3] = cell_lo[3] + sx * sub_w3;
        hi[3] = lo[3] + sub_w3;

        float sub_min = 0.0f, sub_max = 0.0f;

        deeppoly_forward(
            params, lo, hi, tid,
            sA_aL, sA_bL, sA_aU, sA_bU, sA_zl, sA_zu,
            sB_aL, sB_bL, sB_aU, sB_bU, sB_zl, sB_zu,
            sub_min, sub_max);

        if (tid == 0) {
            global_min = fminf(global_min, sub_min);
            global_max = fmaxf(global_max, sub_max);
        }
        // __syncthreads already called at end of deeppoly_forward
    }

    // ── Write result ─────────────────────────────────────────────────
    if (tid == 0) {
        int idx = cz * dims.x * dims.y + cy * dims.x + cx;
        d_output[idx] = make_float2(global_min, global_max);
        if (d_ev_output)
            d_ev_output[idx] = (global_min + global_max) * 0.5f;
    }
}
