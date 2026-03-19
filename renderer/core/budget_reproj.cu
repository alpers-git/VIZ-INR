/**
 * @file budget_reproj.cu
 * @brief Temporal reprojection of ray-budget state on camera change.
 *
 * When the camera moves, per-pixel budget data (divergence + skip countdown)
 * becomes stale.  This kernel warps both buffers into the new view using the
 * same world-position / motion-vector math used for colour reprojection.
 *
 * Divergence output = max(reprojected_old_divergence, motion_magnitude).
 * Skip output       = nearest-neighbour gather from old skip buffer.
 * Invalid / disoccluded pixels → divergence 1.0, skip 0 (force render).
 */

#include <cuda_runtime.h>
#include "core/launch_parameters.h"
#include "camera.h"

extern __constant__ LaunchParameters launchParams;

// ---- device helpers -------------------------------------------------------

static __device__ __forceinline__
float2 budgetProjToScreen(float3 wp, const Camera& cam, int w, int h)
{
    float3 pos = cam.getPosition();
    float3 fwd = cam.getForward();
    float3 rgt = cam.getRight();
    float3 upv = cam.getUp();

    float3 local = make_float3(wp.x - pos.x, wp.y - pos.y, wp.z - pos.z);

    float z = local.x * fwd.x + local.y * fwd.y + local.z * fwd.z;
    if (z <= 1e-6f) return make_float2(-1.0f, -1.0f);

    float aspect = (float)w / (float)h;
    float px = (local.x * rgt.x + local.y * rgt.y + local.z * rgt.z) / (z * aspect);
    float py = (local.x * upv.x + local.y * upv.y + local.z * upv.z) / z;

    float u = (px + 1.0f) * 0.5f;
    float v = (1.0f - py) * 0.5f;
    return make_float2(u * w, v * h);
}

// --------------------------------------------------------------------------

__global__ void reprojBudgetKernel(
    const float4*        __restrict__ reprojWorldPos,
    const float*         __restrict__ divergenceIn,
    float*               __restrict__ divergenceOut,
    const unsigned char* __restrict__ skipIn,
    unsigned char*       __restrict__ skipOut,
    int width,
    int height)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= width || y >= height) return;

    int idx = y * width + x;

    // Defaults: disoccluded / invalid → max divergence, skip 0 (force render)
    float divResult  = 1.0f;
    unsigned char skipResult = 0;

    float4 stored = reprojWorldPos[idx];
    if (stored.w > 0.0f) {
        float3 wp = make_float3(stored.x, stored.y, stored.z);
        float2 curr = budgetProjToScreen(wp, *launchParams.camera, width, height);

        if (curr.x >= 0.0f) {
            float pxCX = x + 0.5f;
            float pxCY = y + 0.5f;
            float dx = curr.x - pxCX;
            float dy = curr.y - pxCY;

            // Motion magnitude → divergence proxy.
            // ~8 px of motion ≈ 1.0 (full re-render priority).
            float motion = sqrtf(dx * dx + dy * dy);
            float motionDiv = fminf(motion * 0.125f, 1.0f);

            // Backward gather: source pixel in old frame
            int srcX = (int)(pxCX - dx);
            int srcY = (int)(pxCY - dy);

            if (srcX >= 0 && srcX < width && srcY >= 0 && srcY < height) {
                int srcIdx = srcY * width + srcX;
                float oldDiv = divergenceIn[srcIdx];
                divResult  = fmaxf(oldDiv, motionDiv);

                // Boost: ensure valid volume pixels maintain meaningful
                // divergence during camera motion so the budget system
                // prioritises them over trivial background.  Without this
                // floor, stable volume pixels (oldDiv≈0, motionDiv≈0) get
                // starved because background pixels flood the histogram
                // at 1.0.  The floor scales with motion: faster camera
                // movement → more aggressive volume rendering.
                float motionFloor = fmaxf(0.15f, motionDiv * 3.0f);
                divResult = fmaxf(divResult, fminf(motionFloor, 0.8f));

                skipResult = skipIn[srcIdx];
            }
            // else: source off-screen → defaults (1.0, 0)
        }
        // else: behind camera → defaults
    }

    divergenceOut[idx] = divResult;
    skipOut[idx]       = skipResult;
}

// --------------------------------------------------------------------------
// Histogram from divergence buffer (used to bootstrap threshold after reproj)
// --------------------------------------------------------------------------

// Only counts pixels where reprojWorldPos.w > 0 (valid volume hits).
// Background / disoccluded pixels (w == 0, divergence forced to 1.0) are
// excluded so they don't drown out the small number of validly-reprojected
// budget decisions when computing the percentile threshold.
__global__ void histogramFromDivergenceKernel(
    const float*  __restrict__ divergence,
    const float4* __restrict__ reprojWorldPos,
    unsigned int* __restrict__ histogram,
    int count)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= count) return;
    if (reprojWorldPos[idx].w <= 0.0f) return;   // skip background / invalid
    float d = divergence[idx];
    d = fminf(fmaxf(d, 0.0f), 1.0f);
    int bin = min(__float2int_rd(d * 256.0f), 255);
    atomicAdd(&histogram[bin], 1u);
}

// --------------------------------------------------------------------------
// Accumulation buffer reprojection (warps old colors to new viewpoint)
// --------------------------------------------------------------------------

__global__ void reprojAccumBufferKernel(
    const float4*  __restrict__ reprojWorldPos,
    const float4*  __restrict__ accumIn,
    float4*        __restrict__ accumOut,
    float3 backgroundColor,
    int width,
    int height)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= width || y >= height) return;

    int idx = y * width + x;
    float4 bg = make_float4(backgroundColor.x, backgroundColor.y, backgroundColor.z, 1.0f);

    float4 stored = reprojWorldPos[idx];
    if (stored.w <= 0.0f) {
        accumOut[idx] = bg;  // miss / invalid → background
        return;
    }

    float3 wp = make_float3(stored.x, stored.y, stored.z);
    float2 curr = budgetProjToScreen(wp, *launchParams.camera, width, height);
    if (curr.x < 0.0f) {
        accumOut[idx] = bg;  // behind camera
        return;
    }

    // Motion vector: where this pixel's content moved
    float pxCX = x + 0.5f;
    float pxCY = y + 0.5f;
    float dx = curr.x - pxCX;
    float dy = curr.y - pxCY;

    // Backward gather: source pixel in old frame
    float srcX = pxCX - dx;
    float srcY = pxCY - dy;

    if (srcX < 0.0f || srcX >= (float)width || srcY < 0.0f || srcY >= (float)height) {
        accumOut[idx] = bg;  // source off-screen → disoccluded
        return;
    }

    // Bilinear sample from old accumulation buffer
    float fx = srcX - 0.5f;
    float fy = srcY - 0.5f;
    int x0 = (int)floorf(fx);
    int y0 = (int)floorf(fy);
    float wx = fx - x0;
    float wy = fy - y0;

    int x1 = min(x0 + 1, width  - 1);
    int y1 = min(y0 + 1, height - 1);
    x0 = max(x0, 0);
    y0 = max(y0, 0);

    float4 s00 = accumIn[y0 * width + x0];
    float4 s10 = accumIn[y0 * width + x1];
    float4 s01 = accumIn[y1 * width + x0];
    float4 s11 = accumIn[y1 * width + x1];

    float4 result;
    result.x = (1-wx)*(1-wy)*s00.x + wx*(1-wy)*s10.x + (1-wx)*wy*s01.x + wx*wy*s11.x;
    result.y = (1-wx)*(1-wy)*s00.y + wx*(1-wy)*s10.y + (1-wx)*wy*s01.y + wx*wy*s11.y;
    result.z = (1-wx)*(1-wy)*s00.z + wx*(1-wy)*s10.z + (1-wx)*wy*s01.z + wx*wy*s11.z;
    result.w = (1-wx)*(1-wy)*s00.w + wx*(1-wy)*s10.w + (1-wx)*wy*s01.w + wx*wy*s11.w;

    accumOut[idx] = result;
}

// ---- host launch wrappers ------------------------------------------------

namespace renderer::launch::core {

void launch_reproj_budget(
    const float4* reprojWorldPos,
    float* divergenceIn,
    float* divergenceOut,
    unsigned char* skipIn,
    unsigned char* skipOut,
    int width,
    int height)
{
    dim3 block(16, 16);
    dim3 grid((width + block.x - 1) / block.x,
              (height + block.y - 1) / block.y);
    reprojBudgetKernel<<<grid, block>>>(
        reprojWorldPos, divergenceIn, divergenceOut,
        skipIn, skipOut, width, height);
}

void launch_histogram_from_divergence(
    const float* divergence,
    const float4* reprojWorldPos,
    unsigned int* histogram,
    int pixelCount)
{
    int block = 256;
    int grid = (pixelCount + block - 1) / block;
    histogramFromDivergenceKernel<<<grid, block>>>(divergence, reprojWorldPos, histogram, pixelCount);
}

void launch_reproj_accum_buffer(
    const float4* reprojWorldPos,
    const float4* accumIn,
    float4* accumOut,
    float3 backgroundColor,
    int width,
    int height)
{
    dim3 block(16, 16);
    dim3 grid((width + block.x - 1) / block.x,
              (height + block.y - 1) / block.y);
    reprojAccumBufferKernel<<<grid, block>>>(
        reprojWorldPos, accumIn, accumOut, backgroundColor, width, height);
}

} // namespace renderer::launch::core
