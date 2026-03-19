#pragma once

#include <cuda_runtime.h>
#include "core/launch_parameters.h"
#include "inr/fcnn_model.cuh"  // for neural::FCNNModelDevice (DefaultINRModel)

/**
 * @file renderer_device_helpers.cuh
 * @brief Shared constants, typedefs, and __device__ helper functions used by
 *        multiple renderer translation units (renderer.cu, renderer_std.cu).
 *
 * Functions are __forceinline__ so each TU compiles its own copy without
 * generating an external device symbol.
 *
 * Requires: __constant__ LaunchParameters launchParams  to be visible (defined or
 * declared extern) in the including TU.
 */

// Light-marker visual constants (used by render_kernel, wavefront finalize, etc.)
constexpr float kLightMarkerRadius  = 0.05f;
constexpr float kLightMarkerColorR  = 1.0f;
constexpr float kLightMarkerColorG  = 0.95f;
constexpr float kLightMarkerColorB  = 0.85f;

// Default scalar INR model alias (shared by both renderer TUs)
using DefaultINRModel = neural::FCNNModelDevice;

/**
 * @brief Generate a high-quality per-pixel, per-frame RNG seed using TEA (Tiny Encryption Algorithm).
 *
 * XOR-ing a sequential frameID with pixel hashes produces only ~1 bit of
 * change between adjacent frames, creating correlated noise that shows up as
 * grid artifacts at macrocell boundaries. TEA (4 rounds) gives excellent
 * decorrelation both spatially and temporally.
 *
 * @param pixel_index  Linearised pixel index (y * width + x)
 * @param frame_id     Frame counter (incremented each frame)
 * @return A well-distributed 32-bit seed
 */
__device__ __forceinline__ unsigned int seed_tea(unsigned int pixel_index, unsigned int frame_id)
{
    unsigned int v0 = pixel_index;
    unsigned int v1 = frame_id;
    unsigned int s0 = 0u;

    // 4 rounds of TEA
    s0 += 0x9e3779b9u;
    v0 += ((v1 << 4) + 0xa341316cu) ^ (v1 + s0) ^ ((v1 >> 5) + 0xc8013ea4u);
    v1 += ((v0 << 4) + 0xad90777du) ^ (v0 + s0) ^ ((v0 >> 5) + 0x7e95761eu);

    s0 += 0x9e3779b9u;
    v0 += ((v1 << 4) + 0xa341316cu) ^ (v1 + s0) ^ ((v1 >> 5) + 0xc8013ea4u);
    v1 += ((v0 << 4) + 0xad90777du) ^ (v0 + s0) ^ ((v0 >> 5) + 0x7e95761eu);

    s0 += 0x9e3779b9u;
    v0 += ((v1 << 4) + 0xa341316cu) ^ (v1 + s0) ^ ((v1 >> 5) + 0xc8013ea4u);
    v1 += ((v0 << 4) + 0xad90777du) ^ (v0 + s0) ^ ((v0 >> 5) + 0x7e95761eu);

    s0 += 0x9e3779b9u;
    v0 += ((v1 << 4) + 0xa341316cu) ^ (v1 + s0) ^ ((v1 >> 5) + 0xc8013ea4u);
    v1 += ((v0 << 4) + 0xad90777du) ^ (v0 + s0) ^ ((v0 >> 5) + 0x7e95761eu);

    return v0;
}

__device__ __forceinline__ float4 applyTransferFunction(float val)
{
    return launchParams.transferFunction->map(val);
}

__device__ __forceinline__ float randf(unsigned int &seed)
{
    constexpr unsigned int PHILOX_M0 = 0xD2511F53u;
    constexpr unsigned int PHILOX_M1 = 0xCD9E8D57u;

    unsigned int s0 = seed;
    unsigned int s1 = seed >> 16;

    unsigned int hi = __umulhi(s0, PHILOX_M0);
    unsigned int lo = s0 * PHILOX_M1;
    s0 = hi ^ s1;
    s1 = lo;

    seed = (s0 << 16) ^ s1;
    seed = (seed * 1664525u) + 1013904223u;

    return float(s0) * (1.0f / 4294967296.0f);
}

__device__ __forceinline__ float length_f3(float3 v)
{
    return sqrtf(v.x * v.x + v.y * v.y + v.z * v.z);
}

__device__ __forceinline__ void calculateAttenuation(float4 &color, bool shadow_hit)
{
    float intensity = launchParams.pointLightIntensity;
    float ambient   = launchParams.ambientTerm;

    if (!shadow_hit) {
        color.x = (1.f - ambient) * intensity * color.x + ambient;
        color.y = (1.f - ambient) * intensity * color.y + ambient;
        color.z = (1.f - ambient) * intensity * color.z + ambient;
    } else {
        color.x *= ambient * intensity;
        color.y *= ambient * intensity;
        color.z *= ambient * intensity;
    }
}

__device__ __forceinline__ void rayBudgetRecordPrimaryLaunch(int ray_idx)
{
#ifdef VIZINR_ENABLE_RAY_BUDGET_DIAGNOSTICS
    if (launchParams.enableRayBudgeting && launchParams.rayBudgetRayCountBuffer) {
        launchParams.rayBudgetRayCountBuffer[ray_idx] += 1u;
    }
#else
    (void)ray_idx;
#endif
}

//=============================================================================
// RAY BUDGET DIVERGENCE HELPERS
//=============================================================================

/// Number of histogram bins for divergence distribution (maps [0,1] -------- 256 bins)
constexpr int RAY_BUDGET_HISTOGRAM_BINS = 256;
/// Quantile-STBN: update divergence histogram every N frames to reduce overhead.
constexpr unsigned int QUANTILE_STBN_HIST_UPDATE_PERIOD = 4u;

/**
 * @brief Compute color divergence and contribute to histogram.
 *
 * Call BEFORE the accumulation blend so that finalColor is the raw new-frame
 * result and accumBuffer still holds the previous blended value.
 *
 * @param finalColor   The new frame's color for this pixel
 * @param ray_idx      Linear pixel index (y * width + x)
 * @return The computed divergence value [0,1]
 */
__device__ __forceinline__
float rayBudgetComputeDivergence(const float4& finalColor, int ray_idx)
{
    if (!launchParams.enableRayBudgeting ||
        !launchParams.rayBudgetDivergenceBuffer ||
        !launchParams.accumBuffer)
        return 0.0f;

    // accumID == 0 with no reprojection: no baseline to compare against.
    // During reprojection (budgetDivergenceReprojected=true), accumID is
    // also 0, but accumBuffer still has meaningful old-viewpoint colors.
    // Computing |fresh − old| for RENDERED pixels keeps the divergence
    // buffer alive during continuous camera movement.  Skipped pixels
    // never call this function, so their reprojected values stay intact.
    if (launchParams.accumID == 0 && !launchParams.budgetDivergenceReprojected)
        return 0.0f;

    float4 prev = launchParams.accumBuffer[ray_idx];
    float diff = (fabsf(finalColor.x - prev.x) +
                  fabsf(finalColor.y - prev.y) +
                  fabsf(finalColor.z - prev.z)) * (1.0f / 3.0f);
    diff = fminf(diff, 1.0f);

    // Store per-pixel divergence
    launchParams.rayBudgetDivergenceBuffer[ray_idx] = diff;

    // Contribute to histogram when needed.
    bool needsHistogram = (launchParams.rayBudgetMode != 3) ||
        ((launchParams.frameID & (QUANTILE_STBN_HIST_UPDATE_PERIOD - 1u)) == 0u);
    if (needsHistogram && launchParams.rayBudgetHistogram) {
        int bin = min(__float2int_rd(diff * RAY_BUDGET_HISTOGRAM_BINS), RAY_BUDGET_HISTOGRAM_BINS - 1);
        atomicAdd(&launchParams.rayBudgetHistogram[bin], 1u);
    }

    return diff;
}

/**
 * @brief Assign skip countdown based on divergence vs threshold.
 *
 * Pixels above the threshold (most divergent) get skip=0 (render next frame).
 * Pixels below get a skip proportional to how far below they are, up to
 * rayBudgetMaxSkipFrames.
 *
 * Call AFTER the accumulation blend and divergence computation.
 *
 * @param ray_idx    Linear pixel index
 * @param divergence Per-pixel divergence computed by rayBudgetComputeDivergence
 */
__device__ __forceinline__
void rayBudgetAssignSkip(int ray_idx, float divergence)
{
    if (!launchParams.enableRayBudgeting || !launchParams.rayBudgetBuffer)
        return;

    float threshold = launchParams.rayBudgetDivergenceThreshold;
    unsigned int maxSkip = launchParams.rayBudgetMaxSkipFrames;
    // Ramp max skip with budgetAge (survives camera moves, unlike accumID)
    maxSkip = min(maxSkip, launchParams.budgetAge / 4u);

    if (threshold <= 0.0f || divergence >= threshold) {
        // Above threshold -------- render next frame
        launchParams.rayBudgetBuffer[ray_idx] = 0;
    } else {
        // Below threshold -------- skip proportional to stability
        float ratio = 1.0f - (divergence / threshold);  // 0..1, higher = more stable
        unsigned int skip = (unsigned int)(ratio * maxSkip + 0.5f);
        skip = min(skip, maxSkip);
        launchParams.rayBudgetBuffer[ray_idx] = (unsigned char)skip;
    }
}

//=============================================================================
// STBN (SPATIOTEMPORAL BLUE NOISE) RAY BUDGET HELPERS
//=============================================================================

/// STBN texture spatial resolution (each texture is 128-----128)
constexpr int STBN_SPATIAL_RES = 128;

/**
 * @brief Shared helper: look up a blue-noise byte for pixel (x, y) at frameID.
 *
 * Two randomness improvements applied per tile (128x128 block):
 *
 * 1. Per-tile phase desynchronization
 *    A full 32-bit hash of the tile index drives a pseudo-random, non-uniform
 *    phase offset across the whole texture array.  Adjacent tiles never share
 *    the same temporal phase, eliminating the global sync pattern that occurs
 *    with a simple XOR hash.
 *
 * 2. Per-tile dihedral-8 UV rotation / flip
 *    Each tile draws one of 8 orientations (4 rotations × 2 mirrors) from a
 *    second independent hash channel.  Rotating the 128x128 sampling window
 *    breaks spatial harmonics without any extra memory and without visible
 *    seams (whole-tile transforms preserve tileability).
 */
__device__ __forceinline__
unsigned char stbnSampleNoise(int x, int y, unsigned int frameID, int numTex)
{
    // Tile indices
    int tx = x >> 7;  // x / 128
    int ty = y >> 7;  // y / 128

    // --- 1. Per-tile phase desynchronization ---
    // Wang-hash of packed tile coords → full 32-bit dispersion, no patterns.
    unsigned int th = (unsigned int)(tx * 2246822519u ^ ty * 3266489917u);
    th ^= th >> 16; th *= 0x45d9f3bu; th ^= th >> 16;   // finalise
    int phase = (int)(th & 0x7FFFFFFFu) % numTex;        // [0, numTex)
    int tex_idx = (phase + (int)frameID) % numTex;

    // --- 2. Per-tile dihedral-8 UV rotation / flip ---
    // Use a different hash channel so rotation is independent of phase.
    unsigned int rh = (unsigned int)(tx * 3266489917u ^ ty * 2246822519u);
    rh ^= rh >> 16; rh *= 0x85ebca6bu; rh ^= rh >> 16;
    int orient = (int)(rh & 7u);  // 0..7

    // Local pixel within tile, centred at (63.5, 63.5)
    int lx = x & 127;
    int ly = y & 127;

    // Apply one of 8 dihedral transforms (centre-preserving on 128x128)
    int rx, ry;
    switch (orient) {
        // Rotations 0°, 90°, 180°, 270° and their mirrors
        case 0: rx = lx;        ry = ly;       break;  // identity
        case 1: rx = 127 - ly;  ry = lx;       break;  // 90° CCW
        case 2: rx = 127 - lx;  ry = 127 - ly; break;  // 180°
        case 3: rx = ly;        ry = 127 - lx; break;  // 270° CCW
        case 4: rx = 127 - lx;  ry = ly;       break;  // flip-X
        case 5: rx = lx;        ry = 127 - ly; break;  // flip-Y
        case 6: rx = ly;        ry = lx;       break;  // transpose
        default:rx = 127 - ly;  ry = 127 - lx; break;  // anti-transpose
    }

    int idx = tex_idx * (STBN_SPATIAL_RES * STBN_SPATIAL_RES)
            + ry      *  STBN_SPATIAL_RES
            + rx;
    return launchParams.stbnData[idx];
}

/**
 * @brief Determine if a pixel should be rendered this frame using the STBN mask.
 *
 * We have 16 spatially-decorrelated blue-noise textures (128-----128 each).
 * Each frame, a pixel selects its texture via:
 *   tex_idx = (spatial_tile_hash + frameID) % 16
 * This ensures every pixel cycles through all 16 different noise patterns
 * over 16 consecutive frames.  With a well-distributed threshold, every
 * pixel will be selected in approximately fraction ----- 16 out of every 16 frames,
 * guaranteeing full coverage.
 *
 * @param x       Pixel x coordinate
 * @param y       Pixel y coordinate
 * @param frameID Current frame counter
 * @return true if this pixel should trace a ray this frame
 */
__device__ __forceinline__
bool stbnShouldRender(int x, int y, unsigned int frameID)
{
    if (!launchParams.stbnData || launchParams.stbnTextureCount <= 0)
        return true;

    unsigned char noise = stbnSampleNoise(x, y, frameID, launchParams.stbnTextureCount);

    // Threshold: render this pixel if noise value is below fraction * 256
    // Using 256 (not 255) so that fraction=1.0 maps to threshold=256 and ALL
    // byte values 0-255 pass, guaranteeing every pixel renders at fraction=1.
    int threshold = (int)(launchParams.stbnRenderFraction * 256.0f);
    return (int)noise < threshold;
}

/**
 * @brief Variance-weighted STBN selection (mode 2).
 *
 * Same blue-noise pattern as stbnShouldRender, but the per-pixel threshold
 * is modulated by the divergence from the previous frame.  High-divergence
 * pixels get a boosted render probability; low-divergence pixels get reduced.
 *
 * effective_fraction = baseFraction + adaptivity * (divergence - baseFraction)
 *
 * When adaptivity=0 this is identical to pure STBN.  When adaptivity=1 the
 * threshold is fully proportional to divergence (clamped to [floor, 1]).
 *
 * A small floor (2/256) guarantees every pixel has some render chance per
 * frame so no pixel is permanently starved.
 */
__device__ __forceinline__
bool stbnShouldRenderWeighted(int x, int y, unsigned int frameID, int ray_idx)
{
    if (!launchParams.stbnData || launchParams.stbnTextureCount <= 0)
        return true;

    unsigned char noise = stbnSampleNoise(x, y, frameID, launchParams.stbnTextureCount);

    float baseFrac   = launchParams.stbnRenderFraction;
    float adaptivity = launchParams.stbnAdaptivity;

    // Read per-pixel divergence (0 on first frame / after reset).
    // budgetDivergenceReprojected means valid reprojected data exists even
    // though accumID may be 0 (fresh frame after camera change).
    float divergence = 0.0f;
    if (launchParams.rayBudgetDivergenceBuffer &&
        (launchParams.accumID > 0 || launchParams.budgetDivergenceReprojected))
        divergence = launchParams.rayBudgetDivergenceBuffer[ray_idx];

    // Blend: pure STBN fraction ---[adaptivity]---> divergence-driven fraction
    float effective = baseFrac + adaptivity * (divergence - baseFrac);

    // Floor: guarantee minimum render chance so no pixel is permanently starved
    effective = fmaxf(effective, 2.0f / 256.0f);
    effective = fminf(effective, 1.0f);

    int threshold = (int)(effective * 256.0f);
    return (int)noise < threshold;
}

/**
 * @brief Variance-Quantile STBN selection (mode 3).
 *
 * Classifies pixels into HIGH or LOW divergence using the percentile threshold
 * (already computed on the host from the histogram), then applies a constant
 * STBN threshold per class.  This preserves blue-noise structure perfectly
 * within each class (no per-pixel continuous threshold modulation) while
 * keeping the total render budget budget-neutral:
 *
 *   E[M] = q * p_H + (1 - q) * p_L = f
 *
 * where q = high-divergence fraction, f = base render fraction.
 * p_H and p_L are precomputed on the host each histogram update frame.
 *
 * Band optimization: only pixels with noise in [p_L, p_H) are ambiguous and
 * need to read the divergence buffer.  Pixels outside this band have their
 * outcome determined by the noise value alone, skipping the global memory
 * read entirely.  The mask output is bit-for-bit identical to the full
 * two-rate evaluation.
 */
__device__ __forceinline__
bool stbnShouldRenderQuantile(int x, int y, unsigned int frameID, int ray_idx)
{
    if (!launchParams.stbnData || launchParams.stbnTextureCount <= 0)
        return true;

    unsigned char noise = stbnSampleNoise(x, y, frameID, launchParams.stbnTextureCount);
    float u = (float)noise * (1.0f / 256.0f);

    // Fall back to plain STBN when adaptivity is off or divergence unavailable.
    // budgetDivergenceReprojected means reprojected data is valid even with low accumID.
    if (launchParams.stbnAdaptivity <= 1e-6f ||
        !launchParams.rayBudgetDivergenceBuffer ||
        (launchParams.accumID < 2 && !launchParams.budgetDivergenceReprojected)) {
        return u < launchParams.stbnRenderFraction;
    }

    float rL = launchParams.stbnRateLow;
    float rH = launchParams.stbnRateHigh;

    // Fast path: noise below the low rate → renders under BOTH classes.
    // No divergence read needed.
    if (u < rL) return true;

    // Fast path: noise at or above the high rate → skips under BOTH classes.
    // No divergence read needed.
    if (u >= rH) return false;

    // Ambiguous band [rL, rH): outcome depends on divergence class.
    // High-divergence → render (u < rH), low-divergence → skip (u >= rL).
    float divergence = launchParams.rayBudgetDivergenceBuffer[ray_idx];
    return (divergence >= launchParams.rayBudgetDivergenceThreshold);
}

/**
 * @brief Anti-starvation wrapper for STBN-based modes (2 and 3).
 *
 * Uses rayBudgetBuffer as a per-pixel "frames since last render" counter
 * (modes 2/3 don't use it for skip countdowns like mode 0 does).
 * When a pixel hasn't rendered for rayBudgetMaxSkipFrames consecutive
 * frames, it is forced to render regardless of the STBN mask.
 *
 * Disabled during reprojected camera interaction (budgetDivergenceReprojected
 * is true) so the reprojected budget decisions are honoured without
 * interference from the staleness override.
 *
 * Must be called AFTER the normal STBN decision, BEFORE marking the
 * pixel as budget-skipped.  Returns the (possibly overridden) decision.
 */
__device__ __forceinline__
bool stbnAntiStarvation(bool shouldRender, int ray_idx)
{
    if (!launchParams.rayBudgetBuffer)
        return shouldRender;

    if (shouldRender) {
        // Pixel is rendering — reset its staleness counter.
        launchParams.rayBudgetBuffer[ray_idx] = 0;
        return true;
    }

    unsigned char age = launchParams.rayBudgetBuffer[ray_idx];

    // During reprojected interaction: skip anti-starvation entirely.
    // Starvation during camera movement is acceptable; the reprojected
    // budget pattern drives decisions.  No counter writes = less
    // global-memory pressure during interaction.
    if (launchParams.budgetDivergenceReprojected)
        return false;

    unsigned int maxAge = launchParams.rayBudgetMaxSkipFrames;
    // Ramp max-age with budgetAge just like mode 0 does, so the
    // first few frames after a reset don't aggressively force-render.
    maxAge = min(maxAge, launchParams.budgetAge / 4u);

    if (maxAge > 0 && age >= (unsigned char)min(maxAge, 255u)) {
        // Stale — force render this frame, reset counter.
        launchParams.rayBudgetBuffer[ray_idx] = 0;
        return true;
    }

    // Not yet stale — increment counter, stay skipped.
    launchParams.rayBudgetBuffer[ray_idx] = age + 1;
    return false;
}

/**
 * @brief Accumulate a rendered color for STBN into the shared accumBuffer.
 *
 * Stores a running average directly in accumBuffer.  Uses the per-pixel
 * stbnSampleCount to weight old vs new since pixels render at different
 * rates under the blue-noise mask.
 *
 * When accumID == 0 (camera just moved): REPLACE so stale data doesn't persist.
 * When accumID  > 0 (static camera):     blend as running average.
 *
 * @param ray_idx Linear pixel index
 * @param color   The rendered color to accumulate
 */
__device__ __forceinline__
void stbnAccumulate(int ray_idx, const float4& color)
{
    if (launchParams.accumID == 0) {
        // Fresh frame (camera moved or first frame): replace old data
        launchParams.accumBuffer[ray_idx] = color;
        launchParams.stbnSampleCount[ray_idx] = 1;
    } else {
        // Static camera: blend into running average
        int count = launchParams.stbnSampleCount[ray_idx] + 1;
        float weight_old = (float)(count - 1) / (float)count;
        float weight_new = 1.0f / (float)count;
        float4 prev = launchParams.accumBuffer[ray_idx];
        launchParams.accumBuffer[ray_idx] = make_float4(
            prev.x * weight_old + color.x * weight_new,
            prev.y * weight_old + color.y * weight_new,
            prev.z * weight_old + color.z * weight_new,
            prev.w * weight_old + color.w * weight_new
        );
        launchParams.stbnSampleCount[ray_idx] = count;
    }
}

/**
 * @brief Get the current display color for a pixel from accumBuffer (STBN path).
 *
 * Since stbnAccumulate stores a running average, just return the buffer value.
 * Falls back to background color if no samples have been accumulated yet.
 *
 * @param ray_idx Linear pixel index
 * @return The current averaged color
 */
__device__ __forceinline__
float4 stbnGetDisplayColor(int ray_idx)
{
    int count = launchParams.stbnSampleCount[ray_idx];
    if (count == 0) {
        float3 bg = launchParams.backgroundColor;
        return make_float4(bg.x, bg.y, bg.z, 1.0f);
    }
    return launchParams.accumBuffer[ray_idx];
}

//=============================================================================
// Temporal Reprojection Helpers (STBN-based modes)
//=============================================================================

/**
 * @brief Project a world-space position to continuous pixel coordinates.
 *
 * Uses the camera's basis vectors (forward, right, up) to reverse the
 * generate_camera_ray mapping.  Returns pixel-center coordinates (so
 * integer + 0.5 = exact pixel center).  Returns (-1,-1) if the point
 * is behind the camera.
 */
__device__ __forceinline__
float2 reprojProjectToScreen(float3 worldPos, const Camera& cam, int width, int height)
{
    float3 pos = cam.getPosition();
    float3 fwd = cam.getForward();
    float3 rgt = cam.getRight();
    float3 upv = cam.getUp();

    float3 local = make_float3(worldPos.x - pos.x,
                               worldPos.y - pos.y,
                               worldPos.z - pos.z);

    float z = local.x * fwd.x + local.y * fwd.y + local.z * fwd.z;
    if (z <= 1e-6f) return make_float2(-1.0f, -1.0f);  // behind camera

    float aspect = (float)width / (float)height;
    float px = (local.x * rgt.x + local.y * rgt.y + local.z * rgt.z) / (z * aspect);
    float py = (local.x * upv.x + local.y * upv.y + local.z * upv.z) / z;

    // Map NDC [-1..1] -------- pixel coordinates
    float u = (px + 1.0f) * 0.5f;          // [0, 1]
    float v = (1.0f - py) * 0.5f;          // [0, 1], y-inverted
    return make_float2(u * width, v * height);
}

/**
 * @brief Bilinear sample from a float4 buffer at fractional pixel coordinates.
 *
 * @param buffer  The float4 image buffer (row-major)
 * @param cx, cy  Continuous pixel coordinates (pixel centres at integer + 0.5)
 */
__device__ __forceinline__
float4 bilinearSampleF4(const float4* buffer, float cx, float cy, int width, int height)
{
    float fx = cx - 0.5f;   // shift to corner-based coords
    float fy = cy - 0.5f;
    int x0 = (int)floorf(fx);
    int y0 = (int)floorf(fy);
    float wx = fx - x0;     // fractional part [0,1)
    float wy = fy - y0;

    // Clamp
    int x1 = min(x0 + 1, width  - 1);
    int y1 = min(y0 + 1, height - 1);
    x0 = max(x0, 0);
    y0 = max(y0, 0);
    x1 = max(x1, 0);
    y1 = max(y1, 0);

    float4 c00 = buffer[y0 * width + x0];
    float4 c10 = buffer[y0 * width + x1];
    float4 c01 = buffer[y1 * width + x0];
    float4 c11 = buffer[y1 * width + x1];

    // Horizontal lerp
    float4 c0 = make_float4(c00.x * (1 - wx) + c10.x * wx,
                             c00.y * (1 - wx) + c10.y * wx,
                             c00.z * (1 - wx) + c10.z * wx,
                             c00.w * (1 - wx) + c10.w * wx);
    float4 c1 = make_float4(c01.x * (1 - wx) + c11.x * wx,
                             c01.y * (1 - wx) + c11.y * wx,
                             c01.z * (1 - wx) + c11.z * wx,
                             c01.w * (1 - wx) + c11.w * wx);
    // Vertical lerp
    return make_float4(c0.x * (1 - wy) + c1.x * wy,
                       c0.y * (1 - wy) + c1.y * wy,
                       c0.z * (1 - wy) + c1.z * wy,
                       c0.w * (1 - wy) + c1.w * wy);
}

/**
 * @brief Gather a reprojected color for a skipped pixel (STBN-based modes).
 *
 * Uses the stored world-space hit position to compute a motion vector
 * (where the old content moved on screen) and fetches from the
 * accumBuffer at the backward-offset source location.
 *
 * Falls back to the accumBuffer color at this pixel when reprojection
 * data is unavailable or the source is out of screen bounds.
 * (stbnGetDisplayColor is NOT used as fallback because stbnSampleCount
 * is zeroed on camera change, causing it to return background color —
 * the accumBuffer still has valid old-viewpoint colors that are a much
 * better placeholder during the transition.)
 */
__device__ __forceinline__
float4 reprojGatherColor(int x, int y, int ray_idx, int width, int height)
{
    // Fallback: old accumBuffer color at this pixel (ghosted but visible)
    auto fallback = [&]() -> float4 {
        if (launchParams.accumBuffer)
            return launchParams.accumBuffer[ray_idx];
        float3 bg = launchParams.backgroundColor;
        return make_float4(bg.x, bg.y, bg.z, 1.0f);
    };

    // Fall back if prerequisites missing
    if (!launchParams.reprojWorldPos || !launchParams.prevCamera ||
        !launchParams.accumBuffer)
        return fallback();

    float4 stored = launchParams.reprojWorldPos[ray_idx];
    if (stored.w == 0.0f)                             // miss -------- no world pos
        return fallback();

    float3 worldPos = make_float3(stored.x, stored.y, stored.z);

    // Where does the stored world position appear on screen NOW?
    float2 curr = reprojProjectToScreen(worldPos, *launchParams.camera, width, height);
    if (curr.x < 0.0f)                               // behind current camera
        return fallback();

    // Motion vector: how far the content at this pixel shifted
    float pxCenterX = x + 0.5f;
    float pxCenterY = y + 0.5f;
    float dx = curr.x - pxCenterX;
    float dy = curr.y - pxCenterY;

    // Backward gather: source pixel = pixel centre minus motion
    float srcX = pxCenterX - dx;
    float srcY = pxCenterY - dy;

    // Reject if source is off screen (extreme or invalid motion)
    if (srcX < 0.0f || srcX >= (float)width || srcY < 0.0f || srcY >= (float)height)
        return fallback();

    return bilinearSampleF4(launchParams.accumBuffer, srcX, srcY, width, height);
}

/**
 * @brief Store the world-space hit position for a rendered pixel.
 *
 * Called from finalize kernels for every rendered pixel that hit the volume.
 * Skipped pixels do not call this, so their stored world pos from the
 * previous render is preserved for future reprojection.
 */
__device__ __forceinline__
void reprojStoreHit(int ray_idx, float3 hitPos)
{
    if (launchParams.reprojWorldPos)
        launchParams.reprojWorldPos[ray_idx] = make_float4(hitPos.x, hitPos.y, hitPos.z, 1.0f);
}

/**
 * @brief Mark a rendered pixel as a miss (no volume hit) for reprojection.
 */
__device__ __forceinline__
void reprojStoreMiss(int ray_idx)
{
    if (launchParams.reprojWorldPos)
        launchParams.reprojWorldPos[ray_idx] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
}
