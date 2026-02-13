#pragma once

#include <cuda_runtime.h>

/**
 * @file morton_utils.cuh
 * @brief Device-only Morton / Hilbert code utility functions.
 *
 * Lightweight header safe to include in any TU — no __global__ kernels,
 * no CUB, no heavy templates.  Used by spatial_sort.cuh and ray_coherence.cuh.
 *
 * Define USE_HILBERT_SORT before including to switch sample sorting
 * from Z-order (Morton) to Hilbert curve keys.
 */

namespace spatial_sort {

/// Expand a 10-bit integer into 30 bits by inserting 2 zeros after each bit
__device__ __forceinline__ uint32_t expand_bits_10(uint32_t v) {
    v = (v | (v << 16)) & 0x030000FFu;
    v = (v | (v <<  8)) & 0x0300F00Fu;
    v = (v | (v <<  4)) & 0x030C30C3u;
    v = (v | (v <<  2)) & 0x09249249u;
    return v;
}

/// Interleave 10-bit x, y, z into a 30-bit Morton code
__device__ __forceinline__ uint32_t morton3D(uint32_t x, uint32_t y, uint32_t z) {
    return (expand_bits_10(z) << 2) | (expand_bits_10(y) << 1) | expand_bits_10(x);
}

//=============================================================================
// 3D Hilbert curve encoding (Skilling transpose algorithm)
//=============================================================================

/**
 * @brief Transform (x,y,z) coordinates to transposed Hilbert representation.
 *
 * Implements the "AxesToTranspose" algorithm from:
 *   J. Skilling, "Programming the Hilbert curve",
 *   AIP Conference Proceedings 707, 381 (2004).
 *
 * After transformation, interleaving the output bits with morton3D yields
 * a 30-bit Hilbert curve index with 10 bits per axis.
 *
 * @param x,y,z  Input: 10-bit grid coordinates [0..1023].
 *               Output: transposed Hilbert representation (modified in-place).
 */
__device__ __forceinline__ void axes_to_hilbert_transpose(
    uint32_t& x, uint32_t& y, uint32_t& z)
{
    constexpr int    b = 10;
    constexpr uint32_t M = 1u << (b - 1);   // 512

    // --- Inverse undo excess work ---
    for (uint32_t Q = M; Q > 1; Q >>= 1) {
        uint32_t P = Q - 1;
        // i = 2 (z)
        if (z & Q) x ^= P;
        else { uint32_t t = (x ^ z) & P; x ^= t; z ^= t; }
        // i = 1 (y)
        if (y & Q) x ^= P;
        else { uint32_t t = (x ^ y) & P; x ^= t; y ^= t; }
        // i = 0 (x): exchange is identity; only invert applies
        if (x & Q) x ^= P;
    }

    // --- Gray encode ---
    y ^= x;
    z ^= y;
    uint32_t t = 0;
    for (uint32_t Q = M; Q > 1; Q >>= 1)
        if (z & Q) t ^= Q - 1;
    x ^= t;
    y ^= t;
    z ^= t;
}

/**
 * @brief Encode 10-bit (x,y,z) into a 30-bit 3D Hilbert curve index.
 *
 * The Hilbert curve provides better spatial locality than the Z-order
 * (Morton) curve because it avoids the large jumps at power-of-two
 * boundaries, which can improve cache hit rates for batched evaluation.
 */
__device__ __forceinline__ uint32_t hilbert3D(uint32_t x, uint32_t y, uint32_t z) {
    axes_to_hilbert_transpose(x, y, z);
    return morton3D(x, y, z);   // interleave transposed bits
}

} // namespace spatial_sort
