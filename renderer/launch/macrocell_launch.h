#pragma once

#include <cuda_runtime.h>

struct TransferFunction;
struct MacrocellGrid;

namespace renderer::launch::macrocell {

MacrocellGrid* allocate_macrocell_grid(
    uint3 gridDims,
    float3 boundsMin,
    float3 boundsMax,
    unsigned int numGrids,
    float2 timeRange);

// is_siren_model / is_coordnet_model select the scalar model type d_model points
// at (FCNN by default, SIREN, or CoordNet).  CoordNet is scalar-only, so it
// always implies use_batched_model == false.
// Kept defaulted so unrelated call sites stay byte-identical.
void launch_compute_macrocells(MacrocellGrid* d_grid, void* d_model,
                               bool use_batched_model, float time,
                               bool is_siren_model = false,
                               bool is_coordnet_model = false);
void launch_reset_to_time(MacrocellGrid* d_grid, float time);
void launch_update_majorants(MacrocellGrid* d_grid, TransferFunction* h_tf);
unsigned int launch_read_correction_count(MacrocellGrid* d_grid);
void launch_reset_correction_count(MacrocellGrid* d_grid);
void cleanup_macrocell_grid(MacrocellGrid* d_grid);

} // namespace renderer::launch::macrocell
