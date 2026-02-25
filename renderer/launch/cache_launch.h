#pragma once

#include <cuda_runtime.h>

namespace renderer::launch::cache {

void launch_clear_lazy_cache(cudaSurfaceObject_t cache, uint3 dims);
void launch_clear_temporal_cache(cudaSurfaceObject_t cache, uint3 dims);
void launch_clear_accumulation_cache(
    cudaSurfaceObject_t value_cache,
    cudaSurfaceObject_t counter_cache,
    uint3 dims);
void launch_clear_reservoir_cache(cudaSurfaceObject_t cache, uint3 dims);

} // namespace renderer::launch::cache