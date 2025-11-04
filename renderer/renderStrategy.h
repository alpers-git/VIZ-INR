#pragma once

#include "renderer.h"
#include <iostream>

/**
 * @brief Base class for render strategies using CRTP (Curiously Recurring Template Pattern)
 * Eliminates virtual function calls and runtime dispatch overhead
 */
template<typename Derived>
class RenderStrategyBase {
public:
    /**
     * @brief Initialize strategy-specific resources
     * Called once during renderer construction
     */
    void initializeStrategy() {
        static_cast<Derived*>(this)->initializeStrategyImpl();
    }
    
    /**
     * @brief Perform strategy-specific rendering
     * Called each frame
     */
    void renderStrategy() {
        static_cast<Derived*>(this)->renderStrategyImpl();
    }
};

/**
 * @brief Templated Renderer that dispatches at compile time
 * No runtime branches or virtual functions in the rendering path
 */
template<RenderStrategy Strategy>
class RendererImpl : public RenderStrategyBase<RendererImpl<Strategy>> {
private:
    friend class RenderStrategyBase<RendererImpl<Strategy>>;
    
    void initializeStrategyImpl() {
        if constexpr (Strategy == RenderStrategy::DELTA_TRACKER) {
            std::cout << "RendererImpl<DELTA_TRACKER>: Initializing delta tracking resources" << std::endl;
        } else {
            std::cout << "RendererImpl<RAY_MARCHER>: Initializing ray marching resources" << std::endl;
        }
    }
    
    void renderStrategyImpl() {
        if constexpr (Strategy == RenderStrategy::DELTA_TRACKER) {
            // Delta tracking specific rendering
            // This code is compiled only for the DELTA_TRACKER variant
        } else {
            // Ray marching specific rendering
            // This code is compiled only for the RAY_MARCHER variant
        }
    }
};

/**
 * @brief Factory function to create a renderer with the appropriate strategy at compile time
 * This is evaluated at compile time if used in a consteval context
 */
inline std::unique_ptr<Renderer> createRenderer(
    RenderStrategy strategy, uint2 viewPortResolution, float renderScale = 1.0f) {
    
    // Strategy selection happens at runtime, but the Renderer class
    // will use compile-time strategy information for kernel selection
    return std::make_unique<Renderer>(strategy, viewPortResolution, renderScale);
}
