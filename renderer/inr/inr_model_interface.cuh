#pragma once

#include <cuda_runtime.h>

/**
 * @file inr_model_interface.cuh
 * @brief CRTP-based INR model interface for compile-time polymorphism
 * 
 * This header defines the interface for Implicit Neural Representation models
 * using the Curiously Recurring Template Pattern (CRTP). This enables:
 * 
 * 1. Zero-overhead polymorphism at compile time
 * 2. Support for different model evaluation strategies (per-sample vs batched)
 * 3. Seamless integration with samplers via template specialization
 * 
 * Model Types:
 * - ScalarINRModel: Per-sample evaluation (e.g., FCNNModelDevice)
 * - BatchedINRModel: Warp-cooperative batched evaluation (e.g., FCNNModelDeviceBatched)
 * 
 * Usage:
 * - Samplers are templated on model type
 * - Kernels can dispatch to appropriate evaluation based on model capabilities
 * - Host code selects model type at pipeline creation time
 */

namespace neural {

//=============================================================================
// MODEL CAPABILITY TAGS
//=============================================================================

/**
 * @brief Tag indicating model supports only per-sample evaluation
 */
struct ScalarEvalTag {};

/**
 * @brief Tag indicating model supports batched warp-cooperative evaluation
 */
struct BatchedEvalTag {};

// NOTE: INRModelType enum is defined in core/launch_parameters.h to avoid duplicate definitions

//=============================================================================
// CRTP BASE INTERFACE
//=============================================================================

/**
 * @brief CRTP base class for INR models
 * 
 * Provides the interface that all INR models must implement.
 * The Derived class must provide:
 * - __device__ float evaluate_impl(float4 coord) const
 * - A type alias `EvalTag` (ScalarEvalTag or BatchedEvalTag)
 * 
 * @tparam Derived The derived model class (CRTP pattern)
 */
template<typename Derived>
struct INRModelBase {
    /**
     * @brief Evaluate the INR at a single coordinate
     * 
     * This is the primary interface for all samplers. Calls the derived
     * class's evaluate_impl() via CRTP.
     * 
     * @param coord 4D coordinate (x, y, z, t) packed as float4
     * @return Scalar value at the coordinate
     */
    __device__ __forceinline__ float evaluate(float4 coord) const {
        return static_cast<const Derived*>(this)->evaluate_impl(coord);
    }
    
    /**
     * @brief Get the derived class pointer
     */
    __device__ __forceinline__ const Derived* derived() const {
        return static_cast<const Derived*>(this);
    }
};

//=============================================================================
// BATCHED MODEL EXTENSION
//=============================================================================

/**
 * @brief Forward declaration for shared memory struct used by batched models
 */
struct TCSharedMemory;

/**
 * @brief CRTP extension for models that support batched evaluation
 * 
 * Models that support warp-cooperative batched evaluation should inherit
 * from this in addition to INRModelBase.
 * 
 * The Derived class must provide:
 * - __device__ void evaluate_batch_impl(const float4* coords, float* outputs,
 *                                        TCSharedMemory& smem, int batch_size, int lane) const
 * - static constexpr int BATCH_SIZE
 * 
 * @tparam Derived The derived batched model class
 */
template<typename Derived>
struct BatchedINRModelBase : public INRModelBase<Derived> {
    using EvalTag = BatchedEvalTag;
    
    /**
     * @brief Evaluate a batch of coordinates using warp-cooperative processing
     * 
     * This method should be called by all 32 threads in a warp cooperatively.
     * The warp will process up to BATCH_SIZE samples together.
     * 
     * @param coords Input coordinates array [batch_size] in global memory
     * @param outputs Output values array [batch_size] in global memory
     * @param smem Shared memory workspace for this warp
     * @param batch_size Number of samples to process (may be < BATCH_SIZE)
     * @param lane Warp lane ID [0-31]
     */
    __device__ __forceinline__ void evaluate_batch(
        const float4* __restrict__ coords,
        float* __restrict__ outputs,
        TCSharedMemory& smem,
        int batch_size,
        int lane) const
    {
        static_cast<const Derived*>(this)->evaluate_batch_impl(coords, outputs, smem, batch_size, lane);
    }
    
    /**
     * @brief Get the batch size for this model
     */
    __device__ __forceinline__ static constexpr int batch_size() {
        return Derived::BATCH_SIZE;
    }
};

//=============================================================================
// TYPE TRAITS FOR MODEL CAPABILITIES
//=============================================================================

/**
 * @brief Type trait to check if a model supports batched evaluation
 */
template<typename Model, typename = void>
struct supports_batched_eval : std::false_type {};

template<typename Model>
struct supports_batched_eval<Model, 
    std::void_t<typename Model::EvalTag,
                decltype(std::declval<Model>().evaluate_batch(
                    std::declval<const float4*>(),
                    std::declval<float*>(),
                    std::declval<TCSharedMemory&>(),
                    0, 0))>> 
    : std::is_same<typename Model::EvalTag, BatchedEvalTag> {};

template<typename Model>
inline constexpr bool supports_batched_eval_v = supports_batched_eval<Model>::value;

/**
 * @brief Helper to get batch size for a model (returns 1 for scalar models)
 */
template<typename Model, typename = void>
struct model_batch_size {
    static constexpr int value = 1;
};

template<typename Model>
struct model_batch_size<Model, std::enable_if_t<supports_batched_eval_v<Model>>> {
    static constexpr int value = Model::BATCH_SIZE;
};

template<typename Model>
inline constexpr int model_batch_size_v = model_batch_size<Model>::value;

} // namespace neural
