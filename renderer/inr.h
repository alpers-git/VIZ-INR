#pragma once

#include <string>
#include <memory>
#include <iostream>
#include "mathHelpers.h"

namespace INR {

/**
 * Abstract base class for Implicit Neural Representation models
 * Provides a unified interface for loading and querying INR models
 */
class INRModelBase {
public:
    /**
     * Execution mode for the model (GPU operations only; CPU loading for GPU upload)
     */
    enum class ExecutionMode {
        GPU
    };

    /**
     * Constructor that loads the model from file
     * @param modelPath Path to the model file (binary weights, checkpoint, etc.)
     */
    explicit INRModelBase(const std::string& modelPath) : model_path_(modelPath) {}
    
    virtual ~INRModelBase() = default;

    /**
     * Initialize the model - load weights from file and prepare for GPU inference
     * @param mode Execution mode (GPU)
     * @return true if initialization successful, false otherwise
     */
    virtual bool initialize(ExecutionMode mode = ExecutionMode::GPU) = 0;

    /**
     * Check if the model is ready for inference
     * @return true if model is initialized and ready
     */
    virtual bool isReady() const = 0;

    /**
     * Returns the bounding box of the model in 3D space
     * @return AABox<float3> representing min and max corners of the bounding box
     */
    virtual AABox<float3> getBoundingBox() const = 0;

    /**
     * Get the model file path
     * @return Path to the model file
     */
    const std::string& getModelPath() const { return model_path_; }

    /**
     * Prints model information
     * Override in derived classes to provide specific details
     */
    virtual std::string getModelInfo() const = 0;

protected:
    std::string model_path_;
};

/**
 * Fully Connected Neural Network model for INR with compile-time architecture
 * Template parameters define the network structure at compile time for maximum efficiency
 * 
 * @tparam InputDim Input dimension (typically 4 for t,x,y,z)
 * @tparam GaussCols Number of Gaussian feature columns (typically 128)
 * @tparam HiddenDim Hidden layer dimension (typically 256)
 * @tparam NumHiddenLayers Number of hidden layers (typically 5)
 * @tparam OutputDim Output dimension (typically 1)
 */
template<int InputDim = 4, int GaussCols = 128, int HiddenDim = 256, int NumHiddenLayers = 5, int OutputDim = 1>
class FCNNModel : public INRModelBase {
public:
    static constexpr int kInputDim = InputDim;
    static constexpr int kGaussCols = GaussCols;
    static constexpr int kHiddenDim = HiddenDim;
    static constexpr int kNumHiddenLayers = NumHiddenLayers;
    static constexpr int kOutputDim = OutputDim;
    static constexpr int kEncodedDim = GaussCols * 2; // cos + sin
    static constexpr int kTotalLayers = NumHiddenLayers + 1; // hidden + output layer
    
    // Calculate sizes for weight and bias arrays at compile time
    static constexpr int kLayer0WeightSize = kEncodedDim * HiddenDim;
    static constexpr int kLayer0BiasSize = HiddenDim;
    static constexpr int kHiddenWeightSize = HiddenDim * HiddenDim;
    static constexpr int kHiddenBiasSize = HiddenDim;
    static constexpr int kOutputWeightSize = HiddenDim * OutputDim;
    static constexpr int kOutputBiasSize = OutputDim;
    
    // Total sizes
    static constexpr int kTotalWeightSize = kLayer0WeightSize + 
                                            (NumHiddenLayers - 1) * kHiddenWeightSize + 
                                            kOutputWeightSize;
    static constexpr int kTotalBiasSize = kLayer0BiasSize + 
                                          (NumHiddenLayers - 1) * kHiddenBiasSize + 
                                          kOutputBiasSize;
    
    // Offsets into the weight array for each layer
    static constexpr int kLayer0WeightOffset = 0;
    static constexpr int kLayer0BiasOffset = 0;
    
    // Helper to compute hidden layer offsets at compile time
    static constexpr int getHiddenWeightOffset(int layer_idx) {
        return kLayer0WeightSize + layer_idx * kHiddenWeightSize;
    }
    static constexpr int getHiddenBiasOffset(int layer_idx) {
        return kLayer0BiasSize + layer_idx * kHiddenBiasSize;
    }
    static constexpr int kOutputWeightOffset = kLayer0WeightSize + (NumHiddenLayers - 1) * kHiddenWeightSize;
    static constexpr int kOutputBiasOffset = kLayer0BiasSize + (NumHiddenLayers - 1) * kHiddenBiasSize;
    
    explicit FCNNModel(const std::string& binPath,
        AABox<float3> bbox = AABox<float3>{make_float3(-1.0f, -1.0f, -1.0f), make_float3(1.0f, 1.0f, 1.0f)})
        : INRModelBase(binPath) {}
    ~FCNNModel() override = default;

    bool initialize(ExecutionMode mode = ExecutionMode::GPU) override { 
        // Model will be initialized via GPU upload in inr.cu
        return true; 
    }
    bool isReady() const override { return true; }
    AABox<float3> getBoundingBox() const override { 
        return AABox<float3>{make_float3(-1.0f, -1.0f, -1.0f), make_float3(1.0f, 1.0f, 1.0f)}; 
    }
    std::string getModelInfo() const override { return "FCNNModel (GPU-only)"; }

private:
    // No CPU-side implementation; GPU operations only
};

// Type alias for the standard architecture used in the project
using FCNNModelStandard = FCNNModel<4, 128, 256, 5, 1>;

/**
 * Factory function to create appropriate INR model based on file extension
 * @param modelPath Path to the model file (.bin or .pth)
 * @param bbox Bounding box for the model in 3D space
 * @return Unique pointer to INRModelBase implementation
 */
std::unique_ptr<INRModelBase> createINRModel(const std::string& modelPath, AABox<float3> bbox);

} // namespace INR