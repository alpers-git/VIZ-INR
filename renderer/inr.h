#pragma once

#include <string>
#include <vector>
#include <memory>

namespace INR {

/**
 * Abstract base class for Implicit Neural Representation models
 * Provides a unified interface for loading and querying INR models
 */
class INRModelBase {
public:
    enum class ExecutionMode {
        CPU,
        CUDA
    };

    /**
     * Constructor that loads the model from file
     * @param modelPath Path to the model file (ONNX, checkpoint, etc.)
     */
    explicit INRModelBase(const std::string& modelPath) : model_path_(modelPath) {}
    
    virtual ~INRModelBase() = default;

    /**
     * Initialize the model and prepare for inference
     * @param mode Execution mode (CPU or CUDA)
     * @return true if initialization successful, false otherwise
     */
    virtual bool initialize(ExecutionMode mode = ExecutionMode::CUDA) = 0;

    /**
     * Check if the model is ready for inference
     * @return true if model is initialized and ready
     */
    virtual bool isReady() const = 0;

    /**
     * Evaluate the INR at given 4D coordinates (x, y, z, t)
     * @param x X spatial coordinate  
     * @param y Y spatial coordinate
     * @param z Z spatial coordinate
     * @param t Time coordinate
     * @return Evaluated value at the given coordinates
     */
    virtual float evaluate(float x, float y, float z, float t) const = 0;

    /**
     * Evaluate the INR at given 3D coordinates (x, y, z) with t=0
     * @param x X spatial coordinate
     * @param y Y spatial coordinate  
     * @param z Z spatial coordinate
     * @return Evaluated value at the given coordinates
     */
    virtual float evaluate(float x, float y, float z) const {
        return evaluate(x, y, z, 0.0f);
    }

    /**
     * Batch evaluation for multiple coordinates
     * @param coordinates Vector of coordinate vectors [x, y, z, t]
     * @return Vector of evaluated values
     */
    virtual std::vector<float> evaluateBatch(const std::vector<std::vector<float>>& coordinates) const = 0;

    /**
     * Get the current execution mode
     * @return Current execution mode
     */
    virtual ExecutionMode getExecutionMode() const = 0;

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
 * TensorRT-based implementation of INRModelBase
 * Uses ONNX models with TensorRT for GPU acceleration
 */
class TensorRTModel : public INRModelBase {
public:
    explicit TensorRTModel(const std::string& onnxPath);
    ~TensorRTModel() override;

    bool initialize(ExecutionMode mode = ExecutionMode::CUDA) override;
    bool isReady() const override;
    
    float evaluate(float x, float y, float z, float t) const override;
    std::vector<float> evaluateBatch(const std::vector<std::vector<float>>& coordinates) const override;

    std::string getModelInfo() const override;
    
    ExecutionMode getExecutionMode() const override { return execution_mode_; }

private:
    // Forward declarations to avoid exposing TensorRT types in header
    class Impl;
    std::unique_ptr<Impl> pimpl_;
    ExecutionMode execution_mode_ = ExecutionMode::CUDA;
    bool ready_ = false;
};

/**
 * Factory function to create appropriate INR model based on file extension
 * @param modelPath Path to the model file
 * @return Unique pointer to INRModelBase implementation
 */
std::unique_ptr<INRModelBase> createINRModel(const std::string& modelPath);

} // namespace INR