#pragma once

#include <string>
#include <vector>
#include <memory>
#include "mathHelpers.h"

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
     * @param modelPath Path to the model file (binary weights, checkpoint, etc.)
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
     * Returns the bounding box of the model in 3D space
     * @return AABox<float3> representing min and max corners of the bounding box
     */
    virtual AABox<float3> getBoundingBox() const = 0;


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
    AABox<float3> bounding_box_;
};

/**
 * Fully Connected Neural Network model for INR
 * Loads binary weight files and performs inference
 * Supports both CPU and CUDA execution modes
 */
class FCNNModel : public INRModelBase {
public:
    explicit FCNNModel(const std::string& binPath,
        AABox<float3> bbox = AABox<float3>{make_float3(-1.0f, -1.0f, -1.0f), make_float3(1.0f, 1.0f, 1.0f)});
    ~FCNNModel() override;

    bool initialize(ExecutionMode mode = ExecutionMode::CPU) override;
    bool isReady() const override;
    
    float evaluate(float x, float y, float z, float t) const override;
    std::vector<float> evaluateBatch(const std::vector<std::vector<float>>& coordinates) const override;

    AABox<float3> getBoundingBox() const override;
    std::string getModelInfo() const override;
    ExecutionMode getExecutionMode() const override { return execution_mode_; }

private:
    struct Layer {
        std::vector<float> weight;  // Row-major: [out_features, in_features]
        std::vector<float> bias;    // [out_features]
        int out_features;
        int in_features;
    };

    // Model parameters
    std::vector<float> gaussian_features_;  // [4, 128] stored row-major
    std::vector<Layer> layers_;
    int gauss_rows_ = 0;
    int gauss_cols_ = 0;
    
    // Geometry for coordinate normalization
    int nangles_ = 181;
    int nrows_ = 512;
    int ncols_ = 512;
    float scale_lac_ = 0.1f;
    
    ExecutionMode execution_mode_ = ExecutionMode::CPU;
    bool ready_ = false;
    
    // Helper functions
    bool loadWeights(const std::string& binPath);
    void normalizeCoordinates(float t, float x, float y, float z, float* normalized) const;
    float swish(float x) const;
    void matmul(const float* input, int in_size, const Layer& layer, float* output) const;
};

/**
 * Factory function to create appropriate INR model based on file extension
 * @param modelPath Path to the model file (.bin or .pth)
 * @param bbox Bounding box for the model in 3D space
 * @return Unique pointer to INRModelBase implementation
 */
std::unique_ptr<INRModelBase> createINRModel(const std::string& modelPath, AABox<float3> bbox);

} // namespace INR