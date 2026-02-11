#pragma once

#include <string>
#include <memory>
#include <iostream>
#include "../mathHelpers.h"

namespace INR {

/**
 * Enum for identifying model types at runtime
 * Used for CPU-side dispatch to correct GPU template instantiations
 */
enum class ModelType {
    FCNN,           // Fully Connected Neural Network with Gaussian Fourier Features
    // Future model types can be added here:
    // TRIPLANE,    // Triplane-based representation
    // HASHGRID,    // Hash grid encoding (InstantNGP style)
    // SIREN,       // Sinusoidal representation networks
};

/**
 * Abstract base class for Implicit Neural Representation models
 * Defines the interface for GPU-based INR evaluation
 */
class INRModelBase {
public:
    /**
     * Constructor that loads the model from file
     * @param modelPath Path to the model file (binary weights, checkpoint, etc.)
     */
    explicit INRModelBase(const std::string& modelPath) : model_path_(modelPath) {}
    
    virtual ~INRModelBase() = default;

    /**
     * Get the model type for CPU-side dispatch to GPU template instantiations
     * @return ModelType enum identifying this model's concrete type
     */
    virtual ModelType getModelType() const = 0;

    /**
     * Initialize the model - load weights from file to GPU memory
     * @return true if initialization successful, false otherwise
     */
    virtual bool initialize() = 0;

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

    /**
     * GPU-based single coordinate evaluation using float4
     * @param coords float4 containing (x, y, z, t) coordinates
     * @return Evaluated value at the given coordinates
     */
    virtual float evaluate(float4 coords) const = 0;

    /**
     * GPU-based batch evaluation with parallel execution
     * @param d_coordinates Device pointer to array of float4 coordinates (x, y, z, t)
     * @param count Number of coordinates to evaluate
     * @return Device pointer to array of results (must be freed by caller)
     */
    virtual float* evaluate(const float4* d_coordinates, size_t count) const = 0;

    /**
     * Get the raw device pointer to the GPU model (scalar version)
     * Used by kernels that need direct access to the model structure
     * @return Opaque void pointer to device model, or nullptr if not ready
     */
    virtual void* getDeviceModel() const = 0;
    
    /**
     * Get the raw device pointer to the batched GPU model (tensor core version)
     * Used by wavefront/multi-wavefront trackers for batched evaluation
     * @return Opaque void pointer to batched device model, or nullptr if not supported
     */
    virtual void* getDeviceModelBatched() const { return nullptr; }

protected:
    std::string model_path_;
};

/**
 * Fully Connected Neural Network INR implementation
 * 
 * Architecture:
 * - Gaussian Fourier Features encoding (4 -> 256)
 * - 5 Linear layers with Swish activation (256 -> 256)
 * - Final linear layer (256 -> 1)
 * - Scale by scale_lac
 * 
 * FCNN-specific configuration:
 * - scale_lac: 0.1f (output scaling factor)
 * - nangles: 181 (temporal dimension size)
 * - nrows: 512 (z dimension size)
 * - ncols: 512 (x/y dimension size)
 */
class FCNNModel : public INRModelBase {
public:
    // FCNN network architecture and properties
    static constexpr int kNumInputs = 4;
    static constexpr int kNumFeatures = 128;
    static constexpr int kHiddenDim = 256;
    static constexpr int kNumLayers = 5;
    
    // FCNN-specific geometry and scaling parameters
    static constexpr float kScaleLac = 0.1f;
    static constexpr int kNAngles = 181;
    static constexpr int kNRows = 512;
    static constexpr int kNCols = 512;
    
    explicit FCNNModel(const std::string& binPath,
        AABox<float3> bbox = AABox<float3>{make_float3(-1.0f, -1.0f, -1.0f), make_float3(1.0f, 1.0f, 1.0f)})
        : INRModelBase(binPath), bounding_box_(bbox) {}
    ~FCNNModel() override;

    ModelType getModelType() const override { return ModelType::FCNN; }
    bool initialize() override;
    bool isReady() const override { return device_model_ != nullptr; }
    AABox<float3> getBoundingBox() const override { return bounding_box_; }
    std::string getModelInfo() const override { 
        return "FCNNModel: 4D Fourier-encoded FCNN (128 features, 5 hidden layers, 256 dim)"; 
    }

    float evaluate(float4 coords) const override;
    float* evaluate(const float4* d_coordinates, size_t count) const override;
    void* getDeviceModel() const override { return device_model_; }
    void* getDeviceModelBatched() const override { return device_model_batched_; }

private:
    AABox<float3> bounding_box_;
    void* device_model_ = nullptr;          // Opaque pointer to neural::FCNNModelDevice on GPU
    void* device_model_batched_ = nullptr;  // Opaque pointer to neural::FCNNModelDeviceBatched on GPU
};

/**
 * Factory function to create appropriate INR model based on file extension
 * @param modelPath Path to the model file (.bin or .pth)
 * @param bbox Bounding box for the model in 3D space
 * @return Unique pointer to INRModelBase implementation
 */
std::unique_ptr<INRModelBase> createINRModel(const std::string& modelPath, AABox<float3> bbox);

} // namespace INR