#include <argparse/argparse.hpp>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>
#include <functional>
#include <optional>
#include <type_traits>

#include "glfwHandler.h"
#include "inr.h"
#include "renderer.h"

// Utility function for safe file operations with lambda
template<typename Lambda>
bool withFile(const std::string& filePath, Lambda&& operation) {
    // Check if file exists and is readable
    std::ifstream file(filePath);
    if (!file.good()) {
        std::cerr << "Error: File not found or not readable: " << filePath << std::endl;
        return false;
    }
    
    try {
        // Pass the open file to the lambda for processing
        operation(file);
        return true;
    } catch (const std::exception& e) {
        std::cerr << "Error processing file " << filePath << ": " << e.what() << std::endl;
        return false;
    }
}

// Advanced file processing utility that returns a result from the lambda
template<typename Lambda, typename ReturnType = std::invoke_result_t<Lambda, std::ifstream&>>
std::optional<ReturnType> withFileResult(const std::string& filePath, Lambda&& operation) {
    std::ifstream file(filePath);
    if (!file.good()) {
        std::cerr << "Error: File not found or not readable: " << filePath << std::endl;
        return std::nullopt;
    }
    
    try {
        return operation(file);
    } catch (const std::exception& e) {
        std::cerr << "Error processing file " << filePath << ": " << e.what() << std::endl;
        return std::nullopt;
    }
}

struct Viewer
{
public:
    /* data */
    Viewer(int argc, char *argv[]);
    void Run();

    void TakeSnapshot(std::string filename = "frame.png", bool overlayColormap = false);
    void LeftMouseDrag(const glfw_math::vec2i &where, const glfw_math::vec2i &delta);
    void RightMouseDrag(const glfw_math::vec2i &where, const glfw_math::vec2i &delta);
    void CenterMouseDrag(const glfw_math::vec2i &where, const glfw_math::vec2i &delta);
    void printCameraParameters();
    void printLightParameters();

private:

    // imgui
    void InitImGui();
    void RequestImGuiFrame();
    void RenderImGuiFrame();

    void AddArguments();
    

    struct
    {
        const float kbd_rotate_degrees = 100.f;
        const float degrees_per_drag_fraction = 250;
        const float pixels_per_move = 90.f;
    }sensitivity;

    // Add framebuffer mirroring flag to Viewer
    // This will be passed to renderer
    bool mirrorFramebuffer = false;
    argparse::ArgumentParser* program;
};

void Viewer::AddArguments()
{
    // Add any additional arguments specific to the viewer here
    // For example, you could add options for window size, title, etc.
    program->add_argument("-i", "--inr")
        .required()
        .help("Path to the INR model file to load (ONNX)");
    program->add_argument("-r", "--resolution")
        .nargs(2)
        .default_value(std::vector<unsigned int>{1024, 1024})
        .scan<'u', unsigned int>()
        .help("Resolution of the window (default: 1024x1024)");
    program->add_argument("-rs", "--renscale")
        .default_value(100.0f)
        .scan<'g', float>()
        .help("Rendering scale factor (default: 100.0)");

}

Viewer::Viewer(int argc, char *argv[])
{
    program = new argparse::ArgumentParser("viewer");
    AddArguments();
    
    try {
        program->parse_args(argc, argv);
    } catch (const std::exception& err) {
        std::cerr << err.what() << std::endl;
        std::cerr << *program;
        exit(1);
    }

    std::string inr_path = program->get<std::string>("--inr");
    std::unique_ptr<INR::INRModelBase> model;

    // Use the withFile utility function for safe file handling
    bool fileProcessed = withFile(inr_path, [&](std::ifstream& file) {
        // File is valid and open, we can proceed with model creation
        // The actual file reading will be done by the INR model loader
        std::cout << "Loading INR model: " << inr_path << std::endl;
        model = INR::createINRModel(inr_path);
        
        // Initialize the model
        if (model && model->initialize(INR::INRModelBase::ExecutionMode::CUDA)) {
            std::cout << model->getModelInfo() << std::endl;
        }
    });

    if (!fileProcessed || !model || !model->isReady()) {
        std::cerr << "Failed to create or initialize INR model" << std::endl;
        exit(1);
    }
    
    std::cout << "INR model loaded and initialized successfully!" << std::endl;
}

void Viewer::Run()
{
    auto glfw = GLFWHandler::getInstance();
    auto res = program->get<std::vector<unsigned int>>("--resolution");
    //apply rendering scale
    float renscale = program->get<float>("--renscale");
    glfw->initWindow(res[0], res[1], "INR Viewer");
    
    // Calculate scaled resolution for internal rendering
    auto scaledRes = res;
    scaledRes[0] = static_cast<unsigned int>(scaledRes[0] * (renscale / 100.0f));
    scaledRes[1] = static_cast<unsigned int>(scaledRes[1] * (renscale / 100.0f));

    // Create renderer with window resolution and internal framebuffer resolution
    uint2 windowRes = {res[0], res[1]};
    uint2 framebufferRes = {scaledRes[0], scaledRes[1]};
    Renderer renderer(windowRes, framebufferRes);

    while (!glfw->windowShouldClose())
    {
        glfw->pollEvents();
        
        // Render the checkerboard pattern
        renderer.render();
        glfw->draw(renderer.getFramebuffer());
        
        glfw->swapBuffers();
    }

    glfw->destroyWindow();
}


int main(int argc, char* argv[]) {
    Viewer viewer(argc, argv);
    viewer.Run();

    return 0;
}
