// Transfer function widget - must be included first to avoid OpenGL conflicts
#include "transfer_function_widget.h"

#include <argparse/argparse.hpp>
#include <algorithm>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>
#include <functional>
#include <optional>
#include <type_traits>
#include <chrono>
#include <ctime>

// Windows file dialog
#ifdef _WIN32
#include <windows.h>
#include <commdlg.h>
#endif

#include "glfwHandler.h"
#include "inr/inr.h"
#include "core/renderer.h"

// ImGui includes
#include "imgui.h"
#include "imgui_impl_glfw.h"
#include "imgui_impl_opengl3.h"

// Image writing
#define STB_IMAGE_WRITE_IMPLEMENTATION
#include "submodules/ImTFN/util/stb_image_write.h"

// Utility function for safe file operations with lambda
template <typename Lambda>
bool withFile(const std::string &filePath, Lambda &&operation)
{
    // Check if file exists and is readable
    std::ifstream file(filePath);
    if (!file.good())
    {
        std::cerr << "Error: File not found or not readable: " << filePath << std::endl;
        return false;
    }

    try
    {
        // Pass the open file to the lambda for processing
        operation(file);
        return true;
    }
    catch (const std::exception &e)
    {
        std::cerr << "Error processing file " << filePath << ": " << e.what() << std::endl;
        return false;
    }
}

// Advanced file processing utility that returns a result from the lambda
template <typename Lambda, typename ReturnType = std::invoke_result_t<Lambda, std::ifstream &>>
std::optional<ReturnType> withFileResult(const std::string &filePath, Lambda &&operation)
{
    std::ifstream file(filePath);
    if (!file.good())
    {
        std::cerr << "Error: File not found or not readable: " << filePath << std::endl;
        return std::nullopt;
    }

    try
    {
        return operation(file);
    }
    catch (const std::exception &e)
    {
        std::cerr << "Error processing file " << filePath << ": " << e.what() << std::endl;
        return std::nullopt;
    }
}

struct Viewer
{
public:
    /* data */
    Viewer(int argc, char *argv[]);
    ~Viewer();
    void Run();

    void TakeSnapshot(std::string filename = "frame.png", bool overlayColormap = false);
    void ProcessInputs();
    void LeftMouseDrag(const glfw_math::vec2f &where, const glfw_math::vec2f &delta);
    void RightMouseDrag(const glfw_math::vec2f &where, const glfw_math::vec2f &delta);
    void CenterMouseDrag(const glfw_math::vec2f &where, const glfw_math::vec2f &delta);
    void DrawGUI();
    void printCameraParameters();
    void printLightArgs();
    std::string buildCommandLine();

private:
    // imgui
    void InitImGui();
    void RequestImGuiFrame();
    void RenderImGuiFrame();
    void DestroyImGuiFrame();

    void AddArguments();

    struct
    {
        const float kbd_rotate_degrees = 100.f;
        const float degrees_per_drag_fraction = 250;
        const float pixels_per_move = 90.f;
    } sensitivity;

    // Mouse tracking for camera controls
    glfw_math::vec2f lastMousePos;
    bool isDragging = false;

    // Add framebuffer mirroring flag to Viewer
    // This will be passed to renderer
    bool mirrorFramebuffer = false;
    argparse::ArgumentParser *program;
    // Transfer function widget
    std::unique_ptr<ImTF::TransferFunctionWidget> transferFunction;
    // Renderer instance
    std::unique_ptr<Renderer> renderer;
    // Current render scale (0.0 to 1.0)
    float currentRenderScale = 1.0f;
    // INR model bounding box
    AABox<float3> inrBoundingBox;
    // World-space domain the INR considers its [-1,1]^4 input.  Defaults to
    // (--bounds + -tr); overridden by --inr-domain.  Only consumed by SIREN.
    float4 inrInputMin_ = make_float4(-1.f, -1.f, -1.f, -1.f);
    float4 inrInputMax_ = make_float4( 1.f,  1.f,  1.f,  1.f);
    bool   inrInputDomainOverridden_ = false;
    // Temporal range for time slider
    float2 temporalRange = {-0.5f, 1.0f};
    // INR model (stored here until passed to renderer)
    std::unique_ptr<INR::INRModelBase> inrModel;

    // Stored paths for command-line reconstruction
    std::string inrPath_;
    std::string tfPath_;
    std::string objPath_;

    // Point light parameters
    bool enablePointLight = false;
    float3 pointLightPosition = {2.0f, 2.0f, 2.0f};
    float pointLightIntensity = 1.0f;
    float ambientTerm = 0.1f;  // Ambient light contribution

    // Light orbital control parameters
    float lightDistance = 3.0f;
    float lightTheta = 0.0f; // Azimuthal angle
    float lightPhi = 0.0f;   // Polar angle

#if OFFLINE_VIEWER
    unsigned int numFrames = 100;
    unsigned int snapshotInterval = 0; // 0 = disabled, >0 = dump every N frames
    bool heatmapEnabled = false;
#endif
};

void Viewer::AddArguments()
{
    // Add any additional arguments specific to the viewer here
    // For example, you could add options for window size, title, etc.
    program->add_argument("-i", "--inr")
        .required()
        .help("Path to the INR model file to load");
    program->add_argument("-r", "--resolution")
        .nargs(2)
        .default_value(std::vector<unsigned int>{1024, 1024})
        .scan<'u', unsigned int>()
        .help("Resolution of the window (default: 1024x1024)");
    program->add_argument("-rs", "--renscale")
        .default_value(100.0f)
        .scan<'g', float>()
        .help("Rendering scale factor (default: 100.0)");
    program->add_argument("-bg", "--background")
        .nargs(3)
        .default_value(std::vector<float>{0.0f, 0.0f, 0.0f})
        .scan<'g', float>()
        .help("Background color as RGB values in range [0.0, 1.0] (default: 0.0 0.0 0.0)");
    program->add_argument("--bounds")
        .nargs(6)
        .default_value(std::vector<float>{-1.0f, -1.0f, -1.0f, 1.0f, 1.0f, 1.0f})
        .scan<'g', float>()
        .help("Bounding box for the INR model in format: minX minY minZ maxX maxY maxZ (default: -1 -1 -1 1 1 1)");
    program->add_argument("-dt")
        .default_value(0.5f)
        .scan<'g', float>()
        .help("Ray step size for volume rendering (default: 0.5)");
    program->add_argument("-m", "--mode")
        .default_value(std::string("marcher"))
        .help("Rendering mode: 'marcher', 'tracker', 'wavefront', or 'dbg_maj' (default: marcher)");
    program->add_argument("-mc", "--macrocells")
        .default_value(std::vector<unsigned int>{16, 16, 16, 1})
        .scan<'u', unsigned int>()
        .nargs(argparse::nargs_pattern::at_least_one)
        .help("Number of macrocells in the grid: X Y Z [T]. "
              "If 3 values given: spatial dimensions (default: 16 16 16). "
              "If 4th value given: number of temporal grids (1 = single grid at t=0).");
    program->add_argument("-tr", "--temporal-range")
        .nargs(2)
        .default_value(std::vector<float>{-0.5f, 1.0f})
        .scan<'g', float>()
        .help("Time range for temporal macrocell grids (default: -0.5 1.0)");
    program->add_argument("--inr-domain")
        .nargs(8)
        .scan<'g', float>()
        .help("World-space domain that maps to the INR's expected [-1,1]^4 input "
              "space, in the order:  xmin ymin zmin tmin xmax ymax zmax tmax. "
              "If omitted, defaults to (--bounds + -tr), i.e. the rendered AABB "
              "and temporal range are also treated as the INR input domain. "
              "Only consumed by models that support input remapping (currently SIREN); "
              "ignored by FCNN.");
    program->add_argument("-c", "--camera")
        .nargs(10)
        .scan<'g', float>()
        .help("Camera parameters: pos_x pos_y pos_z gaze_x gaze_y gaze_z up_x up_y up_z fov_degrees");
    program->add_argument("-tf", "--transfer-function")
        .help("Path to transfer function state file to load");
    program->add_argument("--obj")
        .help("Optional OBJ surface mesh for wavefront-family volume clipping and shadows");
    program->add_argument("--cache")
        .nargs(argparse::nargs_pattern::at_least_one)
        .default_value(std::vector<std::string>{"lazy", "1024"})
        .help("Cache settings: strategy (none|lazy|tss|accumulation) [size in MB] [temporal_sensitivity] [accum_probability] (default: lazy 1024).\n"
              "  none         - No caching, direct INR evaluation\n"
              "  lazy         - Spatial-only lazy voxel cache\n"
              "  tss          - Temporally Stochastic Sampler with stochastic refresh\n"
              "  accumulation - Probabilistic refinement cache (uses 4th arg as probability 0-1)");
    program->add_argument("-w", "--waves")
        .default_value(4)
        .scan<'i', int>()
        .help("Number of look-ahead waves for multi-wavefront tracking (default: 4)");
    program->add_argument("-l","--light")
        .nargs(4)
        .scan<'g', float>()
        .help("Point light: position XYZ and intensity (enables shadows when specified)");
    program->add_argument("-hmthr","--homogeneity-threshold")
        .nargs(argparse::nargs_pattern::at_least_one)
        .scan<'g', float>()
        .help("Homogeneity culling: threshold [falloff] [expectedValOn]. threshold=skip threshold (0=off, try 0.01), falloff=stochastic falloff width (default 0), expectedValOn=1 to use expected value (default 0).");
    program->add_argument("--distance-cull")
        .nargs(argparse::nargs_pattern::at_least_one)
        .default_value(std::vector<std::string>{})
        .help("Distance culling: skip INR for distant cells using expected value.\n"
              "  --distance-cull <start>         Culling starts at ray.t=<start> (e.g. 1.5)\n"
              "  --distance-cull <start> <bias>  Also set bias [0,1] (higher = more aggressive, shifts start closer)");
    program->add_argument("--ray-budget", "-rbgt")
        .nargs(argparse::nargs_pattern::any)
        .default_value(std::vector<std::string>{})
        .help("Enable ray budgeting. Usage:\n"
              "  -rbgt                            var-thre mode, defaults (percentile=0.2, max_skip=5)\n"
              "  -rbgt var-thre [p] [s]           variance thresholding, optional percentile & max_skip\n"
              "  -rbgt stbn-thre [fraction]       STBN thresholding, optional render fraction (default 0.5)\n"
              "  -rbgt var-stbn [frac] [adapt]    variance-weighted STBN (default frac=0.5, adapt=0.5)\n"
              "  -rbgt quant-stbn [f] [a]         variance-quantile STBN (default f=0.5,a=0.5)\n"
              "  -rbgt [p] [s]                    legacy: var-thre mode with percentile & max_skip");
    program->add_argument("--no-reproj")
        .default_value(false)
        .implicit_value(true)
        .help("Disable temporal reprojection for STBN-based modes");
    program->add_argument("-gp", "--ghost-passes")
        .nargs(argparse::nargs_pattern::any)
        .default_value(std::vector<std::string>{})
        .help("Enable ghost passes (macrocell bound correction).\n"
              "  -gp                 enable with defaults (count=16, frames=2)\n"
              "  -gp <count> <frames>  set spike count and frames per spike");
    program->add_argument("-t", "--timestep")
        .scan<'g', float>()
        .help("Set the initial timestep value for temporal rendering");
#if OFFLINE_VIEWER
    program->add_argument("-n", "--num-frames")
        .default_value(100u)
        .scan<'u', unsigned int>()
        .help("Number of frames to render (offline mode only)");
    program->add_argument("--snapshot")
        .help("Path to save a snapshot of the first rendered frame (offline mode only)");
    program->add_argument("--heatmap")
        .default_value(false)
        .implicit_value(true)
        .help("Enable ray-budget diagnostics heatmap. Saves both rendered frame and heatmap PNG, prints min/max ray counts.");
    program->add_argument("-nt", "--snapshot-interval")
        .default_value(0u)
        .scan<'u', unsigned int>()
        .help("Dump a snapshot every N frames (e.g. -nt 50 dumps at frame 0, 50, 100, ...). Requires --snapshot.");
#endif
}

Viewer::Viewer(int argc, char *argv[])
{
    program = new argparse::ArgumentParser("viewer");
    AddArguments();

    try
    {
        program->parse_args(argc, argv);
    }
    catch (const std::exception &err)
    {
        std::cerr << err.what() << std::endl;
        std::cerr << *program;
        exit(1);
    }

    std::string inr_path = program->get<std::string>("--inr");
    inrPath_ = inr_path;
    auto bounds = program->get<std::vector<float>>("--bounds");

    // Create bounding box from command line arguments
    inrBoundingBox = AABox<float3>{
        make_float3(bounds[0], bounds[1], bounds[2]),
        make_float3(bounds[3], bounds[4], bounds[5])};

    // ---- INR input-space domain --------------------------------------------
    // Models that accept an input remap (currently only SIREN) need to know
    // which world-space box maps to their expected [-1,1]^4 input.  Default
    // = (--bounds + -tr) so that "render this AABB" also means "the INR was
    // trained on this AABB."  This makes  --bounds -1 -1 -1 1 1 1 -tr -1 1
    // the identity transform, preserving every existing run's behaviour.
    {
        auto trArgs = program->get<std::vector<float>>("--temporal-range");
        inrInputMin_ = make_float4(bounds[0], bounds[1], bounds[2], trArgs[0]);
        inrInputMax_ = make_float4(bounds[3], bounds[4], bounds[5], trArgs[1]);
        if (auto domain = program->present<std::vector<float>>("--inr-domain")) {
            const auto& d = *domain;
            inrInputMin_ = make_float4(d[0], d[1], d[2], d[3]);
            inrInputMax_ = make_float4(d[4], d[5], d[6], d[7]);
            inrInputDomainOverridden_ = true;
        }
    }

    // Use the withFile utility function for safe file handling
    bool fileProcessed = withFile(inr_path, [&](std::ifstream &file)
                                  {
        // File is valid and open, we can proceed with model creation
        // The actual file reading will be done by the INR model loader
        std::cout << "Loading INR model: " << inr_path << std::endl;
        inrModel = INR::createINRModel(inr_path, inrBoundingBox);

        // Inform the model of the world-space input domain BEFORE upload.
        // Models that don't care (FCNN) override the virtual to a no-op.
        if (inrModel) {
            inrModel->setInputDomain(inrInputMin_, inrInputMax_);
        }

        // Initialize the model - loads weights from file to GPU
        if (inrModel && inrModel->initialize()) {
            std::cout << "\n" << inrModel->getModelInfo() << std::endl;
        } });

    if (!fileProcessed || !inrModel || !inrModel->isReady())
    {
        std::cerr << "Failed to create or initialize INR model" << std::endl;
        exit(1);
    }
    std::cout << "INR model loaded and initialized successfully!" << std::endl;
}

Viewer::~Viewer()
{
#if !OFFLINE_VIEWER
    DestroyImGuiFrame();
    auto glfw = GLFWHandler::getInstance();
    glfw->destroyWindow();
#endif
}

void Viewer::Run()
{
    auto res = program->get<std::vector<unsigned int>>("--resolution");
    float renderScale = program->get<float>("--renscale");
    std::string strategyStr = program->get<std::string>("--mode");

    std::cout << "Requested rendering mode: '" << strategyStr << "'" << std::endl;

    // Parse rendering strategy
    RenderStrategy strategy = RenderStrategy::RAY_MARCHER; // default
    if (strategyStr == "marcher")
    {
        strategy = RenderStrategy::RAY_MARCHER;
    }
    else if (strategyStr == "tracker")
    {
        strategy = RenderStrategy::DELTA_TRACKER;
    }
    else if (strategyStr == "wavefront")
    {
        strategy = RenderStrategy::WAVEFRONT_TRACKER;
    }
    else if (strategyStr == "multiwave")
    {
        strategy = RenderStrategy::MULTI_WAVEFRONT_TRACKER;
    }
    else if (strategyStr == "dbg_maj")
    {
        strategy = RenderStrategy::MAJORANT_VISUALIZER;
    }
#ifdef ENABLE_OPTIX
    else if (strategyStr == "rt_wavefront")
    {
        strategy = RenderStrategy::RT_WAVEFRONT_TRACKER;
    }
#endif
    else
    {
        std::cerr << "Warning: Unknown strategy '" << strategyStr
                  << "', defaulting to 'marcher'" << std::endl;
    }

#if !OFFLINE_VIEWER
    auto glfw = GLFWHandler::getInstance();
    glfw->initWindow(res[0], res[1], "INR Viewer");

    // Initialize ImGui
    InitImGui();

    // Initialize transfer function widget after OpenGL context is ready
    transferFunction = std::make_unique<ImTF::TransferFunctionWidget>();
#else
    // Initialize transfer function widget without GUI for offline mode
    transferFunction = std::make_unique<ImTF::TransferFunctionWidget>(true);
#endif

    // Store the initial render scale
    currentRenderScale = renderScale / 100.f;

    // Create renderer with strategy, window resolution and internal framebuffer resolution
    uint2 windowRes = {static_cast<unsigned int>(res[0]), static_cast<unsigned int>(res[1])};
    renderer = std::make_unique<Renderer>(strategy, windowRes, currentRenderScale);

    if (auto objPath = program->present<std::string>("--obj"))
    {
        objPath_ = *objPath;
        const bool surfaceCapable =
            strategy == RenderStrategy::WAVEFRONT_TRACKER ||
            strategy == RenderStrategy::MULTI_WAVEFRONT_TRACKER ||
            strategy == RenderStrategy::RT_WAVEFRONT_TRACKER ||
            strategy == RenderStrategy::RAY_MARCHER;

        if (!surfaceCapable)
        {
            std::cerr << "Warning: --obj is currently respected only by wavefront, "
                      << "multiwave, rt_wavefront, and ray_march modes; mesh will not be loaded."
                      << std::endl;
            objPath_.clear();
        }
        else if (!renderer->loadSurfaceMesh(objPath_))
        {
            std::cerr << "Error: failed to load OBJ surface mesh: "
                      << objPath_ << std::endl;
            exit(1);
        }
    }

    // Set the INR bounding box in the renderer
    renderer->setINRBounds(inrBoundingBox);

    // Set macrocell grid dimensions from command line arguments
    auto mcDims = program->get<std::vector<unsigned int>>("--macrocells");
    // Validate and extract spatial dimensions (require at least 3)
    if (mcDims.size() < 3)
    {
        std::cerr << "Error: --macrocells requires at least 3 values (X Y Z)" << std::endl;
        exit(1);
    }
    renderer->setMacrocellGridDimensions({mcDims[0], mcDims[1], mcDims[2]});

    // Set temporal macrocell grid parameters - 4th value is temporal grid count (default: 1)
    unsigned int numTemporalGrids = (mcDims.size() >= 4) ? mcDims[3] : 1;
    auto trArgs = program->get<std::vector<float>>("--temporal-range");
    temporalRange = make_float2(trArgs[0], trArgs[1]); // Store for UI slider
    renderer->setTemporalMacrocellParams(numTemporalGrids, temporalRange);

    // Set background color from command line arguments
    auto bgColor = program->get<std::vector<float>>("--background");
    renderer->backgroundColor = make_float3(bgColor[0], bgColor[1], bgColor[2]);
    renderer->dt = program->get<float>("-dt");

    // Transfer ownership of the INR model to the renderer
    if (!inrModel)
    {
        std::cerr << "Error: INR model was not properly initialized" << std::endl;
        exit(1);
    }
    renderer->setINRModel(std::move(inrModel));

    // Set camera parameters from command line if provided
    if (auto cameraArgs = program->present<std::vector<float>>("--camera"))
    {
        if (cameraArgs->size() == 10)
        {
            float3 pos = make_float3((*cameraArgs)[0], (*cameraArgs)[1], (*cameraArgs)[2]);
            float3 gaze = make_float3((*cameraArgs)[3], (*cameraArgs)[4], (*cameraArgs)[5]);
            float3 up = make_float3((*cameraArgs)[6], (*cameraArgs)[7], (*cameraArgs)[8]);
            float fov = (*cameraArgs)[9];

            renderer->camera.setPosition(pos);
            renderer->camera.setGaze(gaze);
            renderer->camera.setUp(up);
            renderer->camera.setFov(fov);

            std::cout << "Camera initialized from command line: " << std::endl;
            renderer->camera.printCameraArgs();
        }
        else
        {
            std::cerr << "Warning: Camera argument requires exactly 10 values (pos_x pos_y pos_z gaze_x gaze_y gaze_z up_x up_y up_z fov)" << std::endl;
        }
    }

    // Load transfer function state from command line if provided
    if (auto tfPath = program->present<std::string>("--transfer-function"))
    {
        tfPath_ = *tfPath;
        if (transferFunction->LoadState(*tfPath))
        {
            std::cout << "Transfer function loaded from: " << *tfPath << std::endl;
            // Update renderer with loaded transfer function
            auto cm = transferFunction->GetColormapf();
            std::vector<float4> colorMapVec;
            for (size_t i = 0; i < cm.size(); i += 4)
            {
                colorMapVec.push_back(make_float4(cm[i], cm[i + 1], cm[i + 2], cm[i + 3]));
            }
            renderer->SetTFColormap(colorMapVec);
            renderer->SetTFOpacityScale(transferFunction->GetOpacityScale());
            renderer->SetTFRange(make_float2(transferFunction->GetRange().x, transferFunction->GetRange().y));
        }
        else
        {
            std::cerr << "Warning: Failed to load transfer function from: " << *tfPath << std::endl;
        }
    }

    if (program->is_used("--timestep")) {
        renderer->getTimeStep() = program->get<float>("--timestep");
        std::cout << "Initial timestep set to: " << renderer->getTimeStep() << std::endl;
    }

#if OFFLINE_VIEWER
    numFrames = program->get<unsigned int>("--num-frames");
    heatmapEnabled = program->get<bool>("--heatmap");
    snapshotInterval = program->get<unsigned int>("--snapshot-interval");
#endif

    // Set cache parameters from command line
    // Format: --cache <strategy> [size_mb] [param1] [param2]
    //   lazy:         --cache lazy 384
    //   tss:          --cache tss 384 <temporal_sensitivity>
    //   accumulation: --cache accumulation 384 <accum_probability>
    //   restir:       --cache restir 384 <refresh_probability> <max_M>
    auto cacheArgs = program->get<std::vector<std::string>>("--cache");
    std::string cacheStrategy = cacheArgs.size() > 0 ? cacheArgs[0] : "lazy";
    int cacheSizeMB = cacheArgs.size() > 1 ? std::stoi(cacheArgs[1]) : 384;
    float temporalSensitivity     = cacheArgs.size() > 2 ? std::stof(cacheArgs[2]) : 1.0f;
    float accumulationProbability = cacheArgs.size() > 3 ? std::stof(cacheArgs[3]) : 0.5f;
    float reservoirRefreshProb    = cacheArgs.size() > 2 ? std::stof(cacheArgs[2]) : 0.1f;
    float reservoirMaxM           = cacheArgs.size() > 3 ? std::stof(cacheArgs[3]) : 32.0f;

    // Validate strategy and set in renderer
    int cacheStrategyId = 1; // Default to lazy
    if (cacheStrategy == "none")
    {
        cacheStrategyId = 0;
        std::cout << "Cache disabled" << std::endl;
    }
    else if (cacheStrategy == "lazy")
    {
        cacheStrategyId = 1;
        std::cout << "Cache strategy: lazy (3D voxel cache), size: "
                  << cacheSizeMB << " MB" << std::endl;
    }
    else if (cacheStrategy == "tss")
    {
        cacheStrategyId = 2;
        std::cout << "Cache strategy: TSS (Temporally Stochastic Sampler), size: "
                  << cacheSizeMB << " MB, sensitivity: " << temporalSensitivity << std::endl;
    }
    else if (cacheStrategy == "accumulation")
    {
        cacheStrategyId = 3;
        std::cout << "Cache strategy: Accumulation (Probabilistic Refinement), size: "
                  << cacheSizeMB << " MB, probability: " << accumulationProbability << std::endl;
    }
    else if (cacheStrategy == "restir")
    {
        cacheStrategyId = 4;
        std::cout << "Cache strategy: ReSTIR (WRS reservoir), size: " << cacheSizeMB
                  << " MB, refresh_prob: " << reservoirRefreshProb
                  << ", max_M: " << reservoirMaxM << std::endl;
    }
    else
    {
        std::cerr << "Warning: Unknown cache strategy '" << cacheStrategy
                  << "', using 'lazy'" << std::endl;
        cacheStrategy = "lazy";
        cacheStrategyId = 1;
    }

    renderer->setCacheStrategy(cacheStrategyId);
    if (cacheStrategyId != 0)
    {
        renderer->setCacheSize(cacheSizeMB);
    }
    if (cacheStrategyId == 2)
    {
        renderer->setTemporalSensitivity(temporalSensitivity);
    }
    if (cacheStrategyId == 3)
    {
        renderer->setAccumulationProbability(accumulationProbability);
    }
    if (cacheStrategyId == 4)
    {
        renderer->setReservoirRefreshProbability(reservoirRefreshProb);
        renderer->setReservoirMaxM(reservoirMaxM);
    }

    // Set number of waves for multi-wavefront tracking
    int numWaves = program->get<int>("--waves");
    renderer->setNumWaves(numWaves);
    if (strategy == RenderStrategy::MULTI_WAVEFRONT_TRACKER)
    {
        std::cout << "Multi-wavefront tracking with " << numWaves << " waves" << std::endl;
    }
    else if(program->is_used("--waves")) // 4 is the default value, only print warning if user explicitly set it to something else
    {
        std::cout << "Number of waves parameter set to " << numWaves
                  << " but will be ignored since strategy is not multi-wavefront" << std::endl;
    }

    // Parse light parameters - only enable if --light argument is provided
    auto lightParamsOpt = program->present<std::vector<float>>("--light");
    enablePointLight = lightParamsOpt.has_value();

    if (enablePointLight)
    {
        auto lightParams = *lightParamsOpt;
        // Set up point light (lightParams: x, y, z, intensity)
        pointLightPosition = {lightParams[0], lightParams[1], lightParams[2]};
        pointLightIntensity = lightParams[3];
    }
    else
    {
        // Use default values when light is not specified
        pointLightPosition = {2.0f, 2.0f, 2.0f};
        pointLightIntensity = 1.0f;
    }

    // Calculate initial orbital parameters from position
    lightDistance = sqrtf(pointLightPosition.x * pointLightPosition.x +
                          pointLightPosition.y * pointLightPosition.y +
                          pointLightPosition.z * pointLightPosition.z);
    lightTheta = atan2f(pointLightPosition.y, pointLightPosition.x);
    lightPhi = acosf(pointLightPosition.z / lightDistance);

    if (enablePointLight)
    {
        std::cout << "Point light enabled at position (" << pointLightPosition.x << ", "
                  << pointLightPosition.y << ", " << pointLightPosition.z << ") with intensity "
                  << pointLightIntensity << std::endl;
    }

    // Parse unified ray budget argument: -rbgt [histogram|stbn] [params...]
    auto rayBudgetArgs = program->get<std::vector<std::string>>("--ray-budget");
    if (program->is_used("--ray-budget"))
    {
        renderer->setEnableRayBudgeting(true);

        // Detect mode keyword in first token (if present)
        std::string firstToken = rayBudgetArgs.size() > 0 ? rayBudgetArgs[0] : "";
        bool isSTBN = (firstToken == "stbn-thre");
        bool isHybrid = (firstToken == "var-stbn");
        bool isHybridR = (firstToken == "quant-stbn");
        bool isHistogramKeyword = (firstToken == "var-thre");
        int paramOffset = (isSTBN || isHybrid || isHybridR || isHistogramKeyword) ? 1 : 0;  // skip keyword

        if (isSTBN || isHybrid || isHybridR) {
            int mode = isHybridR ? 3 : (isHybrid ? 2 : 1);
            renderer->setRayBudgetMode(mode);
            float stbnFrac = (rayBudgetArgs.size() > (size_t)paramOffset)
                ? std::stof(rayBudgetArgs[paramOffset]) : 0.5f;
            renderer->setSTBNRenderFraction(stbnFrac);
            if (isHybrid || isHybridR) {
                float adapt = (rayBudgetArgs.size() > (size_t)(paramOffset + 1))
                    ? std::stof(rayBudgetArgs[paramOffset + 1]) : 0.5f;
                renderer->setSTBNAdaptivity(adapt);
            }
            if (!renderer->loadSTBNTextures(std::string(RENDERER_SOURCE_DIR) + "/assets/stbn_tex")) {
                std::cerr << "Warning: failed to load STBN textures, falling back to var-thre mode" << std::endl;
                renderer->setRayBudgetMode(0);
            } else {
                const char* modeName = isHybridR ? "quant-stbn" : (isHybrid ? "var-stbn" : "stbn-thre");
                std::cout << "Ray budgeting enabled: " << modeName << " mode, fraction = " << stbnFrac;
                if (isHybrid || isHybridR) std::cout << ", adaptivity = " << renderer->getSTBNAdaptivity();
                std::cout << std::endl;
            }
        } else {
            // Histogram/percentile mode (default)
            renderer->setRayBudgetMode(0);
            float rbPercentile = (rayBudgetArgs.size() > (size_t)paramOffset)
                ? std::stof(rayBudgetArgs[paramOffset]) : 0.2f;
            unsigned int rbMaxSkip = (rayBudgetArgs.size() > (size_t)(paramOffset + 1))
                ? (unsigned int)std::stoi(rayBudgetArgs[paramOffset + 1]) : 5u;
            renderer->setRayBudgetDivergencePercentile(rbPercentile);
            renderer->setRayBudgetMaxSkipFrames(rbMaxSkip);
            std::cout << "Ray budgeting enabled: var-thre mode, percentile = " << rbPercentile
                      << ", max skip = " << rbMaxSkip << std::endl;
        }
    }

    // Temporal reprojection toggle (applies to STBN-based modes)
    if (program->get<bool>("--no-reproj")) {
        renderer->setEnableReprojection(false);
        std::cout << "Temporal reprojection disabled" << std::endl;
    }

    // Ghost passes
    if (program->is_used("--ghost-passes")) {
        renderer->setGhostPassesEnabled(true);
        auto gpArgs = program->get<std::vector<std::string>>("--ghost-passes");
        if (gpArgs.size() >= 1) {
            renderer->setGhostPassCount(std::stoi(gpArgs[0]));
        }
        if (gpArgs.size() >= 2) {
            renderer->setGhostFramesPerSpike(std::stoi(gpArgs[1]));
        }
        std::cout << "Ghost passes enabled: " << renderer->getGhostPassCount()
                  << " spikes, " << renderer->getGhostFramesPerSpike()
                  << " frames/spike" << std::endl;
    }

    auto hmArgs = program->get<std::vector<float>>("--homogeneity-threshold");
    if (!hmArgs.empty() && hmArgs[0] > 0.0f) {
        renderer->setMacrocellHomogeneityThreshold(hmArgs[0]);
        std::cout << "Macrocell homogeneity culling enabled: threshold = " << hmArgs[0];
        if (hmArgs.size() >= 2) {
            renderer->setHomogeneityStochasticFalloff(hmArgs[1]);
            std::cout << ", falloff = " << hmArgs[1];
        }
        if (hmArgs.size() >= 3 && hmArgs[2] > 0.0f) {
            renderer->setUseExpectedValue(true);
            std::cout << ", expectedValue = on";
        }
        std::cout << std::endl;
    }

    auto dcArgs = program->get<std::vector<std::string>>("--distance-cull");
    if (!dcArgs.empty()) {
        float dcStart = std::stof(dcArgs[0]);
        renderer->setDistanceCullStart(dcStart);
        std::cout << "Distance culling enabled: start = " << dcStart;
        if (dcArgs.size() >= 2) {
            float dcBias = std::stof(dcArgs[1]);
            renderer->setDistanceCullBias(dcBias);
            std::cout << ", bias = " << dcBias;
        }
        std::cout << std::endl;
    }

#if OFFLINE_VIEWER
    // Apply parameters once before headless rendering
    renderer->setPointLightEnabled(enablePointLight);
    renderer->setPointLightPosition(pointLightPosition);
    renderer->setPointLightIntensity(pointLightIntensity);
    renderer->setAmbientTerm(ambientTerm);

    // Enable ray-budget heatmap if requested
#ifdef VIZINR_ENABLE_RAY_BUDGET_DIAGNOSTICS
    if (heatmapEnabled) {
        if (!renderer->isRayBudgetingEnabled()) {
            std::cerr << "Warning: --heatmap requires ray budgeting (--ray-budget). Ignoring." << std::endl;
            heatmapEnabled = false;
        } else {
            renderer->setRayBudgetDiagnosticsViewEnabled(true);
            std::cout << "Ray-budget heatmap enabled" << std::endl;
        }
    }
#else
    if (heatmapEnabled) {
        std::cerr << "Warning: --heatmap requires VIZINR_ENABLE_RAY_BUDGET_DIAGNOSTICS. Ignoring." << std::endl;
        heatmapEnabled = false;
    }
#endif

    std::string snapshotPath = program->get<std::string>("--snapshot");

    // Derive base and extension from snapshot path for interval naming
    std::string snapBase, snapExt;
    if (!snapshotPath.empty()) {
        size_t dotPos = snapshotPath.rfind('.');
        if (dotPos != std::string::npos) {
            snapBase = snapshotPath.substr(0, dotPos);
            snapExt = snapshotPath.substr(dotPos);
        } else {
            snapBase = snapshotPath;
            snapExt = ".png";
        }
    }

    std::cout << "\nStarting offline rendering (" << numFrames << " frames)..." << std::endl;
    if (snapshotInterval > 0 && !snapshotPath.empty()) {
        std::cout << "Snapshot interval: every " << snapshotInterval << " frames" << std::endl;
    }

    // Warm-up render (first frame often slower due to initialization)
    renderer->render();
    renderer->resetAccumulation(); // Clear any cached data to ensure fair timing
    std::cout << "Warm-up frame complete." << std::endl;

    // When homogeneity culling with expected value is enabled, the EV grid
    // starts with naive (min+max)/2 estimates.  Run extra warm-up frames so
    // the per-macrocell EMA converges before the measured run begins.
    // During warm-up we must disable the culling threshold — otherwise culled
    // cells skip INR evaluation entirely and their EVs never get refined.
    if (renderer->getMacrocellHomogeneityThreshold() > 0.0f &&
        renderer->getUseExpectedValue())
    {
        const unsigned int evWarmupFrames = 100;
        const float savedThreshold = renderer->getMacrocellHomogeneityThreshold();
        const float savedFalloff   = renderer->getHomogeneityStochasticFalloff();

        // Disable culling so every cell gets full INR evaluation → EV updates
        renderer->setMacrocellHomogeneityThreshold(0.0f);
        renderer->setHomogeneityStochasticFalloff(0.0f);

        std::cout << "Expected-value warm-up: rendering " << evWarmupFrames
                  << " frames to build EV estimates (culling disabled)..." << std::endl;
        for (unsigned int w = 0; w < evWarmupFrames; ++w) {
            renderer->render();
            if ((w + 1) % 25 == 0)
                printf("  EV warm-up %u / %u\n", w + 1, evWarmupFrames);
        }

        // Restore culling settings and reset accumulation + metrics for the real run
        renderer->setMacrocellHomogeneityThreshold(savedThreshold);
        renderer->setHomogeneityStochasticFalloff(savedFalloff);
        renderer->resetAccumulation();
        std::cout << "Expected-value warm-up complete. Accumulation and metrics reset." << std::endl;
    }

    auto wallStart = std::chrono::steady_clock::now();

    for (unsigned int frame = 0; frame < numFrames; ++frame)
    {
        renderer->render();
        if ((frame + 1) % 10 == 0 || frame == 0)
        {
            printf("\rRendered frame %u / %u\n", frame + 1, numFrames);
        }

        // Dump snapshot at interval (frame 0, interval, 2*interval, ...)
        if (snapshotInterval > 0 && !snapshotPath.empty() && (frame % snapshotInterval == 0))
        {
            // Print parseable per-interval stats
            auto wallNow = std::chrono::steady_clock::now();
            float wallElapsed = std::chrono::duration<float>(wallNow - wallStart).count();
            float intervalAvgFT = renderer->getAvgFrameTime();
            float intervalAvgFPS = (intervalAvgFT > 0.0f) ? 1000.0f / intervalAvgFT : 0.0f;
            std::cout << "[INTERVAL] frame=" << frame
                      << " avg_fps=" << intervalAvgFPS
                      << " avg_frame_time=" << intervalAvgFT
                      << " wall_elapsed=" << wallElapsed << std::endl;

            std::string frameSnap = snapBase + "_frame" + std::to_string(frame) + snapExt;
            if (heatmapEnabled) {
                renderer->setRayBudgetDiagnosticsViewEnabled(false);
                renderer->render();
                TakeSnapshot(frameSnap);
                renderer->setRayBudgetDiagnosticsViewEnabled(true);
                renderer->render();
                std::string heatmapSnap = snapBase + "_frame" + std::to_string(frame) + "_heatmap" + snapExt;
                TakeSnapshot(heatmapSnap);

                const RayBudgetDiagnosticsStats stats = renderer->getRayBudgetDiagnosticsStats();
                if (stats.valid) {
                    std::cout << "[HEATMAP_STATS] frame=" << frame
                              << " min_rays=" << stats.minRayCount
                              << " max_rays=" << stats.maxRayCount << std::endl;
                }

                // Save raw ray counts as binary file for offline normalization
                const auto rayCounts = renderer->getRayBudgetRayCounts();
                const uint2 rcRes = renderer->getRayBudgetRayCountResolution();
                if (!rayCounts.empty()) {
                    std::string rawPath = snapBase + "_frame" + std::to_string(frame) + "_raycounts.bin";
                    std::ofstream rawFile(rawPath, std::ios::binary);
                    // Header: width, height as uint32
                    rawFile.write(reinterpret_cast<const char*>(&rcRes.x), sizeof(unsigned int));
                    rawFile.write(reinterpret_cast<const char*>(&rcRes.y), sizeof(unsigned int));
                    // Data: uint32 per pixel
                    rawFile.write(reinterpret_cast<const char*>(rayCounts.data()),
                                  rayCounts.size() * sizeof(unsigned int));
                    std::cout << "Raw ray counts saved: " << rawPath
                              << " (" << rcRes.x << "x" << rcRes.y << ")" << std::endl;
                }
            } else {
                TakeSnapshot(frameSnap);
            }
        }
    }
    const float avgFrameTime = renderer->getAvgFrameTime();
    const float avgFPS = 1000.0f / avgFrameTime;
    std::cout << "\n=== Offline Rendering Complete ===" << std::endl;
    std::cout << "Total frames: " << numFrames << std::endl;
    std::cout << "Average frame time: " << avgFrameTime << " ms" << std::endl;
    std::cout << "Average FPS: " << avgFPS << std::endl;
    std::cout << "===================================" << std::endl;

    if (!snapshotPath.empty()) {
        if (heatmapEnabled) {
            // Save the rendered frame (without heatmap overlay)
            renderer->setRayBudgetDiagnosticsViewEnabled(false);
            renderer->render();
            TakeSnapshot(snapshotPath);

            // Save heatmap version with _heatmap suffix
            renderer->setRayBudgetDiagnosticsViewEnabled(true);
            renderer->render();
            std::string heatmapPath = snapBase + "_heatmap" + snapExt;
            TakeSnapshot(heatmapPath);

            // Print heatmap stats
            const RayBudgetDiagnosticsStats stats = renderer->getRayBudgetDiagnosticsStats();
            if (stats.valid) {
                std::cout << "Ray-budget heatmap: min=" << stats.minRayCount
                          << ", max=" << stats.maxRayCount << std::endl;
            }
        } else {
            TakeSnapshot(snapshotPath);
        }
    }
#else
    while (!glfw->windowShouldClose())
    {
        glfw->pollEvents();
        uint2 glfwWindowRes = {static_cast<unsigned int>(glfw->getWindowSize().x), static_cast<unsigned int>(glfw->getWindowSize().y)};
        uint2 currentWindowRes = renderer->getViewPortResolution();
        if (glfwWindowRes.x != currentWindowRes.x || glfwWindowRes.y != currentWindowRes.y)
        {
            printf("Window resized: %u x %u\n", glfwWindowRes.x, glfwWindowRes.y);
            printf("Current render ViewPort Resolution: %u x %u\n", currentWindowRes.x, currentWindowRes.y);
            // setViewPortResolution automatically preserves render scale
            renderer->setViewPortResolution(glfwWindowRes);
        }

        // Start ImGui frame
        DrawGUI();

        // Process inputs after ImGui (so we can check if ImGui wants input)
        ProcessInputs();

        // Update point light parameters in renderer
        renderer->setPointLightEnabled(enablePointLight);
        renderer->setPointLightPosition(pointLightPosition);
        renderer->setPointLightIntensity(pointLightIntensity);
        renderer->setAmbientTerm(ambientTerm);

        // Render the checkerboard pattern
        renderer->render();
        glfw->draw(renderer->getFramebuffer());

        // Render ImGui
        RenderImGuiFrame();

        glfw->swapBuffers();
    }
#endif
}

void Viewer::InitImGui()
{
    // Setup ImGui context
    IMGUI_CHECKVERSION();
    ImGui::CreateContext();
    ImGuiIO &io = ImGui::GetIO();
    (void)io;

    // Enable docking
    io.ConfigFlags |= ImGuiConfigFlags_DockingEnable;
    io.ConfigFlags |= ImGuiConfigFlags_ViewportsEnable;

    // Setup Dear ImGui style
    ImGui::StyleColorsDark();

    // When viewports are enabled we tweak WindowRounding/WindowBg so platform windows can look identical to regular ones.
    ImGuiStyle &style = ImGui::GetStyle();
    if (io.ConfigFlags & ImGuiConfigFlags_ViewportsEnable)
    {
        style.WindowRounding = 0.0f;
        style.Colors[ImGuiCol_WindowBg].w = 1.0f;
    }

    // Setup Platform/Renderer backends
    auto glfw = GLFWHandler::getInstance();
    ImGui_ImplGlfw_InitForOpenGL(glfw->getWindow(), true);
    ImGui_ImplOpenGL3_Init("#version 130");
}

void Viewer::RequestImGuiFrame()
{
    // Start the Dear ImGui frame
    ImGui_ImplOpenGL3_NewFrame();
    ImGui_ImplGlfw_NewFrame();
    ImGui::NewFrame();
}

void Viewer::RenderImGuiFrame()
{
    // Rendering
    ImGui::Render();
    ImGui_ImplOpenGL3_RenderDrawData(ImGui::GetDrawData());

    // Update and Render additional Platform Windows
    ImGuiIO &io = ImGui::GetIO();
    if (io.ConfigFlags & ImGuiConfigFlags_ViewportsEnable)
    {
        GLFWwindow *backup_current_context = glfwGetCurrentContext();
        ImGui::UpdatePlatformWindows();
        ImGui::RenderPlatformWindowsDefault();
        glfwMakeContextCurrent(backup_current_context);
    }
}

void Viewer::DestroyImGuiFrame()
{
    // Cleanup ImGui
    ImGui_ImplOpenGL3_Shutdown();
    ImGui_ImplGlfw_Shutdown();
    ImGui::DestroyContext();
}

void Viewer::ProcessInputs()
{
    auto glfw = GLFWHandler::getInstance();
    ImGuiIO &io = ImGui::GetIO();

    // Only process mouse input if ImGui is not using it
    if (!io.WantCaptureMouse)
    {
        auto &mouseState = glfw->mouseState;

        // Check if left mouse button is pressed
        // NOTE: do NOT call resetAccumulation() here — render() detects camera
        // changes via memcmp and calls resetAccumulation(cameraChanged=true)
        // which preserves budget buffers for reprojection.  The old calls used
        // the non-camera path which zeroed divergence/skip before reprojection
        // could read them, destroying all spatial budget adaptation.
        if (mouseState.leftButtonDown)
        {
            LeftMouseDrag(mouseState.position, mouseState.delta);
        }
        if (mouseState.middleButtonDown || glfw->key.isDown(GLFW_KEY_LEFT_ALT))
        {
            CenterMouseDrag(mouseState.position, mouseState.delta);
        }
        if (mouseState.rightButtonDown)
        {
            RightMouseDrag(mouseState.position, mouseState.delta);
        }
    }
    if (glfw->key.isDown(GLFW_KEY_EQUAL) && glfw->key.isDown(GLFW_KEY_RIGHT_SHIFT))
    {
        renderer->dt *= 1.1f;
        renderer->forceFullFrameRender();
    }
    if (glfw->key.isDown(GLFW_KEY_MINUS))
    {
        renderer->dt *= 0.9f;
        renderer->forceFullFrameRender();
    }
    // Toggle between orbit and gaze camera modes
    if (glfw->key.isPressed(GLFW_KEY_O))
    {
        bool currentMode = renderer->camera.isOrbitMode();
        renderer->camera.setOrbitMode(!currentMode);
        std::cout << "Camera mode: " << (!currentMode ? "Orbit" : "Gaze") << std::endl;
        // renderer->resetAccumulation();
    }
    // Toggle camera up vector along X axis
    if (glfw->key.isPressed(GLFW_KEY_X))
    {
        renderer->camera.toggleUpAxis('X');
        float3 up = renderer->camera.getUp();
        std::cout << "Camera up vector: (" << up.x << ", " << up.y << ", " << up.z << ")" << std::endl;
        renderer->resetAccumulation();
    }
    // Toggle camera up vector along Y axis
    if (glfw->key.isPressed(GLFW_KEY_Y))
    {
        renderer->camera.toggleUpAxis('Y');
        float3 up = renderer->camera.getUp();
        std::cout << "Camera up vector: (" << up.x << ", " << up.y << ", " << up.z << ")" << std::endl;
        renderer->resetAccumulation();
    }
    // Toggle camera up vector along Z axis
    if (glfw->key.isPressed(GLFW_KEY_Z))
    {
        renderer->camera.toggleUpAxis('Z');
        float3 up = renderer->camera.getUp();
        std::cout << "Camera up vector: (" << up.x << ", " << up.y << ", " << up.z << ")" << std::endl;
        renderer->resetAccumulation();
    }
    // Print camera parameters when 'C' is pressed
    if (glfw->key.isPressed(GLFW_KEY_C))
    {
        renderer->camera.printCameraArgs();
    }
    // Save transfer function state when 'T' is pressed
    if (glfw->key.isPressed(GLFW_KEY_T))
    {
        std::string tfFilename = "transfer_function.tf";
        if (transferFunction->SaveState(tfFilename))
        {
            std::cout << "Transfer function saved to: " << tfFilename << std::endl;
            std::cout << "Load with: -tf " << tfFilename << std::endl;
        }
        else
        {
            std::cerr << "Failed to save transfer function" << std::endl;
        }
    }
    // Save current frame as PNG when Shift+1 is pressed
    // Add colorbar if Left Control is also pressed (Ctrl+Shift+1)
    if (glfw->key.isPressed(GLFW_KEY_1) && (glfw->key.isDown(GLFW_KEY_LEFT_SHIFT) || glfw->key.isDown(GLFW_KEY_RIGHT_SHIFT)))
    {
        bool addColorbar = glfw->key.isDown(GLFW_KEY_LEFT_CONTROL) || glfw->key.isDown(GLFW_KEY_RIGHT_CONTROL);
        TakeSnapshot("frame.png", addColorbar);
    }
    if(glfw->key.isPressed(GLFW_KEY_L))
    {
        printLightArgs();
    }
    // Print full reproducible command line when '/' is pressed
    if (glfw->key.isPressed(GLFW_KEY_SLASH))
    {
        std::string cmdLine = buildCommandLine();
        std::cout << "\n" << cmdLine << "\n" << std::endl;
    }
}

void Viewer::TakeSnapshot(std::string filename, bool overlayColormap)
{
    const bool rayBudgetHeatmap = renderer->isRayBudgetDiagnosticsViewEnabled() &&
                                  renderer->isRayBudgetingEnabled();
    if (rayBudgetHeatmap) {
        overlayColormap = false;
    }

    // Get framebuffer data and resolution
    // Use viewport resolution since the displayed framebuffer is at viewport size (upscaled from frame resolution)
    uint2 res = renderer->getViewPortResolution();
    uint32_t *framebuffer = static_cast<uint32_t *>(renderer->getFramebuffer());

    // Copy image data (flipped vertically - OpenGL has origin at bottom-left)
    std::vector<uint32_t> imageData(res.x * res.y);
    for (unsigned int y = 0; y < res.y; ++y)
    {
        memcpy(&imageData[y * res.x], &framebuffer[(res.y - 1 - y) * res.x], res.x * sizeof(uint32_t));
    }

    // Add colorbar if requested
    if (overlayColormap)
    {
        // Make scale proportional to image height
        const float scale = res.y / 600.0f; // Base scale on 600px reference height

        // Proportional margins based on image size
        const int marginRight = static_cast<int>(res.x * 0.06f);                   // 6% from right edge
        const int marginBottom = static_cast<int>(res.y * 0.05f);                  // 5% from bottom edge
        const int marginLeft = res.x - marginRight - static_cast<int>(40 * scale); // Position from left

        // Position using distance from bottom-left corner
        ImVec2 pos(static_cast<float>(marginLeft), static_cast<float>(marginBottom));

        // Data range from transfer function
        ImVec2 dataRange(transferFunction->GetRange().x, transferFunction->GetRange().y);

        // Store original image for alpha blending
        std::vector<uint32_t> originalImage = imageData;

        // Overlay the colormap bar (flip_vertically = false for correct orientation)
        transferFunction->OverlayColormapBar(imageData, res.x, res.y, pos, dataRange, scale, false);

        // Alpha blend the colorbar region with original image based on colormap opacity
        // But preserve the white outline (don't alpha blend the border pixels)
        auto colormap = transferFunction->GetColormap();
        if (!colormap.empty())
        {
            const int barWidth = static_cast<int>(40 * scale);
            const int barHeight = static_cast<int>(200 * scale);
            const int barX = marginLeft;
            const int barY = res.y - marginBottom - barHeight;
            const int outlineThickness = 2; // Preserve outline border

            for (int y = 0; y < barHeight; ++y)
            {
                // Get opacity at this y position from colormap
                float t = 1.0f - static_cast<float>(y) / (barHeight - 1);
                int cmapIndex = static_cast<int>(t * (colormap.size() / 4 - 1)) * 4;
                cmapIndex = std::max(0, std::min(cmapIndex, static_cast<int>(colormap.size()) - 4));
                uint8_t alpha = colormap[cmapIndex + 3];
                float alphaF = alpha / 255.0f;

                for (int x = 0; x < barWidth; ++x)
                {
                    // Skip outline pixels - keep them fully visible
                    if (x < outlineThickness || x >= barWidth - outlineThickness ||
                        y < outlineThickness || y >= barHeight - outlineThickness)
                    {
                        continue;
                    }

                    int pixelX = barX + x;
                    int pixelY = barY + y;

                    if (pixelX >= 0 && pixelX < static_cast<int>(res.x) &&
                        pixelY >= 0 && pixelY < static_cast<int>(res.y))
                    {
                        int pixelIndex = pixelY * res.x + pixelX;

                        // Get colorbar pixel and original pixel
                        uint32_t cbPixel = imageData[pixelIndex];
                        uint32_t origPixel = originalImage[pixelIndex];

                        uint8_t cbR = (cbPixel >> 0) & 0xFF;
                        uint8_t cbG = (cbPixel >> 8) & 0xFF;
                        uint8_t cbB = (cbPixel >> 16) & 0xFF;

                        uint8_t origR = (origPixel >> 0) & 0xFF;
                        uint8_t origG = (origPixel >> 8) & 0xFF;
                        uint8_t origB = (origPixel >> 16) & 0xFF;

                        // Alpha blend: colorbar over original
                        uint8_t outR = static_cast<uint8_t>(cbR * alphaF + origR * (1.0f - alphaF));
                        uint8_t outG = static_cast<uint8_t>(cbG * alphaF + origG * (1.0f - alphaF));
                        uint8_t outB = static_cast<uint8_t>(cbB * alphaF + origB * (1.0f - alphaF));

                        imageData[pixelIndex] = (255 << 24) | (outB << 16) | (outG << 8) | outR;
                    }
                }
            }
        }
    }

    // Save as PNG
    if (stbi_write_png(filename.c_str(), res.x, res.y, 4, imageData.data(), res.x * 4))
    {
        std::cout << "Frame saved to: " << filename << " (" << res.x << "x" << res.y << ")"
                  << (overlayColormap ? " with colorbar" : "") << std::endl;
        if (rayBudgetHeatmap) {
            const RayBudgetDiagnosticsStats stats = renderer->getRayBudgetDiagnosticsStats();
            if (stats.valid) {
                std::cout << "Ray-budget heatmap range: min=" << stats.minRayCount
                          << ", max=" << stats.maxRayCount << std::endl;
            }
        }
    }
    else
    {
        std::cerr << "Failed to save frame" << std::endl;
    }
}

void Viewer::LeftMouseDrag(const glfw_math::vec2f &where, const glfw_math::vec2f &delta)
{
    // Enable orbit mode on the camera if not already enabled
    if (!renderer->camera.isOrbitMode())
    {
        renderer->camera.setOrbitMode(true);
    }

    // Convert screen-space pixel deltas to rotation angles in radians
    // Sensitivity: how many radians per pixel of mouse movement
    const float sensitivity_rad_per_pixel = 0.005f;

    float deltaScreenX = -delta.x * sensitivity_rad_per_pixel; // Horizontal drag -> rotation around Y axis
    float deltaScreenY = delta.y * sensitivity_rad_per_pixel;  // Vertical drag -> rotation around camera-right axis

    renderer->camera.orbitRotate(deltaScreenX, deltaScreenY);
}

void Viewer::CenterMouseDrag(const glfw_math::vec2f &where, const glfw_math::vec2f &delta)
{
    // Pan the camera based on mouse movement
    // Get window size for normalizing delta
    auto glfw = GLFWHandler::getInstance();
    glfw_math::vec2i windowSize = glfw->getWindowSize();

    // Convert pixel delta to world movement
    float moveX = -(delta.x / static_cast<float>(windowSize.x)) * sensitivity.pixels_per_move;
    float moveY = -(delta.y / static_cast<float>(windowSize.y)) * sensitivity.pixels_per_move;

    // Pan the camera
    renderer->camera.pan(moveX, moveY);
}

void Viewer::RightMouseDrag(const glfw_math::vec2f &where, const glfw_math::vec2f &delta)
{
    // Zoom the camera based on vertical mouse movement
    // Get window size for normalizing delta
    auto glfw = GLFWHandler::getInstance();
    glfw_math::vec2i windowSize = glfw->getWindowSize();

    // Convert pixel delta to zoom factor
    float zoomAmount = -(delta.y / static_cast<float>(windowSize.y)) * sensitivity.pixels_per_move;

    // Zoom the camera
    renderer->camera.zoom(zoomAmount);
}

// Helper function to get render strategy display info
std::pair<const char *, ImVec4> GetRenderStrategyDisplayInfo(RenderStrategy strategy)
{
    switch (strategy)
    {
    case RenderStrategy::RAY_MARCHER:
        return {"Ray Marcher", ImVec4(1.0f, 0.4f, 0.4f, 1.0f)}; // Red tint
    case RenderStrategy::DELTA_TRACKER:
        return {"Delta Tracker", ImVec4(0.4f, 0.6f, 1.0f, 1.0f)}; // Blue tint
    case RenderStrategy::WAVEFRONT_TRACKER:
        return {"Wavefront Tracker", ImVec4(0.3f, 0.5f, 0.9f, 1.0f)}; // Darker blue tint
    case RenderStrategy::MULTI_WAVEFRONT_TRACKER:
        return {"Multi-Wavefront Tracker", ImVec4(0.6f, 0.3f, 0.9f, 1.0f)}; // Purple tint
    case RenderStrategy::MAJORANT_VISUALIZER:
        return {"Majorant Visualizer", ImVec4(0.4f, 0.9f, 0.4f, 1.0f)}; // Green
    case RenderStrategy::RT_WAVEFRONT_TRACKER:
        return {"RT Wavefront Tracker", ImVec4(0.2f, 0.9f, 0.9f, 1.0f)}; // Cyan
    default:
        return {"Unknown", ImVec4(1.0f, 1.0f, 1.0f, 1.0f)};
    }
}

void Viewer::DrawGUI()
{
    // Start ImGui frame
    RequestImGuiFrame();

    // Create floating windows that can be moved around
    // Controls window
    ImGui::Begin("Controls");

    // Display colormap and transfer function
    if (ImGui::CollapsingHeader("Transfer Function", ImGuiTreeNodeFlags_DefaultOpen))
    {
        transferFunction->DrawColorMap(false);
        // Save/Load buttons for transfer function
        if (ImGui::Button("Save TF"))
        {
            std::string tfFilename = "transfer_function.tf";
            if (transferFunction->SaveState(tfFilename))
            {
                std::cout << "Transfer function saved to: " << tfFilename << std::endl;
            }
            else
            {
                std::cerr << "Failed to save transfer function" << std::endl;
            }
        }
        ImGui::SameLine();
        if (ImGui::Button("Load TF"))
        {
#ifdef _WIN32
            char filename[MAX_PATH] = "";
            OPENFILENAMEA ofn = {};
            ofn.lStructSize = sizeof(ofn);
            ofn.hwndOwner = NULL;
            ofn.lpstrFilter = "Transfer Function Files (*.tf)\0*.tf\0All Files (*.*)\0*.*\0";
            ofn.lpstrFile = filename;
            ofn.nMaxFile = MAX_PATH;
            ofn.lpstrTitle = "Load Transfer Function";
            ofn.Flags = OFN_FILEMUSTEXIST | OFN_PATHMUSTEXIST | OFN_NOCHANGEDIR;

            if (GetOpenFileNameA(&ofn))
            {
                std::string tfFilename(filename);
                if (transferFunction->LoadState(tfFilename))
                {
                    std::cout << "Transfer function loaded from: " << tfFilename << std::endl;
                    // Update renderer with loaded transfer function
                    auto cm = transferFunction->GetColormapf();
                    std::vector<float4> colorMapVec;
                    for (size_t i = 0; i < cm.size(); i += 4)
                    {
                        colorMapVec.push_back(make_float4(cm[i], cm[i + 1], cm[i + 2], cm[i + 3]));
                    }
                    renderer->SetTFColormap(colorMapVec);
                    renderer->SetTFOpacityScale(transferFunction->GetOpacityScale());
                    renderer->SetTFRange(make_float2(transferFunction->GetRange().x, transferFunction->GetRange().y));
                    renderer->forceFullFrameRender();
                }
                else
                {
                    std::cerr << "Failed to load transfer function from: " << tfFilename << std::endl;
                }
            }
#else
            std::cerr << "File dialog not supported on this platform" << std::endl;
#endif
        }
        transferFunction->DrawOpacityScale();
        transferFunction->DrawRanges();
    }

    if (transferFunction->ColorMapChanged())
    {
        auto cm = transferFunction->GetColormapf();

        std::vector<float4> colorMapVec;
        for (int i = 0; i < cm.size(); i += 4)
        {
            colorMapVec.push_back(make_float4(cm[i],
                                              cm[i + 1], cm[i + 2], cm[i + 3]));
        }
        renderer->SetTFColormap(colorMapVec);
    }

    if (transferFunction->OpacityScaleChanged())
    {
        renderer->SetTFOpacityScale(transferFunction->GetOpacityScale());
    }

    if (transferFunction->RangeChanged())
    {
        renderer->SetTFRange(make_float2(transferFunction->GetRange().x,
                                         transferFunction->GetRange().y));
    }

    // Time Step slider - uses temporal range from command line
    if (ImGui::SliderFloat("Time Step", &renderer->timeStep, temporalRange.x, temporalRange.y, "%.4f"))
    {
        renderer->forceFullFrameRender();
        // Only clear LAZY cache when time changes - it has no temporal awareness
        // TSS cache should NOT be cleared - stochastic refresh handles temporal changes
        if (renderer->getCacheStrategy() == 1)
        { // LAZY only
            renderer->clearCache();
        }
    }
    // Ghost passes (macrocell bound correction on timestep change)
    {
        bool ghostEnabled = renderer->getGhostPassesEnabled();
        if (ImGui::Checkbox("Ghost Passes", &ghostEnabled)) {
            renderer->setGhostPassesEnabled(ghostEnabled);
        }
        if (ImGui::IsItemHovered())
            ImGui::SetTooltip("Run correctional render passes with spike TFs\nafter each timestep change to tighten macrocell bounds");
        if (ghostEnabled) {
            ImGui::SameLine();
            int ghostCount = renderer->getGhostPassCount();
            ImGui::SetNextItemWidth(80);
            if (ImGui::InputInt("##ghostP", &ghostCount, 1, 4)) {
                renderer->setGhostPassCount(ghostCount);
            }
            if (ImGui::IsItemHovered())
                ImGui::SetTooltip("Number of TF spike pieces (P)");
            ImGui::SameLine();
            int ghostFrames = renderer->getGhostFramesPerSpike();
            ImGui::SetNextItemWidth(60);
            if (ImGui::InputInt("##ghostF", &ghostFrames, 1, 1)) {
                renderer->setGhostFramesPerSpike(ghostFrames);
            }
            if (ImGui::IsItemHovered())
                ImGui::SetTooltip("Frames per spike (at 50%% resolution)");
        }
    }

    if (ImGui::CollapsingHeader("Renderer", ImGuiTreeNodeFlags_DefaultOpen))
    {
        // Display current rendering mode with color coding
        {
            auto [modeName, modeColor] = GetRenderStrategyDisplayInfo(renderer->getStrategy());
            ImGui::Text("Mode: ");
            ImGui::SameLine();
            ImGui::TextColored(modeColor, "%s", modeName);
        }

        {
            const float frameTimeMs = renderer->getAvgFrameTime();
            if (frameTimeMs > 1e-6f) {
                ImGui::Text("Application average %.3f ms/frame (%.1f FPS)", frameTimeMs, 1000.0f / frameTimeMs);
            } else {
                ImGui::Text("Application average collecting...");
            }
        }

        // Convert render scale to percentage for UI display
        float scalePercent = currentRenderScale * 100.0f;
        // Write out framebuffer and viewport resolutions
        ImGui::Text("ViewPort Resolution: %u x %u",
                    renderer->getViewPortResolution().x,
                    renderer->getViewPortResolution().y);
        ImGui::SameLine();
        ImGui::Text("Frame Resolution: %u x %u",
                    renderer->getFrameResolution().x,
                    renderer->getFrameResolution().y);
        
        ImGui::SeparatorText("Framebuffer Management");
        if (ImGui::SliderFloat("Render Scale", &scalePercent, 1.0f, 100.0f, "%.1f%%"))
        {
            // Update the stored render scale
            currentRenderScale = scalePercent / 100.0f;
            auto viewPortResolution = renderer->getViewPortResolution();

            // setFrameResolution automatically recalculates framebuffer resolution
            // and calls resetAccumulation internally when resolution changes
            renderer->setFrameResolution(
                {static_cast<unsigned int>(viewPortResolution.x * currentRenderScale + 0.5f),
                 static_cast<unsigned int>(viewPortResolution.y * currentRenderScale + 0.5f)});
        }
        static bool rayBudgets = renderer->isRayBudgetingEnabled();
        rayBudgets = renderer->isRayBudgetingEnabled();
        ImGui::SameLine();
        static bool enableAccum = true;
        if (rayBudgets && !enableAccum)
        {
            enableAccum = true;
        }
        if (rayBudgets) ImGui::BeginDisabled();
        if (ImGui::Checkbox("Accumulation", &enableAccum))
        {
            renderer->setEnableAccumulation(enableAccum);
        }
        if (rayBudgets)
        {
            if (ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled))
            {
                ImGui::SetTooltip("Disable ray budgeting first to turn off accumulation.");
            }
            ImGui::EndDisabled();
        }
        // Background color picker (normalized 0-1 RGB)
        float3 prev_bg = renderer->backgroundColor;
        ImGui::ColorEdit3("Background Color", &renderer->backgroundColor.x);
        if (prev_bg.x != renderer->backgroundColor.x ||
            prev_bg.y != renderer->backgroundColor.y ||
            prev_bg.z != renderer->backgroundColor.z)
        {
            renderer->forceFullFrameRender();
        }

        ImGui::SeparatorText("Optimization Parameters");
         // Number of Waves control - only show for multi-wavefront tracker
        if (renderer->getStrategy() == RenderStrategy::MULTI_WAVEFRONT_TRACKER)
        {
            ImGui::Separator();
            int numWaves = renderer->getNumWaves();
            if (ImGui::InputInt("Waves", &numWaves, 1))
            {
                renderer->setNumWaves(numWaves);
                renderer->forceFullFrameRender();
            }
        }
        if(ImGui::Checkbox("Ray Budgeting", &rayBudgets))
        {
            renderer->setEnableRayBudgeting(rayBudgets);
            if (rayBudgets && !enableAccum)
            {
                enableAccum = true;
            }
        }
        if (rayBudgets)
        {
            ImGui::Indent();

            // Mode selection: Variance Thresholding (0), STBN Thresholding (1), Variance-weighted STBN (2), Variance-Quantile STBN (3)
            static int rbMode = renderer->getRayBudgetMode();
            const char* modeLabels[] = {
                "Variance Thresholding",
                "STBN Thresholding",
                "Variance-weighted STBN",
                "Variance-Quantile STBN"
            };
            if (ImGui::Combo("Budget Mode", &rbMode, modeLabels, 4))
            {
                if ((rbMode == 1 || rbMode == 2 || rbMode == 3) && !renderer->areSTBNTexturesLoaded()) {
                    // Auto-load STBN textures on first switch
                    if (!renderer->loadSTBNTextures(std::string(RENDERER_SOURCE_DIR) + "/assets/stbn_tex")) {
                        rbMode = 0;  // fallback
                    }
                }
                renderer->setRayBudgetMode(rbMode);
            }

            if (rbMode == 0) {
                // Histogram mode controls
                static float divergencePercentile = renderer->getRayBudgetDivergencePercentile();
                if (ImGui::SliderFloat("Re-render Percentile", &divergencePercentile, 0.01f, 1.0f, "%.2f"))
                {
                    renderer->setRayBudgetDivergencePercentile(divergencePercentile);
                }
                ImGui::SetItemTooltip("Fraction of most-divergent pixels re-rendered each frame");
                static int maxSkipFrames = (int)renderer->getRayBudgetMaxSkipFrames();
                if (ImGui::SliderInt("Max Skip Frames", &maxSkipFrames, 1, 30))
                {
                    renderer->setRayBudgetMaxSkipFrames((unsigned int)maxSkipFrames);
                }
                ImGui::SetItemTooltip("Maximum frames a stable pixel can be skipped");
            } else if (rbMode == 1) {
                // STBN mode controls
                static float stbnFraction = renderer->getSTBNRenderFraction();
                if (ImGui::SliderFloat("Render Fraction", &stbnFraction, 0.01f, 1.0f, "%.2f"))
                {
                    renderer->setSTBNRenderFraction(stbnFraction);
                }
                ImGui::SetItemTooltip("Fraction of pixels rendered per frame via blue-noise scheduling");
            } else if (rbMode == 2) {
                // Variance-weighted STBN controls
                static float stbnFraction = renderer->getSTBNRenderFraction();
                if (ImGui::SliderFloat("Base Fraction", &stbnFraction, 0.01f, 1.0f, "%.2f"))
                {
                    renderer->setSTBNRenderFraction(stbnFraction);
                }
                ImGui::SetItemTooltip("Base render fraction (modulated continuously by divergence)");
                static float adaptivity = renderer->getSTBNAdaptivity();
                if (ImGui::SliderFloat("Adaptivity", &adaptivity, 0.0f, 1.0f, "%.2f"))
                {
                    renderer->setSTBNAdaptivity(adaptivity);
                }
                ImGui::SetItemTooltip("0 = pure STBN (uniform), 1 = fully divergence-weighted");
            } else {
                // Variance-Quantile STBN controls
                static float stbnFractionQ = renderer->getSTBNRenderFraction();
                if (ImGui::SliderFloat("Base Fraction", &stbnFractionQ, 0.01f, 1.0f, "%.2f"))
                {
                    renderer->setSTBNRenderFraction(stbnFractionQ);
                }
                ImGui::SetItemTooltip("Base render fraction; two-rate quantile gating keeps budget neutral");
                static float adaptivityQ = renderer->getSTBNAdaptivity();
                if (ImGui::SliderFloat("Adaptivity", &adaptivityQ, 0.0f, 1.0f, "%.2f"))
                {
                    renderer->setSTBNAdaptivity(adaptivityQ);
                }
                ImGui::SetItemTooltip("0 = pure STBN, 1 = stronger quantile-gated budget adaptation");
            }

            // Temporal reprojection checkbox — auto-enabled with budgeting,
            // but user can override.  Re-read actual state each frame since
            // setEnableRayBudgeting auto-toggles it.
            {
                bool reproj = renderer->isReprojectionEnabled();
                if (ImGui::Checkbox("Temporal Reprojection", &reproj))
                {
                    renderer->setEnableReprojection(reproj);
                }
                ImGui::SetItemTooltip("Reproject budget state during camera movement (auto-enabled with ray budgeting)");
            }

#ifdef VIZINR_ENABLE_RAY_BUDGET_DIAGNOSTICS
            if (ImGui::TreeNodeEx("Diagnostics", ImGuiTreeNodeFlags_SpanAvailWidth))
            {
                bool showHeatmap = renderer->isRayBudgetDiagnosticsViewEnabled();
                if (ImGui::Checkbox("Heatmap View", &showHeatmap))
                {
                    renderer->setRayBudgetDiagnosticsViewEnabled(showHeatmap);
                }
                ImGui::SetItemTooltip("Displays a normalized turbo heatmap of primary camera-ray launches per pixel.");

                RayBudgetDiagnosticsStats stats = renderer->getRayBudgetDiagnosticsStats();
                if (showHeatmap && stats.valid)
                {
                    ImGui::Text("Launch Range: %u .. %u", stats.minRayCount, stats.maxRayCount);
                    ImGui::TextDisabled("Normalized by the current max launch count.");
                }
                else
                {
                    ImGui::TextDisabled("Heatmap data appears after the next render.");
                }

                ImGui::TreePop();
            }
#endif

            ImGui::Unindent();
        }

        // Macrocell homogeneity culling - show for wavefront trackers
        if (renderer->getStrategy() == RenderStrategy::WAVEFRONT_TRACKER ||
            renderer->getStrategy() == RenderStrategy::MULTI_WAVEFRONT_TRACKER ||
            renderer->getStrategy() == RenderStrategy::RT_WAVEFRONT_TRACKER ||
            renderer->getStrategy() == RenderStrategy::MAJORANT_VISUALIZER)
        {
            float hThresh = renderer->getMacrocellHomogeneityThreshold();
            if (ImGui::SliderFloat("Homogeneity Cull", &hThresh, 0.0f, 0.1f, "%.7f")) {
                renderer->setMacrocellHomogeneityThreshold(hThresh);
                renderer->forceFullFrameRender();
            }
            ImGui::SameLine();
            if (ImGui::Button("Off##hcull")) {
                renderer->setMacrocellHomogeneityThreshold(0.0f);
                renderer->forceFullFrameRender();
            }
            bool useEV = renderer->getUseExpectedValue();
            if (ImGui::Checkbox("Expected Value", &useEV)) {
                renderer->setUseExpectedValue(useEV);
                renderer->forceFullFrameRender();
            }
            if (ImGui::IsItemHovered())
                ImGui::SetTooltip("Use E[scalar] (precomputed + runtime-refined) instead of (min+max)/2");
            float falloff = renderer->getHomogeneityStochasticFalloff();
            if (ImGui::SliderFloat("Stochastic Falloff", &falloff, 0.0f, 0.5f, "%.4f")) {
                renderer->setHomogeneityStochasticFalloff(falloff);
                renderer->forceFullFrameRender();
            }
            if (ImGui::IsItemHovered())
                ImGui::SetTooltip("Soft falloff beyond threshold: probabilistically skip INR for cells in [thresh, thresh+falloff]");

            // Distance culling
            ImGui::Spacing();
            float dcStart = renderer->getDistanceCullStart();
            if (ImGui::SliderFloat("Distance Cull", &dcStart, 0.0f, 10.0f, "%.3f")) {
                renderer->setDistanceCullStart(dcStart);
                renderer->forceFullFrameRender();
            }
            ImGui::SameLine();
            if (ImGui::Button("Off##dcull")) {
                renderer->setDistanceCullStart(0.0f);
                renderer->forceFullFrameRender();
            }
            if (ImGui::IsItemHovered())
                ImGui::SetTooltip("ray.t distance where distance culling begins (0 = disabled). Distant cells use cached expected value instead of INR eval.");
            if (dcStart > 0.0f) {
                float dcBias = renderer->getDistanceCullBias();
                if (ImGui::SliderFloat("Distance Bias", &dcBias, 0.0f, 1.0f, "%.3f")) {
                    renderer->setDistanceCullBias(dcBias);
                    renderer->forceFullFrameRender();
                }
                if (ImGui::IsItemHovered())
                    ImGui::SetTooltip("Bias [0,1] shifts effective start closer to camera. 0 = starts at Distance Cull threshold, 1 = starts at camera.");
            }
        }
        ImGui::SeparatorText("General Settings");
        if (ImGui::InputFloat("Ray Step Size", &renderer->dt))
            renderer->forceFullFrameRender();
        ImGui::SameLine();
        if (ImGui::Button("Reset##99"))
        {
            renderer->dt = 0.1f;
            renderer->forceFullFrameRender();
        }

        ImGui::SameLine();
        if (ImGui::Button("+"))
        {
            renderer->dt *= 1.1f;
            renderer->forceFullFrameRender();
        }

        ImGui::SameLine();
        if (ImGui::Button("-"))
        {
            renderer->dt *= 0.9f;
            renderer->forceFullFrameRender();
        }
        
        if(ImGui::Checkbox("Shadows", &enablePointLight))
        {
            renderer->forceFullFrameRender();
        }
        ImGui::Indent();
         // Point Light Controls
        if (enablePointLight &&ImGui::CollapsingHeader("Light", ImGuiTreeNodeFlags_DefaultOpen))
        {
            // Calculate consistent width for sliders and inputs
            float availWidth = ImGui::GetContentRegionAvail().x;
            float itemWidth = availWidth * 0.35f; // Use 50% of available width
            
            // Light orbital controls
            ImGui::BeginGroup();
            ImGui::Text("Orbital Controls");

            bool lightChanged = false;
            
            ImGui::PushItemWidth(itemWidth);
            // Distance slider
            lightChanged |= ImGui::SliderFloat("Distance", &lightDistance, 0.5f, 10.0f, "%.2f");

            // Theta (azimuthal) and Phi (polar) angle sliders
            float thetaDeg = lightTheta * 180.0f / 3.14159f;
            float phiDeg = lightPhi * 180.0f / 3.14159f;

            lightChanged |= ImGui::SliderFloat("Azimuth", &thetaDeg, -180.0f, 180.0f, "%.1f deg");
            lightChanged |= ImGui::SliderFloat("Polar", &phiDeg, 0.0f, 180.0f, "%.1f deg");
            ImGui::PopItemWidth();

            ImGui::EndGroup();
            
            // Direct position editing
            ImGui::SameLine();
            ImGui::BeginGroup();
            ImGui::Text("Direct Position");
            
            ImGui::PushItemWidth(itemWidth);
            bool posChanged = ImGui::SliderFloat("X", &pointLightPosition.x, -10.0f, 10.0f);
            posChanged |= ImGui::SliderFloat("Y", &pointLightPosition.y, -10.0f, 10.0f);
            posChanged |= ImGui::SliderFloat("Z", &pointLightPosition.z, -10.0f, 10.0f);
            ImGui::PopItemWidth();

            if (posChanged)
            {
                // Update orbital parameters from position
                lightDistance = sqrtf(pointLightPosition.x * pointLightPosition.x +
                                        pointLightPosition.y * pointLightPosition.y +
                                        pointLightPosition.z * pointLightPosition.z);
                lightTheta = atan2f(pointLightPosition.y, pointLightPosition.x);
                lightPhi = acosf(pointLightPosition.z / lightDistance);
                renderer->forceFullFrameRender();
            }
            ImGui::EndGroup();
            
            // Intensity slider on its own line, same width
            ImGui::PushItemWidth(itemWidth);
            lightChanged |= ImGui::SliderFloat("Intensity", &pointLightIntensity, 0.0f, 5.0f, "%.2f");
            lightChanged |= ImGui::SliderFloat("Ambient", &ambientTerm, 0.0f, 1.0f, "%.3f");
            ImGui::PopItemWidth();
            if (lightChanged)
            {
                // Convert back to radians
                lightTheta = thetaDeg * 3.14159f / 180.0f;
                lightPhi = phiDeg * 3.14159f / 180.0f;

                // Update position from orbital parameters
                pointLightPosition.x = lightDistance * sinf(lightPhi) * cosf(lightTheta);
                pointLightPosition.y = lightDistance * sinf(lightPhi) * sinf(lightTheta);
                pointLightPosition.z = lightDistance * cosf(lightPhi);
                renderer->forceFullFrameRender();
            }
        }
        ImGui::Unindent();
    }


    // Cache Controls - only show if cache is enabled
    if (renderer->isCacheEnabled())
    {
        if (ImGui::CollapsingHeader("Cache Controls", ImGuiTreeNodeFlags_DefaultOpen))
        {
            // Display cache strategy
            int strategy = renderer->getCacheStrategy();
            if (strategy == 1)
            {
                ImGui::Text("Strategy: Lazy cache");
            }
            else if (strategy == 2)
            {
                ImGui::Text("Strategy: TSS (Temporally Stochastic Sampler)");
                // Show and allow editing temporal sensitivity
                float sensitivity = renderer->getTemporalSensitivity();
                if (ImGui::SliderFloat("Temporal Sensitivity", &sensitivity, 0.1f, 10.0f, "%.2f"))
                {
                    renderer->setTemporalSensitivity(sensitivity);
                }
            }
            else if (strategy == 3)
            {
                ImGui::Text("Strategy: Accumulation Cache (Probabilistic Refinement)");
                // Show and allow editing accumulation probability
                float probability = renderer->getAccumulationProbability();
                if (ImGui::SliderFloat("Refinement Probability", &probability, 0.0f, 1.0f, "%.3f"))
                {
                    renderer->setAccumulationProbability(probability);
                }
            }
            else if (strategy == 4)
            {
                ImGui::Text("Strategy: ReSTIR (WRS Reservoir)");
                float refreshProb = renderer->getReservoirRefreshProbability();
                if (ImGui::SliderFloat("Refresh Probability", &refreshProb, 0.0f, 1.0f, "%.3f"))
                {
                    renderer->setReservoirRefreshProbability(refreshProb);
                }
                float maxM = renderer->getReservoirMaxM();
                if (ImGui::SliderFloat("Max M (age cap)", &maxM, 2.0f, 256.0f, "%.0f"))
                {
                    renderer->setReservoirMaxM(maxM);
                }
            }

            // Display cache size
            int cacheSizeMB = renderer->getCacheSizeMB();
            ImGui::Text("Cache Size: %d MB", cacheSizeMB);

            // Clear cache button
            if (ImGui::Button("Clear Cache"))
            {
                renderer->clearCache();
            }
        }
    }

    // Memory Statistics - separate collapsing header with tabs
    if (ImGui::CollapsingHeader("Memory Stats"))
    {
        MemoryStats stats = renderer->getMemoryStats();
        RenderStrategy currentStrategy = renderer->getStrategy();
        bool isTrackerMode = (currentStrategy == RenderStrategy::DELTA_TRACKER ||
                              currentStrategy == RenderStrategy::WAVEFRONT_TRACKER ||
                              currentStrategy == RenderStrategy::RT_WAVEFRONT_TRACKER ||
                              currentStrategy == RenderStrategy::MAJORANT_VISUALIZER);

        auto formatBytes = [](size_t bytes) -> std::string
        {
            if (bytes >= 1024 * 1024)
            {
                char buf[32];
                snprintf(buf, sizeof(buf), "%.2f MB", bytes / (1024.0f * 1024.0f));
                return buf;
            }
            else if (bytes >= 1024)
            {
                char buf[32];
                snprintf(buf, sizeof(buf), "%.2f KB", bytes / 1024.0f);
                return buf;
            }
            return std::to_string(bytes) + " B";
        };

        if (ImGui::BeginTabBar("MemoryStatsTabs"))
        {
            // INR Model Tab
            if (ImGui::BeginTabItem("INR Model"))
            {
                ImGui::TextColored(ImVec4(0.4f, 1.0f, 0.4f, 1.0f), "Total: %s",
                                   formatBytes(stats.getINRTotalBytes()).c_str());
                ImGui::Separator();
                ImGui::Text("Hidden Layers: %d", stats.inrHiddenLayerCount);
                ImGui::Text("Hidden Layer Size: %d", stats.inrHiddenLayerSize);
                ImGui::EndTabItem();
            }

            // Macrocell Grid Tab (only for tracker modes)
            if (isTrackerMode)
            {
                if (ImGui::BeginTabItem("Macrocell Grid"))
                {
                    ImGui::TextColored(ImVec4(0.4f, 1.0f, 0.4f, 1.0f), "Total: %s",
                                       formatBytes(stats.getMacrocellTotalBytes()).c_str());
                    ImGui::Separator();

                    unsigned int T = stats.numTemporalGrids > 0 ? stats.numTemporalGrids : 1;
                    ImGui::Text("Grid: %u x %u x %u x %u",
                                stats.macrocellDims.x, stats.macrocellDims.y,
                                stats.macrocellDims.z, T);

                    ImGui::Text("MinMax (working): %s", formatBytes(stats.macrocellMinMaxBytes).c_str());
                    ImGui::Text("Expected Value:   %s", formatBytes(stats.macrocellEvBytes).c_str());
                    ImGui::Text("Majorants (3D tex): %s", formatBytes(stats.macrocellMajorantBytes).c_str());

                    if (stats.numTemporalGrids > 1)
                    {
                        ImGui::Text("Temporal (%u slices): %s",
                                    stats.numTemporalGrids,
                                    formatBytes(stats.macrocellTemporalBytes).c_str());
                    }

                    ImGui::EndTabItem();
                }
            }

            // Voxel Cache Tab
            if (stats.cacheStrategy > 0 && stats.cacheBytes > 0)
            {
                if (ImGui::BeginTabItem("Voxel Cache"))
                {
                    ImGui::TextColored(ImVec4(0.4f, 1.0f, 0.4f, 1.0f), "Total: %s",
                                       formatBytes(stats.cacheBytes).c_str());
                    ImGui::Separator();

                    const char* cacheNames[] = {"None", "Lazy", "Temporal", "Accumulation", "ReSTIR"};
                    int idx = stats.cacheStrategy < 5 ? stats.cacheStrategy : 0;
                    ImGui::Text("Strategy: %s", cacheNames[idx]);
                    ImGui::Text("Dims: %u x %u x %u", stats.cacheDims.x, stats.cacheDims.y, stats.cacheDims.z);

                    ImGui::EndTabItem();
                }
            }

            // Framebuffer Tab
            if (ImGui::BeginTabItem("Framebuffer"))
            {
                ImGui::TextColored(ImVec4(0.4f, 1.0f, 0.4f, 1.0f), "Total: %s",
                                   formatBytes(stats.getFramebufferTotalBytes()).c_str());
                ImGui::Separator();
                ImGui::Text("Display: %s", formatBytes(stats.displayFramebufferBytes).c_str());
                ImGui::Text("Accumulation: %s", formatBytes(stats.accumulationBufferBytes).c_str());
                if (stats.wavefrontBuffersBytes > 0)
                {
                    ImGui::Text("Wavefront Buffers: %s", formatBytes(stats.wavefrontBuffersBytes).c_str());
                }
                ImGui::EndTabItem();
            }

            ImGui::EndTabBar();
        }

        ImGui::Separator();
        ImGui::TextColored(ImVec4(0.4f, 1.0f, 0.4f, 1.0f), "Total GPU Memory: %.2f MB", stats.getTotalMB());
    }

    ImGui::End();
}

std::string Viewer::buildCommandLine()
{
    std::ostringstream cmd;
    cmd << std::fixed;

    // Helper: convert backslashes to forward slashes for Linux-style paths
    auto toLinuxPath = [](std::string p) {
        std::replace(p.begin(), p.end(), '\\', '/');
        return p;
    };

    cmd << "./viewer";

    // INR model path
    cmd << " -i " << toLinuxPath(inrPath_);

    // Resolution (viewport)
    uint2 vpRes = renderer->getViewPortResolution();
    cmd << " -r " << vpRes.x << " " << vpRes.y;

    // Render scale
    cmd << std::setprecision(1) << " -rs " << (currentRenderScale * 100.0f);

    // Bounds
    cmd << std::setprecision(6)
        << " --bounds"
        << " " << inrBoundingBox.min.x << " " << inrBoundingBox.min.y << " " << inrBoundingBox.min.z
        << " " << inrBoundingBox.max.x << " " << inrBoundingBox.max.y << " " << inrBoundingBox.max.z;

    // Ray step size
    cmd << std::setprecision(6) << " -dt " << renderer->dt;

    // Rendering mode
    {
        const char* modeStr = "marcher";
        switch (renderer->getStrategy()) {
            case RenderStrategy::RAY_MARCHER:              modeStr = "marcher";      break;
            case RenderStrategy::DELTA_TRACKER:            modeStr = "tracker";      break;
            case RenderStrategy::MAJORANT_VISUALIZER:      modeStr = "dbg_maj";      break;
            case RenderStrategy::WAVEFRONT_TRACKER:        modeStr = "wavefront";    break;
            case RenderStrategy::MULTI_WAVEFRONT_TRACKER:  modeStr = "multiwave";    break;
            case RenderStrategy::RT_WAVEFRONT_TRACKER:     modeStr = "rt_wavefront"; break;
        }
        cmd << " -m " << modeStr;
    }

    // Camera
    {
        float3 pos  = renderer->camera.getPosition();
        float3 gaze = renderer->camera.getGaze();
        float3 up   = renderer->camera.getUp();
        float  fov  = renderer->camera.getFov();
        cmd << std::setprecision(6)
            << " -c " << pos.x  << " " << pos.y  << " " << pos.z
            << " "    << gaze.x << " " << gaze.y << " " << gaze.z
            << " "    << up.x   << " " << up.y   << " " << up.z
            << " "    << fov;
    }

    // Macrocell grid
    {
        MemoryStats stats = renderer->getMemoryStats();
        unsigned int T = stats.numTemporalGrids > 0 ? stats.numTemporalGrids : 1;
        cmd << " -mc " << stats.macrocellDims.x << " " << stats.macrocellDims.y
            << " " << stats.macrocellDims.z << " " << T;
    }

    // Temporal range
    cmd << std::setprecision(6)
        << " -tr " << temporalRange.x << " " << temporalRange.y;

    // INR input domain — only emit when explicitly overridden so the default
    // (= --bounds + -tr) keeps the printed command tidy and back-compat.
    if (inrInputDomainOverridden_) {
        cmd << std::setprecision(6)
            << " --inr-domain "
            << inrInputMin_.x << " " << inrInputMin_.y << " " << inrInputMin_.z << " " << inrInputMin_.w
            << " "
            << inrInputMax_.x << " " << inrInputMax_.y << " " << inrInputMax_.z << " " << inrInputMax_.w;
    }

    // Timestep
    if (renderer->timeStep != 0.0f) {
        cmd << std::setprecision(6) << " -t " << renderer->timeStep;
    }

    // Background color
    {
        float3 bg = renderer->backgroundColor;
        if (bg.x != 0.0f || bg.y != 0.0f || bg.z != 0.0f) {
            cmd << std::setprecision(4)
                << " -bg " << bg.x << " " << bg.y << " " << bg.z;
        }
    }

    // Transfer function
    if (!tfPath_.empty()) {
        cmd << " -tf " << toLinuxPath(tfPath_);
    }

    if (!objPath_.empty()) {
        cmd << " --obj " << toLinuxPath(objPath_);
    }

    // Cache strategy
    {
        int cacheId = renderer->getCacheStrategy();
        const char* cacheNames[] = {"none", "lazy", "tss", "accumulation", "restir"};
        const char* name = (cacheId >= 0 && cacheId <= 4) ? cacheNames[cacheId] : "lazy";
        cmd << " --cache " << name;
        if (cacheId != 0) {
            cmd << " " << renderer->getCacheSizeMB();
        }
        if (cacheId == 2) {
            cmd << std::setprecision(4) << " " << renderer->getTemporalSensitivity();
        }
        if (cacheId == 3) {
            cmd << std::setprecision(4) << " " << renderer->getAccumulationProbability();
        }
        if (cacheId == 4) {
            cmd << std::setprecision(4) << " " << renderer->getReservoirRefreshProbability()
                << " " << renderer->getReservoirMaxM();
        }
    }

    // Waves (for multi-wavefront)
    if (renderer->getStrategy() == RenderStrategy::MULTI_WAVEFRONT_TRACKER) {
        cmd << " -w " << renderer->getNumWaves();
    }

    // Light
    if (enablePointLight) {
        cmd << std::setprecision(6)
            << " -l " << pointLightPosition.x << " " << pointLightPosition.y
            << " " << pointLightPosition.z << " " << pointLightIntensity;
    }

    // Homogeneity culling
    {
        float hmThr = renderer->getMacrocellHomogeneityThreshold();
        if (hmThr > 0.0f) {
            cmd << std::setprecision(4) << " -hmthr " << hmThr;
            float falloff = renderer->getHomogeneityStochasticFalloff();
            if (falloff > 0.0f) {
                cmd << " " << falloff;
            }
            if (renderer->getUseExpectedValue()) {
                cmd << " 1";
            }
        }
    }

    // Distance culling
    {
        float dcStart = renderer->getDistanceCullStart();
        if (dcStart > 0.0f) {
            cmd << std::setprecision(4) << " --distance-cull " << dcStart;
            float dcBias = renderer->getDistanceCullBias();
            if (dcBias > 0.0f) {
                cmd << " " << dcBias;
            }
        }
    }

    // Ray budgeting
    if (renderer->isRayBudgetingEnabled()) {
        int mode = renderer->getRayBudgetMode();
        switch (mode) {
            case 0: {
                cmd << std::setprecision(4)
                    << " -rbgt var-thre " << renderer->getRayBudgetDivergencePercentile()
                    << " " << renderer->getRayBudgetMaxSkipFrames();
                break;
            }
            case 1: {
                cmd << std::setprecision(4)
                    << " -rbgt stbn-thre " << renderer->getSTBNRenderFraction();
                break;
            }
            case 2: {
                cmd << std::setprecision(4)
                    << " -rbgt var-stbn " << renderer->getSTBNRenderFraction()
                    << " " << renderer->getSTBNAdaptivity();
                break;
            }
            case 3: {
                cmd << std::setprecision(4)
                    << " -rbgt quant-stbn " << renderer->getSTBNRenderFraction()
                    << " " << renderer->getSTBNAdaptivity();
                break;
            }
        }
        if (!renderer->isReprojectionEnabled()) {
            cmd << " --no-reproj";
        }
    }

    // Ghost passes
    if (renderer->getGhostPassesEnabled()) {
        cmd << " -gp " << renderer->getGhostPassCount()
            << " " << renderer->getGhostFramesPerSpike();
    }

    return cmd.str();
}

void Viewer::printLightArgs()
{
    if (enablePointLight)
    {
        std::cout << "--light " << pointLightPosition.x << " " 
                  << pointLightPosition.y << " " << pointLightPosition.z << " " 
                  << pointLightIntensity << std::endl;
    }
    else
    {
        std::cout << "Shadows disabled (no --light argument)" << std::endl;
    }
}

int main(int argc, char *argv[])
{
    Viewer viewer(argc, argv);
    viewer.Run();

    return 0;
}
