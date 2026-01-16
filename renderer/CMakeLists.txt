cmake_minimum_required(VERSION 3.25)

project(viewer LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

# CUDA configuration
set(CUDA_TOOLKIT_ROOT_DIR "C:/Program Files/NVIDIA GPU Computing Toolkit/CUDA/v12.6" CACHE PATH "CUDA installation path")

#=============================================================================
# BUILD ACCELERATION SETTINGS
#=============================================================================

# 1. Target ONLY your GPU architecture (RTX 4070 = sm_89)
#    This dramatically reduces compile time by not generating code for old GPUs
#    Change this if you have a different GPU
set(CMAKE_CUDA_ARCHITECTURES "89" CACHE STRING "CUDA architectures to compile for")

# 2. Enable parallel CUDA compilation within each file (use all CPU threads)
#    This uses multiple threads for CUDA's internal compilation phases
set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} --threads 0")

# 3. Enable multi-processor compilation for MSVC (C++ files ONLY, not CUDA)
if(MSVC)
    # Apply /MP only to CXX compiler, not CUDA
    set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} /MP")
    # Disable minimal rebuild (incompatible with /MP)
    string(REPLACE "/Gm" "" CMAKE_CXX_FLAGS_DEBUG "${CMAKE_CXX_FLAGS_DEBUG}")
endif()

# 4. Keep separable compilation OFF - it adds linking overhead
set(CMAKE_CUDA_SEPARABLE_COMPILATION OFF)

# 5. Use -lineinfo instead of full debug for faster builds with profiling support
set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} -lineinfo")

# 6. CRITICAL SPEEDUP: Use native architecture only (no PTX fallback)
#    Generates only machine code for sm_89, no portable PTX
#    WARNING: Binary won't run on other GPU architectures
set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} --generate-code arch=compute_89,code=sm_89")

# 7. Reduce excessive inlining that causes compile time bloat
set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} -Xptxas -O3,-v")

# 8. Limit compile-time unroll hints (keeps #pragma unroll but limits depth)
#    This helps with the 256x256 neural network layer templates
set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} --expt-relaxed-constexpr")

# Add argparse header-only library
add_subdirectory(submodules/argparse)

#--------------------GLFW---------------------#
set(GLFW_BUILD_DOCS OFF CACHE STRING "" FORCE)
set(GLFW_BUILD_EXAMPLES OFF CACHE STRING "" FORCE)
set(GLFW_BUILD_TESTS    OFF CACHE STRING "" FORCE)
set(GLFW_INSTALL        OFF CACHE STRING "" FORCE)
add_subdirectory(submodules/glfw)
set_property(TARGET glfw PROPERTY FOLDER "submodules/glfw" )
#----------------------------------------------#

#--------------------ImGui--------------------#
set(IMGUI_DIR "${CMAKE_CURRENT_SOURCE_DIR}/submodules/imgui")
add_library(imgui STATIC
    ${IMGUI_DIR}/imgui.cpp
    ${IMGUI_DIR}/imgui_draw.cpp
    ${IMGUI_DIR}/imgui_tables.cpp
    ${IMGUI_DIR}/imgui_widgets.cpp
    ${IMGUI_DIR}/backends/imgui_impl_glfw.cpp
    ${IMGUI_DIR}/backends/imgui_impl_opengl3.cpp
)
target_include_directories(imgui PUBLIC 
    ${IMGUI_DIR}
    ${IMGUI_DIR}/backends
)
target_link_libraries(imgui PUBLIC glfw)
#----------------------------------------------#

#--------------------ImTFN--------------------#
set(IMTFN_DIR "${CMAKE_CURRENT_SOURCE_DIR}/submodules/ImTFN")
add_library(imtfn STATIC
    ${IMTFN_DIR}/transfer_function_widget.cpp
    ${IMTFN_DIR}/gl_core_4_5.c
)
target_include_directories(imtfn PUBLIC 
    ${IMTFN_DIR}
)
target_link_libraries(imtfn PUBLIC imgui opengl32)
target_compile_definitions(imtfn PUBLIC
    -DIMGUI_IMPL_OPENGL_LOADER_CUSTOM)
#----------------------------------------------#

add_executable(viewer
    camera.h
    glfwHandler.cpp
    gpuVariable.h
    launchParameters.h
    inr.h
    inr.cpp
    inr.cu
    mathHelpers.h
    transferFunction.h
    transferFunction.cpp
    renderStrategy.h
    renderer.h
    renderer.cpp
    renderer.cu
    macrocellGrid.cuh
    macrocellGrid.cu
    batchedDeltaTracker.h
    batchedDeltaTracker.cuh
    batchedDeltaTracker.cu
    viewer.cpp)

target_include_directories(viewer PRIVATE 
    ${CUDA_TOOLKIT_ROOT_DIR}/include
)
target_link_libraries(viewer PRIVATE 
    ${CUDA_TOOLKIT_ROOT_DIR}/lib/x64/cudart.lib
    glfw
    imgui
    imtfn
    argparse
    opengl32
)

target_compile_definitions(viewer PRIVATE
    -DIMGUI_IMPL_OPENGL_LOADER_CUSTOM)

# Set CUDA-specific compile options for viewer
set_target_properties(viewer PROPERTIES
    CUDA_RESOLVE_DEVICE_SYMBOLS ON
)

# Enable OpenMP if available
find_package(OpenMP)
if (OpenMP_CXX_FOUND)
    target_link_libraries(viewer PRIVATE OpenMP::OpenMP_CXX)
endif()

# Test executable for batching correctness and performance
add_executable(test_batching
    inr.h
    inr.cpp
    mathHelpers.h
    testBatching.cpp)
target_include_directories(test_batching PRIVATE 
    ${CUDA_TOOLKIT_ROOT_DIR}/include
)
target_link_libraries(test_batching PRIVATE 
    argparse
)

if (OpenMP_CXX_FOUND)
    target_link_libraries(test_batching PRIVATE OpenMP::OpenMP_CXX)
endif()

#=============================================================================
# BUILD PERFORMANCE TIPS (printed during configuration)
#=============================================================================
message(STATUS "")
message(STATUS "=== BUILD ACCELERATION ENABLED ===")
message(STATUS "CUDA Architecture: ${CMAKE_CUDA_ARCHITECTURES} (targeting your RTX 4070)")
message(STATUS "CUDA Parallel Threads: enabled (--threads 0)")
message(STATUS "MSVC Multi-Processor: enabled (/MP)")
message(STATUS "")
message(STATUS "For fastest incremental builds, use:")
message(STATUS "  cmake --build . --config Release --parallel")
message(STATUS "==================================")
