cmake_minimum_required(VERSION 3.25)

project(viewer LANGUAGES C CXX CUDA)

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
#    "89-real" = cubin only, no PTX forward-compatibility pass (faster compile).
#    Change this if you have a different GPU.
# Force-set so cached "89" from old builds doesn't override it
set(CMAKE_CUDA_ARCHITECTURES "89-real" CACHE STRING "CUDA architectures to compile for" FORCE)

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

# 4. Separable compilation ON — required so renderer.cu, renderer_tc.cu,
#    renderer_sort.cu, renderer_wavefront.cu, renderer_multiwave.cu, and
#    renderer_std.cu share the __constant__ LaunchParameters launchParams
#    symbol via nvlink.
set(CMAKE_CUDA_SEPARABLE_COMPILATION ON)

# 5. -lineinfo only for Debug / RelWithDebInfo — adds symbol work in every build
if(CMAKE_BUILD_TYPE STREQUAL "Debug" OR CMAKE_BUILD_TYPE STREQUAL "RelWithDebInfo" OR NOT CMAKE_BUILD_TYPE)
    set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} -lineinfo")
endif()

# NOTE: --generate-code arch=compute_89,code=sm_89 was removed.
#   CMAKE_CUDA_ARCHITECTURES "89-real" already emits -gencode arch=compute_89,code=sm_89.
#   Having both caused ptxas to compile every kernel twice.

# NOTE: -Xptxas -O3 was removed — ptxas defaults to -O3 already.

# 6. Relaxed constexpr for templates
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
    glfwHandler.cpp
    transferFunction.cpp
    INR/inr.cu
    renderer.cpp
    renderer.cu
    renderer_tc.cu
    renderer_sort.cu
    renderer_wavefront.cu
    renderer_multiwave.cu
    renderer_std.cu
    renderer_factory.cu
    macrocellGrid.cu
    wavefrontTracker.cu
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

# Spatial sort curve: OFF = Morton (Z-order), ON = Hilbert curve
option(USE_HILBERT_SORT "Use Hilbert curve instead of Morton (Z-order) for spatial sorting" OFF)

target_compile_definitions(viewer PRIVATE
    -DIMGUI_IMPL_OPENGL_LOADER_CUSTOM
    $<$<BOOL:${USE_HILBERT_SORT}>:USE_HILBERT_SORT>)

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
    INR/inr.h
    INR/inr.cu
    INR/fcnn_model.cuh
    mathHelpers.h
    testBatching.cpp)
target_include_directories(test_batching PRIVATE 
    ${CUDA_TOOLKIT_ROOT_DIR}/include
)
target_link_libraries(test_batching PRIVATE 
    argparse
    ${CUDA_TOOLKIT_ROOT_DIR}/lib/x64/cudart.lib
)

set_target_properties(test_batching PROPERTIES
    CUDA_RESOLVE_DEVICE_SYMBOLS ON
)

if (OpenMP_CXX_FOUND)
    target_link_libraries(test_batching PRIVATE OpenMP::OpenMP_CXX)
endif()