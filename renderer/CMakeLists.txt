cmake_minimum_required(VERSION 3.25)

# ---------------------------------------------------------------------------
# CUDA compiler detection -------- must happen BEFORE project() so CMake's CUDA
# language setup uses it.  On Linux the toolkit is often not on PATH; on
# Windows the installer puts nvcc on PATH automatically.
# Priority: user-supplied cache > PATH > common install locations.
# ---------------------------------------------------------------------------
# CMAKE_CUDA_ARCHITECTURES must also be set before project() or CMake may
# validate an empty cached value and abort.  Set it here; the later set()
# with FORCE keeps it correct across reconfigures.
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES OR
   CMAKE_CUDA_ARCHITECTURES STREQUAL "" OR
   CMAKE_CUDA_ARCHITECTURES STREQUAL "CMAKE_CUDA_ARCHITECTURES-NOTFOUND")
    set(CMAKE_CUDA_ARCHITECTURES "89-real" CACHE STRING "CUDA architectures to compile for" FORCE)
endif()

if(NOT DEFINED CMAKE_CUDA_COMPILER OR
   CMAKE_CUDA_COMPILER STREQUAL "CMAKE_CUDA_COMPILER-NOTFOUND")
    find_program(_found_nvcc
        NAMES nvcc
        HINTS
            $ENV{CUDA_PATH}/bin          # Windows: set by CUDA installer
            /usr/local/cuda/bin          # Linux: canonical symlink
            /usr/local/cuda-13.0/bin
            /usr/local/cuda-12.6/bin
            /usr/local/cuda-12/bin
    )
    if(_found_nvcc)
        set(CMAKE_CUDA_COMPILER "${_found_nvcc}" CACHE FILEPATH "CUDA compiler" FORCE)
        # Derive toolkit root so find_package(CUDAToolkit) locates headers/libs
        get_filename_component(_cuda_bin_dir "${_found_nvcc}" DIRECTORY)
        get_filename_component(_cuda_root    "${_cuda_bin_dir}" DIRECTORY)
        set(CUDAToolkit_ROOT "${_cuda_root}" CACHE PATH "CUDA Toolkit root" FORCE)
    endif()
    unset(_found_nvcc)
    unset(_cuda_bin_dir)
    unset(_cuda_root)
endif()

project(viewer LANGUAGES C CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

# CUDAToolkit: provides CUDA::cudart (-------- cudart.lib on Windows, libcudart.so on Linux)
find_package(CUDAToolkit REQUIRED)
# OpenGL: provides OpenGL::GL (-------- opengl32.lib on Windows, libGL.so on Linux)
find_package(OpenGL REQUIRED)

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

# 4. Separable compilation ON - required so core/launch_params.cu and the
#    split pipeline translation units share the __constant__ LaunchParameters
#    launchParams symbol via nvlink.
set(CMAKE_CUDA_SEPARABLE_COMPILATION ON)

# 5. -lineinfo only for Debug / RelWithDebInfo -------- adds symbol work in every build
if(CMAKE_BUILD_TYPE STREQUAL "Debug" OR CMAKE_BUILD_TYPE STREQUAL "RelWithDebInfo" OR NOT CMAKE_BUILD_TYPE)
    set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} -lineinfo")
endif()

# NOTE: --generate-code arch=compute_89,code=sm_89 was removed.
#   CMAKE_CUDA_ARCHITECTURES "89-real" already emits -gencode arch=compute_89,code=sm_89.
#   Having both caused ptxas to compile every kernel twice.

# NOTE: -Xptxas -O3 was removed -------- ptxas defaults to -O3 already.

# 6. Relaxed constexpr for templates
set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} --expt-relaxed-constexpr")

#=============================================================================
# OptiX SDK (header-only, loaded at runtime via stubs)
#=============================================================================
find_path(OptiX_INCLUDE_DIR
    NAMES optix.h
    HINTS
        "$ENV{HOME}/Dev/NVIDIA-OptiX-SDK-9.0.0-linux64-x86_64/include"
        /home/alpers/Dev/NVIDIA-OptiX-SDK-9.0.0-linux64-x86_64/include
        "C:/ProgramData/NVIDIA Corporation/OptiX SDK 9.0.0/include"
        "C:/ProgramData/NVIDIA Corporation/OptiX SDK 8.0.0/include"
        "C:/ProgramData/NVIDIA Corporation/OptiX SDK 7.5.0/include"
        /usr/local/include
        /opt/optix/include
    DOC "OptiX SDK include directory"
)
if(OptiX_INCLUDE_DIR)
    message(STATUS "Found OptiX: ${OptiX_INCLUDE_DIR}")
    set(ENABLE_OPTIX ON)
else()
    message(WARNING "OptiX SDK not found — RT wavefront tracker will be disabled")
    set(ENABLE_OPTIX OFF)
endif()

#=============================================================================
# OptiX PTX compilation (device programs compiled to PTX, loaded at runtime)
#=============================================================================
if(ENABLE_OPTIX)
    # Compile optix_rt_programs.cu → PTX using nvcc
    # OptiX device programs must be compiled to PTX (not object code)
    set(OPTIX_PTX_SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/optix/optix_rt_programs.cu")
    set(OPTIX_PTX_OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/optix_rt_programs.ptx")

    # Headers that optix_rt_programs.cu includes (directly or transitively).
    # PTX is compiled via add_custom_command so CMake can't auto-detect deps.
    set(OPTIX_PTX_HEADERS
        "${CMAKE_CURRENT_SOURCE_DIR}/optix/optix_rt_types.h"
        "${CMAKE_CURRENT_SOURCE_DIR}/ray.cuh"
        "${CMAKE_CURRENT_SOURCE_DIR}/wavefront/wavefront_types.cuh"
        "${CMAKE_CURRENT_SOURCE_DIR}/camera.h"
        "${CMAKE_CURRENT_SOURCE_DIR}/mathHelpers.h"
        "${CMAKE_CURRENT_SOURCE_DIR}/transferFunction.h"
        "${CMAKE_CURRENT_SOURCE_DIR}/rt_utils.cuh"
        "${CMAKE_CURRENT_SOURCE_DIR}/dda.h"
        "${CMAKE_CURRENT_SOURCE_DIR}/core/renderer.h"
        "${CMAKE_CURRENT_SOURCE_DIR}/inr/inr.h"
    )

    add_custom_command(
        OUTPUT ${OPTIX_PTX_OUTPUT}
        COMMAND ${CMAKE_CUDA_COMPILER}
            -ptx
            -std=c++17
            --expt-relaxed-constexpr
            -I${CMAKE_CURRENT_SOURCE_DIR}
            -I${OptiX_INCLUDE_DIR}
            -I${CUDAToolkit_INCLUDE_DIRS}
            --gpu-architecture=compute_89
            -DRENDERER_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}"
            -o ${OPTIX_PTX_OUTPUT}
            ${OPTIX_PTX_SOURCE}
        DEPENDS ${OPTIX_PTX_SOURCE} ${OPTIX_PTX_HEADERS}
        COMMENT "Compiling OptiX PTX: optix_rt_programs.cu"
        VERBATIM
    )
    add_custom_target(optix_ptx ALL DEPENDS ${OPTIX_PTX_OUTPUT})
endif()

# Add argparse header-only library
add_subdirectory(submodules/argparse)

#--------------------GLFW---------------------#
set(GLFW_BUILD_DOCS     OFF CACHE STRING "" FORCE)
set(GLFW_BUILD_EXAMPLES OFF CACHE STRING "" FORCE)
set(GLFW_BUILD_TESTS    OFF CACHE STRING "" FORCE)
set(GLFW_INSTALL        OFF CACHE STRING "" FORCE)
# Disable Wayland on Linux: requires xkbcommon which may not be installed.
# X11 support (also detected by GLFW) is sufficient for the viewer.
if(UNIX AND NOT APPLE)
    set(GLFW_BUILD_WAYLAND OFF CACHE STRING "" FORCE)
endif()
add_subdirectory(submodules/glfw)
set_property(TARGET glfw PROPERTY FOLDER "submodules/glfw" )
# On Linux, imgui_impl_glfw.cpp directly calls XFlush and other X11 symbols;
# libX11 must be on the link line explicitly.
if(UNIX AND NOT APPLE)
    find_package(X11 REQUIRED)
endif()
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
target_link_libraries(imgui PUBLIC glfw OpenGL::GL)
if(UNIX AND NOT APPLE)
    target_link_libraries(imgui PUBLIC X11::X11)
endif()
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
target_link_libraries(imtfn PUBLIC imgui OpenGL::GL)
target_compile_definitions(imtfn PUBLIC
    -DIMGUI_IMPL_OPENGL_LOADER_CUSTOM)
#----------------------------------------------#

set(VIEWER_SOURCES
    glfwHandler.cpp
    transferFunction.cpp
    inr/inr.cu
    core/renderer.cpp
    core/launch_params.cu
    core/budget_reproj.cu
    pipelines/wavefront/wavefront_inr_eval_tc.cu
    pipelines/wavefront/wavefront_sort_kernels.cu
    pipelines/wavefront/wavefront_kernels.cu
    pipelines/wavefront/multiwave_kernels.cu
    pipelines/standard/standard_kernels.cu
    core/render_pipeline_factory.cu
    accel/macrocell_grid.cu
    surface/surface_scene.cu
    wavefront/wavefront_tracking_driver.cu
    viewer.cpp)

if(ENABLE_OPTIX)
    list(APPEND VIEWER_SOURCES
        optix/optix_rt_tracker.cu
        optix/optix_rt_driver.cu)
endif()

add_executable(viewer ${VIEWER_SOURCES})

target_include_directories(viewer PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CUDAToolkit_INCLUDE_DIRS}
    $<$<BOOL:${ENABLE_OPTIX}>:${OptiX_INCLUDE_DIR}>
)
# CUDA::cudart -------- cudart.lib on Windows, libcudart.so on Linux (cross-platform)
# OpenGL::GL  -------- opengl32.lib on Windows, libGL.so on Linux (cross-platform)
# CUDA::cuda_driver -- required by OptiX (cuCtxGetCurrent, optixInit)
target_link_libraries(viewer PRIVATE
    CUDA::cudart
    glfw
    imgui
    imtfn
    argparse
    OpenGL::GL
    $<$<BOOL:${ENABLE_OPTIX}>:CUDA::cuda_driver>
)

if(ENABLE_OPTIX)
    target_compile_definitions(viewer PRIVATE ENABLE_OPTIX=1)
    add_dependencies(viewer optix_ptx)
endif()

# Spatial sort curve: OFF = Morton (Z-order), ON = Hilbert curve
option(USE_HILBERT_SORT "Use Hilbert curve instead of Morton (Z-order) for spatial sorting" OFF)
option(ENABLE_RAY_BUDGET_DIAGNOSTICS "Enable per-pixel ray budget heatmap diagnostics" OFF)
# Macrocell construction mode:
#   0 = UNIFORM  (legacy 8 corners + center, 9 samples/cell)
#   1 = LATTICE  (half-step lattice, 27 samples/cell)          [default]
#   2 = ADAPTIVE (lattice + interleaved refinement, up to 35 samples/cell)
#   3 = CONSERVATIVE (lattice + curvature padding, guaranteed bounds)
set(MACROCELL_CONSTRUCTION_MODE "1" CACHE STRING "Macrocell min/max construction strategy (0/1/2/3)")
option(HERMITE_TEMPORAL_INTERPOLATION "Use cubic Hermite spline with analytical envelope for temporal macrocell interpolation (instead of linear lerp)" OFF)
option(VIZINR_PROFILE "Enable profiling printouts (GAS rebuild time, avg iterations)" OFF)

target_compile_definitions(viewer PRIVATE
    -DIMGUI_IMPL_OPENGL_LOADER_CUSTOM
    -DRENDERER_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}"
    $<$<BOOL:${USE_HILBERT_SORT}>:USE_HILBERT_SORT>
    -DMACROCELL_CONSTRUCTION_MODE=${MACROCELL_CONSTRUCTION_MODE}
    $<$<BOOL:${HERMITE_TEMPORAL_INTERPOLATION}>:HERMITE_TEMPORAL_INTERPOLATION>
    $<$<BOOL:${ENABLE_RAY_BUDGET_DIAGNOSTICS}>:VIZINR_ENABLE_RAY_BUDGET_DIAGNOSTICS>
    $<$<BOOL:${VIZINR_PROFILE}>:VIZINR_PROFILE>)

# Set CUDA-specific compile options for viewer
set_target_properties(viewer PROPERTIES
    CUDA_RESOLVE_DEVICE_SYMBOLS ON
)

#=============================================================================
# OFFLINE VIEWER -------- same sources as viewer, compiled with OFFLINE_VIEWER=1.
# Renders --num-frames frames headlessly and saves a PNG; no GLFW window or
# ImGui UI.  Build with: cmake --build . --target offline_viewer
#=============================================================================
set(OFFLINE_SOURCES
    glfwHandler.cpp
    transferFunction.cpp
    inr/inr.cu
    core/renderer.cpp
    core/launch_params.cu
    core/budget_reproj.cu
    pipelines/wavefront/wavefront_inr_eval_tc.cu
    pipelines/wavefront/wavefront_sort_kernels.cu
    pipelines/wavefront/wavefront_kernels.cu
    pipelines/wavefront/multiwave_kernels.cu
    pipelines/standard/standard_kernels.cu
    core/render_pipeline_factory.cu
    accel/macrocell_grid.cu
    surface/surface_scene.cu
    wavefront/wavefront_tracking_driver.cu
    viewer.cpp)

if(ENABLE_OPTIX)
    list(APPEND OFFLINE_SOURCES
        optix/optix_rt_tracker.cu
        optix/optix_rt_driver.cu)
endif()

add_executable(offline_viewer ${OFFLINE_SOURCES})

target_include_directories(offline_viewer PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CUDAToolkit_INCLUDE_DIRS}
    $<$<BOOL:${ENABLE_OPTIX}>:${OptiX_INCLUDE_DIR}>
)
target_link_libraries(offline_viewer PRIVATE
    CUDA::cudart
    glfw
    imgui
    imtfn
    argparse
    OpenGL::GL
    $<$<BOOL:${ENABLE_OPTIX}>:CUDA::cuda_driver>
)
target_compile_definitions(offline_viewer PRIVATE
    -DIMGUI_IMPL_OPENGL_LOADER_CUSTOM
    -DOFFLINE_VIEWER=1
    -DRENDERER_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}"
    $<$<BOOL:${USE_HILBERT_SORT}>:USE_HILBERT_SORT>
    -DMACROCELL_CONSTRUCTION_MODE=${MACROCELL_CONSTRUCTION_MODE}
    $<$<BOOL:${HERMITE_TEMPORAL_INTERPOLATION}>:HERMITE_TEMPORAL_INTERPOLATION>
    $<$<BOOL:${ENABLE_RAY_BUDGET_DIAGNOSTICS}>:VIZINR_ENABLE_RAY_BUDGET_DIAGNOSTICS>
    $<$<BOOL:${ENABLE_OPTIX}>:ENABLE_OPTIX=1>
    $<$<BOOL:${VIZINR_PROFILE}>:VIZINR_PROFILE>)
set_target_properties(offline_viewer PROPERTIES
    CUDA_RESOLVE_DEVICE_SYMBOLS ON
)
if(ENABLE_OPTIX)
    add_dependencies(offline_viewer optix_ptx)
endif()

# Test executable for batching correctness and performance
# add_executable(test_batching
#     inr/inr.h
#     inr/inr.cu
#     inr/fcnn_model.cuh
#     mathHelpers.h
#     testBatching.cpp)
# target_include_directories(test_batching PRIVATE
#     ${CUDAToolkit_INCLUDE_DIRS}
# )
# target_link_libraries(test_batching PRIVATE
#     argparse
#     CUDA::cudart
# )

# set_target_properties(test_batching PROPERTIES
#     CUDA_RESOLVE_DEVICE_SYMBOLS ON
# )

# if (OpenMP_CXX_FOUND)
#     target_link_libraries(test_batching PRIVATE OpenMP::OpenMP_CXX)
# endif()

# Micro-benchmark: INR query (scalar / WMMA batched) vs. presampled-volume texture fetch.
# Build with: cmake --build . --target inr_query_bench
add_executable(inr_query_bench
    inr/inr.cu
    bench/inr_query_bench.cu)
target_include_directories(inr_query_bench PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CUDAToolkit_INCLUDE_DIRS}
)
target_link_libraries(inr_query_bench PRIVATE CUDA::cudart)
set_target_properties(inr_query_bench PROPERTIES
    CUDA_RESOLVE_DEVICE_SYMBOLS ON
)
