cmake_minimum_required(VERSION 3.5)

project(viewer LANGUAGES CXX)

# Use a reasonable modern C++ standard
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Build only this single source file
add_executable(viewer viewer.cpp)

# Place runtime binary inside the build directory's bin folder
foreach(OUTPUTCONFIG IN LISTS CMAKE_CONFIGURATION_TYPES)
  string(TOUPPER "${OUTPUTCONFIG}" OUTPUTCONFIG)
  set_target_properties(viewer PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY_${OUTPUTCONFIG} "${CMAKE_BINARY_DIR}/bin/${OUTPUTCONFIG}"
    OUTPUT_NAME viewer
  )
endforeach()

# Install rule (optional)
install(TARGETS viewer RUNTIME DESTINATION bin)
