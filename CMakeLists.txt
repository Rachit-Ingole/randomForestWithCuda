cmake_minimum_required(VERSION 3.8 FATAL_ERROR)
project(cuda_random_forest LANGUAGES CXX CUDA)

set(CMAKE_CUDA_STANDARD 14)

# Specify the source files
set(SOURCES
    src/RandomForest.cu
)

# Create the executable
add_executable(cuda_random_forest ${SOURCES})

# Include directories if needed
# target_include_directories(cuda_random_forest PRIVATE include)

# Link libraries if needed
# target_link_libraries(cuda_random_forest PRIVATE some_library)