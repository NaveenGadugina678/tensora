cmake_minimum_required(VERSION 3.18)
project(tensora VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

option(TENSORA_BUILD_PYTHON "Build pybind11 Python bindings if pybind11 is available" OFF)

find_package(OpenMP)

add_library(tensora STATIC
    src/storage.cpp
    src/kernels.cpp
    src/tensor.cpp
    src/nn.cpp
)

target_include_directories(tensora PUBLIC include)
target_compile_options(tensora PRIVATE -O3 -Wall -Wextra -Wpedantic)
if(OpenMP_CXX_FOUND)
    target_link_libraries(tensora PUBLIC OpenMP::OpenMP_CXX)
endif()

add_executable(test_tensora tests/test_tensora.cpp)
target_link_libraries(test_tensora PRIVATE tensora)

add_executable(bench_matmul benchmarks/bench_matmul.cpp)
target_link_libraries(bench_matmul PRIVATE tensora)

enable_testing()
add_test(NAME unit_tests COMMAND test_tensora)

if(TENSORA_BUILD_PYTHON)
    find_package(pybind11 REQUIRED)
    pybind11_add_module(_tensora bindings/pybind_module.cpp)
    target_link_libraries(_tensora PRIVATE tensora)
endif()
