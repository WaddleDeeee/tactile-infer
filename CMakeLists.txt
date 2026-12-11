cmake_minimum_required(VERSION 3.18)
project(tactile_infer VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

option(TACTILE_BUILD_TESTS "Build unit tests" ON)
option(TACTILE_ENABLE_SANITIZERS "Enable AddressSanitizer and UndefinedBehaviorSanitizer" OFF)

find_package(Threads REQUIRED)

# Locate ONNX Runtime SDK (supports -DONNXRUNTIME_ROOT=..., env var, or ~/deps/onnxruntime)
if(NOT DEFINED ONNXRUNTIME_ROOT)
    if(DEFINED ENV{ONNXRUNTIME_ROOT})
        set(ONNXRUNTIME_ROOT "$ENV{ONNXRUNTIME_ROOT}")
    elseif(EXISTS "$ENV{HOME}/deps/onnxruntime")
        set(ONNXRUNTIME_ROOT "$ENV{HOME}/deps/onnxruntime")
    endif()
endif()

find_path(ONNXRUNTIME_INCLUDE_DIR
    NAMES onnxruntime_cxx_api.h
    HINTS "${ONNXRUNTIME_ROOT}/include" /usr/local/include /usr/include
)
find_library(ONNXRUNTIME_LIB
    NAMES onnxruntime
    HINTS "${ONNXRUNTIME_ROOT}/lib" /usr/local/lib /usr/lib
)

if(NOT ONNXRUNTIME_INCLUDE_DIR OR NOT ONNXRUNTIME_LIB)
    message(FATAL_ERROR "ONNX Runtime not found. Pass -DONNXRUNTIME_ROOT=/path/to/onnxruntime")
endif()

message(STATUS "Found ONNX Runtime include: ${ONNXRUNTIME_INCLUDE_DIR}")
message(STATUS "Found ONNX Runtime library: ${ONNXRUNTIME_LIB}")

get_filename_component(ONNXRUNTIME_LIB_DIR "${ONNXRUNTIME_LIB}" DIRECTORY)

# Core reusable C++ inference library
add_library(tactile_infer_core STATIC
    src/preprocessor.cpp
    src/inference_engine.cpp
    src/batch_server.cpp
)
target_include_directories(tactile_infer_core PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${ONNXRUNTIME_INCLUDE_DIR}
)
target_link_libraries(tactile_infer_core PUBLIC
    ${ONNXRUNTIME_LIB}
    Threads::Threads
)
target_compile_options(tactile_infer_core PRIVATE -Wall -Wextra -Wpedantic)

if(TACTILE_ENABLE_SANITIZERS)
    message(STATUS "Sanitizers enabled: AddressSanitizer + UndefinedBehaviorSanitizer")
    target_compile_options(tactile_infer_core PUBLIC -fsanitize=address,undefined -fno-omit-frame-pointer -g)
    target_link_options(tactile_infer_core PUBLIC -fsanitize=address,undefined)
endif()

# Demo executable
add_executable(tactile_infer_demo src/main.cpp)
target_link_libraries(tactile_infer_demo PRIVATE tactile_infer_core)
target_compile_options(tactile_infer_demo PRIVATE -Wall -Wextra -Wpedantic)
target_compile_definitions(tactile_infer_demo PRIVATE
    TACTILE_PROJECT_ROOT="${CMAKE_CURRENT_SOURCE_DIR}"
)
set_target_properties(tactile_infer_demo PROPERTIES
    BUILD_RPATH "${ONNXRUNTIME_LIB_DIR}"
    INSTALL_RPATH "${ONNXRUNTIME_LIB_DIR}"
)

# Offline sensor stream replay benchmark
add_executable(tactile_bench src/bench_main.cpp)
target_link_libraries(tactile_bench PRIVATE tactile_infer_core)
target_compile_options(tactile_bench PRIVATE -Wall -Wextra -Wpedantic)
target_compile_definitions(tactile_bench PRIVATE
    TACTILE_PROJECT_ROOT="${CMAKE_CURRENT_SOURCE_DIR}"
)
set_target_properties(tactile_bench PROPERTIES
    BUILD_RPATH "${ONNXRUNTIME_LIB_DIR}"
    INSTALL_RPATH "${ONNXRUNTIME_LIB_DIR}"
)

# Unit tests via GoogleTest + CTest
if(TACTILE_BUILD_TESTS)
    enable_testing()
    find_package(GTest REQUIRED)

    function(add_tactile_test target_name source_file)
        add_executable(${target_name} ${source_file})
        target_link_libraries(${target_name} PRIVATE tactile_infer_core GTest::gtest_main)
        target_compile_options(${target_name} PRIVATE -Wall -Wextra -Wpedantic)
        target_compile_definitions(${target_name} PRIVATE
            TACTILE_PROJECT_ROOT="${CMAKE_CURRENT_SOURCE_DIR}"
        )
        set_target_properties(${target_name} PROPERTIES
            BUILD_RPATH "${ONNXRUNTIME_LIB_DIR}"
            INSTALL_RPATH "${ONNXRUNTIME_LIB_DIR}"
        )
        add_test(NAME ${target_name} COMMAND ${target_name})
    endfunction()

    add_tactile_test(test_preprocessor tests/test_preprocessor.cpp)
    add_tactile_test(test_inference_engine tests/test_inference_engine.cpp)
    add_tactile_test(test_batch_server tests/test_batch_server.cpp)
endif()
