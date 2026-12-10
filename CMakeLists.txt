cmake_minimum_required(VERSION 3.20)

project(edge_vla_runtime
    VERSION 0.2.0
    DESCRIPTION "Real-Time C++20 Vision-Language-Action Runner & Qualification Bench"
    LANGUAGES CXX
)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

option(EDGE_VLA_ENABLE_METAL "Enable Apple Metal GPU temporal patch pruning on macOS" OFF)
option(EDGE_VLA_BUILD_TESTS "Build automated CTest/GoogleTest suite" ON)
set(ONNXRUNTIME_ROOT "" CACHE PATH "Optional path to ONNX Runtime C++ SDK")

set(EDGE_VLA_CORE_SOURCES
    src/cli_options.cpp
    src/frame_stream.cpp
    src/token_pruner_cpu.cpp
    src/vla_runner.cpp
    src/telemetry.cpp
    src/qualifier.cpp
)

if(APPLE AND EDGE_VLA_ENABLE_METAL)
    enable_language(OBJCXX)
    set_source_files_properties(src/token_pruner_metal.mm PROPERTIES COMPILE_FLAGS "-fobjc-arc")
    list(APPEND EDGE_VLA_CORE_SOURCES src/token_pruner_metal.mm)
endif()

add_library(edge_vla_core STATIC ${EDGE_VLA_CORE_SOURCES})

target_include_directories(edge_vla_core
    PUBLIC
        ${CMAKE_CURRENT_SOURCE_DIR}/include
)

target_compile_features(edge_vla_core PUBLIC cxx_std_20)

target_compile_options(edge_vla_core
    PRIVATE
        -Wall
        -Wextra
        -Wpedantic
        -Werror
)

if(APPLE AND EDGE_VLA_ENABLE_METAL)
    target_compile_definitions(edge_vla_core PUBLIC EDGE_VLA_ENABLE_METAL=1)
    target_link_libraries(edge_vla_core
        PUBLIC
            "-framework Metal"
            "-framework Foundation"
    )
    # Metal shader compiles at runtime via newLibraryWithSource if AOT .metallib is absent.
endif()

if(ONNXRUNTIME_ROOT)
    target_include_directories(edge_vla_core PUBLIC "${ONNXRUNTIME_ROOT}/include/onnxruntime")
    target_link_directories(edge_vla_core PUBLIC "${ONNXRUNTIME_ROOT}/lib")
    target_link_libraries(edge_vla_core PUBLIC onnxruntime)
    target_compile_definitions(edge_vla_core PUBLIC EDGE_VLA_HAS_ORT=1)
endif()

add_executable(edge_vla_runtime
    src/main.cpp
)

target_link_libraries(edge_vla_runtime
    PRIVATE
        edge_vla_core
)

target_compile_options(edge_vla_runtime
    PRIVATE
        -Wall
        -Wextra
        -Wpedantic
        -Werror
)

if(EDGE_VLA_BUILD_TESTS)
    enable_testing()
    find_package(GTest REQUIRED)

    add_executable(edge_vla_tests
        tests/test_smoke.cpp
        tests/test_runtime.cpp
    )

    target_link_libraries(edge_vla_tests
        PRIVATE
            edge_vla_core
            GTest::gtest_main
    )

    target_compile_options(edge_vla_tests
        PRIVATE
            -Wall
            -Wextra
            -Wpedantic
            -Werror
    )

    add_test(NAME edge_vla_tests COMMAND edge_vla_tests)
endif()
