cmake_minimum_required(VERSION 3.20)
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()
project(TFactory LANGUAGES CXX)
set(LLAMA_DIR "$ENV{HOME}/.local/src/llama.cpp" CACHE PATH "Built llama.cpp checkout")
set(LIB_DIR "${LLAMA_DIR}/build/bin")
find_library(LLAMA llama PATHS "${LIB_DIR}" NO_DEFAULT_PATH REQUIRED)
find_library(GGML_BASE ggml-base PATHS "${LIB_DIR}" NO_DEFAULT_PATH REQUIRED)
find_library(GGML ggml PATHS "${LIB_DIR}" NO_DEFAULT_PATH REQUIRED)

add_library(runtime INTERFACE)
target_compile_features(runtime INTERFACE cxx_std_20)
target_compile_options(runtime INTERFACE -Wall -Wextra -Wpedantic)
target_include_directories(runtime SYSTEM INTERFACE "${LLAMA_DIR}/include" "${LLAMA_DIR}/ggml/include")
target_link_libraries(runtime INTERFACE "${LLAMA}" "${GGML}" "${GGML_BASE}")
find_package(Threads REQUIRED)
add_executable(tfactory main.cpp telemetry.cpp thermwatch.cpp)
target_include_directories(tfactory SYSTEM PRIVATE "${LLAMA_DIR}/vendor")
include(XeVulkan.cmake)
target_link_libraries(tfactory PRIVATE xe_vulkan runtime Threads::Threads)
target_compile_options(tfactory PRIVATE -mavx2)
target_compile_definitions(tfactory PRIVATE
    TF_XE_LIB_DIR="${CMAKE_CURRENT_BINARY_DIR}/xe"
    TF_LLAMA_BIN_DIR="${LIB_DIR}"
    TF_UI_DIR="${CMAKE_CURRENT_SOURCE_DIR}/ui")

enable_testing()
add_test(NAME xe_q8_decode COMMAND tfactory --check --tokens 6
    "Explain how clouds form.")
set_tests_properties(xe_q8_decode PROPERTIES
    PASS_REGULAR_EXPRESSION "Logit cosine .*Logit cosine .*first decode"
    FAIL_REGULAR_EXPRESSION "tfactory:")
add_test(NAME xe_logits COMMAND tfactory --check --tokens 4
    "What is the capital of France? Answer in one word.")
set_tests_properties(xe_logits PROPERTIES FAIL_REGULAR_EXPRESSION "Logit check failed;tfactory:"
    PASS_REGULAR_EXPRESSION "Paris")
add_test(NAME xe_independent_prompts COMMAND tfactory --tokens 12
    "What is the capital of France? Answer in one word."
    "Explain the life cycle of stars in detail."
    "What is the capital of Japan? Answer in one word.")
set_tests_properties(xe_independent_prompts PROPERTIES
    PASS_REGULAR_EXPRESSION "\\[1\\] Paris.*\\[2\\] .+.*\\[3\\] Tokyo"
    FAIL_REGULAR_EXPRESSION "tfactory:")
if(EXISTS "$ENV{HOME}/models/Qwen3.5-0.8B-Q8_0.gguf")
    add_test(NAME xe_qwen35_logits COMMAND tfactory --model "$ENV{HOME}/models/Qwen3.5-0.8B-Q8_0.gguf" --check --tokens 8
        "What is the capital of France? Answer in one word.")
    set_tests_properties(xe_qwen35_logits PROPERTIES
        PASS_REGULAR_EXPRESSION "ParisLogit cosine .*CPU top 11751 \\| Xe top 11751.*Logit cosine .*CPU top 248046 \\| Xe top 248046"
        FAIL_REGULAR_EXPRESSION "Logit check failed;tfactory:")
    add_test(NAME xe_qwen35_recurrence COMMAND tfactory --model "$ENV{HOME}/models/Qwen3.5-0.8B-Q8_0.gguf" --check --tokens 16
        "Explain why rainbows appear in the sky in three sentences.")
    set_tests_properties(xe_qwen35_recurrence PROPERTIES
        PASS_REGULAR_EXPRESSION "Logit cosine .*Logit cosine .*Logit cosine .*first decode"
        FAIL_REGULAR_EXPRESSION "Logit check failed;tfactory:")
    add_test(NAME xe_qwen35_fast_vocab COMMAND tfactory --model "$ENV{HOME}/models/Qwen3.5-0.8B-Q8_0.gguf"
        --check --fast-vocab 32768 --tokens 8 "What is the capital of France? Answer in one word.")
    set_tests_properties(xe_qwen35_fast_vocab PROPERTIES
        PASS_REGULAR_EXPRESSION "ParisRetained logits only .*CPU top 11751 .*Xe top 11751.*Retained logits only .*CPU top 248046 .*Xe top 248046"
        FAIL_REGULAR_EXPRESSION "Logit check failed;tfactory:")
    add_test(NAME xe_qwen35_verify_columns COMMAND tfactory --model "$ENV{HOME}/models/Qwen3.5-0.8B-Q8_0.gguf"
        --check "Explain how a solar eclipse works.")
    set_tests_properties(xe_qwen35_verify_columns PROPERTIES ENVIRONMENT "TF_CHECK_COLUMNS=1"
        PASS_REGULAR_EXPRESSION "Verified all 10 output positions" FAIL_REGULAR_EXPRESSION "tfactory:")
    add_test(NAME xe_qwen35_batch COMMAND tfactory --model "$ENV{HOME}/models/Qwen3.5-0.8B-Q8_0.gguf" --tokens 12
        "What is the capital of France? Answer in one word."
        "What is the capital of Japan? Answer in one word.")
    set_tests_properties(xe_qwen35_batch PROPERTIES
        PASS_REGULAR_EXPRESSION "\\[1\\] .*Paris.*\\[2\\] .*Tokyo"
        FAIL_REGULAR_EXPRESSION "tfactory:")
endif()
