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
include(XeSampling.cmake)
target_link_libraries(tfactory PRIVATE xe_vulkan runtime Threads::Threads)
target_compile_options(tfactory PRIVATE -mavx2)
target_compile_definitions(tfactory PRIVATE
    TF_RSI_PATH="${CMAKE_CURRENT_SOURCE_DIR}/rsi.py"
    TF_XE_LIB_DIR="${CMAKE_CURRENT_BINARY_DIR}/xe"
    TF_LLAMA_BIN_DIR="${LIB_DIR}"
    TF_UI_DIR="${CMAKE_CURRENT_SOURCE_DIR}/ui")

enable_testing()
add_test(NAME xe_rsi_controller COMMAND python3 -B "${CMAKE_CURRENT_SOURCE_DIR}/test_rsi.py")
add_executable(xe_candidates_test xe_candidates_test.cpp)
target_link_libraries(xe_candidates_test PRIVATE runtime)
target_compile_options(xe_candidates_test PRIVATE -mavx2)
add_test(NAME xe_candidates COMMAND xe_candidates_test)
add_executable(xe_qwen4_parity EXCLUDE_FROM_ALL validation/qwen4-parity.cpp)
target_include_directories(xe_qwen4_parity PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
target_link_libraries(xe_qwen4_parity PRIVATE xe_vulkan runtime)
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
    add_test(NAME xe_qwen35_active_pruning COMMAND tfactory --model
        "$ENV{HOME}/models/Qwen3.5-0.8B-Q8_0.gguf" --check --tokens 8 "The capital of Japan is")
    set_tests_properties(xe_qwen35_active_pruning PROPERTIES
        ENVIRONMENT "TF_XE_PRUNE_PERMILLE=50" TIMEOUT 90
        PASS_REGULAR_EXPRESSION "active FFN pruning pipeline.*Tokyo.*Logit cosine"
        FAIL_REGULAR_EXPRESSION "Logit check failed;tfactory:;failed to add token")
    add_test(NAME xe_qwen35_conversation COMMAND tfactory chat --conversation
        --simple-io --single-turn --seed 42 -n 64 -p "What is the capital of Japan?")
    set_tests_properties(xe_qwen35_conversation PROPERTIES TIMEOUT 60
        PASS_REGULAR_EXPRESSION "Tokyo"
        FAIL_REGULAR_EXPRESSION "Start thinking;Thinking Process;<think>;tfactory:;failed to add token")
    add_test(NAME xe_conversation_lookup_conflict COMMAND tfactory chat --conversation --draft-lookup)
    set_tests_properties(xe_conversation_lookup_conflict PROPERTIES
        PASS_REGULAR_EXPRESSION "select different draft strategies" TIMEOUT 5)
    # Three output tokens leave room for just one proposal after prefill
    # and the verifier's bonus token, regardless of the configured depth.
    add_test(NAME xe_conversation_draft_budget COMMAND tfactory chat --conversation
        --spec-draft-n-max 3 --simple-io --single-turn --seed 42 -n 3
        -p "Explain how a rainbow forms.")
    set_tests_properties(xe_conversation_draft_budget PROPERTIES
        ENVIRONMENT "TF_XE_PROF=1" TIMEOUT 45
        PASS_REGULAR_EXPRESSION "draft_llama_process: 1 calls,"
        FAIL_REGULAR_EXPRESSION "tfactory:;failed to add token")
    add_test(NAME xe_qwen35_direct_chat COMMAND tfactory chat
        --model "$ENV{HOME}/models/Qwen3.5-0.8B-Q8_0.gguf" --draft-lookup
        --simple-io --single-turn --seed 42 -n 64 -p "hi")
    set_tests_properties(xe_qwen35_direct_chat PROPERTIES TIMEOUT 45
        PASS_REGULAR_EXPRESSION "Generation:"
        FAIL_REGULAR_EXPRESSION "Start thinking;Thinking Process;<think>;tfactory:")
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
        --check "Explain how a solar eclipse works and why the Moon sometimes covers only part of the Sun. Give three examples of things an observer can notice.")
    set_tests_properties(xe_qwen35_verify_columns PROPERTIES ENVIRONMENT "TF_CHECK_COLUMNS=1"
        PASS_REGULAR_EXPRESSION "Verified all 36 output positions" FAIL_REGULAR_EXPRESSION "tfactory:")
    add_test(NAME xe_qwen35_batch COMMAND tfactory --model "$ENV{HOME}/models/Qwen3.5-0.8B-Q8_0.gguf" --tokens 12
        "What is the capital of France? Answer in one word."
        "What is the capital of Japan? Answer in one word.")
    set_tests_properties(xe_qwen35_batch PROPERTIES
        PASS_REGULAR_EXPRESSION "\\[1\\] .*Paris.*\\[2\\] .*Tokyo"
        FAIL_REGULAR_EXPRESSION "tfactory:")
endif()
