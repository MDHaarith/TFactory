# Specialize the installed llama.cpp Vulkan backend while reusing its already
# compiled SPIR-V and companion objects. Keep the system llama.cpp tree intact.
find_package(Vulkan REQUIRED)
set(vk_src "${LLAMA_DIR}/ggml/src/ggml-vulkan")
set(LLAMA_VULKAN_BUILD_DIR "${LLAMA_DIR}/build" CACHE PATH "llama.cpp build with compiled Vulkan shaders")
set(vk_build "${LLAMA_VULKAN_BUILD_DIR}/ggml/src/ggml-vulkan")
set(vk_objects "${vk_build}/CMakeFiles/ggml-vulkan.dir")
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS
    "${vk_src}/ggml-vulkan.cpp" "${vk_objects}/flags.make"
    "${CMAKE_CURRENT_SOURCE_DIR}/xe_decode.cmake" "${CMAKE_CURRENT_SOURCE_DIR}/xe_qwen4.cmake")
file(READ "${vk_src}/ggml-vulkan.cpp" backend)
set(upstream "if (m <= 8192 && k >= 1024) {")
string(FIND "${backend}" "${upstream}" position)
if(position EQUAL -1)
    message(FATAL_ERROR "Expected llama.cpp b13156 Vulkan workgroup selection")
endif()
# Change only the non-MoE matrix-vector path. The 1024-wide projections
# use a single subgroup to avoid cross-subgroup reductions on Tiger Lake.
string(SUBSTRING "${backend}" 0 ${position} prefix)
string(LENGTH "${upstream}" length)
math(EXPR suffix_start "${position} + ${length}")
string(SUBSTRING "${backend}" ${suffix_start} -1 suffix)
set(tuned [=[const bool compact = ctx->device->vendor_id == VK_VENDOR_ID_INTEL &&
                a_type == GGML_TYPE_Q4_0 && k == 1024 && num_cols == 1 &&
                std::getenv("TFACTORY_STOCK") == nullptr;
            if (!compact && m <= 8192 && k >= 1024) {]=])
set(backend "${prefix}${tuned}${suffix}")
include(xe_decode.cmake)
include(xe_qwen4.cmake)
file(CONFIGURE OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/xe-vulkan.cpp"
     CONTENT "@backend@" @ONLY)

file(STRINGS "${vk_objects}/flags.make" definitions REGEX "^CXX_DEFINES = ")
string(REPLACE "CXX_DEFINES = " "" definitions "${definitions}")
separate_arguments(definitions UNIX_COMMAND "${definitions}")
file(GLOB companions CONFIGURE_DEPENDS "${vk_objects}/*.cpp.o")
list(REMOVE_ITEM companions "${vk_objects}/ggml-vulkan.cpp.o")
if(NOT companions OR NOT definitions)
    message(FATAL_ERROR "Build llama.cpp b13156 with Unix Makefiles and GGML_VULKAN=ON first")
endif()
find_program(GLSLC glslc REQUIRED)
foreach(kernel xe_q8 xe_swiglu xe_qkv xe_rms_q8 xe_fa_decode xe_fa_reduce xe_l2_norm xe_gdn_norm_q8 xe_sigmoid_mul_q8 xe_ssm_gate xe_gdn xe_gdn_conv_silu xe_topk_shortlist xe_gdn_conv_silu_replay xe_fa_decode_256 xe_fa_reduce_256 xe_fa_prefill_256 xe_gdn_store xe_argmax xe_lm_topk xe_lm_topk_merge)
    set(shader "${CMAKE_CURRENT_SOURCE_DIR}/${kernel}.comp")
    add_custom_command(OUTPUT ${kernel}.inc
        COMMAND "${GLSLC}" -O --target-env=vulkan1.2 -mfmt=num
                "${shader}" -o ${kernel}.inc
        DEPENDS "${shader}" VERBATIM)
endforeach()
add_library(xe_vulkan SHARED "${CMAKE_CURRENT_BINARY_DIR}/xe-vulkan.cpp" ${companions}
    xe_decode.cpp xe_q8.inc xe_swiglu.inc xe_qkv.inc xe_rms_q8.inc xe_fa_decode.inc xe_fa_reduce.inc
    xe_l2_norm.inc xe_gdn_norm_q8.inc xe_sigmoid_mul_q8.inc xe_ssm_gate.inc xe_gdn.inc xe_gdn_conv_silu.inc xe_topk_shortlist.inc xe_gdn_conv_silu_replay.inc xe_fa_decode_256.inc xe_fa_reduce_256.inc xe_fa_prefill_256.inc xe_gdn_store.inc xe_argmax.inc xe_lm_topk.inc xe_lm_topk_merge.inc)
foreach(bits 2 3 4 6)
    set(shader "${CMAKE_CURRENT_SOURCE_DIR}/xe_qwen4.comp")
    set(output "xe_qwen4_q${bits}.inc")
    add_custom_command(OUTPUT "${output}"
        COMMAND "${GLSLC}" -O --target-env=vulkan1.2 -mfmt=num -DQ_BITS=${bits}
                "${shader}" -o "${output}"
        DEPENDS "${shader}" VERBATIM)
    target_sources(xe_vulkan PRIVATE "${output}")
endforeach()
target_include_directories(xe_vulkan PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}" "${CMAKE_CURRENT_BINARY_DIR}")
set_target_properties(xe_vulkan PROPERTIES OUTPUT_NAME ggml-vulkan SOVERSION 1
    LIBRARY_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/xe" CXX_VISIBILITY_PRESET hidden
    VISIBILITY_INLINES_HIDDEN YES)
target_compile_features(xe_vulkan PRIVATE cxx_std_17)
target_compile_options(xe_vulkan PRIVATE ${definitions})
target_compile_definitions(xe_vulkan PRIVATE GGML_BACKEND_DL)
target_include_directories(xe_vulkan PRIVATE "${vk_src}" "${vk_src}/.." "${vk_build}" "${LLAMA_DIR}/ggml/include")
target_link_libraries(xe_vulkan PRIVATE "${GGML_BASE}" Vulkan::Vulkan)
