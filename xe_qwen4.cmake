xe_edit([=[#include "xe_decode.hpp"]=] [=[#include "xe_decode.hpp"
#include "xe_qwen4.hpp"]=])

xe_edit([=[    static constexpr uint32_t mul_mat_vec_id_num_bindings = 6;]=]
[=[    static constexpr uint32_t mul_mat_vec_id_num_bindings = 6;
    if (device->architecture == vk_device_architecture::INTEL_XE1 &&
        xe_supported(device) && std::getenv("TF_XE_NO_QWEN4") == nullptr) {
        ggml_vk_create_pipeline(device, xe_qwen4_pipeline(device, XE_QWEN4_HEAD),
            "xe_qwen4_head_q6", sizeof(xe_qwen4_q6), xe_qwen4_q6, "main", mul_mat_vec_num_bindings,
            sizeof(vk_mat_vec_push_constants), {4, 1, 1}, {}, 1, true, true, 16);
        if (std::getenv("TF_XE_QWEN4_GDN") != nullptr) {
            ggml_vk_create_pipeline(device, xe_qwen4_pipeline(device, XE_QWEN4_GDN),
                "xe_qwen4_gdn_q4", sizeof(xe_qwen4_q4), xe_qwen4_q4, "main", mul_mat_vec_num_bindings,
                sizeof(vk_mat_vec_push_constants), {4, 1, 1}, {}, 1, true, true, 16);
        }
        // Experiment: the Q3_K path changes activation precision at K=512.
        if (std::getenv("TF_XE_QWEN4_EXPERTS") != nullptr) {
            ggml_vk_create_pipeline(device, xe_qwen4_pipeline(device, XE_QWEN4_GATE_UP),
                "xe_qwen4_expert_q2", sizeof(xe_qwen4_q2), xe_qwen4_q2, "main", mul_mat_vec_id_num_bindings,
                sizeof(vk_mat_vec_id_push_constants), {4, 1, 1}, {}, 1, true, true, 16);
            ggml_vk_create_pipeline(device, xe_qwen4_pipeline(device, XE_QWEN4_DOWN),
                "xe_qwen4_expert_q3", sizeof(xe_qwen4_q3), xe_qwen4_q3, "main", mul_mat_vec_id_num_bindings,
                sizeof(vk_mat_vec_id_push_constants), {4, 1, 1}, {}, 1, true, true, 16);
        }
    }]=])

# Use the stock Q8_1 staging, fused descriptors and push constants.
xe_edit([=[    ggml_pipeline_request_descriptor_sets(ctx, dmmv, CEIL_DIV(ne12 * ne13, ctx->device->properties.limits.maxComputeWorkGroupCount[1]));]=]
[=[    if (const auto & gdn = xe_qwen4_pipeline(ctx->device, XE_QWEN4_GDN);
        gdn && quantize_y && !swap_inputs && !batch_n && ne11 == 1 &&
        ne02 == 1 && ne03 == 1 && ne12 == 1 && ne13 == 1 &&
        src0->type == GGML_TYPE_Q4_K && ne00 == 2048 && ne01 == 12288 &&
        ggml_is_contiguous(src0) && ggml_is_contiguous(dst) &&
        (fusion_flags & ~3u) == 0 &&
        ggml_nbytes(src0) <= ctx->device->properties.limits.maxStorageBufferRange &&
        CEIL_DIV(ne01, gdn->wg_denoms[0]) <= max_groups_x) {
        dmmv = gdn;
        groups_x = ne01;
        groups_z = 1;
        xe_qwen4_trace(XE_QWEN4_GDN, gdn);
    }
    if (const auto & head = xe_qwen4_pipeline(ctx->device, XE_QWEN4_HEAD);
        head && quantize_y && !swap_inputs && !batch_n &&
        ne02 == 1 && ne03 == 1 && ne12 == 1 && ne13 == 1 &&
        src0->type == GGML_TYPE_Q6_K && ne00 == 2048 && ne01 == 248320 &&
        ggml_is_contiguous(src0) && ggml_is_contiguous(dst) &&
        ggml_nbytes(src0) <= ctx->device->properties.limits.maxStorageBufferRange &&
        CEIL_DIV(ne01, head->wg_denoms[0]) <= max_groups_x) {
        dmmv = head;
        groups_x = ne01;
        groups_z = 1;
        xe_qwen4_trace(XE_QWEN4_HEAD, head);
    }
    ggml_pipeline_request_descriptor_sets(ctx, dmmv, CEIL_DIV(ne12 * ne13, ctx->device->properties.limits.maxComputeWorkGroupCount[1]));]=])

xe_edit([=[    bool quantize_y = ctx->device->integer_dot_signed && src1->type == GGML_TYPE_F32 && ggml_is_contiguous(src1) && !y_non_contig && (ne11 * ne10) % 4 == 0 && ggml_vk_src1_prec_allows_q8(dst) && ggml_vk_should_use_mmvq(ctx->device, ne01, ne12, ne10, src0->type);]=]
[=[    const bool can_quantize_y = ctx->device->integer_dot_signed && src1->type == GGML_TYPE_F32 &&
        ggml_is_contiguous(src1) && !y_non_contig && (ne11 * ne10) % 4 == 0 && ggml_vk_src1_prec_allows_q8(dst);
    bool quantize_y = can_quantize_y && ggml_vk_should_use_mmvq(ctx->device, ne01, ne12, ne10, src0->type);]=])

xe_edit([=[    vk_pipeline dmmv = quantize_y ? ggml_vk_get_dequantize_mul_mat_vec_id(ctx, src0->type, GGML_TYPE_Q8_1, ne20, ne00) : nullptr;]=]
[=[    vk_pipeline dmmv = quantize_y ? ggml_vk_get_dequantize_mul_mat_vec_id(ctx, src0->type, GGML_TYPE_Q8_1, ne20, ne00) : nullptr;
    // Stock selects the float-activation kernel at K=512. The Xe down
    // projection uses Q8_1 when precision and the runtime MMVQ mode permit it.
    if (can_quantize_y && ctx->device->mmvq_mode != -1 &&
        nei0 == 8 && nei1 == 1 && ne12 == 1 && (ne11 == 1 || ne11 == nei0) &&
        ids->nb[0] == sizeof(int32_t) && ggml_is_contiguous(src0) && ggml_is_contiguous(dst) &&
        src0->ne[2] == 256 && src0->ne[3] == 1 &&
        ggml_nbytes(src0) <= ctx->device->properties.limits.maxStorageBufferRange) {
        const bool gate_up = src0->type == GGML_TYPE_Q2_K && ne00 == 2048 && ne01 == 512;
        const bool down = src0->type == GGML_TYPE_Q3_K && ne00 == 512 && ne01 == 2048;
        const auto slot = gate_up ? XE_QWEN4_GATE_UP : XE_QWEN4_DOWN;
        if (const auto & expert = xe_qwen4_pipeline(ctx->device, slot); (gate_up || down) && expert) {
            dmmv = expert;
            quantize_y = true;
            xe_qwen4_trace(slot, expert);
        }
    }]=])

# Identify the stock Q4_K projection path without changing its dispatch.
xe_edit([=[    vk_subbuffer xe_y_q8 {};
    const bool xe_y_hit = fast_q8 && xe_act_lookup(ctx, src1, xe_y_q8);]=]
[=[    if (src0->type == GGML_TYPE_Q4_K && ne00 == 2048 && ne01 == 12288 && ne11 == 1 &&
        ctx->device->architecture == vk_device_architecture::INTEL_XE1 && std::getenv("TF_XE_TRACE")) {
        static std::once_flag seen;
        std::call_once(seen, [&] {
            GGML_LOG_INFO("Xe Qwen4: Q4_K GDN projection uses %s (%s activations)\n",
                          dmmv->name.c_str(), quantize_y ? "Q8_1" : ggml_type_name(y_kernel_type));
        });
    }
    vk_subbuffer xe_y_q8 {};
    const bool xe_y_hit = fast_q8 && xe_act_lookup(ctx, src1, xe_y_q8);]=])
