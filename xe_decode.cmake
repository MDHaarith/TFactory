# b13156 uses only subgroup MMVQ on Intel. Use the spare large slots for
# single-vector Q8 decode (index 0) and paired feed-forward projections (1).
function(xe_edit anchor replacement)
    string(FIND "${backend}" "${anchor}" found)
    if(found EQUAL -1)
        message(FATAL_ERROR "Unexpected llama.cpp Vulkan source: ${anchor}")
    endif()
    string(LENGTH "${anchor}" length)
    math(EXPR end "${found} + ${length}")
    string(SUBSTRING "${backend}" 0 ${found} before)
    string(SUBSTRING "${backend}" ${end} -1 after)
    set(backend "${before}${replacement}${after}" PARENT_SCOPE)
endfunction()

xe_edit([=[#include "ggml-vulkan-common.h"]=] [=[#include "xe_decode.hpp"
#include <unordered_set>
// Unused integer slots in the pinned MMVQ table hold the 2-4 column pipelines.
static constexpr ggml_type xe_slots[] = {GGML_TYPE_Q8_0, GGML_TYPE_I8, GGML_TYPE_I16, GGML_TYPE_I32, GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_I64, GGML_TYPE_F64};
static const bool g_xe_no_fusion_cm     = std::getenv("TF_NO_FUSION") != nullptr;
static const bool g_xe_no_rec_fusion_cm = std::getenv("TF_NO_RECURRENT_FUSION") != nullptr;
static const bool g_xe_trace_cm         = std::getenv("TF_XE_TRACE") != nullptr;
static const bool g_xe_no_sync_cache_cm = std::getenv("TF_XE_NO_SYNC_CACHE") != nullptr;
static const bool g_xe_no_fast_sync_cm  = std::getenv("TF_XE_NO_FAST_SYNC") != nullptr;]=])
xe_edit([=[size_t ggml_vk_tensor_buffer_offset(const ggml_backend_vk_context * ctx, const ggml_tensor * t) {
    // vk_tensor_offset() is relative to vk_ptr_base, but mapped host tensors need an offset relative to their Vulkan buffer.
    if (ctx->device->uma) {]=]
[=[size_t ggml_vk_tensor_buffer_offset(const ggml_backend_vk_context * ctx, const ggml_tensor * t) {
    // vk_tensor_offset() is relative to vk_ptr_base, but mapped host tensors need an offset relative to their Vulkan buffer.
    if (ctx->device->uma && (!t->buffer || t->buffer->buft != &ctx->device->buffer_type)) {]=])
xe_edit([=[vk_subbuffer ggml_vk_tensor_subbuffer(
    const ggml_backend_vk_context * ctx, const ggml_tensor * tensor, bool allow_misalign) {

    vk_buffer buffer = nullptr;
    size_t offset = 0;
    if (ctx->device->uma) {]=]
[=[vk_subbuffer ggml_vk_tensor_subbuffer(
    const ggml_backend_vk_context * ctx, const ggml_tensor * tensor, bool allow_misalign) {

    vk_buffer buffer = nullptr;
    size_t offset = 0;
    if (ctx->device->uma && tensor->buffer->buft != &ctx->device->buffer_type) {]=])
xe_edit("ctx = new ggml_backend_vk_context;" "ctx = new XeContext;")
xe_edit([=[    ggml_vk_cleanup(ctx);

    delete ctx;]=] [=[    ggml_vk_cleanup(ctx);

    if (const auto& counters = static_cast<XeContext*>(ctx)->prune_counters) {
        const auto* p = static_cast<const uint32_t*>(counters->ptr);
        fprintf(stderr, "XE_BLOCKS early=%u/%u late=%u/%u shared_skipped=%u/%u\n",
            p[0],p[1],p[2],p[3],p[4],p[5]);
    }
    delete static_cast<XeContext*>(ctx);]=])
xe_edit([=[                    const uint32_t rows = use_four_rows]=] [=[                    if (i == 0 && shader.type == GGML_TYPE_Q8_0 && w == DMMV_WG_SIZE_LARGE && xe_supported(device)) {
                        ggml_vk_create_pipeline(device, device->pipeline_dequant_mul_mat_vec_q8_1_f32[w][shader.type][0],
                            "xe_q8_decode", xe_shader_size, xe_shader, "main", mul_mat_vec_num_bindings,
                            sizeof(vk_mat_vec_push_constants), {2, 1, 1}, {128, 0}, 1, true, true, 16);
                        ggml_vk_create_pipeline(device, device->pipeline_dequant_mul_mat_vec_q8_1_f32[w][shader.type][1],
                            "xe_q8_swiglu", xe_swiglu_shader_size, xe_swiglu_shader, "main", mul_mat_vec_num_bindings,
                            sizeof(vk_mat_vec_push_constants), {32, 1, 1}, {1u}, 1, true, true, 16);
                        ggml_vk_create_pipeline(device, device->pipeline_dequant_mul_mat_vec_q8_1_f32[w][shader.type][2],
                            "xe_q8_lmhead", xe_shader_size, xe_shader, "main", mul_mat_vec_num_bindings,
                            sizeof(vk_mat_vec_push_constants), {8, 1, 1}, {128, 1}, 1, true, true, 16);
                        ggml_vk_create_pipeline(device, device->pipeline_dequant_mul_mat_vec_q8_1_f32[w][shader.type][3],
                            "xe_qkv_decode", xe_qkv_shader_size, xe_qkv_shader, "main", mul_mat_vec_num_bindings,
                            sizeof(vk_mat_vec_push_constants), {8, 1, 1}, {128}, 1, true, true, 16);
                        ggml_vk_create_pipeline(device, device->pipeline_dequant_mul_mat_vec_q8_1_f32[w][shader.type][4],
                            "xe_rms_q8", xe_rms_q8_shader_size, xe_rms_q8_shader, "main", 4,
                            16, {1, 1, 1}, {}, 1, true, true, 16);
                        ggml_vk_create_pipeline(device, device->pipeline_dequant_mul_mat_vec_q8_1_f32[w][shader.type][5],
                            "xe_fa_decode", xe_fa_decode_shader_size, xe_fa_decode_shader, "main", 7,
                            sizeof(vk_xe_fa_decode_pc), {1, 1, 1}, {}, 1, true, true, 16);
                        ggml_vk_create_pipeline(device, device->pipeline_dequant_mul_mat_vec_q8_1_f32[w][shader.type][6],
                            "xe_l2_norm", xe_l2_norm_shader_size, xe_l2_norm_shader, "main", 2,
                            sizeof(vk_xe_l2_norm_pc), {1, 1, 1}, {}, 1, true, true, 16);
                        ggml_vk_create_pipeline(device, device->pipeline_dequant_mul_mat_vec_q8_1_f32[w][shader.type][7],
                            "xe_fa_reduce", xe_fa_reduce_shader_size, xe_fa_reduce_shader, "main", 3,
                            sizeof(vk_xe_fa_decode_pc), {1, 1, 1}, {}, 1, true, true, 16);
                        ggml_vk_create_pipeline(device, device->pipeline_dequant_mul_mat_vec_q8_1_f32[w][GGML_TYPE_Q8_1][0],
                            "xe_gdn_norm_q8", xe_gdn_norm_q8_shader_size, xe_gdn_norm_q8_shader, "main", 5,
                            24, {1, 1, 1}, {}, 1, true, true, 16);
                        ggml_vk_create_pipeline(device, device->pipeline_dequant_mul_mat_vec_q8_1_f32[w][GGML_TYPE_Q8_1][1],
                            "xe_sigmoid_mul_q8", xe_sigmoid_mul_q8_shader_size, xe_sigmoid_mul_q8_shader, "main", 4,
                            16, {1, 1, 1}, {}, 1, true, true, 16);
                        ggml_vk_create_pipeline(device, device->pipeline_dequant_mul_mat_vec_q8_1_f32[w][GGML_TYPE_Q8_1][2],
                            "xe_ssm_gate", xe_ssm_gate_shader_size, xe_ssm_gate_shader, "main", 6,
                            36, {1, 1, 1}, {}, 1, true, true, 16);
                        ggml_vk_create_pipeline(device, device->pipeline_dequant_mul_mat_vec_q8_1_f32[w][GGML_TYPE_Q8_1][3],
                            "xe_gdn", xe_gdn_shader_size, xe_gdn_shader, "main", 12,
                            128, {1, 1, 1}, {}, 1, true, true, 16);
                        ggml_vk_create_pipeline(device, device->pipeline_dequant_mul_mat_vec_q8_1_f32[w][GGML_TYPE_Q8_1][4],
                            "xe_gdn_conv_silu", xe_gdn_conv_silu_shader_size, xe_gdn_conv_silu_shader, "main", 5,
                            40, {128, 1, 1}, {}, 1, true, true, 16);
                        ggml_vk_create_pipeline(device, device->pipeline_dequant_mul_mat_vec_q8_1_f32[w][GGML_TYPE_Q8_1][5],
                            "xe_topk_shortlist", xe_topk_shortlist_shader_size, xe_topk_shortlist_shader, "main", 2,
                            20, {1, 1, 1}, {}, 1, true, true, 16);
                        ggml_vk_create_pipeline(device, device->pipeline_dequant_mul_mat_vec_q8_1_f32[w][GGML_TYPE_Q8_1][6],
                            "xe_gdn_conv_silu_replay", xe_gdn_conv_silu_replay_shader_size, xe_gdn_conv_silu_replay_shader, "main", 5,
                            40, {128, 1, 1}, {}, 1, true, true, 16);
                        ggml_vk_create_pipeline(device, device->pipeline_dequant_mul_mat_vec_q8_1_f32[w][GGML_TYPE_Q8_1][7],
                            "xe_fa_reduce_256", xe_fa_reduce_256_shader_size, xe_fa_reduce_256_shader, "main", 3,
                            68, {1, 1, 1}, {}, 1, true, true, 32);
                        ggml_vk_create_pipeline(device, device->pipeline_dequant_mul_mat_vec_q8_1_f32[w][GGML_TYPE_Q8_K][7],
                            "xe_fa_prefill_256", xe_fa_prefill_256_shader_size, xe_fa_prefill_256_shader, "main", 8,
                            80, {1, 1, 1}, {}, 1, true, true, 16);
                        for (uint32_t nt = 1; nt <= 8; ++nt) {
                            const uint32_t wg_sz = (nt == 1u) ? 128u : (nt * 64u);
                            const uint32_t sg_sz = (nt == 1u) ? 32u : 16u;
                            auto & fa_slot = (nt <= 4u)
                                ? device->pipeline_dequant_mul_mat_vec_q8_1_f32[w][GGML_TYPE_Q8_K][nt - 1]
                                : device->pipeline_dequant_mul_mat_vec_q8_1_f32[w][GGML_TYPE_I32][nt - 1];
                            ggml_vk_create_pipeline(device, fa_slot,
                                ("xe_fa_decode_256_n" + std::to_string(nt)).c_str(),
                                xe_fa_decode_256_shader_size, xe_fa_decode_256_shader, "main", 8,
                                72, {1, 1, 1}, {nt, wg_sz}, 1, true, true, sg_sz);
                        }
                        ggml_vk_create_pipeline(device, device->pipeline_dequant_mul_mat_vec_q8_1_f32[w][GGML_TYPE_Q8_K][4],
                            "xe_gdn_store", xe_gdn_store_shader_size, xe_gdn_store_shader, "main", 8,
                            64, {1, 1, 1}, {}, 1, true, true, 16);
                        ggml_vk_create_pipeline(device, device->pipeline_dequant_mul_mat_vec_q8_1_f32[w][GGML_TYPE_Q8_K][5],
                            "xe_argmax_s0", xe_argmax_shader_size, xe_argmax_shader, "main", 4,
                            16, {1, 1, 1}, {0u}, 1, true, true, 32);
                        ggml_vk_create_pipeline(device, device->pipeline_dequant_mul_mat_vec_q8_1_f32[w][GGML_TYPE_Q8_K][6],
                            "xe_argmax_s1", xe_argmax_shader_size, xe_argmax_shader, "main", 4,
                            16, {1, 1, 1}, {1u}, 1, true, true, 32);
                        static const uint32_t xe_slm_stride = []() {
                            const char * s = std::getenv("TF_XE_SLM_STRIDE");
                            if (!s) return 72u;
                            int v = std::atoi(s);
                            return (v >= 72 && v <= 96) ? uint32_t(v) : 72u;
                        }();
                        for (uint32_t n = 1; n <= 8; ++n) {
                            const uint32_t kp_rows = (n >= 5) ? 4u : 8u;
                            const uint32_t kp_wg   = (n >= 5) ? 64u : 128u;
                            ggml_vk_create_pipeline(device, device->pipeline_dequant_mul_mat_vec_q8_1_f32[w][GGML_TYPE_BF16][n - 1],
                                ("xe_head_al_n" + std::to_string(n)).c_str(),
                                xe_shader_size, xe_shader, "main", mul_mat_vec_num_bindings,
                                sizeof(vk_mat_vec_push_constants), {kp_rows, 1, 1}, {kp_wg, 1u, n, 1u, xe_slm_stride, 1u}, 1, true, true, 16);
                        }
                        static const bool xe_k2048_4row = std::getenv("TF_XE_K2048_4ROW") != nullptr;
                        static const uint32_t xe_prune = [] {
                            if (std::getenv("TF_XE_PRUNE_PAIR") || std::getenv("TF_XE_PRUNE_GDN_ATTN")) return 501u;
                            const char * s = std::getenv("TF_XE_PRUNE_PERMILLE");
                            if (!s || !*s) return 0u;
                            char * end = nullptr;
                            const auto v = std::strtoul(s, &end, 10);
                            return !*end && v <= 500 ? uint32_t(v) : 0u;
                        }();
                        for (uint32_t n = 1; n <= 8; ++n) {
                            const uint32_t k2_wg   = xe_k2048_4row ? 128u : 64u;
                            const uint32_t k2_rows = xe_k2048_4row ? 4u : 2u;
                            const uint32_t k2_grps = xe_k2048_4row ? 2u : 1u;
                            ggml_vk_create_pipeline(device, device->pipeline_dequant_mul_mat_vec_q8_1_f32[DMMV_WG_SIZE_SUBGROUP][GGML_TYPE_BF16][n - 1],
                                ("xe_q8_k2048_n" + std::to_string(n)).c_str(),
                                xe_shader_size, xe_shader, "main", mul_mat_vec_num_bindings,
                                sizeof(vk_mat_vec_push_constants), {k2_rows, 1, 1}, {k2_wg, 0u, n, 0u, 72u, k2_grps}, 1, true, true, 16);
                            ggml_vk_create_pipeline(device, device->pipeline_dequant_mul_mat_vec_q8_1_f32[DMMV_WG_SIZE_SUBGROUP][GGML_TYPE_I8][n - 1],
                                ("xe_q8_k3584_n" + std::to_string(n)).c_str(),
                                xe_shader_size, xe_shader, "main", mul_mat_vec_num_bindings,
                                sizeof(vk_mat_vec_push_constants), {2, 1, 1}, {112u, 0u, n, 0u, 72u, 1u, xe_prune}, 1, true, true, 16);
                        }
                        for (uint32_t n = 1; n <= 4; ++n) {
                            ggml_vk_create_pipeline(device, device->pipeline_dequant_mul_mat_vec_q8_1_f32[w][GGML_TYPE_I8][3 + n],
                                ("xe_lm_topk_n" + std::to_string(n)).c_str(),
                                xe_lm_topk_shader_size, xe_lm_topk_shader, "main", 3,
                                sizeof(vk_mat_vec_push_constants), {1, 1, 1}, {n}, 1, true, true, 16);
                        }
                        ggml_vk_create_pipeline(device, device->pipeline_dequant_mul_mat_vec_q8_1_f32[w][GGML_TYPE_I16][4],
                            "xe_lm_topk_merge", xe_lm_topk_merge_shader_size, xe_lm_topk_merge_shader, "main", 2,
                            8, {1, 1, 1}, {}, 1, true, true, 16);
                        static const bool xe_keep_kp4 = std::getenv("TF_XE_KP4_N56") != nullptr;
                        for (uint32_t n = 2; n <= 8; ++n) {
                            auto & slots = device->pipeline_dequant_mul_mat_vec_q8_1_f32[w][xe_slots[n-1]];
                            const auto suffix = std::to_string(n);
                            const uint32_t kp_lim = xe_keep_kp4 ? 5u : 7u;
                            const uint32_t kp_rows = (n >= kp_lim) ? 4u : 8u;
                            const uint32_t kp_wg   = (n >= kp_lim) ? 64u : 128u;
                            ggml_vk_create_pipeline(device, slots[0], ("xe_q8_verify_" + suffix).c_str(),
                                xe_shader_size, xe_shader, "main", mul_mat_vec_num_bindings,
                                sizeof(vk_mat_vec_push_constants), {2,1,1}, {128,0,n,0u,xe_slm_stride}, 1,true,true,16);
                            ggml_vk_create_pipeline(device, slots[1], ("xe_swiglu_verify_" + suffix).c_str(),
                                xe_swiglu_shader_size, xe_swiglu_shader, "main", mul_mat_vec_num_bindings,
                                sizeof(vk_mat_vec_push_constants), {32,1,1}, {n}, 1,true,true,16);
                            ggml_vk_create_pipeline(device, slots[2], ("xe_head_verify_" + suffix).c_str(),
                                xe_shader_size, xe_shader, "main", mul_mat_vec_num_bindings,
                                sizeof(vk_mat_vec_push_constants), {kp_rows,1,1}, {kp_wg,1,n,0u,xe_slm_stride}, 1,true,true,16);
                            ggml_vk_create_pipeline(device, slots[3], ("xe_qkv_verify_" + suffix).c_str(),
                                xe_qkv_shader_size, xe_qkv_shader, "main", mul_mat_vec_num_bindings,
                                sizeof(vk_mat_vec_push_constants), {kp_rows,1,1}, {kp_wg,n}, 1,true,true,16);
                        }
                        continue;
                    }
                    if (i >= 1 && i <= 7 && shader.type == GGML_TYPE_Q8_0 && w == DMMV_WG_SIZE_LARGE && xe_supported(device)) {
                        continue;
                    }
                    const uint32_t rows = use_four_rows]=])
xe_edit([=[    // Check for mmq first
    vk_pipeline dmmv = quantize_y ? ggml_vk_get_dequantize_mul_mat_vec(]=]
[=[    const bool fast_q8 = !swap_inputs && !x_non_contig && !y_non_contig &&
                         xe_decode_matrix(ctx, src0, src1);
    if (fast_q8) quantize_y = true;
    vk_pipeline dmmv = quantize_y ? ggml_vk_get_dequantize_mul_mat_vec(]=])
xe_edit([=[    vk_pipeline to_q8_1 = nullptr;

    if (dmmv == nullptr)]=]
[=[    const bool xe_glu = fast_q8 && ctx->num_additional_fused_ops == 2 &&
        cgraph->nodes[node_idx + 2]->op == GGML_OP_GLU;
    const bool xe_qkv = fast_q8 && ctx->num_additional_fused_ops == 2 &&
        cgraph->nodes[node_idx + 1]->op == GGML_OP_MUL_MAT &&
        cgraph->nodes[node_idx + 2]->op == GGML_OP_MUL_MAT;
    if (fast_q8) {
        static const bool xe_no_opt_k = std::getenv("TF_XE_NO_OPT_K") != nullptr;
        if (!xe_glu && !xe_qkv && xe_use_lm_align(src0)) {
            dmmv = ctx->device->pipeline_dequant_mul_mat_vec_q8_1_f32[DMMV_WG_SIZE_LARGE][GGML_TYPE_BF16][ne11 - 1];
        } else if (!xe_glu && !xe_qkv && !xe_no_opt_k && (ne00 == 2048 || ne00 == 3584) && ne01 < 8192) {
            if (ne00 == 3584 && std::getenv("TF_XE_PRUNE_PERMILLE")) {
                static std::once_flag notify;
                std::call_once(notify, [] {
                    GGML_LOG_INFO("Xe: active FFN pruning pipeline (K=3584), threshold per mille: %s\n",
                                  std::getenv("TF_XE_PRUNE_PERMILLE"));
                });
            }
            dmmv = ctx->device->pipeline_dequant_mul_mat_vec_q8_1_f32[DMMV_WG_SIZE_SUBGROUP]
                [ne00 == 2048 ? GGML_TYPE_BF16 : GGML_TYPE_I8][ne11 - 1];
        } else {
            uint32_t xe_idx = 0;
            if (xe_glu) xe_idx = 1;
            else if (xe_qkv) xe_idx = 3;
            else if (ne01 >= 8192) xe_idx = 2;
            dmmv = ctx->device->pipeline_dequant_mul_mat_vec_q8_1_f32[DMMV_WG_SIZE_LARGE][xe_slots[ne11 - 1]][xe_idx];
        }
    }
    vk_pipeline to_q8_1 = nullptr;

    if (dmmv == nullptr)]=])
xe_edit([=[    GGML_ASSERT(dmmv != nullptr);

    const uint64_t x_ne = ggml_nelements(src0);]=]
[=[    GGML_ASSERT(dmmv != nullptr);

    vk_subbuffer xe_y_q8 {};
    const bool xe_y_hit = fast_q8 && xe_act_lookup(ctx, src1, xe_y_q8);
    const bool xe_need_q8 = quantize_y && !xe_y_hit;
    const uint64_t x_ne = ggml_nelements(src0);]=])
xe_edit([=[        if ((qy_needs_dequant || quantize_y) && ctx->prealloc_size_y < y_sz) {
            ctx->prealloc_size_y = y_sz;
            ggml_vk_preallocate_buffers(ctx, subctx);
        }

        // Request descriptor sets
        if (qx_needs_dequant) {
            ggml_pipeline_request_descriptor_sets(ctx, to_fp16_vk_0, 1);
        }
        if (qy_needs_dequant) {
            ggml_pipeline_request_descriptor_sets(ctx, to_fp16_vk_1, 1);
        }
        if (quantize_y) {
            ggml_pipeline_request_descriptor_sets(ctx, to_q8_1, 1);
        }
    }

    vk_subbuffer d_D = ggml_vk_tensor_subbuffer(ctx, cgraph->nodes[node_idx + ctx->num_additional_fused_ops]);
    vk_subbuffer d_Qx = ggml_vk_tensor_subbuffer(ctx, src0);
    vk_subbuffer d_Qy = ggml_vk_tensor_subbuffer(ctx, src1);
    vk_subbuffer d_X, d_Y;

    if (qx_needs_dequant) {
        d_X = { ctx->prealloc_x, 0, ctx->prealloc_x->size };
    } else {
        d_X = d_Qx;
        GGML_ASSERT(qx_sz == x_sz);
    }
    if (qy_needs_dequant || quantize_y) {
        d_Y = { ctx->prealloc_y, 0, ctx->prealloc_y->size };
    } else {
        d_Y = d_Qy;
    }

    if (x_non_contig) {
        if (ctx->prealloc_x_need_sync) {
            ggml_vk_sync_buffers(ctx, subctx);
        }

        GGML_ASSERT(x_sz == ggml_vk_align_size(ggml_type_size(src0->type) * x_ne, ctx->device->properties.limits.minStorageBufferOffsetAlignment));
        ggml_vk_cpy_to_contiguous(ctx, subctx, to_fp16_vk_0, src0, d_Qx, d_X);
    }
    if (y_non_contig) {
        GGML_ASSERT(y_sz == ggml_type_size(y_kernel_type) * y_ne);
        if (ctx->prealloc_y_last_pipeline_used != to_fp16_vk_1.get() ||
            ctx->prealloc_y_last_tensor_used != src1 ||
            ctx->prealloc_y_last_k_padded) {
            if (ctx->prealloc_y_need_sync) {
                ggml_vk_sync_buffers(ctx, subctx);
            }
            ggml_vk_cpy_to_contiguous(ctx, subctx, to_fp16_vk_1, src1, d_Qy, d_Y);
            ctx->prealloc_y_last_pipeline_used = to_fp16_vk_1.get();
            ctx->prealloc_y_last_tensor_used = src1;
            ctx->prealloc_y_last_k_padded = false;
        }
    }
    if (quantize_y) {
        if (ctx->prealloc_y_last_pipeline_used != to_q8_1.get() ||
            ctx->prealloc_y_last_tensor_used != src1 ||
            ctx->prealloc_y_last_k_padded) {
            if (ctx->prealloc_y_need_sync) {
                ggml_vk_sync_buffers(ctx, subctx);
            }
            ggml_vk_quantize_q8_1(ctx, subctx, d_Qy, d_Y, y_ne);
            ctx->prealloc_y_last_pipeline_used = to_q8_1.get();
            ctx->prealloc_y_last_tensor_used = src1;
            ctx->prealloc_y_last_k_padded = false;
        }
    }]=]
[=[        if ((qy_needs_dequant || xe_need_q8) && ctx->prealloc_size_y < y_sz) {
            ctx->prealloc_size_y = y_sz;
            ggml_vk_preallocate_buffers(ctx, subctx);
        }

        // Request descriptor sets
        if (qx_needs_dequant) {
            ggml_pipeline_request_descriptor_sets(ctx, to_fp16_vk_0, 1);
        }
        if (qy_needs_dequant) {
            ggml_pipeline_request_descriptor_sets(ctx, to_fp16_vk_1, 1);
        }
        if (xe_need_q8) {
            ggml_pipeline_request_descriptor_sets(ctx, to_q8_1, 1);
        }
    }

    vk_subbuffer d_D = ggml_vk_tensor_subbuffer(ctx, cgraph->nodes[node_idx + ctx->num_additional_fused_ops]);
    vk_subbuffer d_Qx = ggml_vk_tensor_subbuffer(ctx, src0);
    vk_subbuffer d_Qy = ggml_vk_tensor_subbuffer(ctx, src1);
    vk_subbuffer d_X, d_Y;

    if (qx_needs_dequant) {
        d_X = { ctx->prealloc_x, 0, ctx->prealloc_x->size };
    } else {
        d_X = d_Qx;
        GGML_ASSERT(qx_sz == x_sz);
    }
    if (xe_y_hit) {
        d_Y = xe_y_q8;
    } else if (qy_needs_dequant || quantize_y) {
        d_Y = { ctx->prealloc_y, 0, ctx->prealloc_y->size };
    } else {
        d_Y = d_Qy;
    }

    if (x_non_contig) {
        if (ctx->prealloc_x_need_sync) {
            ggml_vk_sync_buffers(ctx, subctx);
        }

        GGML_ASSERT(x_sz == ggml_vk_align_size(ggml_type_size(src0->type) * x_ne, ctx->device->properties.limits.minStorageBufferOffsetAlignment));
        ggml_vk_cpy_to_contiguous(ctx, subctx, to_fp16_vk_0, src0, d_Qx, d_X);
    }
    if (y_non_contig) {
        GGML_ASSERT(y_sz == ggml_type_size(y_kernel_type) * y_ne);
        if (ctx->prealloc_y_last_pipeline_used != to_fp16_vk_1.get() ||
            ctx->prealloc_y_last_tensor_used != src1 ||
            ctx->prealloc_y_last_k_padded) {
            if (ctx->prealloc_y_need_sync) {
                ggml_vk_sync_buffers(ctx, subctx);
            }
            ggml_vk_cpy_to_contiguous(ctx, subctx, to_fp16_vk_1, src1, d_Qy, d_Y);
            ctx->prealloc_y_last_pipeline_used = to_fp16_vk_1.get();
            ctx->prealloc_y_last_tensor_used = src1;
            ctx->prealloc_y_last_k_padded = false;
        }
    }
    if (xe_need_q8) {
        if (ctx->prealloc_y_last_pipeline_used != to_q8_1.get() ||
            ctx->prealloc_y_last_tensor_used != src1 ||
            ctx->prealloc_y_last_k_padded) {
            if (ctx->prealloc_y_need_sync) {
                ggml_vk_sync_buffers(ctx, subctx);
            }
            ggml_vk_quantize_q8_1(ctx, subctx, d_Qy, d_Y, y_ne);
            ctx->prealloc_y_last_pipeline_used = to_q8_1.get();
            ctx->prealloc_y_last_tensor_used = src1;
            ctx->prealloc_y_last_k_padded = false;
        }
    }]=])
xe_edit([=[    // For batch_n, the A matrix is the same for each batch, and B/D use the row stride as the batch stride]=]
[=[    if (fast_q8 && !xe_glu && !xe_qkv) d_X = xe_weights(ctx, src0, d_X);
    // For batch_n, the A matrix is the same for each batch, and B/D use the row stride as the batch stride]=])
xe_edit([=[    vk_subbuffer d_F0 = d_D;
    if (ctx->num_additional_fused_ops > 0) {
        const ggml_tensor * add = cgraph->nodes[node_idx + 1];
        const ggml_tensor * bias = add->src[0] == dst ? add->src[1] : add->src[0];

        d_F0 = ggml_vk_tensor_subbuffer(ctx, bias);
        fusion_flags |= MAT_VEC_FUSION_FLAGS_BIAS0;
    }

    vk_subbuffer d_F1 = d_D;
    if (ctx->num_additional_fused_ops == 2) {
        const ggml_tensor * add = cgraph->nodes[node_idx + 2];
        const ggml_tensor * bias = add->src[0] == cgraph->nodes[node_idx + 1] ? add->src[1] : add->src[0];

        d_F1 = ggml_vk_tensor_subbuffer(ctx, bias);
        fusion_flags |= MAT_VEC_FUSION_FLAGS_BIAS1;
    }]=]
[=[    vk_subbuffer d_F0 = d_D;
    vk_subbuffer d_F1 = d_D;
    if (xe_glu) {
        d_X = xe_interleaved_weights(ctx, cgraph->nodes[node_idx + 2]);
        if ((ne01 % 128u) == 0u && ((ne01 >> 7u) * 144u * ne11) <= XE_ACT_SLOT_BYTES) {
            vk_subbuffer act_out = xe_act_acquire(ctx, cgraph->nodes[node_idx + 2], src1);
            if (act_out.buffer) {
                d_F0 = act_out;
                fusion_flags |= 0x100u;
            }
        }
    } else if (xe_qkv) {
        d_X = xe_qkv_weights(ctx, cgraph->nodes[node_idx]->src[0],
                             cgraph->nodes[node_idx + 1]->src[0],
                             cgraph->nodes[node_idx + 2]->src[0]);
        d_D  = ggml_vk_tensor_subbuffer(ctx, cgraph->nodes[node_idx]);
        d_F0 = ggml_vk_tensor_subbuffer(ctx, cgraph->nodes[node_idx + 1]);
        d_F1 = ggml_vk_tensor_subbuffer(ctx, cgraph->nodes[node_idx + 2]);
    } else {
        if (ctx->num_additional_fused_ops > 0) {
            const ggml_tensor * add = cgraph->nodes[node_idx + 1];
            const ggml_tensor * bias = add->src[0] == dst ? add->src[1] : add->src[0];

            d_F0 = ggml_vk_tensor_subbuffer(ctx, bias);
            fusion_flags |= MAT_VEC_FUSION_FLAGS_BIAS0;
        }
        if (ctx->num_additional_fused_ops == 2) {
            const ggml_tensor * add = cgraph->nodes[node_idx + 2];
            const ggml_tensor * bias = add->src[0] == cgraph->nodes[node_idx + 1] ? add->src[1] : add->src[0];

            d_F1 = ggml_vk_tensor_subbuffer(ctx, bias);
            fusion_flags |= MAT_VEC_FUSION_FLAGS_BIAS1;
        }
    }]=])
xe_edit([=[    ggml_pipeline_request_descriptor_sets(ctx, dmmv, CEIL_DIV(ne12 * ne13, ctx->device->properties.limits.maxComputeWorkGroupCount[1]));

    uint32_t base_work_group_y = 0;
    while (base_work_group_y < ne12 * ne13) {

        uint32_t groups_y = std::min((uint32_t)(ne12 * ne13) - base_work_group_y, ctx->device->properties.limits.maxComputeWorkGroupCount[1]);
        const vk_mat_vec_push_constants pc = {
            (uint32_t)ne00, (uint32_t)ne10, (uint32_t)ne10, (uint32_t)ne01,
            stride_batch_x, stride_batch_y, stride_batch_d,
            fusion_flags, base_work_group_y,
            (uint32_t)ne02, (uint32_t)ne12, (uint32_t)r2, (uint32_t)r3,
        };
        ggml_vk_dispatch_pipeline(ctx, subctx, dmmv,
                                  {
                                    d_X,
                                    d_Y,
                                    d_D,
                                    d_F0,
                                    d_F1,
                                  },
                                  pc, { groups_x, groups_y, groups_z });
        base_work_group_y += groups_y;
    }

    if (x_non_contig) {
        ctx->prealloc_x_need_sync = true;
    }
    if (y_non_contig || quantize_y) {
        ctx->prealloc_y_need_sync = true;
    }]=]
[=[    uint32_t pc_stride_a = (uint32_t)ne10;
    uint32_t pc_stride_b = (uint32_t)ne10;
    uint32_t pc_stride_d = (uint32_t)ne01;
    if (fast_q8 && ne00 == 3584 && ne01 == 1024 && !xe_glu && !xe_qkv &&
        (std::getenv("TF_XE_PRUNE_PAIR") || std::getenv("TF_XE_PRUNE_GDN_ATTN")) &&
        !std::getenv("TF_XE_NO_OPT_K")) {
        static const bool use_gdn_attn = std::getenv("TF_XE_PRUNE_GDN_ATTN") != nullptr;
        static const auto thresholds = [] {
            unsigned a=0,b=0;
            char extra;
            const char * raw = use_gdn_attn ? std::getenv("TF_XE_PRUNE_GDN_ATTN") : std::getenv("TF_XE_PRUNE_PAIR");
            if (sscanf(raw, "%u,%u%c", &a,&b,&extra)!=2 || a>500 || b>500)
                throw std::runtime_error("Expected prune pair in 0..500");
            return std::make_pair(a,b);
        }();
        int layer=-1;
        if (sscanf(src0->name,"blk.%d.",&layer)==1 && layer>=0 && layer<24 &&
            strstr(src0->name,"ffn_down.weight")) {
            const uint32_t t = use_gdn_attn
                ? ((layer % 4 != 3) ? thresholds.first : thresholds.second)
                : (layer < 12 ? thresholds.first : thresholds.second);
            fusion_flags |= t << 16;
            if (std::getenv("TF_XE_COUNT_BLOCKS") && !(fusion_flags & 2u)) {
                d_F1 = xe_prune_counters(ctx);
                fusion_flags |= 0x400u | (layer < 12 ? 0u : 0x800u);
            }
        }
    }
    // Score a prefix plus the special-token tail only when explicitly requested.
    // One extra workgroup masks 128 skipped logits without reading their weights.
    if (fast_q8 && !batch_n && ne01 == 248320 && ne00 == 1024 && !xe_glu && !xe_qkv &&
        ne12 == 1 && ne13 == 1 && fusion_flags == 0) {
        auto read_prefix = [](const char *key) -> uint32_t {
            const char *value = std::getenv(key);
            if (!value) return 0;
            char *end = nullptr;
            const auto n = std::strtoul(value, &end, 10);
            return !*end && n >= 4096 && n <= 245760 && n % 128 == 0 ? uint32_t(n) : 0;
        };
        static const uint32_t all_prefix = read_prefix("TF_XE_VOCAB_PREFIX");
        static const uint32_t draft_prefix = read_prefix("TF_XE_DRAFT_PREFIX");
        // The target never receives the draft restriction, even during one-token fallback.
        const bool draft = std::strncmp(src1->name, "mtp_shared_head_norm", 20) == 0;
        const uint32_t prefix = draft ? draft_prefix : all_prefix;
        if (draft && prefix && g_xe_trace_cm) {
            GGML_LOG_INFO("Xe MTP shortlist: %u + 512 rows\n", prefix);
        }
        if (prefix) {
            constexpr uint32_t tail_start = 247808;
            pc_stride_a = prefix;
            pc_stride_b = tail_start;
            fusion_flags |= 0x200u;
            groups_x = prefix + (uint32_t(ne01) - tail_start) +
                       (tail_start - prefix) * dmmv->wg_denoms[0] / 128u;
            groups_z = 1;
            if (draft) {
                static_cast<XeContext*>(ctx)->draft_logits_tensor = xe_base_tensor(cgraph->nodes[node_idx + ctx->num_additional_fused_ops]);
                static_cast<XeContext*>(ctx)->draft_prefix = prefix;
            }
        }
    }
    if (xe_qkv) {
        pc_stride_a = (uint32_t)cgraph->nodes[node_idx]->src[0]->ne[1];
        pc_stride_b = (uint32_t)cgraph->nodes[node_idx + 1]->src[0]->ne[1];
        pc_stride_d = (uint32_t)cgraph->nodes[node_idx + 2]->src[0]->ne[1];
        groups_x = pc_stride_a + pc_stride_b + pc_stride_d;
    }

    if (fast_q8 && !xe_glu && !xe_qkv && ne11 >= 1 && ne11 <= 4 &&
        xe_can_lmhead_topk(ctx, cgraph, node_idx, src0, src1, fusion_flags)) {
        vk_pipeline p_s1 = ctx->device->pipeline_dequant_mul_mat_vec_q8_1_f32[DMMV_WG_SIZE_LARGE][GGML_TYPE_I8][3 + ne11];
        vk_pipeline p_s2 = ctx->device->pipeline_dequant_mul_mat_vec_q8_1_f32[DMMV_WG_SIZE_LARGE][GGML_TYPE_I16][4];
        vk_subbuffer scratch = p_s1 && p_s2 ? xe_acquire_topk_scratch(ctx) : vk_subbuffer{};
        if (scratch.buffer) {
            const vk_mat_vec_push_constants pc = {
                (uint32_t)ne00, pc_stride_a, pc_stride_b, pc_stride_d,
                stride_batch_x, stride_batch_y, stride_batch_d,
                fusion_flags, 0u,
                (uint32_t)ne02, (uint32_t)ne12, (uint32_t)r2, (uint32_t)r3,
            };
            ggml_pipeline_request_descriptor_sets(ctx, p_s1, 1);
            ggml_vk_dispatch_pipeline(ctx, subctx, p_s1, { d_X, d_Y, scratch }, pc, { 1940u, 1u, 1u });
            ggml_vk_sync_buffers(ctx, subctx);
            struct { uint32_t stride_d, n_wgs; } m_pc = { pc_stride_d, 1940u };
            ggml_pipeline_request_descriptor_sets(ctx, p_s2, 1);
            ggml_vk_dispatch_pipeline(ctx, subctx, p_s2, { scratch, d_D }, m_pc, { (uint32_t)ne11, 1u, 1u });
            auto * xe = static_cast<XeContext*>(ctx);
            xe->last_topk_tensor = dst;
            xe->last_topk_ncols  = (uint32_t)ne11;
            if (x_non_contig) ctx->prealloc_x_need_sync = true;
            if (y_non_contig || xe_need_q8) ctx->prealloc_y_need_sync = true;
            return;
        }
    }

    ggml_pipeline_request_descriptor_sets(ctx, dmmv, CEIL_DIV(ne12 * ne13, ctx->device->properties.limits.maxComputeWorkGroupCount[1]));

    uint32_t base_work_group_y = 0;
    while (base_work_group_y < ne12 * ne13) {

        uint32_t groups_y = std::min((uint32_t)(ne12 * ne13) - base_work_group_y, ctx->device->properties.limits.maxComputeWorkGroupCount[1]);
        const vk_mat_vec_push_constants pc = {
            (uint32_t)ne00, pc_stride_a, pc_stride_b, pc_stride_d,
            stride_batch_x, stride_batch_y, stride_batch_d,
            fusion_flags, base_work_group_y,
            (uint32_t)ne02, (uint32_t)ne12, (uint32_t)r2, (uint32_t)r3,
        };
        ggml_vk_dispatch_pipeline(ctx, subctx, dmmv,
                                  {
                                    d_X,
                                    d_Y,
                                    d_D,
                                    d_F0,
                                    d_F1,
                                  },
                                  pc, { groups_x, groups_y, groups_z });
        base_work_group_y += groups_y;
    }

    if (x_non_contig) {
        ctx->prealloc_x_need_sync = true;
    }
    if (y_non_contig || xe_need_q8) {
        ctx->prealloc_y_need_sync = true;
    }]=])
xe_edit([=[            } else if (ggml_vk_can_fuse(ctx, cgraph, i, { GGML_OP_MUL_MAT, GGML_OP_ADD, GGML_OP_ADD })) {]=]
[=[            } else if (xe_match_recurrent(ctx, cgraph, i)) {
                fusion_string = cgraph->nodes[i]->op == GGML_OP_CONCAT ? "XE_CONV_SILU" : "XE_GDN_STATE";
                std::fill_n(op_srcs_fused_elementwise, ctx->num_additional_fused_ops + 1, false);
            } else if (xe_can_fuse_qkv(ctx, cgraph, i)) {
                ctx->num_additional_fused_ops = 2;
                ctx->fused_ops_write_mask |= (1 << 0) | (1 << 1) | (1 << 2);
                fusion_string = "XE_Q8_QKV";
                std::fill_n(op_srcs_fused_elementwise, 3, false);
            } else if (xe_can_fuse_swiglu(ctx, cgraph, i)) {
                ctx->num_additional_fused_ops = 2;
                fusion_string = "XE_Q8_SWIGLU";
                std::fill_n(op_srcs_fused_elementwise, 3, false);
            } else if (xe_can_fuse_ssm_gate(ctx, cgraph, i)) {
                ctx->num_additional_fused_ops = 3;
                ctx->fused_ops_write_mask |= (1 << 1) | (1 << 3);
                fusion_string = "XE_SSM_GATE";
                std::fill_n(op_srcs_fused_elementwise, 4, true);
            } else if (xe_can_fuse_gdn_norm(ctx, cgraph, i)) {
                ctx->num_additional_fused_ops = static_cast<XeContext*>(ctx)->gdn_apply_silu ? 3 : 2;
                fusion_string = "XE_GDN_NORM";
                std::fill_n(op_srcs_fused_elementwise, ctx->num_additional_fused_ops + 1, true);
            } else if (xe_can_fuse_l2_norm(ctx, cgraph, i)) {
                ctx->num_additional_fused_ops = 1;
                fusion_string = "XE_L2_NORM";
                std::fill_n(op_srcs_fused_elementwise, 2, true);
            } else if (ggml_vk_can_fuse(ctx, cgraph, i, { GGML_OP_MUL_MAT, GGML_OP_ADD, GGML_OP_ADD })) {]=])
xe_edit([=[        ctx->fused_rms_norm_mode = RMS_NORM_COUNT;]=]
[=[        ctx->fused_rms_norm_mode = RMS_NORM_COUNT;
        xe_clear_step_fusions(ctx);]=])
xe_edit([=[                ctx->fused_rms_norm_mode = RMS_NORM_COUNT;
                fusion_string = nullptr;]=]
[=[                ctx->fused_rms_norm_mode = RMS_NORM_COUNT;
                xe_clear_step_fusions(ctx);
                fusion_string = nullptr;]=])
xe_edit([=[        if (keep_topk_moe_pattern(ggml_vk_topk_moe_norm_pattern(graph, first_unused, TOPK_MOE_EARLY_SOFTMAX_NORM))) {]=]
[=[        const std::initializer_list<ggml_op> xe_qkv_pair = { GGML_OP_MUL_MAT, GGML_OP_MUL_MAT, GGML_OP_MUL_MAT };
        if (match_pattern(xe_qkv_pair, first_unused) && xe_can_fuse_qkv(ctx, graph, first_unused)) {
            add_pattern_alloc_deps(xe_qkv_pair, first_unused + 2);
            keep_pattern(xe_qkv_pair);
            continue;
        }
        const std::initializer_list<ggml_op> xe_pair = { GGML_OP_MUL_MAT, GGML_OP_MUL_MAT, GGML_OP_GLU };
        if (match_pattern(xe_pair, first_unused) && xe_can_fuse_swiglu(ctx, graph, first_unused)) {
            add_pattern_alloc_deps(xe_pair, first_unused + 2);
            keep_pattern(xe_pair);
            continue;
        }
        const std::initializer_list<ggml_op> xe_gdn_norm_pair = { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_MUL };
        if (xe_supported(ctx->device) && !g_xe_no_fusion_cm &&
            graph->nodes[first_unused]->op == GGML_OP_RMS_NORM &&
            graph->nodes[first_unused]->src[0] &&
            graph->nodes[first_unused]->src[0]->ne[0] == 128 &&
            graph->nodes[first_unused]->src[0]->ne[1] == 16 &&
            graph->nodes[first_unused]->src[0]->ne[2] >= 1 &&
            graph->nodes[first_unused]->src[0]->ne[2] <= 8 &&
            graph->nodes[first_unused]->src[0]->ne[3] == 1) {
            int non_empty[4] = { first_unused, -1, -1, -1 };
            int ne_cnt = 1;
            int empties[8];
            int emp_cnt = 0;
            for (int k = first_unused + 1; k < std::min(first_unused + 16, graph->n_nodes) && ne_cnt < 4; ++k) {
                if (is_empty(graph->nodes[k])) {
                    if (!used[k] && emp_cnt < 8) empties[emp_cnt++] = k;
                    continue;
                }
                if (used[k]) break;
                non_empty[ne_cnt++] = k;
            }
            // Pull out empty ops interleaved between RMS_NORM, MUL(w), [SILU(z),] MUL so compute ops are consecutive.
            bool ok_gdn = false;
            int keep_n = 0;
            if (ne_cnt >= 4 && xe_can_fuse_gdn_norm_nodes(ctx, graph, non_empty[0], non_empty[1], non_empty[2], non_empty[3])) {
                ok_gdn = true;
                keep_n = 4;
            } else if (ne_cnt >= 3 && xe_can_fuse_gdn_norm_nodes(ctx, graph, non_empty[0], non_empty[1], -1, non_empty[2])) {
                ok_gdn = true;
                keep_n = 3;
            }
            if (ok_gdn) {
                int max_used_node = non_empty[keep_n - 1];
                std::vector<int> pre_emp, post_emp;
                for (int e = 0; e < emp_cnt; ++e) {
                    int ei = empties[e];
                    if (ei > max_used_node) continue;
                    bool dep_on_gdn = false;
                    for (int k = 0; k < keep_n; ++k) {
                        if (is_src_of(graph->nodes[ei], graph->nodes[non_empty[k]])) { dep_on_gdn = true; break; }
                    }
                    if (dep_on_gdn) post_emp.push_back(ei);
                    else            pre_emp.push_back(ei);
                }
                for (int ei : pre_emp) {
                    new_order.push_back(graph->nodes[ei]);
                    used_node_set.insert(graph->nodes[ei]);
                    used[ei] = true;
                }
                std::set<ggml_tensor *> seen;
                for (int k = 0; k < keep_n; ++k) {
                    ggml_tensor * node = graph->nodes[non_empty[k]];
                    for (uint32_t s = 0; s < GGML_MAX_SRC; ++s) {
                        ggml_tensor * src = node->src[s];
                        if (src && seen.insert(src).second) {
                            params->add_alloc_dep(params->user_data, src, graph->nodes[max_used_node]);
                        }
                    }
                    seen.insert(node);
                }
                for (int k = 0; k < keep_n; ++k) {
                    int idx = non_empty[k];
                    new_order.push_back(graph->nodes[idx]);
                    used_node_set.insert(graph->nodes[idx]);
                    used[idx] = true;
                }
                for (int ei : post_emp) {
                    new_order.push_back(graph->nodes[ei]);
                    used_node_set.insert(graph->nodes[ei]);
                    used[ei] = true;
                }
                while (first_unused < graph->n_nodes && used[first_unused]) {
                    first_unused++;
                }
                continue;
            }
        }
        if (xe_supported(ctx->device) && !g_xe_no_fusion_cm && !g_xe_no_rec_fusion_cm &&
            graph->nodes[first_unused]->op == GGML_OP_GATED_DELTA_NET &&
            ggml_node_get_use_count(graph, first_unused) == 2 &&
            !(graph->nodes[first_unused]->flags & GGML_TENSOR_FLAG_OUTPUT)) {
            ggml_tensor * gdn_node = graph->nodes[first_unused];
            int cpy_idx = -1;
            int st_idx = -1;
            for (int k = first_unused + 1; k < std::min(first_unused + 24, graph->n_nodes); ++k) {
                ggml_tensor * cand = graph->nodes[k];
                if (!used[k] && cand->op == GGML_OP_CPY && cand->src[0] &&
                    cand->src[0]->view_src == gdn_node && cand->src[0]->view_offs != 0 &&
                    xe_can_fuse_gdn_cpy_nodes(ctx, graph, first_unused, k)) {
                    auto xe_root = [](const ggml_tensor * t) -> const ggml_tensor * {
                        while (t && t->view_src) t = t->view_src;
                        return t;
                    };
                    const ggml_tensor * dst_root = xe_root(cand->src[1]);
                    int found_st = -1;
                    bool ok_gdn = dst_root && (dst_root->op == GGML_OP_NONE ||
                        used_node_set.find(const_cast<ggml_tensor *>(dst_root)) != used_node_set.end());
                    for (int c = first_unused + 1; ok_gdn && c < k; ++c) {
                        if (used[c]) continue;
                        if (graph->nodes[c] == cand->src[0]) {
                            found_st = c;
                        }
                        if (!is_empty(graph->nodes[c])) {
                            if (graph->nodes[c]->op != GGML_OP_CPY ||
                                is_src_of(cand, graph->nodes[c]) ||
                                !graph->nodes[c]->src[1] ||
                                xe_root(graph->nodes[c]->src[1]) == dst_root) {
                                ok_gdn = false;
                                break;
                            }
                        } else if (is_src_of(cand, graph->nodes[c])) {
                            const ggml_tensor * b = graph->nodes[c];
                            while (b && is_empty(b)) b = b->src[0] ? b->src[0] : b->view_src;
                            if (b && b != gdn_node && b->op != GGML_OP_NONE &&
                                used_node_set.find(const_cast<ggml_tensor *>(b)) == used_node_set.end()) {
                                ok_gdn = false;
                                break;
                            }
                        }
                    }
                    if (ok_gdn && found_st != -1 &&
                        ggml_node_get_use_count(graph, found_st) == 1 &&
                        !(graph->nodes[found_st]->flags & GGML_TENSOR_FLAG_OUTPUT)) {
                        cpy_idx = k;
                        st_idx = found_st;
                    }
                    break;
                }
            }
            if (cpy_idx != -1) {
                std::vector<int> pull_idxs = { first_unused };
                for (int c = first_unused + 1; c < cpy_idx; ++c) {
                    if (!used[c] && is_empty(graph->nodes[c]) &&
                        (c == st_idx || is_src_of(graph->nodes[cpy_idx], graph->nodes[c]))) {
                        pull_idxs.push_back(c);
                    }
                }
                pull_idxs.push_back(cpy_idx);
                std::set<ggml_tensor *> seen;
                for (int idx : pull_idxs) {
                    ggml_tensor * node = graph->nodes[idx];
                    for (uint32_t s = 0; s < GGML_MAX_SRC; ++s) {
                        ggml_tensor * src = node->src[s];
                        if (src && seen.insert(src).second) {
                            params->add_alloc_dep(params->user_data, src, graph->nodes[cpy_idx]);
                        }
                    }
                    seen.insert(node);
                }
                for (int idx : pull_idxs) {
                    new_order.push_back(graph->nodes[idx]);
                    used_node_set.insert(graph->nodes[idx]);
                    used[idx] = true;
                }
                while (first_unused < graph->n_nodes && used[first_unused]) {
                    first_unused++;
                }
                continue;
            }
        }
        const std::initializer_list<ggml_op> xe_ssm_gate_pair = { GGML_OP_ADD, GGML_OP_UNARY, GGML_OP_UNARY, GGML_OP_MUL };
        if (match_pattern(xe_ssm_gate_pair, first_unused) &&
            xe_can_fuse_ssm_gate_nodes(ctx, graph, first_unused, first_unused + 1, first_unused + 2, first_unused + 3)) {
            add_pattern_alloc_deps(xe_ssm_gate_pair, first_unused + 3);
            keep_pattern(xe_ssm_gate_pair);
            continue;
        }
        if (xe_supported(ctx->device) && !g_xe_no_fusion_cm &&
            first_unused + 2 < graph->n_nodes &&
            graph->nodes[first_unused]->op == GGML_OP_ADD &&
            graph->nodes[first_unused + 1]->op == GGML_OP_UNARY &&
            graph->nodes[first_unused + 2]->op == GGML_OP_MUL) {
            int sig_idx = -1;
            for (int k = first_unused + 3; k < std::min(first_unused + 20, graph->n_nodes); ++k) {
                if (!used[k] && xe_can_fuse_ssm_gate_nodes(ctx, graph, first_unused, k, first_unused + 1, first_unused + 2)) {
                    bool ok_sig = true;
                    for (int c = first_unused; c < k; ++c) {
                        if (!used[c] && !is_empty(graph->nodes[c]) && is_src_of(graph->nodes[k], graph->nodes[c])) {
                            ok_sig = false;
                            break;
                        }
                        if (!used[c] && is_empty(graph->nodes[c]) && is_src_of(graph->nodes[k], graph->nodes[c])) {
                            const ggml_tensor * b = graph->nodes[c];
                            while (b && is_empty(b)) b = b->src[0] ? b->src[0] : b->view_src;
                            if (b && b->op != GGML_OP_NONE && used_node_set.find(const_cast<ggml_tensor *>(b)) == used_node_set.end()) {
                                ok_sig = false;
                                break;
                            }
                        }
                    }
                    if (ok_sig) { sig_idx = k; break; }
                }
            }
            if (sig_idx != -1) {
                for (int c = first_unused; c < sig_idx; ++c) {
                    if (!used[c] && is_empty(graph->nodes[c]) && is_src_of(graph->nodes[sig_idx], graph->nodes[c])) {
                        new_order.push_back(graph->nodes[c]);
                        used_node_set.insert(graph->nodes[c]);
                        used[c] = true;
                    }
                }
                const int idxs[4] = { first_unused, sig_idx, first_unused + 1, first_unused + 2 };
                std::set<ggml_tensor *> seen;
                for (int idx : idxs) {
                    ggml_tensor * node = graph->nodes[idx];
                    for (uint32_t s = 0; s < GGML_MAX_SRC; ++s) {
                        ggml_tensor * src = node->src[s];
                        if (src && seen.insert(src).second) {
                            params->add_alloc_dep(params->user_data, src, graph->nodes[first_unused + 2]);
                        }
                    }
                    seen.insert(node);
                }
                for (int idx : idxs) {
                    new_order.push_back(graph->nodes[idx]);
                    used_node_set.insert(graph->nodes[idx]);
                    used[idx] = true;
                }
                while (first_unused < graph->n_nodes && used[first_unused]) {
                    first_unused++;
                }
                continue;
            }
        }
        if (xe_supported(ctx->device) && !g_xe_no_fusion_cm &&
            graph->nodes[first_unused]->op == GGML_OP_RMS_NORM &&
            graph->nodes[first_unused]->src[0] &&
            graph->nodes[first_unused]->src[0]->ne[0] == 128 &&
            ggml_node_get_use_count(graph, first_unused) == 1) {
            int sc_idx = -1;
            for (int k = first_unused + 1; k < std::min(first_unused + 20, graph->n_nodes); ++k) {
                if (!used[k] && graph->nodes[k]->op == GGML_OP_SCALE &&
                    graph->nodes[k]->src[0] == graph->nodes[first_unused]) {
                    sc_idx = k;
                    break;
                }
            }
            if (sc_idx != -1) {
                params->add_alloc_dep(params->user_data, graph->nodes[first_unused]->src[0], graph->nodes[sc_idx]);
                new_order.push_back(graph->nodes[first_unused]);
                used_node_set.insert(graph->nodes[first_unused]);
                used[first_unused] = true;
                new_order.push_back(graph->nodes[sc_idx]);
                used_node_set.insert(graph->nodes[sc_idx]);
                used[sc_idx] = true;
                while (first_unused < graph->n_nodes && used[first_unused]) {
                    first_unused++;
                }
                continue;
            }
        }
        if (keep_topk_moe_pattern(ggml_vk_topk_moe_norm_pattern(graph, first_unused, TOPK_MOE_EARLY_SOFTMAX_NORM))) {]=])
xe_edit([=[                match_pattern(hc_post_sigmoid_gate_pattern, j)) {]=]
[=[                match_pattern(hc_post_sigmoid_gate_pattern, j) ||
                (match_pattern({ GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_MUL }, j) && xe_can_fuse_gdn_norm(ctx, graph, j)) ||
                (match_pattern({ GGML_OP_ADD, GGML_OP_UNARY, GGML_OP_UNARY, GGML_OP_MUL }, j) &&
                    xe_can_fuse_ssm_gate_nodes(ctx, graph, j, j + 1, j + 2, j + 3)) ||
                (xe_supported(ctx->device) && !g_xe_no_fusion_cm &&
                    ((graph->nodes[j]->op == GGML_OP_RMS_NORM && graph->nodes[j]->src[0] && graph->nodes[j]->src[0]->ne[0] == 128) ||
                     (graph->nodes[j]->op == GGML_OP_ADD && graph->nodes[j]->ne[0] == 16 && graph->nodes[j]->ne[1] <= 8 && graph->nodes[j]->ne[2] == 1) ||
                     (graph->nodes[j]->op == GGML_OP_UNARY && ggml_get_unary_op(graph->nodes[j]) == GGML_UNARY_OP_SIGMOID &&
                      graph->nodes[j]->ne[0] == 1 && graph->nodes[j]->ne[1] == 16 &&
                      graph->nodes[j]->ne[2] <= 8 && graph->nodes[j]->ne[3] == 1) ||
                     (graph->nodes[j]->op == GGML_OP_UNARY && ggml_get_unary_op(graph->nodes[j]) == GGML_UNARY_OP_SILU &&
                      graph->nodes[j]->ne[0] == 128 && graph->nodes[j]->ne[1] == 16 &&
                      graph->nodes[j]->ne[2] <= 8 && graph->nodes[j]->ne[3] == 1) ||
                     (!g_xe_no_rec_fusion_cm && graph->nodes[j]->op == GGML_OP_GATED_DELTA_NET)))) {]=])
xe_edit([=[        // mat-vec only
        if (ggml_nrows(mul) != 1) {
            return false;
        }]=]
[=[        // mat-vec only (or multi-column packed Xe verify kernels)
        const ggml_tensor * base_mm = cgraph->nodes[node_idx];
        const bool xe_multi_add = base_mm->op == GGML_OP_MUL_MAT && ggml_is_contiguous(base_mm) &&
            base_mm->src[2] == nullptr && get_misalign_bytes(ctx, base_mm) == 0 &&
            get_misalign_bytes(ctx, base_mm->src[0]) == 0 && get_misalign_bytes(ctx, base_mm->src[1]) == 0 &&
            xe_decode_matrix(const_cast<ggml_backend_vk_context*>(ctx), base_mm->src[0], base_mm->src[1]);
        if (ggml_nrows(mul) != 1 && !xe_multi_add) {
            return false;
        }]=])
xe_edit([=[    case GGML_OP_ADD:
        if (ctx->num_additional_fused_ops) {]=]
[=[    case GGML_OP_ADD:
        if (xe_supported(ctx->device) && static_cast<XeContext*>(ctx)->fused_ssm_gate) {
            vk_pipeline xe_p = ctx->device->pipeline_dequant_mul_mat_vec_q8_1_f32[DMMV_WG_SIZE_LARGE][GGML_TYPE_Q8_1][2];
            if (xe_p) {
                const ggml_tensor * add = cgraph->nodes[node_idx];
                const ggml_tensor * sig = cgraph->nodes[node_idx + 1];
                const ggml_tensor * sp  = cgraph->nodes[node_idx + 2];
                ggml_tensor * mul       = cgraph->nodes[node_idx + 3];
                const ggml_tensor * alpha = add->src[0];
                const ggml_tensor * dt    = add->src[1];
                const ggml_tensor * beta  = sig->src[0];
                const ggml_tensor * a     = (mul->src[0] == sp) ? mul->src[1] : mul->src[0];
                auto sub_f32 = [&](const ggml_tensor * t, vk_subbuffer & sb, uint32_t & off) {
                    sb = ggml_vk_tensor_subbuffer(ctx, t, true);
                    off = uint32_t((sb.size - ggml_nbytes(t)) / sizeof(float));
                };
                vk_subbuffer b0, b1, b2, b3, b4, b5;
                uint32_t o0, o1, o2, o3, o4, o5;
                sub_f32(alpha, b0, o0);
                sub_f32(dt,    b1, o1);
                sub_f32(beta,  b2, o2);
                sub_f32(a,     b3, o3);
                sub_f32(sig,   b4, o4);
                sub_f32(mul,   b5, o5);
                struct { uint32_t count, o0, o1, o2, o3, o4, o5, s0, s2; } pc = {
                    16, o0, o1, o2, o3, o4, o5, uint32_t(alpha->nb[1]/4), uint32_t(beta->nb[2]/4)
                };
                ggml_pipeline_request_descriptor_sets(ctx, xe_p, 1);
                ggml_vk_dispatch_pipeline(ctx, compute_ctx, xe_p, { b0, b1, b2, b3, b4, b5 }, pc, { 1, uint32_t(alpha->ne[1]), 1 });
                break;
            }
        }
        if (ctx->num_additional_fused_ops) {]=])
xe_edit([=[    const bool norepeat = ggml_are_same_shape(src0, src1);
    const int oi = ggml_vk_unary_mul_op_index(ggml_get_unary_op(unary));]=]
[=[    const bool norepeat = ggml_are_same_shape(src0, src1);
    const int oi = ggml_vk_unary_mul_op_index(ggml_get_unary_op(unary));
    if (xe_supported(ctx->device) && !g_xe_no_fusion_cm &&
        oi == 1 && !op_on_b && norepeat &&
        src0->type == GGML_TYPE_F32 && src1->type == GGML_TYPE_F32 && mul->type == GGML_TYPE_F32 &&
        mul->ne[0] == 2048 && mul->ne[1] >= 1 && mul->ne[1] <= 8 && mul->ne[2] == 1 && mul->ne[3] == 1 &&
        ggml_is_contiguous(src0) && ggml_is_contiguous(src1) && ggml_is_contiguous(mul) &&
        ((src0->view_offs | src1->view_offs | mul->view_offs) % ctx->device->properties.limits.minStorageBufferOffsetAlignment) == 0) {
        vk_pipeline xe_p = ctx->device->pipeline_dequant_mul_mat_vec_q8_1_f32[DMMV_WG_SIZE_LARGE][GGML_TYPE_Q8_1][1];
        if (xe_p) {
            vk_subbuffer d_S0 = ggml_vk_tensor_subbuffer(ctx, src0);
            vk_subbuffer d_S1 = ggml_vk_tensor_subbuffer(ctx, src1);
            vk_subbuffer d_D  = ggml_vk_tensor_subbuffer(ctx, mul);
            vk_subbuffer d_Q8 = xe_act_acquire(ctx, mul, src0);
            struct { uint32_t n_blocks; uint32_t emit_q8; uint32_t u0; uint32_t u1; } xe_pc = {
                (uint32_t)(ggml_nelements(mul) / 128), d_Q8.buffer ? 1u : 0u, 0u, 0u
            };
            ggml_pipeline_request_descriptor_sets(ctx, xe_p, 1);
            ggml_vk_dispatch_pipeline(ctx, subctx, xe_p,
                { d_S0, d_S1, d_D, d_Q8.buffer ? d_Q8 : d_D }, xe_pc,
                { (xe_pc.n_blocks + 7u) / 8u, 1, 1 });
            return;
        }
    }]=])

xe_edit([=[            } else if (ggml_vk_can_fuse(ctx, cgraph, i, { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_ROPE }) &&
                       ggml_vk_can_fuse_rms_norm_mul_rope(ctx, cgraph, i)) {
                ctx->num_additional_fused_ops = 2;
                ctx->fused_rms_norm_mode = RMS_NORM_MUL_ROPE;
                fusion_string = "RMS_NORM_MUL_ROPE";
                // rope is approximately elementwise - whole rows are done by a single workgroup and it's row-wise
                op_srcs_fused_elementwise[0] = false;]=]
[=[            } else if (ggml_vk_can_fuse(ctx, cgraph, i, { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_ROPE }) &&
                       ggml_vk_can_fuse_rms_norm_mul_rope(ctx, cgraph, i)) {
                ctx->num_additional_fused_ops = 2;
                ctx->fused_rms_norm_mode = RMS_NORM_MUL_ROPE;
                fusion_string = "RMS_NORM_MUL_ROPE";
                // rope is approximately elementwise - whole rows are done by a single workgroup and it's row-wise
                op_srcs_fused_elementwise[0] = xe_supported(ctx->device) &&
                    ggml_are_same_shape(cgraph->nodes[i]->src[0], cgraph->nodes[i + 2]);]=])
xe_edit([=[            ggml_tensor *output_nodes[2] {};
            output_nodes[0] = cgraph->nodes[i + ctx->num_additional_fused_ops];
            if (bits) {
                int output_idx = find_first_set(bits);
                GGML_ASSERT(bits == (1u << output_idx));
                output_nodes[1] = cgraph->nodes[i + output_idx];
            }

            bool need_disable = false;

            for (int j = 0; j < 2; ++j) {]=]
[=[            ggml_tensor *output_nodes[3] {};
            output_nodes[0] = cgraph->nodes[i + ctx->num_additional_fused_ops];
            int xe_out_cnt = 1;
            while (bits && xe_out_cnt < 3) {
                int output_idx = find_first_set(bits);
                output_nodes[xe_out_cnt++] = cgraph->nodes[i + output_idx];
                bits &= ~(1u << output_idx);
            }
            GGML_ASSERT(bits == 0);

            bool need_disable = false;

            for (int j = 0; j < 3; ++j) {]=])
xe_edit([=[    ctx->prealloc_size_add_rms_partials_offset = 0;
    ctx->do_add_rms_partials = false;
    ctx->do_add_rms_partials_offset_calculation = false;]=]
[=[    static const bool xe_prof = std::getenv("TF_XE_PROF") != nullptr;
    const auto xe_gc_t0 = xe_prof ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    ctx->prealloc_size_add_rms_partials_offset = 0;
    ctx->do_add_rms_partials = false;
    ctx->do_add_rms_partials_offset_calculation = false;
    static_cast<XeContext*>(ctx)->last_topk_tensor = nullptr;
    xe_act_clear(ctx);
    xe_prepare_weights(ctx, cgraph);
    auto * xe_gc_ent = (!vk_perf_logger_enabled && !ctx->device->disable_fusion) ? static_cast<XeContext*>(ctx)->active_graph_cache : nullptr;
    const bool xe_fc_hit = xe_gc_ent && xe_gc_ent->fuse_ready && xe_gc_ent->partials_size == ctx->prealloc_size_add_rms_partials;
    if (xe_gc_ent && !xe_fc_hit) {
        xe_gc_ent->fuse_ready = false;
        xe_gc_ent->sync_ready = false;
    }
    const auto xe_gc_t1 = xe_prof ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    uint64_t xe_fuse_ns = 0, xe_build_ns = 0, xe_sub_ns = 0;]=])
xe_edit([=[        const char *fusion_string {};
        if (!ctx->device->disable_fusion) {]=]
[=[        const auto xe_tf0 = xe_prof ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        const char *fusion_string {};
        const bool xe_use_fc = xe_fc_hit && i < int(xe_gc_ent->steps.size()) &&
            xe_gc_ent->steps[i].valid;
        if (xe_use_fc) {
            const auto & st = xe_gc_ent->steps[i];
            ctx->num_additional_fused_ops = st.num_add;
            ctx->fused_ops_write_mask    = st.write_mask;
            ctx->fused_topk_moe_mode     = static_cast<decltype(ctx->fused_topk_moe_mode)>(st.topk_moe);
            ctx->fused_topk_moe_scale    = st.topk_scale;
            ctx->fused_topk_qsa          = st.topk_qsa;
            ctx->fused_hc_post_gate      = st.hc_post_gate;
            ctx->fused_rms_norm_mode     = static_cast<decltype(ctx->fused_rms_norm_mode)>(st.rms_norm_mode);
            auto & xe_f = *static_cast<XeContext*>(ctx);
            xe_f.fused_l2_norm  = st.fused_l2_norm;
            xe_f.l2_scale       = st.l2_scale;
            xe_f.gdn_norm_w     = st.gdn_norm_w;
            xe_f.gdn_norm_z     = st.gdn_norm_z;
            xe_f.gdn_norm_dst   = st.gdn_norm_dst;
            xe_f.gdn_apply_silu = st.gdn_apply_silu;
            xe_f.fused_ssm_gate = st.fused_ssm_gate;
            xe_f.recurrent_copy = st.recurrent_copy;
            fusion_string       = st.fusion_string;
        }
        if (!xe_use_fc && !ctx->device->disable_fusion) {]=])
xe_edit([=[        // Check whether fusion would overwrite src operands while they're still in use.
        // If so, disable fusion.
        if (ctx->num_additional_fused_ops) {]=]
[=[        // Check whether fusion would overwrite src operands while they're still in use.
        // If so, disable fusion.
        if (!xe_use_fc && ctx->num_additional_fused_ops) {]=])
xe_edit([=[        bool enqueued = ggml_vk_build_graph(ctx, cgraph, i, cgraph->nodes[submit_node_idx], submit_node_idx, i + ctx->num_additional_fused_ops >= last_node, almost_ready, submit);]=]
[=[        if (!xe_use_fc && xe_gc_ent && i < int(xe_gc_ent->steps.size())) {
            auto & st = xe_gc_ent->steps[i];
            auto & xe_f = *static_cast<XeContext*>(ctx);
            st.num_add        = int16_t(ctx->num_additional_fused_ops);
            st.write_mask     = uint16_t(ctx->fused_ops_write_mask);
            st.topk_moe       = uint8_t(ctx->fused_topk_moe_mode);
            st.topk_scale     = ctx->fused_topk_moe_scale;
            st.topk_qsa       = ctx->fused_topk_qsa;
            st.hc_post_gate   = ctx->fused_hc_post_gate;
            st.rms_norm_mode  = uint8_t(ctx->fused_rms_norm_mode);
            st.fused_l2_norm  = xe_f.fused_l2_norm;
            st.l2_scale       = xe_f.l2_scale;
            st.gdn_norm_w     = xe_f.gdn_norm_w;
            st.gdn_norm_z     = xe_f.gdn_norm_z;
            st.gdn_norm_dst   = xe_f.gdn_norm_dst;
            st.gdn_apply_silu = xe_f.gdn_apply_silu;
            st.fused_ssm_gate = xe_f.fused_ssm_gate;
            st.recurrent_copy = xe_f.recurrent_copy;
            st.fusion_string  = fusion_string;
            st.valid = true;
        }
        const auto xe_tb0 = xe_prof ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        if (xe_prof) xe_fuse_ns += std::chrono::duration_cast<std::chrono::nanoseconds>(xe_tb0 - xe_tf0).count();
        bool enqueued = ggml_vk_build_graph(ctx, cgraph, i, cgraph->nodes[submit_node_idx], submit_node_idx, i + ctx->num_additional_fused_ops >= last_node, almost_ready, submit);
        const auto xe_tb1 = xe_prof ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        if (xe_prof) xe_build_ns += std::chrono::duration_cast<std::chrono::nanoseconds>(xe_tb1 - xe_tb0).count();]=])
xe_edit([=[    uint64_t flops_per_submit = ctx->last_total_flops < 1'000'000'000ULL ? 0 :]=]
[=[    static const bool xe_single_submit = std::getenv("TF_XE_SINGLE_SUBMIT") != nullptr;
    uint64_t flops_per_submit = (xe_single_submit || ctx->last_total_flops < (xe_supported(ctx->device) ? 2'000'000'000ULL : 1'000'000'000ULL)) ? 0 :]=])
xe_edit([=[    std::set<ggml_tensor *> used_node_set;]=]
[=[    std::unordered_set<ggml_tensor *> used_node_set;
    used_node_set.reserve(size_t(graph->n_nodes) * 2 + 16);]=])
xe_edit([=[        if (submit && enqueued) {
            submit_after(submit_node_idx, i + (int)ctx->num_additional_fused_ops);
        }
        i += ctx->num_additional_fused_ops;]=]
[=[        if (submit && enqueued) {
            const auto xe_ts0 = xe_prof ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
            submit_after(submit_node_idx, i + (int)ctx->num_additional_fused_ops);
            if (xe_prof) xe_sub_ns += std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - xe_ts0).count();
        }
        xe_act_step_end(ctx, cgraph, i);
        i += ctx->num_additional_fused_ops;]=])
xe_edit([=[    const uint32_t num_partials = ctx->do_add_rms_partials ? ggml_vk_rms_num_partials(ctx, dst) : 0;
    vk_op_binary_push_constants bin = ggml_vk_rms_norm_push_constants(src0, src1, dst, op_params[0], num_partials);

    if (ctx->fused_rms_norm_mode == RMS_NORM_MUL_ROPE ||]=]
[=[    const uint32_t num_partials = ctx->do_add_rms_partials ? ggml_vk_rms_num_partials(ctx, dst) : 0;
    vk_op_binary_push_constants bin = ggml_vk_rms_norm_push_constants(src0, src1, dst, op_params[0], num_partials);

    auto & xe = *static_cast<XeContext*>(ctx);
    if (xe_supported(ctx->device) && xe.fused_l2_norm && !ctx->do_add_rms_partials) {
        vk_pipeline xe_p = ctx->device->pipeline_dequant_mul_mat_vec_q8_1_f32[DMMV_WG_SIZE_LARGE][GGML_TYPE_Q8_0][6];
        if (xe_p) {
            ggml_tensor * sc = cgraph->nodes[node_idx + 1];
            vk_subbuffer d_X = ggml_vk_tensor_subbuffer(ctx, src0, true);
            vk_subbuffer d_D = ggml_vk_tensor_subbuffer(ctx, sc, true);
            const uint32_t s_off = uint32_t((d_X.size - ggml_nbytes(src0)) >> 4);
            const uint32_t d_off = uint32_t((d_D.size - ggml_nbytes(sc)) >> 4);
            const uint32_t n_rows = uint32_t(src0->ne[1] * src0->ne[2] * src0->ne[3]);
            vk_xe_l2_norm_pc pc = {
                (uint32_t)src0->ne[1], (uint32_t)src0->ne[2], (uint32_t)src0->ne[3], n_rows,
                uint32_t(src0->nb[1] >> 4), uint32_t(src0->nb[2] >> 4), uint32_t(src0->nb[3] >> 4),
                uint32_t(sc->nb[1] >> 4), uint32_t(sc->nb[2] >> 4), uint32_t(sc->nb[3] >> 4),
                op_params[0], xe.l2_scale, s_off, d_off
            };
            ggml_pipeline_request_descriptor_sets(ctx, xe_p, 1);
            ggml_vk_dispatch_pipeline(ctx, subctx, xe_p, { d_X, d_D }, pc, { (n_rows + 7u) / 8u, 1, 1 });
            ggml_vk_rms_norm_finish(ctx, src0);
            return;
        }
    }

    if (xe_supported(ctx->device) && xe.gdn_norm_z && !ctx->do_add_rms_partials) {
        vk_pipeline xe_p = ctx->device->pipeline_dequant_mul_mat_vec_q8_1_f32[DMMV_WG_SIZE_LARGE][GGML_TYPE_Q8_1][0];
        if (xe_p) {
            vk_subbuffer d_X  = ggml_vk_tensor_subbuffer(ctx, src0);
            vk_subbuffer d_W  = ggml_vk_tensor_subbuffer(ctx, xe.gdn_norm_w);
            vk_subbuffer d_Z  = ggml_vk_tensor_subbuffer(ctx, xe.gdn_norm_z, true);
            vk_subbuffer d_D  = ggml_vk_tensor_subbuffer(ctx, xe.gdn_norm_dst);
            vk_subbuffer d_Q8 = xe_act_acquire(ctx, xe.gdn_norm_dst, src0);
            const uint32_t z_off = uint32_t((d_Z.size - ggml_nbytes(xe.gdn_norm_z)) >> 4);
            struct { uint32_t n_heads; float eps; uint32_t emit_q8; uint32_t apply_silu; uint32_t z_off, z_tok_v4; } xe_pc = {
                uint32_t(src0->ne[1]*src0->ne[2]), op_params[0], d_Q8.buffer ? 1u : 0u, xe.gdn_apply_silu ? 1u : 0u, z_off, uint32_t(xe.gdn_norm_z->nb[2]/16)
            };
            ggml_pipeline_request_descriptor_sets(ctx, xe_p, 1);
            ggml_vk_dispatch_pipeline(ctx, subctx, xe_p,
                { d_X, d_W, d_Z, d_D, d_Q8.buffer ? d_Q8 : d_D }, xe_pc,
                { (xe_pc.n_heads + 7u) / 8u, 1, 1 });
            ggml_vk_rms_norm_finish(ctx, src0);
            return;
        }
    }

    if (xe_supported(ctx->device) && ctx->fused_rms_norm_mode == RMS_NORM_MUL &&
        !ctx->do_add_rms_partials &&
        src0->type == GGML_TYPE_F32 && src1->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32 &&
        src0->ne[0] == 1024 && ggml_is_matrix(src0) && src0->ne[1] <= 8 && ggml_nelements(src1) == 1024 &&
        ggml_is_contiguous(src0) && ggml_is_contiguous(src1) && ggml_is_contiguous(dst)) {
        vk_pipeline xe_p = ctx->device->pipeline_dequant_mul_mat_vec_q8_1_f32[DMMV_WG_SIZE_LARGE][GGML_TYPE_Q8_0][4];
        if (xe_p) {
            vk_subbuffer d_A = ggml_vk_tensor_subbuffer(ctx, src0);
            vk_subbuffer d_B = ggml_vk_tensor_subbuffer(ctx, src1);
            vk_subbuffer d_D = ggml_vk_tensor_subbuffer(ctx, dst);
            vk_subbuffer d_Q8 = xe_act_acquire(ctx, dst, src0);
            struct { uint32_t ncols; float eps; uint32_t emit_q8; uint32_t unused; } xe_pc = {
                (uint32_t)src0->ne[0], op_params[0], d_Q8.buffer ? 1u : 0u, 0u
            };
            ggml_pipeline_request_descriptor_sets(ctx, xe_p, 1);
            ggml_vk_dispatch_pipeline(ctx, subctx, xe_p,
                { d_A, d_B, d_D, d_Q8.buffer ? d_Q8 : d_D }, xe_pc, { 1, uint32_t(src0->ne[1]), 1 });
            ggml_vk_rms_norm_finish(ctx, src0);
            return;
        }
    }

    if (ctx->fused_rms_norm_mode == RMS_NORM_MUL_ROPE ||]=])
xe_edit([=[    memcpy(&scale,         (const float *) dst->op_params + 0, sizeof(float));
    memcpy(&max_bias,      (const float *) dst->op_params + 1, sizeof(float));
    memcpy(&logit_softcap, (const float *) dst->op_params + 2, sizeof(float));]=]
[=[    memcpy(&scale,         (const float *) dst->op_params + 0, sizeof(float));
    memcpy(&max_bias,      (const float *) dst->op_params + 1, sizeof(float));
    memcpy(&logit_softcap, (const float *) dst->op_params + 2, sizeof(float));

    if (xe_dispatch_fa_decode_256(ctx, subctx, q, k, v, mask, sinks, dst,
            scale, max_bias, logit_softcap, HSK, HSV, KV, (uint32_t)neq1, qk_ratio,
            kv_rows, bias_indexed)) {
        return;
    }

    if (xe_supported(ctx->device) &&
        N == 1 && neq3 == 1 && nek3 == 1 && nev3 == 1 &&
        HSK == 128 && HSV == 128 && qk_ratio == 2 && nek2 == nev2 &&
        q->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32 &&
        (k->type == GGML_TYPE_F16 || k->type == GGML_TYPE_Q8_0) &&
        (v->type == GGML_TYPE_F16 || v->type == GGML_TYPE_Q8_0) &&
        mask != nullptr && mask->type == GGML_TYPE_F16 &&
        nem0 >= KV && nem1 == 1 && nem2 == 1 && nem3 == 1 &&
        !sinks && !kv_rows && !bias_indexed &&
        max_bias == 0.0f && logit_softcap == 0.0f &&
        nbq0 == sizeof(float) && (nbq2 % 16) == 0 &&
        nb0 == sizeof(float) && nb1 == 128 * sizeof(float) &&
        (nbk1 % 4) == 0 && (nbk2 % 4) == 0 &&
        (nbv1 % 4) == 0 && (nbv2 % 4) == 0 &&
        mask->nb[0] == sizeof(ggml_fp16_t)) {
        vk_pipeline p_dec = ctx->device->pipeline_dequant_mul_mat_vec_q8_1_f32[DMMV_WG_SIZE_LARGE][GGML_TYPE_Q8_0][5];
        vk_pipeline p_red = ctx->device->pipeline_dequant_mul_mat_vec_q8_1_f32[DMMV_WG_SIZE_LARGE][GGML_TYPE_Q8_0][7];
        if (p_dec && p_red) {
            vk_subbuffer q_sub    = ggml_vk_tensor_subbuffer(ctx, q);
            vk_subbuffer k_sub    = ggml_vk_tensor_subbuffer(ctx, k);
            vk_subbuffer v_sub    = ggml_vk_tensor_subbuffer(ctx, v);
            vk_subbuffer mask_sub = ggml_vk_tensor_subbuffer(ctx, mask);
            vk_subbuffer dst_sub  = ggml_vk_tensor_subbuffer(ctx, dst);

            uint32_t split_k = 1;
            if (KV > 8192)      split_k = 16;
            else if (KV > 2048) split_k = 8;
            else if (KV > 512)  split_k = 4;

            const size_t sk_bytes = size_t(neq2) * split_k * 130 * sizeof(float);
            if (split_k > 1 && ctx->prealloc_size_split_k < sk_bytes) {
                ctx->prealloc_size_split_k = sk_bytes;
                ggml_vk_preallocate_buffers(ctx, subctx);
            }
            if (split_k > 1 && ctx->prealloc_split_k_need_sync) {
                ggml_vk_sync_buffers(ctx, subctx);
            }

            vk_subbuffer act_out = xe_act_acquire(ctx, dst, q);
            vk_subbuffer sk_sub  = split_k > 1 ? vk_subbuffer{ ctx->prealloc_split_k, 0, sk_bytes } : dst_sub;

            uint32_t flags = 0;
            if (k->type == GGML_TYPE_Q8_0) flags |= 1u;
            if (v->type == GGML_TYPE_Q8_0) flags |= 2u;
            if (act_out.buffer)            flags |= 4u;

            const vk_xe_fa_decode_pc xe_pc = {
                KV, split_k, flags, scale,
                (uint32_t)(nbq2 / 16),
                (uint32_t)(nbk1 / 4), (uint32_t)(nbk2 / 4),
                (uint32_t)(nbv1 / 4), (uint32_t)(nbv2 / 4),
                (uint32_t)nek2
            };

            ggml_pipeline_request_descriptor_sets(ctx, p_dec, 1);
            ggml_vk_dispatch_pipeline(ctx, subctx, p_dec,
                { q_sub, k_sub, v_sub, mask_sub, dst_sub, act_out.buffer ? act_out : dst_sub, sk_sub },
                xe_pc, { (uint32_t)(nek2 * split_k), 1, 1 });

            if (split_k > 1) {
                ggml_vk_sync_buffers(ctx, subctx);
                ggml_pipeline_request_descriptor_sets(ctx, p_red, 1);
                ggml_vk_dispatch_pipeline(ctx, subctx, p_red,
                    { sk_sub, dst_sub, act_out.buffer ? act_out : dst_sub },
                    xe_pc, { (uint32_t)neq2, 1, 1 });
                ctx->prealloc_split_k_need_sync = true;
            }
            return;
        }
    }]=])
xe_edit([=[void ggml_vk_pad(ggml_backend_vk_context * ctx, vk_context& subctx, const ggml_tensor * src0, ggml_tensor * dst) {]=]
[=[void ggml_vk_pad(ggml_backend_vk_context * ctx, vk_context& subctx, const ggml_tensor * src0, ggml_tensor * dst) {
    auto * xe = static_cast<XeContext*>(ctx);
    if (xe->draft_logits_tensor && xe_base_tensor(src0) == xe->draft_logits_tensor) {
        xe->draft_logits_pad = dst;
    }]=])
xe_edit([=[    bool done_one_iter = false;
    uint32_t dbl_buf_index = 0;
    size_t dbl_buf_size;]=]
[=[    bool done_one_iter = false;
    uint32_t dbl_buf_index = 0;
    size_t dbl_buf_size;
    {
        auto * xe = static_cast<XeContext*>(ctx);
        const ggml_tensor * xe_b = src0;
        while (xe_b && xe_b->view_src) xe_b = xe_b->view_src;
        if (xe_supported(ctx->device) && nrows == 1 && ncols == 248320 && k <= 16 &&
            ggml_is_contiguous(src0) && xe->draft_prefix &&
            (xe_b == xe->draft_logits_pad || xe_b == xe->draft_logits_tensor) &&
            (src0->view_offs % ctx->device->properties.limits.minStorageBufferOffsetAlignment) == 0) {
            vk_pipeline xe_tk = ctx->device->pipeline_dequant_mul_mat_vec_q8_1_f32[DMMV_WG_SIZE_LARGE][GGML_TYPE_Q8_1][5];
            if (xe_tk) {
                const uint32_t prefix = xe->draft_prefix;
                const uint32_t tail_start = 247808u;
                const uint32_t prefix_wgs = (prefix + 1023u) / 1024u;
                const uint32_t total_wgs = prefix_wgs + (ncols - tail_start + 1023u) / 1024u;
                const uint32_t num_dst_elements = total_wgs * k;
                dbl_buf_size = ROUNDUP_POW2(size_t(num_dst_elements) * 2 * sizeof(int),
                                            ctx->device->properties.limits.minStorageBufferOffsetAlignment);
                const size_t x_sz = dbl_buf_size * 2;
                if (ctx->prealloc_size_x < x_sz) {
                    ctx->prealloc_size_x = x_sz;
                    ggml_vk_preallocate_buffers(ctx, subctx);
                }
                const ggml_tensor * xe_src_t = (xe->draft_logits_skipped_pad && xe_b == xe->draft_logits_skipped_pad && src0->view_offs == 0)
                    ? xe->draft_logits_tensor : src0;
                vk_subbuffer src_buf = ggml_vk_tensor_subbuffer(ctx, xe_src_t);
                vk_subbuffer tmp_buf = { ctx->prealloc_x, 0, dbl_buf_size };
                struct { uint32_t prefix, tail_start, total_vocab, k, prefix_wgs; } tk_pc = {
                    prefix, tail_start, ncols, k, prefix_wgs
                };
                ggml_pipeline_request_descriptor_sets(ctx, xe_tk, 1);
                ggml_vk_dispatch_pipeline(ctx, subctx, xe_tk, { src_buf, tmp_buf }, tk_pc, { total_wgs, 1, 1 });
                ggml_vk_sync_buffers(ctx, subctx);
                num_elements = num_dst_elements;
                dbl_buf_index = 0;
                done_one_iter = true;
            }
        }
    }]=])
xe_edit([=[        auto const &add_pattern_alloc_deps = [&](const std::initializer_list<ggml_op> &pattern, int last_node) {
            // Keep external inputs alive through the fused output.
            std::set<ggml_tensor *> seen;
            for (size_t j = 0; j < pattern.size(); ++j) {
                ggml_tensor * node = graph->nodes[first_unused + j];
                for (uint32_t s = 0; s < GGML_MAX_SRC; ++s) {
                    ggml_tensor * src = node->src[s];
                    if (src && seen.insert(src).second) {
                        params->add_alloc_dep(params->user_data, src, graph->nodes[last_node]);
                    }
                }
                seen.insert(node);
            }
        };]=]
[=[        auto const &add_pattern_alloc_deps = [&](const std::initializer_list<ggml_op> &pattern, int last_node) {
            // Keep external inputs alive through the fused output.
            const ggml_tensor * seen[32];
            int n_seen = 0;
            auto insert_seen = [&](const ggml_tensor * t) {
                for (int s_i = 0; s_i < n_seen; ++s_i) {
                    if (seen[s_i] == t) return false;
                }
                if (n_seen < 32) seen[n_seen++] = t;
                return true;
            };
            for (size_t j = 0; j < pattern.size(); ++j) {
                ggml_tensor * node = graph->nodes[first_unused + j];
                for (uint32_t s = 0; s < GGML_MAX_SRC; ++s) {
                    ggml_tensor * src = node->src[s];
                    if (src && insert_seen(src)) {
                        params->add_alloc_dep(params->user_data, src, graph->nodes[last_node]);
                    }
                }
                insert_seen(node);
            }
        };]=])
xe_edit([=[    const bool xe_fa_candidate = xe_fa_supported_platform && neq0 % 32 == 0 && nev0 % 16 == 0 &&
                                 q->type == GGML_TYPE_F32 && k->type == GGML_TYPE_F16 && v->type == GGML_TYPE_F16 &&
                                 mask != nullptr && mask->type == GGML_TYPE_F16 &&
                                 ggml_get_op_params_f32(dst, 1) == 0.0f && ggml_get_op_params_f32(dst, 2) == 0.0f &&
                                 tensor_aligned_with(k, 16u) && tensor_aligned_with(v, 16u);]=]
[=[    const bool xe_q8_prefill = xe_supported(ctx->device) && neq1 >= 64 && HSK == 128 && HSV == 128 &&
                                 k->type == GGML_TYPE_Q8_0 && v->type == GGML_TYPE_Q8_0 &&
                                 is_dense_kv_cache(k) && is_dense_kv_cache(v);
    const bool xe_fa_candidate = xe_fa_supported_platform && neq0 % 32 == 0 && nev0 % 16 == 0 &&
                                 q->type == GGML_TYPE_F32 &&
                                 ((k->type == GGML_TYPE_F16 && v->type == GGML_TYPE_F16 &&
                                   tensor_aligned_with(k, 16u) && tensor_aligned_with(v, 16u)) ||
                                  xe_q8_prefill) &&
                                 mask != nullptr && mask->type == GGML_TYPE_F16 &&
                                 ggml_get_op_params_f32(dst, 1) == 0.0f && ggml_get_op_params_f32(dst, 2) == 0.0f;]=])
xe_edit([=[                                // Intel Xe1 regresses, see PR 25494
                                (ctx->device->vendor_id != VK_VENDOR_ID_INTEL || xe_fa_rows_prefill ||
                                 (ctx->device->coopmat_support && ctx->device->architecture != vk_device_architecture::INTEL_XE1)) &&]=]
[=[                                // Intel Xe1 regresses, see PR 25494
                                (ctx->device->vendor_id != VK_VENDOR_ID_INTEL || xe_fa_rows_prefill || xe_q8_prefill ||
                                 (ctx->device->coopmat_support && ctx->device->architecture != vk_device_architecture::INTEL_XE1)) &&]=])
xe_edit([=[    bool xe_fa_opt = xe_fa_candidate && !use_sparse && (!kv_rows || compact_kv || !xe_fa_rows_prefill);]=]
[=[    bool xe_fa_opt = xe_fa_candidate && !use_sparse && (!kv_rows || compact_kv || !xe_fa_rows_prefill) &&
                     (use_dequant_kv || (k->type == GGML_TYPE_F16 && v->type == GGML_TYPE_F16));]=])
xe_edit([=[        uint32_t head_stride_k = uint32_t((compact_kv ? nbk2_eff : nbk2) / ggml_type_size(k->type));
        uint32_t head_stride_v = uint32_t((compact_kv ? nbv2_eff : nbv2) / ggml_type_size(v->type));
        uint32_t batch_stride_q = uint32_t(nbq3 / ggml_type_size(q->type));
        uint32_t batch_stride_k = uint32_t((compact_kv ? nbk3_eff : nbk3) / ggml_type_size(k->type));
        uint32_t batch_stride_v = uint32_t((compact_kv ? nbv3_eff : nbv3) / ggml_type_size(v->type));]=]
[=[        const bool deq_f16 = use_dequant_kv && !kv_raw_strided;
        uint32_t head_stride_k = uint32_t((compact_kv || deq_f16 ? nbk2_eff : nbk2) / (deq_f16 ? sizeof(ggml_fp16_t) : ggml_type_size(k->type)));
        uint32_t head_stride_v = uint32_t((compact_kv || deq_f16 ? nbv2_eff : nbv2) / (deq_f16 ? sizeof(ggml_fp16_t) : ggml_type_size(v->type)));
        uint32_t batch_stride_q = uint32_t(nbq3 / ggml_type_size(q->type));
        uint32_t batch_stride_k = uint32_t((compact_kv || deq_f16 ? nbk3_eff : nbk3) / (deq_f16 ? sizeof(ggml_fp16_t) : ggml_type_size(k->type)));
        uint32_t batch_stride_v = uint32_t((compact_kv || deq_f16 ? nbv3_eff : nbv3) / (deq_f16 ? sizeof(ggml_fp16_t) : ggml_type_size(v->type)));]=])


xe_edit([=[                        if (ggml_vk_tensors_overlap(src, dst, op_srcs_fused_elementwise[k])) {]=]
[=[                        // Each workgroup owns its state column (or convolution channel).
                        const auto * copy = static_cast<XeContext*>(ctx)->recurrent_copy;
                        const bool own_state = copy && dst == copy &&
                            (src == copy->src[1] || src == cgraph->nodes[i]->src[cgraph->nodes[i]->op == GGML_OP_CONCAT ? 0 : 5]);
                        if (ggml_vk_tensors_overlap(src, dst, own_state || op_srcs_fused_elementwise[k])) {]=])
xe_edit([=[        ggml_vk_concat(ctx, compute_ctx, src0, src1, node);]=]
[=[        if (static_cast<XeContext*>(ctx)->recurrent_copy) {
            xe_dispatch_recurrent(ctx, compute_ctx, node, cgraph->nodes[node_idx + ctx->num_additional_fused_ops]);
        } else if (xe_dispatch_conv_replay(ctx, compute_ctx, cgraph, node_idx)) {
        } else {
            ggml_vk_concat(ctx, compute_ctx, src0, src1, node);
        }]=])
xe_edit([=[        ggml_vk_gated_delta_net(ctx, compute_ctx, node);]=]
[=[        if (static_cast<XeContext*>(ctx)->recurrent_copy) {
            xe_dispatch_recurrent(ctx, compute_ctx, node, cgraph->nodes[node_idx + ctx->num_additional_fused_ops]);
        } else {
            ggml_vk_gated_delta_net(ctx, compute_ctx, node);
        }]=])

# On shared-power Intel GPUs the last part of the graph includes the large
# vocabulary projection. Block on the final fence instead of spinning a CPU
# core while the GPU streams those weights. Preserve upstream behavior for A/B.
xe_edit([=[void ggml_vk_wait_for_fence(ggml_backend_vk_context * ctx) {]=]
[=[static bool xe_blocking_wait(const vk_device & device) {
    static const bool spin = std::getenv("TF_XE_SPIN_WAIT") != nullptr;
    return !spin && xe_supported(device);
}

void ggml_vk_wait_for_fence(ggml_backend_vk_context * ctx) {]=])
xe_edit([=[    // Spin (w/pause) waiting for the graph to finish executing.]=]
[=[    if (xe_blocking_wait(ctx->device)) {
        static const bool xe_prof = std::getenv("TF_XE_PROF") != nullptr;
        const auto t0 = xe_prof ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        VK_CHECK(ctx->device->device.waitForFences({ ctx->fence }, true, UINT64_MAX), "Xe graph completion", ctx->device);
        if (xe_prof) {
            const uint64_t us = std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - t0).count();
            static std::atomic<uint64_t> tot_us{0}, cnt{0};
            static bool reg = (std::atexit([]() {
                fprintf(stderr, "XE_PROF wait_fence: %llu calls, %.2f ms (avg %.1f us)\n",
                        (unsigned long long)cnt.load(), tot_us.load()/1000.0, cnt.load() ? double(tot_us.load())/cnt.load() : 0.0);
            }), true);
            (void)reg;
            tot_us += us;
            cnt++;
        }
        ctx->device->device.resetFences({ ctx->fence });
        return;
    }
    // Spin (w/pause) waiting for the graph to finish executing.]=])
xe_edit([=[        bool almost_ready = (cgraph->n_nodes - i) < cgraph->n_nodes / 5;]=]
[=[        bool almost_ready = (cgraph->n_nodes - i) < cgraph->n_nodes / 5 && !xe_blocking_wait(ctx->device);]=])
xe_edit([=[    for (int i = 0; i < cgraph->n_nodes; i++) {
        if (first_node_in_batch) {]=]
[=[    for (int i = 0; i < cgraph->n_nodes; i++) {
        if (xe_should_skip_node(ctx, i)) {
            continue;
        }
        if (first_node_in_batch) {]=])
xe_edit([=[        ggml_vk_pad(ctx, compute_ctx, src0, node);]=]
[=[        if (!xe_maybe_skip_draft_pad(ctx, cgraph, node_idx, src0, node)) {
            ggml_vk_pad(ctx, compute_ctx, src0, node);
        }]=])
xe_edit([=[        if (ctx->fused_topk_qsa) {
            ggml_vk_topk_qsa(ctx, compute_ctx, cgraph, node_idx);
        } else {
            ggml_vk_get_rows(ctx, compute_ctx, src0, src1, node);
        }]=]
[=[        if (ctx->fused_topk_qsa) {
            ggml_vk_topk_qsa(ctx, compute_ctx, cgraph, node_idx);
        } else {
            ggml_tensor xe_remap_scratch;
            ggml_vk_get_rows(ctx, compute_ctx, xe_remap_draft_logits_src(ctx, src0, &xe_remap_scratch), src1, node);
        }]=])
xe_edit([=[        ggml_vk_cpy(ctx, compute_ctx, src0, node);]=]
[=[        if (!xe_dispatch_gdn_store(ctx, compute_ctx, cgraph, node_idx)) {
            ggml_vk_cpy(ctx, compute_ctx, src0, node);
        }]=])
xe_edit([=[    VK_LOG_DEBUG("ggml_backend_vk_get_tensor_2d_async(" << size << ", " << n_copies << ")");
    ggml_backend_vk_context * ctx = (ggml_backend_vk_context *)backend->context;]=]
[=[    VK_LOG_DEBUG("ggml_backend_vk_get_tensor_2d_async(" << size << ", " << n_copies << ")");
    ggml_backend_vk_context * ctx = (ggml_backend_vk_context *)backend->context;
    {
        auto * xe = static_cast<XeContext*>(ctx);
        if (xe->last_topk_tensor && tensor == xe->last_topk_tensor &&
            offset == 0 && n_copies == 1 &&
            size == size_t(xe->last_topk_ncols) * 248320u * sizeof(float)) {
            size = 34u * sizeof(uint32_t);
            n_copies = xe->last_topk_ncols;
            stride_tensor = 248320u * sizeof(uint32_t);
            stride_data = 248320u * sizeof(uint32_t);
            xe->last_topk_tensor = nullptr;
        }
    }]=])
xe_edit([=[        auto const &overlaps_unsynced = [&](const ggml_tensor *node, const std::vector<const ggml_tensor *> &unsynced_nodes) -> bool {
            if (unsynced_nodes.size() == 0) {
                return false;
            }
            auto n_base = vk_tensor_offset(node) + node->view_offs;
            auto n_size = ggml_nbytes(node);
            ggml_backend_vk_buffer_context * a_buf_ctx = (ggml_backend_vk_buffer_context *)node->buffer->context;
            vk_buffer a_buf = a_buf_ctx->dev_buffer;
            for (auto &other : unsynced_nodes) {
                ggml_backend_vk_buffer_context * o_buf_ctx = (ggml_backend_vk_buffer_context *)other->buffer->context;
                vk_buffer o_buf = o_buf_ctx->dev_buffer;
                if (a_buf == o_buf) {
                    auto o_base = vk_tensor_offset(other) + other->view_offs;
                    auto o_size = ggml_nbytes(other);

                    if ((o_base <= n_base && n_base < o_base + o_size) ||
                        (n_base <= o_base && o_base < n_base + n_size)) {
                        return true;
                    }
                }
            }
            return false;
        };

        // For all fused ops, check if the destination node or any of the source
        // nodes require synchronization.
        for (int32_t i = 0; i < ctx->num_additional_fused_ops + 1 && !need_sync; ++i) {
            const ggml_tensor *cur_node = cgraph->nodes[node_idx + i];
            // If the node actually writes to memory, then check if it needs to sync
            if (ctx->fused_ops_write_mask & (1 << i)) {
                if (overlaps_unsynced(cur_node, ctx->unsynced_nodes_read) || overlaps_unsynced(cur_node, ctx->unsynced_nodes_written)) {
                    need_sync = true;
                    break;
                }
            }
            for (uint32_t j = 0; j < GGML_MAX_SRC; ++j) {
                if (!cur_node->src[j]) {
                    continue;
                }
                if (overlaps_unsynced(cur_node->src[j], ctx->unsynced_nodes_written)) {
                    need_sync = true;
                    break;
                }
            }
        }

        if (need_sync) {
            if (vk_enable_sync_logger) {
                std::cerr <<  "sync" << std::endl;
            }
            ctx->unsynced_nodes_written.clear();
            ctx->unsynced_nodes_read.clear();
            ggml_vk_sync_buffers(ctx, compute_ctx);

            if (vk_perf_logger_enabled && vk_perf_logger_concurrent) {
                ctx->query_node_idx[ctx->query_idx] = node_idx;
                compute_ctx->s->buffer->buf.writeTimestamp(vk::PipelineStageFlagBits::eAllCommands, ctx->query_pool, ctx->query_idx++);
                ggml_vk_sync_buffers(ctx, compute_ctx);
            }
        }
        // Add all fused nodes to the unsynchronized lists.
        for (int32_t i = 0; i < ctx->num_additional_fused_ops + 1; ++i) {
            const ggml_tensor *cur_node = cgraph->nodes[node_idx + i];
            // Multiple outputs could be written, e.g. in topk_moe. Add them all to the list.
            if (ctx->fused_ops_write_mask & (1 << i)) {
                ctx->unsynced_nodes_written.push_back(cur_node);
            }
            for (uint32_t j = 0; j < GGML_MAX_SRC; ++j) {
                if (!cur_node->src[j]) {
                    continue;
                }
                ctx->unsynced_nodes_read.push_back(cur_node->src[j]);
            }
        }]=]
[=[        const ggml_tensor * xe_w_nodes[16];
        const ggml_tensor * xe_r_nodes[16 * GGML_MAX_SRC];
        int xe_nw = 0, xe_nr = 0;
        const XeContext::ConvReplayPlan * xe_crp = (node->op == GGML_OP_CONCAT) ? xe_get_conv_replay_plan(ctx, node_idx) : nullptr;
        const XeContext::GdnStorePlan * xe_gsp = (!xe_crp && node->op == GGML_OP_CPY) ? xe_get_gdn_store_plan(ctx, node_idx) : nullptr;
        if (xe_crp) {
            xe_w_nodes[xe_nw++] = xe_crp->dst;
            xe_w_nodes[xe_nw++] = xe_crp->hist_dst;
            xe_r_nodes[xe_nr++] = xe_crp->hist;
            xe_r_nodes[xe_nr++] = xe_crp->qkv;
            xe_r_nodes[xe_nr++] = xe_crp->w;
        } else if (xe_gsp) {
            xe_w_nodes[xe_nw++] = xe_gsp->spk_dst;
            xe_w_nodes[xe_nw++] = xe_gsp->spv_dst;
            xe_w_nodes[xe_nw++] = xe_gsp->spg_dst;
            xe_w_nodes[xe_nw++] = xe_gsp->spb_dst;
            xe_r_nodes[xe_nr++] = xe_gsp->k;
            xe_r_nodes[xe_nr++] = xe_gsp->v;
            xe_r_nodes[xe_nr++] = xe_gsp->g;
            xe_r_nodes[xe_nr++] = xe_gsp->b;
        } else {
            for (int32_t i = 0; i < ctx->num_additional_fused_ops + 1; ++i) {
                const ggml_tensor *cur_node = cgraph->nodes[node_idx + i];
                if (ctx->fused_ops_write_mask & (1 << i)) {
                    xe_w_nodes[xe_nw++] = cur_node;
                }
                for (uint32_t j = 0; j < GGML_MAX_SRC; ++j) {
                    if (cur_node->src[j]) xe_r_nodes[xe_nr++] = cur_node->src[j];
                }
            }
        }
        static const bool xe_no_fast_sync = std::getenv("TF_XE_NO_FAST_SYNC") != nullptr;
        if (xe_no_fast_sync) {
            auto const &overlaps_unsynced = [&](const ggml_tensor *node, const std::vector<const ggml_tensor *> &unsynced_nodes) -> bool {
                if (unsynced_nodes.size() == 0) {
                    return false;
                }
                auto n_base = vk_tensor_offset(node) + node->view_offs;
                auto n_size = ggml_nbytes(node);
                ggml_backend_vk_buffer_context * a_buf_ctx = (ggml_backend_vk_buffer_context *)node->buffer->context;
                vk_buffer a_buf = a_buf_ctx->dev_buffer;
                for (auto &other : unsynced_nodes) {
                    ggml_backend_vk_buffer_context * o_buf_ctx = (ggml_backend_vk_buffer_context *)other->buffer->context;
                    vk_buffer o_buf = o_buf_ctx->dev_buffer;
                    if (a_buf == o_buf) {
                        auto o_base = vk_tensor_offset(other) + other->view_offs;
                        auto o_size = ggml_nbytes(other);

                        if ((o_base <= n_base && n_base < o_base + o_size) ||
                            (n_base <= o_base && o_base < n_base + n_size)) {
                            return true;
                        }
                    }
                }
                return false;
            };
            for (int wi = 0; wi < xe_nw && !need_sync; ++wi) {
                if (overlaps_unsynced(xe_w_nodes[wi], ctx->unsynced_nodes_read) ||
                    overlaps_unsynced(xe_w_nodes[wi], ctx->unsynced_nodes_written)) {
                    need_sync = true;
                }
            }
            for (int ri = 0; ri < xe_nr && !need_sync; ++ri) {
                if (overlaps_unsynced(xe_r_nodes[ri], ctx->unsynced_nodes_written)) {
                    need_sync = true;
                }
            }
            if (need_sync) {
                if (vk_enable_sync_logger) std::cerr << "sync" << std::endl;
                ctx->unsynced_nodes_written.clear();
                ctx->unsynced_nodes_read.clear();
                ggml_vk_sync_buffers(ctx, compute_ctx);
                if (vk_perf_logger_enabled && vk_perf_logger_concurrent) {
                    ctx->query_node_idx[ctx->query_idx] = node_idx;
                    compute_ctx->s->buffer->buf.writeTimestamp(vk::PipelineStageFlagBits::eAllCommands, ctx->query_pool, ctx->query_idx++);
                    ggml_vk_sync_buffers(ctx, compute_ctx);
                }
            }
            for (int wi = 0; wi < xe_nw; ++wi) ctx->unsynced_nodes_written.push_back(xe_w_nodes[wi]);
            for (int ri = 0; ri < xe_nr; ++ri) ctx->unsynced_nodes_read.push_back(xe_r_nodes[ri]);
        } else {
            auto & xe_s = *static_cast<XeContext*>(ctx);
            auto * xe_gc_sync = (!g_xe_no_sync_cache_cm && !vk_perf_logger_enabled && !vk_enable_sync_logger && !ctx->device->disable_fusion)
                ? xe_s.active_graph_cache : nullptr;
            if (xe_gc_sync && xe_gc_sync->sync_ready && size_t(node_idx) < xe_gc_sync->steps.size() && xe_gc_sync->steps[node_idx].valid) {
                need_sync = xe_gc_sync->steps[node_idx].sync_before != 0u;
                if (need_sync) {
                    ggml_vk_sync_buffers(ctx, compute_ctx);
                }
            } else {
                auto const & xe_span = [&](const ggml_tensor * t) -> XeContext::XeSyncSpan {
                    const auto * bc = (const ggml_backend_vk_buffer_context *)t->buffer->context;
                    const size_t s = vk_tensor_offset(t) + t->view_offs;
                    return { bc->dev_buffer.get(), s, s + ggml_nbytes(t) };
                };
                auto const & xe_overlaps = [&](const XeContext::XeSyncSpan & sp,
                                               const std::vector<XeContext::XeSyncSpan> & list,
                                               const void * const bufs[8], uint32_t nbufs) -> bool {
                    if (list.empty() || sp.start >= sp.end) return false;
                    if (nbufs <= 8u) {
                        bool hit = false;
                        for (uint32_t bi = 0; bi < nbufs; ++bi) {
                            if (bufs[bi] == sp.buf) { hit = true; break; }
                        }
                        if (!hit) return false;
                    }
                    for (const auto & o : list) {
                        if (o.buf == sp.buf && o.start < sp.end && sp.start < o.end) return true;
                    }
                    return false;
                };
                auto const & xe_add_buf = [&](const void * b, const void * bufs[8], uint32_t & nbufs) {
                    if (nbufs > 8u) return;
                    for (uint32_t bi = 0; bi < nbufs; ++bi) {
                        if (bufs[bi] == b) return;
                    }
                    if (nbufs < 8u) bufs[nbufs++] = b;
                    else nbufs = 9u;
                };
                XeContext::XeSyncSpan w_spans[16];
                XeContext::XeSyncSpan r_spans[16 * GGML_MAX_SRC];
                bool r_is_weight[16 * GGML_MAX_SRC];
                for (int wi = 0; wi < xe_nw; ++wi) {
                    w_spans[wi] = xe_span(xe_w_nodes[wi]);
                    if (!need_sync && (xe_overlaps(w_spans[wi], xe_s.sync_reads, xe_s.read_bufs, xe_s.n_read_bufs) ||
                                       xe_overlaps(w_spans[wi], xe_s.sync_writes, xe_s.write_bufs, xe_s.n_write_bufs))) {
                        need_sync = true;
                    }
                }
                for (int ri = 0; ri < xe_nr; ++ri) {
                    const ggml_tensor * sj = xe_r_nodes[ri];
                    const auto sp = xe_span(sj);
                    if (!need_sync && xe_overlaps(sp, xe_s.sync_writes, xe_s.write_bufs, xe_s.n_write_bufs)) {
                        need_sync = true;
                    }
                    r_spans[ri] = sp;
                    r_is_weight[ri] = (sj->op == GGML_OP_NONE && !sj->view_src &&
                        (sj->flags & GGML_TENSOR_FLAG_INPUT) == 0 &&
                        ggml_backend_buffer_get_usage(sj->buffer) == GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
                }
                if (xe_gc_sync && size_t(node_idx) < xe_gc_sync->steps.size()) {
                    xe_gc_sync->steps[node_idx].sync_before = need_sync ? 1u : 0u;
                }
                if (need_sync) {
                    if (vk_enable_sync_logger) std::cerr << "sync" << std::endl;
                    xe_s.sync_writes.clear();
                    xe_s.sync_reads.clear();
                    xe_s.n_write_bufs = 0;
                    xe_s.n_read_bufs = 0;
                    ggml_vk_sync_buffers(ctx, compute_ctx);
                    if (vk_perf_logger_enabled && vk_perf_logger_concurrent) {
                        ctx->query_node_idx[ctx->query_idx] = node_idx;
                        compute_ctx->s->buffer->buf.writeTimestamp(vk::PipelineStageFlagBits::eAllCommands, ctx->query_pool, ctx->query_idx++);
                        ggml_vk_sync_buffers(ctx, compute_ctx);
                    }
                }
                for (int wi = 0; wi < xe_nw; ++wi) {
                    xe_s.sync_writes.push_back(w_spans[wi]);
                    xe_add_buf(w_spans[wi].buf, xe_s.write_bufs, xe_s.n_write_bufs);
                }
                for (int ri = 0; ri < xe_nr; ++ri) {
                    if (!r_is_weight[ri]) {
                        xe_s.sync_reads.push_back(r_spans[ri]);
                        xe_add_buf(r_spans[ri].buf, xe_s.read_bufs, xe_s.n_read_bufs);
                    }
                }
            }
        }]=])
xe_edit([=[    ggml_backend_vk_context * ctx = (ggml_backend_vk_context *)backend->context;

    if (ctx->device->disable_graph_optimize) {]=]
[=[    ggml_backend_vk_context * ctx = (ggml_backend_vk_context *)backend->context;
    static_cast<XeContext*>(ctx)->graph_epoch++;

    if (ctx->device->disable_graph_optimize) {]=])
xe_edit([=[    ctx->unsynced_nodes_written.clear();
    ctx->unsynced_nodes_read.clear();]=]
[=[    ctx->unsynced_nodes_written.clear();
    ctx->unsynced_nodes_read.clear();
    {
        auto & xe_s = *static_cast<XeContext*>(ctx);
        xe_s.sync_writes.clear();
        xe_s.sync_reads.clear();
        xe_s.n_write_bufs = 0;
        xe_s.n_read_bufs = 0;
    }]=])
xe_edit([=[        ggml_vk_argmax(ctx, compute_ctx, src0, node);]=]
[=[        if (!xe_dispatch_argmax(ctx, compute_ctx, src0, node)) {
            ggml_vk_argmax(ctx, compute_ctx, src0, node);
        }]=])
xe_edit([=[    if (!ctx->device->support_async) {
        ggml_vk_synchronize(ctx);
    }

    return GGML_STATUS_SUCCESS;]=]
[=[    if (xe_gc_ent && !xe_fc_hit) {
        xe_gc_ent->partials_size = ctx->prealloc_size_add_rms_partials;
        xe_gc_ent->fuse_ready = true;
        xe_gc_ent->sync_ready = (!g_xe_no_sync_cache_cm && !g_xe_no_fast_sync_cm && !vk_enable_sync_logger);
    }
    if (!ctx->device->support_async) {
        ggml_vk_synchronize(ctx);
    }
    if (xe_prof) {
        const uint64_t us = std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - xe_gc_t0).count();
        const uint64_t prep_us = std::chrono::duration_cast<std::chrono::microseconds>(xe_gc_t1 - xe_gc_t0).count();
        static struct alignas(64) {
            uint64_t tgt_us = 0, tgt_prep = 0, tgt_fuse = 0, tgt_build = 0, tgt_sub = 0, tgt_cnt = 0;
            uint64_t dft_us = 0, dft_cnt = 0, sub_cnt = 0;
        } xe_p;
        static bool reg = (std::atexit([]() {
            fprintf(stderr, "XE_PROF graph_compute: tgt=%llu (%.2f ms, avg %.1f us: prep=%.1f fuse=%.1f build=%.1f sub=%.1f) dft=%llu (%.2f ms, avg %.1f us) submits=%llu\n",
                    (unsigned long long)xe_p.tgt_cnt, xe_p.tgt_us/1000.0,
                    xe_p.tgt_cnt ? double(xe_p.tgt_us)/xe_p.tgt_cnt : 0.0,
                    xe_p.tgt_cnt ? double(xe_p.tgt_prep)/xe_p.tgt_cnt : 0.0,
                    xe_p.tgt_cnt ? double(xe_p.tgt_fuse)/xe_p.tgt_cnt : 0.0,
                    xe_p.tgt_cnt ? double(xe_p.tgt_build)/xe_p.tgt_cnt : 0.0,
                    xe_p.tgt_cnt ? double(xe_p.tgt_sub)/xe_p.tgt_cnt : 0.0,
                    (unsigned long long)xe_p.dft_cnt, xe_p.dft_us/1000.0,
                    xe_p.dft_cnt ? double(xe_p.dft_us)/xe_p.dft_cnt : 0.0,
                    (unsigned long long)xe_p.sub_cnt);
        }), true);
        (void)reg;
        if (cgraph->n_nodes > 200) {
            xe_p.tgt_us += us; xe_p.tgt_prep += prep_us;
            xe_p.tgt_fuse += xe_fuse_ns / 1000; xe_p.tgt_build += xe_build_ns / 1000; xe_p.tgt_sub += xe_sub_ns / 1000;
            xe_p.tgt_cnt++;
        }
        else { xe_p.dft_us += us; xe_p.dft_cnt++; }
        xe_p.sub_cnt += submit_count;
    }

    return GGML_STATUS_SUCCESS;]=])
