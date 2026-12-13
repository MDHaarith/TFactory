#include "xe_decode.hpp"
#include "xe_pack.hpp"
#include "ggml-impl.h"
#include <algorithm>
#include <atomic>
#include <cstdlib>
#include <cmath>
#include <thread>
#include <unordered_set>

const uint32_t xe_shader[] = {
#include "xe_q8.inc"
};
const size_t xe_shader_size = sizeof(xe_shader);

const uint32_t xe_swiglu_shader[] = {
#include "xe_swiglu.inc"
};
const size_t xe_swiglu_shader_size = sizeof(xe_swiglu_shader);

const uint32_t xe_qkv_shader[] = {
#include "xe_qkv.inc"
};
const size_t xe_qkv_shader_size = sizeof(xe_qkv_shader);

const uint32_t xe_rms_q8_shader[] = {
#include "xe_rms_q8.inc"
};
const size_t xe_rms_q8_shader_size = sizeof(xe_rms_q8_shader);

const uint32_t xe_fa_decode_shader[] = {
#include "xe_fa_decode.inc"
};
const size_t xe_fa_decode_shader_size = sizeof(xe_fa_decode_shader);

const uint32_t xe_fa_reduce_shader[] = {
#include "xe_fa_reduce.inc"
};
const size_t xe_fa_reduce_shader_size = sizeof(xe_fa_reduce_shader);

const uint32_t xe_l2_norm_shader[] = {
#include "xe_l2_norm.inc"
};
const size_t xe_l2_norm_shader_size = sizeof(xe_l2_norm_shader);

const uint32_t xe_gdn_norm_q8_shader[] = {
#include "xe_gdn_norm_q8.inc"
};
const size_t xe_gdn_norm_q8_shader_size = sizeof(xe_gdn_norm_q8_shader);

const uint32_t xe_sigmoid_mul_q8_shader[] = {
#include "xe_sigmoid_mul_q8.inc"
};
const size_t xe_sigmoid_mul_q8_shader_size = sizeof(xe_sigmoid_mul_q8_shader);

const uint32_t xe_ssm_gate_shader[] = {
#include "xe_ssm_gate.inc"
};
const size_t xe_ssm_gate_shader_size = sizeof(xe_ssm_gate_shader);

const uint32_t xe_gdn_shader[] = {
#include "xe_gdn.inc"
};
const size_t xe_gdn_shader_size = sizeof(xe_gdn_shader);

const uint32_t xe_gdn_conv_silu_shader[] = {
#include "xe_gdn_conv_silu.inc"
};
const size_t xe_gdn_conv_silu_shader_size = sizeof(xe_gdn_conv_silu_shader);

const uint32_t xe_topk_shortlist_shader[] = {
#include "xe_topk_shortlist.inc"
};
const size_t xe_topk_shortlist_shader_size = sizeof(xe_topk_shortlist_shader);

uint32_t xe_rows() {
    return 2;
}

bool xe_supported(const vk_device& device) {
    return device->vendor_id == VK_VENDOR_ID_INTEL && device->uma &&
           device->integer_dot_signed && device->integer_dot_product &&
           device->subgroup_arithmetic && device->subgroup_shuffle &&
           device->subgroup_ballot &&
           device->subgroup_size_control &&
           device->subgroup_require_full_support &&
           device->subgroup_min_size <= 16 && device->subgroup_max_size >= 16 &&
           !std::getenv("TFACTORY_STOCK");
}

bool xe_eligible_weight(ggml_backend_vk_context* ctx, const ggml_tensor* weight) {
    return weight && weight->type == GGML_TYPE_Q8_0 &&
           ggml_is_matrix(weight) &&
           weight->ne[0] % 512 == 0 && weight->ne[1] % xe_rows() == 0 &&
           ggml_nbytes(weight) <= ctx->device->properties.limits.maxStorageBufferRange &&
           ggml_is_contiguous(weight) &&
           weight->buffer && ggml_backend_buffer_get_usage(weight->buffer) == GGML_BACKEND_BUFFER_USAGE_WEIGHTS &&
           xe_supported(ctx->device);
}

bool xe_decode_matrix(ggml_backend_vk_context* ctx, const ggml_tensor* weight, const ggml_tensor* input) {
    if (!input || input->type != GGML_TYPE_F32 ||
        !ggml_is_matrix(input) || input->ne[1] < 1 || input->ne[1] > 8 ||
        (input->ne[1] > 1 && std::getenv("TF_XE_NO_VERIFY_KERNELS")) ||
        !ggml_is_contiguous(input))
        return false;
    return xe_eligible_weight(ctx, weight);
}

static bool xe_swiglu_weights_match(ggml_backend_vk_context* ctx, const ggml_cgraph* graph, int index,
                                    const ggml_tensor*& gateWeight, const ggml_tensor*& upWeight) {
    if (index + 2 >= graph->n_nodes ||
        graph->nodes[index]->op != GGML_OP_MUL_MAT ||
        graph->nodes[index + 1]->op != GGML_OP_MUL_MAT ||
        graph->nodes[index + 2]->op != GGML_OP_GLU)
        return false;
    const auto* glu = graph->nodes[index + 2];
    const auto* gate = glu->src[0];
    const auto* up = glu->src[1];
    const auto* a = graph->nodes[index];
    const auto* b = graph->nodes[index + 1];
    if (!((a == gate && b == up) || (a == up && b == gate)) ||
        ggml_get_glu_op(glu) != GGML_GLU_OP_SWIGLU || ggml_get_op_params_i32(glu, 1) ||
        glu->type != GGML_TYPE_F32 || !ggml_is_contiguous(glu) ||
        gate->src[1] != up->src[1] || gate->src[2] || up->src[2] ||
        gate->src[0]->ne[0] % 512 || gate->src[0]->ne[1] % 32 ||
        !ggml_are_same_shape(gate->src[0], up->src[0]) || std::getenv("TF_NO_FUSION"))
        return false;
    if (!xe_eligible_weight(ctx, gate->src[0]) || !xe_eligible_weight(ctx, up->src[0]) ||
        !ggml_can_fuse_subgraph(graph, index, {GGML_OP_MUL_MAT, GGML_OP_MUL_MAT, GGML_OP_GLU}, {index + 2}))
        return false;
    gateWeight = gate->src[0];
    upWeight = up->src[0];
    return true;
}

void xe_clear_step_fusions(ggml_backend_vk_context* ctx) {
    auto& xe = *static_cast<XeContext*>(ctx);
    xe.fused_l2_norm = false;
    xe.l2_scale = 1.0f;
    xe.gdn_norm_w = nullptr;
    xe.gdn_norm_z = nullptr;
    xe.gdn_norm_dst = nullptr;
    xe.gdn_apply_silu = false;
    xe.fused_ssm_gate = false;
    xe.recurrent_copy = nullptr;
}

bool xe_can_fuse_l2_norm(ggml_backend_vk_context* ctx, const ggml_cgraph* graph, int index) {
    if (!ctx || index + 1 >= graph->n_nodes || ctx->do_add_rms_partials ||
        !xe_supported(ctx->device) || std::getenv("TF_NO_FUSION"))
        return false;
    const auto* rms = graph->nodes[index];
    const auto* sc  = graph->nodes[index + 1];
    if (rms->op != GGML_OP_RMS_NORM || sc->op != GGML_OP_SCALE || sc->src[0] != rms)
        return false;
    if (ggml_node_get_use_count(graph, index) != 1)
        return false;
    const auto* src0 = rms->src[0];
    if (!src0 || src0->type != GGML_TYPE_F32 || sc->type != GGML_TYPE_F32 || src0->ne[0] != 128)
        return false;
    if (src0->nb[0] != sizeof(float) || sc->nb[0] != sizeof(float))
        return false;
    if ((src0->nb[1] % 16) || (src0->nb[2] % 16) || (src0->nb[3] % 16) ||
        (sc->nb[1] % 16) || (sc->nb[2] % 16) || (sc->nb[3] % 16) ||
        (src0->view_offs % 16) || (sc->view_offs % 16))
        return false;
    if (ggml_get_op_params_f32(sc, 1) != 0.0f)
        return false;
    auto& xe = *static_cast<XeContext*>(ctx);
    xe.fused_l2_norm = true;
    xe.l2_scale = ggml_get_op_params_f32(sc, 0);
    return true;
}

bool xe_can_fuse_gdn_norm_nodes(ggml_backend_vk_context* ctx, const ggml_cgraph* graph,
                                int idx_rms, int idx_m1, int idx_silu, int idx_m2,
                                const ggml_tensor** out_w,
                                const ggml_tensor** out_z,
                                ggml_tensor** out_dst) {
    if (!ctx || idx_rms < 0 || idx_m1 < 0 || idx_m2 < 0 ||
        idx_rms >= graph->n_nodes || idx_m1 >= graph->n_nodes || idx_m2 >= graph->n_nodes ||
        idx_silu >= graph->n_nodes || ctx->do_add_rms_partials ||
        !xe_supported(ctx->device) || std::getenv("TF_NO_FUSION"))
        return false;
    const auto* rms  = graph->nodes[idx_rms];
    const auto* m1   = graph->nodes[idx_m1];
    const auto* silu = (idx_silu >= 0) ? graph->nodes[idx_silu] : nullptr;
    auto* m2         = graph->nodes[idx_m2];
    if (rms->op != GGML_OP_RMS_NORM || m1->op != GGML_OP_MUL || m2->op != GGML_OP_MUL)
        return false;
    if (m1->src[0] != rms && m1->src[1] != rms)
        return false;
    if (ggml_node_get_use_count(graph, idx_rms) != 1 || ggml_node_get_use_count(graph, idx_m1) != 1)
        return false;
    if (silu) {
        if (silu->op != GGML_OP_UNARY || ggml_get_unary_op(silu) != GGML_UNARY_OP_SILU)
            return false;
        if (ggml_node_get_use_count(graph, idx_silu) != 1)
            return false;
        if (!((m2->src[0] == m1 && m2->src[1] == silu) || (m2->src[0] == silu && m2->src[1] == m1)))
            return false;
    } else if (m2->src[0] != m1 && m2->src[1] != m1) {
        return false;
    }
    const auto* src0 = rms->src[0];
    if (!src0 || src0->type != GGML_TYPE_F32 || m2->type != GGML_TYPE_F32 ||
        src0->ne[0] != 128 || src0->ne[1] != 16 || src0->ne[2] < 1 || src0->ne[2] > 8 || src0->ne[3] != 1 ||
        !ggml_is_contiguous(src0) || !ggml_is_contiguous(m2) || !ggml_are_same_shape(src0, m2))
        return false;
    const auto* w = (m1->src[0] == rms) ? m1->src[1] : m1->src[0];
    const auto* z = silu ? silu->src[0] : ((m2->src[0] == m1) ? m2->src[1] : m2->src[0]);
    if (!w || !z || w->type != GGML_TYPE_F32 || z->type != GGML_TYPE_F32)
        return false;
    if (ggml_nelements(w) != 128 || w->ne[0] != 128 || !ggml_are_same_shape(src0, z))
        return false;
    if (!ggml_is_contiguous(w) ||
        z->nb[0] != sizeof(float) || z->nb[1] != 128 * sizeof(float) ||
        (z->nb[2] % 16) != 0 || z->ne[3] != 1)
        return false;
    if ((z->view_offs % 16) != 0)
        return false;
    const size_t align = ctx->device->properties.limits.minStorageBufferOffsetAlignment;
    if ((src0->view_offs % align) || (w->view_offs % align) || (m2->view_offs % align))
        return false;
    if (out_w)   *out_w = w;
    if (out_z)   *out_z = z;
    if (out_dst) *out_dst = m2;
    return true;
}

bool xe_can_fuse_gdn_norm(ggml_backend_vk_context* ctx, const ggml_cgraph* graph, int index) {
    const ggml_tensor* w = nullptr;
    const ggml_tensor* z = nullptr;
    ggml_tensor* dst = nullptr;
    bool silu = false;
    if (index + 3 < graph->n_nodes && graph->nodes[index + 2]->op == GGML_OP_UNARY &&
        xe_can_fuse_gdn_norm_nodes(ctx, graph, index, index + 1, index + 2, index + 3, &w, &z, &dst)) {
        silu = true;
    } else if (index + 2 >= graph->n_nodes ||
               !xe_can_fuse_gdn_norm_nodes(ctx, graph, index, index + 1, -1, index + 2, &w, &z, &dst)) {
        return false;
    }
    auto& xe = *static_cast<XeContext*>(ctx);
    xe.gdn_norm_w = w;
    xe.gdn_norm_z = z;
    xe.gdn_norm_dst = dst;
    xe.gdn_apply_silu = silu;
    return true;
}

bool xe_can_fuse_ssm_gate_nodes(ggml_backend_vk_context* ctx, const ggml_cgraph* graph,
                                int idx_add, int idx_sig, int idx_sp, int idx_mul) {
    if (!ctx || idx_add < 0 || idx_sig < 0 || idx_sp < 0 || idx_mul < 0 ||
        idx_add >= graph->n_nodes || idx_sig >= graph->n_nodes ||
        idx_sp >= graph->n_nodes || idx_mul >= graph->n_nodes ||
        !xe_supported(ctx->device) || std::getenv("TF_NO_FUSION"))
        return false;
    const auto* add = graph->nodes[idx_add];
    const auto* sig = graph->nodes[idx_sig];
    const auto* sp  = graph->nodes[idx_sp];
    const auto* mul = graph->nodes[idx_mul];
    if (add->op != GGML_OP_ADD || sig->op != GGML_OP_UNARY || sp->op != GGML_OP_UNARY || mul->op != GGML_OP_MUL)
        return false;
    if (ggml_get_unary_op(sig) != GGML_UNARY_OP_SIGMOID ||
        ggml_get_unary_op(sp)  != GGML_UNARY_OP_SOFTPLUS ||
        sp->src[0] != add || (mul->src[0] != sp && mul->src[1] != sp))
        return false;
    if (ggml_node_get_use_count(graph, idx_add) != 1 || ggml_node_get_use_count(graph, idx_sp) != 1)
        return false;
    const auto* alpha = add->src[0];
    const auto* dt    = add->src[1];
    const auto* beta  = sig->src[0];
    const auto* a     = (mul->src[0] == sp) ? mul->src[1] : mul->src[0];
    if (!alpha || !dt || !beta || !a)
        return false;
    const int64_t n_t = alpha->ne[1];
    if (n_t < 1 || n_t > 8)
        return false;
    auto is_alpha = [&](const ggml_tensor* t) {
        return t->type == GGML_TYPE_F32 && t->ne[0] == 16 && t->ne[1] == n_t &&
               t->ne[2] == 1 && t->ne[3] == 1 && t->nb[0] == sizeof(float) && (t->nb[1] % sizeof(float)) == 0;
    };
    auto is_vec16 = [](const ggml_tensor* t) {
        return t->type == GGML_TYPE_F32 && ggml_nelements(t) == 16 && ggml_is_contiguous(t);
    };
    auto is_1x16 = [&](const ggml_tensor* t) {
        return t->type == GGML_TYPE_F32 && t->ne[0] == 1 && t->ne[1] == 16 &&
               t->ne[2] == n_t && t->ne[3] == 1 && t->nb[0] == 4 && t->nb[1] == 4 && (t->nb[2] % sizeof(float)) == 0;
    };
    return is_alpha(alpha) && is_alpha(mul) && ggml_is_contiguous(mul) &&
           is_vec16(dt) && is_vec16(a) && is_1x16(beta) && is_1x16(sig) && ggml_is_contiguous(sig);
}

bool xe_can_fuse_ssm_gate(ggml_backend_vk_context* ctx, const ggml_cgraph* graph, int index) {
    if (index + 3 >= graph->n_nodes ||
        !xe_can_fuse_ssm_gate_nodes(ctx, graph, index, index + 1, index + 2, index + 3))
        return false;
    static_cast<XeContext*>(ctx)->fused_ssm_gate = true;
    return true;
}

bool xe_can_fuse_gdn_cpy_nodes(ggml_backend_vk_context* ctx, const ggml_cgraph* graph,
                               int idx_gdn, int idx_cpy) {
    if (!ctx || idx_gdn < 0 || idx_cpy <= idx_gdn || idx_cpy >= graph->n_nodes ||
        !xe_supported(ctx->device) || std::getenv("TF_NO_FUSION"))
        return false;
    const auto* gdn = graph->nodes[idx_gdn];
    const auto* cpy = graph->nodes[idx_cpy];
    if (gdn->op != GGML_OP_GATED_DELTA_NET || cpy->op != GGML_OP_CPY)
        return false;
    if (ggml_get_op_params_i32(gdn, 0) != 1)
        return false;
    if (gdn->src[6] != nullptr) {
        const auto* pk = gdn->src[6];
        const auto* pv = gdn->src[7];
        const auto* pgb = gdn->src[8];
        const auto* nrep = gdn->src[9];
        const int32_t n_pend = ggml_get_op_params_i32(gdn, 1);
        if (!pk || !pv || !pgb || !nrep || n_pend < 1 ||
            pk->type != GGML_TYPE_F32 || pv->type != GGML_TYPE_F32 ||
            pgb->type != GGML_TYPE_F32 || nrep->type != GGML_TYPE_I32 ||
            pk->nb[0] != sizeof(float) || pv->nb[0] != sizeof(float) ||
            (pk->nb[1] % 4) || (pk->nb[2] % 4) ||
            (pv->nb[1] % 4) || (pv->nb[2] % 4) ||
            (pgb->nb[1] % 4) || (pgb->nb[2] % 4) ||
            pgb->ne[2] < 2 * n_pend)
            return false;
    }
    const auto* q = gdn->src[0];
    const auto* k = gdn->src[1];
    const auto* v = gdn->src[2];
    const auto* g = gdn->src[3];
    const auto* b = gdn->src[4];
    const auto* s = gdn->src[5];
    if (!q || !k || !v || !g || !b || !s)
        return false;
    if (q->type != GGML_TYPE_F32 || k->type != GGML_TYPE_F32 || v->type != GGML_TYPE_F32 ||
        g->type != GGML_TYPE_F32 || b->type != GGML_TYPE_F32 || s->type != GGML_TYPE_F32 ||
        gdn->type != GGML_TYPE_F32 || cpy->type != GGML_TYPE_F32)
        return false;
    const int64_t H = v->ne[1], n_t = v->ne[2], n_s = v->ne[3];
    if (v->ne[0] != 128 || q->ne[0] != 128 || k->ne[0] != 128 ||
        !ggml_are_same_shape(q, v) || !ggml_are_same_shape(k, v) || g->ne[0] != 1 || b->ne[0] != 1 ||
        g->ne[1] != H || g->ne[2] != n_t || g->ne[3] != n_s ||
        b->ne[1] != H || b->ne[2] != n_t || b->ne[3] != n_s ||
        n_t < 1 || n_t > 16 || n_s != 1)
        return false;
    if (q->nb[0] != sizeof(float) || k->nb[0] != sizeof(float) || v->nb[0] != sizeof(float) ||
        (q->nb[1] % 4) || (q->nb[2] % 4) || (q->nb[3] % 4) ||
        (k->nb[1] % 4) || (k->nb[2] % 4) || (k->nb[3] % 4) ||
        (v->nb[1] % 4) || (v->nb[2] % 4) || (v->nb[3] % 4) ||
        (g->nb[1] % 4) || (g->nb[2] % 4) || (g->nb[3] % 4) ||
        (b->nb[1] % 4) || (b->nb[2] % 4) || (b->nb[3] % 4) ||
        !ggml_is_contiguous(s) || !ggml_is_contiguous(gdn))
        return false;
    const size_t s_off_bytes = size_t(128) * H * n_t * n_s * sizeof(float);
    const size_t state_bytes = size_t(128) * 128 * H * n_s * sizeof(float);
    const auto* src0 = cpy->src[0];
    const auto* dst1 = cpy->src[1];
    if (ggml_nbytes(s) != state_bytes || ggml_nbytes(gdn) != s_off_bytes + state_bytes)
        return false;
    // Only the attention prefix remains in the GDN result. Its other consumer
    // must be a view of that prefix, never a reader of the omitted state tail.
    bool attention = false;
    for (int j = idx_gdn + 1; j < graph->n_nodes && j <= idx_gdn + 24; ++j) {
        const auto* t = graph->nodes[j];
        if (t->op == GGML_OP_VIEW && t->src[0] == gdn && t->view_src == gdn &&
            t->view_offs == 0 && ggml_nbytes(t) == s_off_bytes) {
            attention = true;
            break;
        }
    }
    if (!attention || !src0 || !dst1 || dst1->type != GGML_TYPE_F32 || !ggml_is_contiguous(dst1) ||
        ggml_nbytes(dst1) != state_bytes || !ggml_is_contiguous(src0) ||
        ggml_nbytes(src0) != state_bytes || src0->view_src != gdn || src0->view_offs != s_off_bytes ||
        ggml_node_get_use_count(graph, idx_cpy) != 0)
        return false;
    return true;
}

static bool xe_can_fuse_gdn_conv_silu_nodes(ggml_backend_vk_context* ctx, const ggml_cgraph* graph,
                                     int idx_cat, int idx_cpy, int idx_conv, int idx_silu) {
    if (!ctx || idx_cat < 0 || idx_cpy < 0 || idx_conv < 0 || idx_silu < 0 ||
        idx_cat >= graph->n_nodes || idx_cpy >= graph->n_nodes ||
        idx_conv >= graph->n_nodes || idx_silu >= graph->n_nodes ||
        !xe_supported(ctx->device) || std::getenv("TF_NO_FUSION"))
        return false;
    const auto* cat  = graph->nodes[idx_cat];
    const auto* cpy  = graph->nodes[idx_cpy];
    const auto* conv = graph->nodes[idx_conv];
    const auto* silu = graph->nodes[idx_silu];
    if (cat->op != GGML_OP_CONCAT || cpy->op != GGML_OP_CPY ||
        conv->op != GGML_OP_SSM_CONV || silu->op != GGML_OP_UNARY ||
        ggml_get_unary_op(silu) != GGML_UNARY_OP_SILU)
        return false;
    if (ggml_get_op_params_i32(cat, 0) != 0)
        return false;
    const auto* cs = cat->src[0];
    const auto* x  = cat->src[1];
    const auto* kw = conv->src[1];
    const auto* last = cpy->src[0];
    const auto* cell = cpy->src[1];
    if (!cs || !x || !kw || !last || !cell)
        return false;
    if (cs->type != GGML_TYPE_F32 || x->type != GGML_TYPE_F32 || kw->type != GGML_TYPE_F32 ||
        cat->type != GGML_TYPE_F32 || cpy->type != GGML_TYPE_F32 ||
        conv->type != GGML_TYPE_F32 || silu->type != GGML_TYPE_F32)
        return false;
    const int64_t nr  = cs->ne[1];
    const int64_t n_t = x->ne[0];
    if (cs->ne[0] != 3 || cs->ne[2] != 1 || cs->ne[3] != 1 || !ggml_is_contiguous(cs))
        return false;
    if (n_t < 1 || n_t > 8 || x->ne[1] != nr || x->ne[2] != 1 || x->ne[3] != 1 ||
        (x->nb[0] % sizeof(float)) != 0 || (x->nb[1] % sizeof(float)) != 0)
        return false;
    if (kw->ne[0] != 4 || kw->ne[1] != nr || kw->ne[2] != 1 || kw->ne[3] != 1 || !ggml_is_contiguous(kw))
        return false;
    if ((conv->flags & GGML_TENSOR_FLAG_OUTPUT) || conv->src[0] != cat || silu->src[0] != conv || ggml_node_get_use_count(graph, idx_conv) != 1 ||
        ggml_node_get_use_count(graph, idx_cpy) != 0)
        return false;
    if (last->view_src != cat || last->view_offs != size_t(n_t) * sizeof(float) ||
        last->ne[0] != 3 || last->ne[1] != nr || last->ne[2] != 1 ||
        last->nb[0] != sizeof(float) || last->nb[1] != size_t(3 + n_t) * sizeof(float))
        return false;
    if (cell->type != GGML_TYPE_F32 || !ggml_is_contiguous(cell) || ggml_nbytes(cell) != size_t(3) * nr * sizeof(float) ||
        !ggml_is_contiguous(silu) || silu->ne[0] != nr || silu->ne[1] != n_t || silu->ne[2] != 1)
        return false;
    return true;
}

// Only skip metadata and zero-length cache maintenance. Never cross another dispatch.
bool xe_match_recurrent(ggml_backend_vk_context* ctx, const ggml_cgraph* graph, int i) {
    const auto* first = graph->nodes[i];
    const bool conv = first->op == GGML_OP_CONCAT;
    if ((!conv && first->op != GGML_OP_GATED_DELTA_NET) || !xe_supported(ctx->device) ||
        std::getenv("TF_NO_FUSION") || std::getenv("TF_NO_RECURRENT_FUSION"))
        return false;
    const auto& pipelines = ctx->device->pipeline_dequant_mul_mat_vec_q8_1_f32[DMMV_WG_SIZE_LARGE][GGML_TYPE_Q8_1];
    if (!pipelines[conv ? 4 : 3]) return false;
    int ops[3] = {}, count = 0, state = -1;
    const int required = conv ? 3 : 1;
    for (int j = i + 1; j < graph->n_nodes && j <= i + 12 && count < required; ++j) {
        const auto* t = graph->nodes[j];
        if (t->op == GGML_OP_VIEW || t->op == GGML_OP_RESHAPE ||
            t->op == GGML_OP_TRANSPOSE || t->op == GGML_OP_PERMUTE) {
            if (t->view_src == first && t->view_offs != 0) state = j;
            continue;
        }
        if (ggml_is_empty(t)) continue;
        ops[count++] = j;
    }
    if (count != required || state < 0 || graph->nodes[ops[0]]->src[0] != graph->nodes[state] ||
        ggml_node_get_use_count(graph, state) != 1 || ggml_node_get_use_count(graph, i) != 2 ||
        (graph->nodes[state]->flags & GGML_TENSOR_FLAG_OUTPUT) || (first->flags & GGML_TENSOR_FLAG_OUTPUT))
        return false;
    if (conv ? !xe_can_fuse_gdn_conv_silu_nodes(ctx, graph, i, ops[0], ops[1], ops[2])
             : !xe_can_fuse_gdn_cpy_nodes(ctx, graph, i, ops[0]))
        return false;
    static_cast<XeContext*>(ctx)->recurrent_copy = graph->nodes[ops[0]];
    ctx->num_additional_fused_ops = ops[required - 1] - i;
    ctx->fused_ops_write_mask |= 1u << (conv ? ops[0] - i : 0);
    return true;
}

void xe_dispatch_recurrent(ggml_backend_vk_context* ctx, vk_context& subctx, ggml_tensor* node, ggml_tensor* last) {
    auto* copy = static_cast<XeContext*>(ctx)->recurrent_copy;
    const bool conv = node->op == GGML_OP_CONCAT;
    auto pipeline = ctx->device->pipeline_dequant_mul_mat_vec_q8_1_f32[DMMV_WG_SIZE_LARGE][GGML_TYPE_Q8_1][conv ? 4 : 3];
    ggml_pipeline_request_descriptor_sets(ctx, pipeline, 1);
    auto bind = [&](const ggml_tensor* t, uint32_t& offset) {
        auto buf = ggml_vk_tensor_subbuffer(ctx, t, true);
        offset = uint32_t((buf.size - ggml_nbytes(t)) / sizeof(float));
        return buf;
    };
    if (conv) {
        auto* x = node->src[1];
        struct {
            uint32_t channels, tokens, history, input, weights, cell, dst, xs0, xs1, ys1;
        } pc{};
        static_assert(sizeof(pc) == 40);
        pc.channels = uint32_t(x->ne[1]);
        pc.tokens = uint32_t(x->ne[0]);
        pc.xs0 = uint32_t(x->nb[0]/4);
        pc.xs1 = uint32_t(x->nb[1]/4);
        pc.ys1 = uint32_t(last->nb[1]/4);
        auto h = bind(node->src[0], pc.history);
        auto in = bind(x, pc.input);
        auto w = bind(last->src[0]->src[1], pc.weights);
        auto cell = bind(copy, pc.cell);
        auto dst = bind(last, pc.dst);
        ggml_vk_dispatch_pipeline(ctx, subctx, pipeline, {h, in, w, cell, dst}, pc, {pc.channels, 1, 1});
        return;
    }
    const bool replay = node->src[6] != nullptr;
    const uint32_t keep = replay && ggml_get_op_params_i32(node, 2) != 0 ? 1u : 0u;
    const uint32_t n_pend = replay ? uint32_t(ggml_get_op_params_i32(node, 1)) : 0u;
    struct {
        uint32_t heads, tokens;
        float scale;
        uint32_t strides[5][3];
        uint32_t state_in, state_out, dst, flags;
        uint32_t r_strides[3][3];
        uint32_t nrep_off;
    } pc{};
    static_assert(sizeof(pc) == 128);
    pc.heads = uint32_t(node->src[2]->ne[1]);
    pc.tokens = uint32_t(node->src[2]->ne[2]);
    pc.scale = 1.0f / std::sqrt(128.0f);
    pc.flags = 1u | (replay ? 2u : 0u) | (keep ? 4u : 0u) | (n_pend << 8);
    vk_subbuffer inputs[5];
    for (int i = 0; i < 5; ++i) {
        auto* t = node->src[i];
        pc.strides[i][0] = uint32_t(t->nb[1] / 4);
        pc.strides[i][1] = uint32_t(t->nb[2] / 4);
        inputs[i] = bind(t, pc.strides[i][2]);
    }
    auto state = bind(node->src[5], pc.state_in);
    auto out = bind(copy, pc.state_out);
    auto dst = bind(node, pc.dst);
    vk_subbuffer rep[4] = {state, state, state, state};
    if (replay) {
        for (int i = 0; i < 3; ++i) {
            auto* t = node->src[6 + i];
            pc.r_strides[i][0] = uint32_t(t->nb[1] / 4);
            pc.r_strides[i][1] = uint32_t(t->nb[2] / 4);
            rep[i] = bind(t, pc.r_strides[i][2]);
        }
        rep[3] = bind(node->src[9], pc.nrep_off);
    }
    ggml_vk_dispatch_pipeline(ctx, subctx, pipeline,
        {inputs[0], inputs[1], inputs[2], inputs[3], inputs[4], state, dst, out, rep[0], rep[1], rep[2], rep[3]},
        pc, {pc.heads, 1, 128});
}

bool xe_can_fuse_swiglu(ggml_backend_vk_context* ctx, const ggml_cgraph* graph, int index) {
    const ggml_tensor* gw = nullptr;
    const ggml_tensor* uw = nullptr;
    if (!xe_swiglu_weights_match(ctx, graph, index, gw, uw))
        return false;
    const auto* gate = graph->nodes[index + 2]->src[0];
    return xe_decode_matrix(ctx, gate->src[0], gate->src[1]) &&
           xe_decode_matrix(ctx, uw, gate->src[1]);
}

static bool xe_qkv_triple_match(ggml_backend_vk_context* ctx, const ggml_cgraph* graph, int index,
                                bool checkVector) {
    if (index + 2 >= graph->n_nodes || std::getenv("TF_NO_FUSION"))
        return false;
    const auto* n0 = graph->nodes[index];
    const auto* n1 = graph->nodes[index + 1];
    const auto* n2 = graph->nodes[index + 2];
    if (n0->op != GGML_OP_MUL_MAT || n1->op != GGML_OP_MUL_MAT || n2->op != GGML_OP_MUL_MAT)
        return false;
    if (n0->src[2] || n1->src[2] || n2->src[2])
        return false;
    if (n0->src[1] != n1->src[1] || n0->src[1] != n2->src[1])
        return false;
    const auto* w0 = n0->src[0];
    const auto* w1 = n1->src[0];
    const auto* w2 = n2->src[0];
    if (w0->ne[0] != w1->ne[0] || w0->ne[0] != w2->ne[0])
        return false;
    if (w0 == w1 || w0 == w2 || w1 == w2)
        return false;
    const bool ok = checkVector
        ? (xe_decode_matrix(ctx, w0, n0->src[1]) && xe_eligible_weight(ctx, w1) && xe_eligible_weight(ctx, w2) &&
           ggml_is_contiguous(n0) && ggml_is_contiguous(n1) && ggml_is_contiguous(n2))
        : (xe_eligible_weight(ctx, w0) && xe_eligible_weight(ctx, w1) && xe_eligible_weight(ctx, w2));
    if (!ok)
        return false;
    const size_t align = std::max<size_t>(256, ctx->device->properties.limits.minStorageBufferOffsetAlignment);
    if ((ggml_nbytes(w0) % align) != 0 || (ggml_nbytes(w1) % align) != 0)
        return false;
    if (ggml_nbytes(w0) + ggml_nbytes(w1) + ggml_nbytes(w2) > ctx->device->properties.limits.maxStorageBufferRange)
        return false;
    return ggml_can_fuse_subgraph(graph, index,
        {GGML_OP_MUL_MAT, GGML_OP_MUL_MAT, GGML_OP_MUL_MAT}, {index, index + 1, index + 2});
}

bool xe_can_fuse_qkv(ggml_backend_vk_context* ctx, const ggml_cgraph* graph, int index) {
    return xe_qkv_triple_match(ctx, graph, index, true);
}

static vk_buffer xe_alloc_host_buffer(ggml_backend_vk_context* ctx, size_t size) {
    const auto cached =
        vk::MemoryPropertyFlagBits::eDeviceLocal |
        vk::MemoryPropertyFlagBits::eHostVisible |
        vk::MemoryPropertyFlagBits::eHostCoherent |
        vk::MemoryPropertyFlagBits::eHostCached;
    const auto uncached =
        vk::MemoryPropertyFlagBits::eDeviceLocal |
        vk::MemoryPropertyFlagBits::eHostVisible |
        vk::MemoryPropertyFlagBits::eHostCoherent;
    vk_buffer buf = ggml_vk_create_buffer_check(ctx->device, size, cached, uncached);
    if (!buf || !buf->ptr) {
        buf = ggml_vk_create_buffer_check(ctx->device, size, uncached);
    }
    return buf;
}

static size_t xe_pack_align(ggml_backend_vk_context* ctx) {
    return std::max<size_t>(256, ctx->device->properties.limits.minStorageBufferOffsetAlignment);
}

static size_t xe_align_up(size_t val, size_t align) {
    return (val + align - 1) & ~(align - 1);
}

namespace {

struct PackTask {
    void* dst = nullptr;
    const void* src0 = nullptr;
    const void* src1 = nullptr;
    size_t rowBegin = 0;
    size_t rowEnd = 0;
    size_t cols = 0;
    bool interleaved = false;
};

static void xe_run_pack_tasks(const std::vector<PackTask>& tasks) {
    if (tasks.empty()) return;

    size_t totalBytes = 0;
    for (const auto& t : tasks) {
        const size_t rowBytes = (t.cols / 512) * 544 * (t.interleaved ? 2 : 1);
        totalBytes += (t.rowEnd - t.rowBegin) * rowBytes;
    }

    auto run_task = [](const PackTask& t) {
        if (t.interleaved) {
            xe_pack_q8_interleaved(t.dst, t.src0, t.src1, t.rowBegin, t.rowEnd, t.cols);
        } else {
            xe_pack_q8_rows(t.dst, t.src0, t.rowBegin, t.rowEnd, t.cols);
        }
    };

    const size_t nThreads = (tasks.size() >= 2 && totalBytes >= (256u << 10))
        ? std::min<size_t>(4, tasks.size())
        : 1;

    if (nThreads <= 1) {
        for (const auto& t : tasks) run_task(t);
        return;
    }

    std::atomic<size_t> next{0};
    std::vector<std::thread> workers;
    workers.reserve(nThreads - 1);
    for (size_t i = 0; i < nThreads - 1; ++i) {
        workers.emplace_back([&]() {
            while (true) {
                const size_t idx = next.fetch_add(1, std::memory_order_relaxed);
                if (idx >= tasks.size()) break;
                run_task(tasks[idx]);
            }
        });
    }
    while (true) {
        const size_t idx = next.fetch_add(1, std::memory_order_relaxed);
        if (idx >= tasks.size()) break;
        run_task(tasks[idx]);
    }
    for (auto& w : workers) w.join();
}

static void xe_enqueue_matrix_tasks(std::vector<PackTask>& tasks, void* dst, const void* src0, const void* src1,
                                    size_t rows, size_t cols, bool interleaved) {
    constexpr size_t SLICE_ROWS = 4096;
    for (size_t r = 0; r < rows; r += SLICE_ROWS) {
        tasks.push_back({dst, src0, src1, r, std::min(rows, r + SLICE_ROWS), cols, interleaved});
    }
}

} // namespace

void xe_prepare_weights(ggml_backend_vk_context* ctx, const ggml_cgraph* graph) {
    if (!ctx || !graph || !xe_supported(ctx->device)) return;
    auto& xe = *static_cast<XeContext*>(ctx);

    bool needWork = xe.packed.empty() && xe.packed_glu.empty();
    if (!needWork) {
        for (int i = 0; i < graph->n_nodes; ++i) {
            const auto* n = graph->nodes[i];
            if (n->op != GGML_OP_MUL_MAT) continue;
            const ggml_tensor* gw = nullptr;
            const ggml_tensor* uw = nullptr;
            if (xe_swiglu_weights_match(ctx, graph, i, gw, uw)) {
                auto itg = xe.packed_glu.find({gw, uw});
                if (itg == xe.packed_glu.end() || (!itg->second.ready && xe_decode_matrix(ctx, gw, n->src[1]))) {
                    needWork = true;
                    break;
                }
                i += 2;
                continue;
            }
            const auto* w = n->src[0];
            if (xe_eligible_weight(ctx, w)) {
                auto it = xe.packed.find(w);
                if (it == xe.packed.end() || (!it->second.ready && xe_decode_matrix(ctx, w, n->src[1]))) {
                    needWork = true;
                    break;
                }
            }
        }
    }
    if (!needWork) return;

    const size_t align = xe_pack_align(ctx);

    struct PendingSingle {
        const ggml_tensor* w;
        size_t offset;
        size_t bytes;
    };
    struct PendingGlu {
        std::pair<const ggml_tensor*, const ggml_tensor*> key;
        size_t offset;
        size_t bytes;
    };

    std::vector<PendingSingle> pendingSingles;
    std::vector<PendingGlu> pendingGlus;
    std::unordered_set<const ggml_tensor*> queuedSingles;
    std::unordered_set<std::pair<const ggml_tensor*, const ggml_tensor*>, XePairHash> queuedGlus;
    size_t pendingBytes = 0;

    auto queue_single = [&](const ggml_tensor* w, bool alignStart) {
        if (xe.packed.count(w) || !queuedSingles.insert(w).second) return;
        if (alignStart) pendingBytes = xe_align_up(pendingBytes, align);
        const size_t sz = ggml_nbytes(w);
        pendingSingles.push_back({w, pendingBytes, sz});
        pendingBytes += sz;
    };

    // Pass 1: discover all eligible weights and group QKV / SwiGLU contiguously in graph order
    for (int i = 0; i < graph->n_nodes; ++i) {
        const ggml_tensor* gw = nullptr;
        const ggml_tensor* uw = nullptr;
        if (xe_swiglu_weights_match(ctx, graph, i, gw, uw)) {
            const std::pair<const ggml_tensor*, const ggml_tensor*> key{gw, uw};
            if (!xe.packed_glu.count(key) && queuedGlus.insert(key).second) {
                pendingBytes = xe_align_up(pendingBytes, align);
                const size_t sz = ggml_nbytes(gw) * 2;
                pendingGlus.push_back({key, pendingBytes, sz});
                pendingBytes += sz;
            }
            i += 2;
            continue;
        }
        if (xe_qkv_triple_match(ctx, graph, i, false)) {
            const auto* w0 = graph->nodes[i]->src[0];
            const auto* w1 = graph->nodes[i + 1]->src[0];
            const auto* w2 = graph->nodes[i + 2]->src[0];
            // Allocate [w0 | w1 | w2] back-to-back in exact graph order when all three are new
            const bool anyQueued = xe.packed.count(w0) || queuedSingles.count(w0) ||
                                   xe.packed.count(w1) || queuedSingles.count(w1) ||
                                   xe.packed.count(w2) || queuedSingles.count(w2);
            queue_single(w0, true);
            queue_single(w1, anyQueued);
            queue_single(w2, anyQueued);
            i += 2;
            continue;
        }
        const auto* node = graph->nodes[i];
        if (node->op == GGML_OP_MUL_MAT && xe_eligible_weight(ctx, node->src[0])) {
            queue_single(node->src[0], true);
        }
    }

    // Allocate one single arena for all newly discovered matrices
    if (pendingBytes > 0) {
        const size_t maxBuf = std::min<size_t>(ctx->device->max_memory_allocation_size,
                                               ctx->device->max_buffer_size);
        const size_t allocSize = xe_align_up(pendingBytes, align);
        if (allocSize <= maxBuf) {
            vk_buffer buf = xe_alloc_host_buffer(ctx, allocSize);
            if (buf && buf->ptr) {
                xe.arenas.push_back(buf);
                for (const auto& s : pendingSingles) {
                    xe.packed.emplace(s.w, XeWeightSlot{{buf, s.offset, s.bytes}, false});
                }
                for (const auto& g : pendingGlus) {
                    xe.packed_glu.emplace(g.key, XeWeightSlot{{buf, g.offset, g.bytes}, false});
                }
            }
        } else {
            // Fallback chunked allocation if exceeding max buffer limit
            vk_buffer cur;
            size_t curOff = 0;
            auto ensure_chunk = [&](size_t need) -> vk_buffer {
                if (!cur || curOff + need > cur->size) {
                    const size_t chunkSz = std::max<size_t>(256ULL << 20, xe_align_up(need, align));
                    cur = xe_alloc_host_buffer(ctx, chunkSz);
                    if (cur && cur->ptr) xe.arenas.push_back(cur);
                    curOff = 0;
                }
                return cur;
            };
            for (const auto& s : pendingSingles) {
                curOff = xe_align_up(curOff, align);
                vk_buffer b = ensure_chunk(s.bytes);
                if (b && b->ptr) {
                    xe.packed.emplace(s.w, XeWeightSlot{{b, curOff, s.bytes}, false});
                    curOff += s.bytes;
                }
            }
            for (const auto& g : pendingGlus) {
                curOff = xe_align_up(curOff, align);
                vk_buffer b = ensure_chunk(g.bytes);
                if (b && b->ptr) {
                    xe.packed_glu.emplace(g.key, XeWeightSlot{{b, curOff, g.bytes}, false});
                    curOff += g.bytes;
                }
            }
        }
    }

    // Pass 2: collect packing work only for active decode matrices in this graph
    std::vector<PackTask> tasks;
    std::vector<XeWeightSlot*> packedSlots;
    std::unordered_set<XeWeightSlot*> scheduled;

    for (int i = 0; i < graph->n_nodes; ++i) {
        const auto* node = graph->nodes[i];
        const ggml_tensor* gw = nullptr;
        const ggml_tensor* uw = nullptr;
        if (xe_swiglu_weights_match(ctx, graph, i, gw, uw)) {
            const auto* x = graph->nodes[i]->src[1];
            if (xe_decode_matrix(ctx, gw, x)) {
                auto it = xe.packed_glu.find({gw, uw});
                if (it != xe.packed_glu.end() && !it->second.ready && scheduled.insert(&it->second).second) {
                    vk_subbuffer sg = ggml_vk_tensor_subbuffer(ctx, gw);
                    vk_subbuffer su = ggml_vk_tensor_subbuffer(ctx, uw);
                    if (sg.buffer && sg.buffer->ptr && su.buffer && su.buffer->ptr) {
                        const void* pGate = static_cast<const uint8_t*>(sg.buffer->ptr) + sg.offset;
                        const void* pUp   = static_cast<const uint8_t*>(su.buffer->ptr) + su.offset;
                        void* dst = static_cast<uint8_t*>(it->second.sub.buffer->ptr) + it->second.sub.offset;
                        xe_enqueue_matrix_tasks(tasks, dst, pGate, pUp, gw->ne[1], gw->ne[0], true);
                        packedSlots.push_back(&it->second);
                    }
                }
            }
            i += 2;
            continue;
        }
        if (node->op == GGML_OP_MUL_MAT && xe_decode_matrix(ctx, node->src[0], node->src[1])) {
            auto it = xe.packed.find(node->src[0]);
            if (it != xe.packed.end() && !it->second.ready && scheduled.insert(&it->second).second) {
                vk_subbuffer src = ggml_vk_tensor_subbuffer(ctx, node->src[0]);
                if (src.buffer && src.buffer->ptr) {
                    const void* srcPtr = static_cast<const uint8_t*>(src.buffer->ptr) + src.offset;
                    void* dstPtr = static_cast<uint8_t*>(it->second.sub.buffer->ptr) + it->second.sub.offset;
                    xe_enqueue_matrix_tasks(tasks, dstPtr, srcPtr, nullptr, node->src[0]->ne[1], node->src[0]->ne[0], false);
                    packedSlots.push_back(&it->second);
                }
            }
        }
    }

    if (!tasks.empty()) {
        xe_run_pack_tasks(tasks);
        for (XeWeightSlot* slot : packedSlots) {
            slot->ready = true;
        }
    }
}

vk_subbuffer xe_weights(ggml_backend_vk_context* ctx, const ggml_tensor* weight, vk_subbuffer source) {
    auto& xe = *static_cast<XeContext*>(ctx);
    auto it = xe.packed.find(weight);
    if (it != xe.packed.end()) {
        if (!it->second.ready && source.buffer && source.buffer->ptr) {
            std::vector<PackTask> tasks;
            const void* srcPtr = static_cast<const uint8_t*>(source.buffer->ptr) + source.offset;
            void* dstPtr = static_cast<uint8_t*>(it->second.sub.buffer->ptr) + it->second.sub.offset;
            xe_enqueue_matrix_tasks(tasks, dstPtr, srcPtr, nullptr, weight->ne[1], weight->ne[0], false);
            xe_run_pack_tasks(tasks);
            it->second.ready = true;
        }
        return it->second.sub;
    }

    const size_t align = xe_pack_align(ctx);
    const size_t bytes = ggml_nbytes(weight);
    const size_t need = xe_align_up(bytes, align);
    if (!xe.arena || xe.used + need > xe.arena->size) {
        const size_t chunk = std::max<size_t>(32ULL << 20, need);
        xe.arena = xe_alloc_host_buffer(ctx, chunk);
        if (xe.arena) xe.arenas.push_back(xe.arena);
        xe.used = 0;
    }

    const size_t offset = xe.used;
    xe.used += need;
    vk_subbuffer sub{xe.arena, offset, bytes};
    if (source.buffer && source.buffer->ptr && xe.arena && xe.arena->ptr) {
        std::vector<PackTask> tasks;
        const void* srcPtr = static_cast<const uint8_t*>(source.buffer->ptr) + source.offset;
        void* dstPtr = static_cast<uint8_t*>(xe.arena->ptr) + offset;
        xe_enqueue_matrix_tasks(tasks, dstPtr, srcPtr, nullptr, weight->ne[1], weight->ne[0], false);
        xe_run_pack_tasks(tasks);
    }
    xe.packed.emplace(weight, XeWeightSlot{sub, true});
    return sub;
}

vk_subbuffer xe_interleaved_weights(ggml_backend_vk_context* ctx, const ggml_tensor* glu) {
    auto& xe = *static_cast<XeContext*>(ctx);
    const auto* gw = glu->src[0]->src[0];
    const auto* uw = glu->src[1]->src[0];
    const std::pair<const ggml_tensor*, const ggml_tensor*> key{gw, uw};
    auto it = xe.packed_glu.find(key);
    if (it != xe.packed_glu.end()) {
        if (!it->second.ready) {
            vk_subbuffer sg = ggml_vk_tensor_subbuffer(ctx, gw);
            vk_subbuffer su = ggml_vk_tensor_subbuffer(ctx, uw);
            std::vector<PackTask> tasks;
            const void* pGate = static_cast<const uint8_t*>(sg.buffer->ptr) + sg.offset;
            const void* pUp   = static_cast<const uint8_t*>(su.buffer->ptr) + su.offset;
            void* dst = static_cast<uint8_t*>(it->second.sub.buffer->ptr) + it->second.sub.offset;
            xe_enqueue_matrix_tasks(tasks, dst, pGate, pUp, gw->ne[1], gw->ne[0], true);
            xe_run_pack_tasks(tasks);
            it->second.ready = true;
        }
        return it->second.sub;
    }

    const size_t align = xe_pack_align(ctx);
    const size_t bytes = ggml_nbytes(gw) * 2;
    const size_t need = xe_align_up(bytes, align);
    if (!xe.arena || xe.used + need > xe.arena->size) {
        const size_t chunk = std::max<size_t>(32ULL << 20, need);
        xe.arena = xe_alloc_host_buffer(ctx, chunk);
        if (xe.arena) xe.arenas.push_back(xe.arena);
        xe.used = 0;
    }
    const size_t offset = xe.used;
    xe.used += need;
    vk_subbuffer sub{xe.arena, offset, bytes};
    vk_subbuffer sg = ggml_vk_tensor_subbuffer(ctx, gw);
    vk_subbuffer su = ggml_vk_tensor_subbuffer(ctx, uw);
    std::vector<PackTask> tasks;
    const void* pGate = static_cast<const uint8_t*>(sg.buffer->ptr) + sg.offset;
    const void* pUp   = static_cast<const uint8_t*>(su.buffer->ptr) + su.offset;
    void* dst = static_cast<uint8_t*>(xe.arena->ptr) + offset;
    xe_enqueue_matrix_tasks(tasks, dst, pGate, pUp, gw->ne[1], gw->ne[0], true);
    xe_run_pack_tasks(tasks);
    xe.packed_glu.emplace(key, XeWeightSlot{sub, true});
    return sub;
}

vk_subbuffer xe_qkv_weights(ggml_backend_vk_context* ctx, const ggml_tensor* q,
                            const ggml_tensor* v, const ggml_tensor* k) {
    auto& xe = *static_cast<XeContext*>(ctx);
    vk_subbuffer sq = xe_weights(ctx, q, ggml_vk_tensor_subbuffer(ctx, q));
    vk_subbuffer sv = xe_weights(ctx, v, ggml_vk_tensor_subbuffer(ctx, v));
    vk_subbuffer sk = xe_weights(ctx, k, ggml_vk_tensor_subbuffer(ctx, k));
    if (sq.buffer == sv.buffer && sq.buffer == sk.buffer &&
        sv.offset == sq.offset + sq.size && sk.offset == sv.offset + sv.size) {
        return {sq.buffer, sq.offset, sq.size + sv.size + sk.size};
    }

    const XeQkvKey key{q, v, k};
    auto it = xe.packed_qkv.find(key);
    if (it != xe.packed_qkv.end()) return it->second;

    const size_t align = xe_pack_align(ctx);
    const size_t bytes = sq.size + sv.size + sk.size;
    const size_t need = xe_align_up(bytes, align);
    if (!xe.arena || xe.used + need > xe.arena->size) {
        const size_t chunk = std::max<size_t>(32ULL << 20, need);
        xe.arena = xe_alloc_host_buffer(ctx, chunk);
        if (xe.arena) xe.arenas.push_back(xe.arena);
        xe.used = 0;
    }
    const size_t offset = xe.used;
    xe.used += need;
    vk_subbuffer sub{xe.arena, offset, bytes};
    if (xe.arena && xe.arena->ptr) {
        auto* dst = static_cast<uint8_t*>(xe.arena->ptr) + offset;
        std::memcpy(dst, static_cast<const uint8_t*>(sq.buffer->ptr) + sq.offset, sq.size);
        std::memcpy(dst + sq.size, static_cast<const uint8_t*>(sv.buffer->ptr) + sv.offset, sv.size);
        std::memcpy(dst + sq.size + sv.size, static_cast<const uint8_t*>(sk.buffer->ptr) + sk.offset, sk.size);
    }
    xe.packed_qkv.emplace(key, sub);
    return sub;
}

const ggml_tensor* xe_base_tensor(const ggml_tensor* t) {
    while (t && t->view_src && t->view_offs == 0 && ggml_nelements(t) == ggml_nelements(t->view_src)) {
        t = t->view_src;
    }
    return t;
}

void xe_act_clear(ggml_backend_vk_context* ctx) {
    auto& xe = *static_cast<XeContext*>(ctx);
    xe.act_tensors[0] = nullptr;
    xe.act_tensors[1] = nullptr;
    xe.act_just_wrote = nullptr;
    xe.act_write_slot = 0;
    xe.draft_logits_tensor = nullptr;
    xe.draft_logits_pad = nullptr;
    xe.draft_prefix = 0;
}

void xe_act_invalidate(ggml_backend_vk_context* ctx, const ggml_tensor* written) {
    if (!written) return;
    auto& xe = *static_cast<XeContext*>(ctx);
    const ggml_tensor* base = xe_base_tensor(written);
    for (int s = 0; s < 2; ++s) {
        if (xe.act_tensors[s] &&
            (xe.act_tensors[s] == base ||
             (xe.act_tensors[s]->data && base->data && xe.act_tensors[s]->data == base->data))) {
            xe.act_tensors[s] = nullptr;
        }
    }
}

void xe_act_step_end(ggml_backend_vk_context* ctx, const ggml_cgraph* cgraph, int node_idx) {
    auto& xe = *static_cast<XeContext*>(ctx);
    for (int k = 0; k <= ctx->num_additional_fused_ops; ++k) {
        if ((ctx->fused_ops_write_mask & (1 << k)) != 0) {
            const ggml_tensor* n = cgraph->nodes[node_idx + k];
            if (!ggml_op_is_empty(n->op) && xe_base_tensor(n) != xe.act_just_wrote) {
                xe_act_invalidate(ctx, n);
            }
        }
    }
    xe.act_just_wrote = nullptr;
    xe_clear_step_fusions(ctx);
}

static bool xe_ensure_act_buf(XeContext& xe) {
    if (xe.act_buf) return true;
    const auto devOnly = vk::MemoryPropertyFlagBits::eDeviceLocal;
    xe.act_buf = ggml_vk_create_buffer_check(xe.device, 2 * XE_ACT_SLOT_BYTES, devOnly);
    return static_cast<bool>(xe.act_buf);
}

bool xe_act_lookup(ggml_backend_vk_context* ctx, const ggml_tensor* t, vk_subbuffer& out) {
    auto& xe = *static_cast<XeContext*>(ctx);
    const ggml_tensor* base = xe_base_tensor(t);
    if (!base) return false;
    for (int s = 0; s < 2; ++s) {
        if (xe.act_tensors[s] == base) {
            if (!xe_ensure_act_buf(xe)) return false;
            out = {xe.act_buf, size_t(s) * XE_ACT_SLOT_BYTES, XE_ACT_SLOT_BYTES};
            return true;
        }
    }
    return false;
}

vk_subbuffer xe_act_acquire(ggml_backend_vk_context* ctx, const ggml_tensor* dst, const ggml_tensor* avoid) {
    auto& xe = *static_cast<XeContext*>(ctx);
    if (ggml_nelements(dst) > int64_t(XE_ACT_SLOT_BYTES / 36 * 32) ||
        !xe_ensure_act_buf(xe)) return {nullptr, 0, 0};
    const ggml_tensor* avoidBase = xe_base_tensor(avoid);
    uint32_t slot = xe.act_write_slot;
    if (avoidBase && xe.act_tensors[slot] == avoidBase) {
        slot ^= 1u;
    }
    xe.act_write_slot = slot ^ 1u;
    const ggml_tensor* base = xe_base_tensor(dst);
    xe.act_tensors[slot] = base;
    xe.act_just_wrote = base;
    return {xe.act_buf, size_t(slot) * XE_ACT_SLOT_BYTES, XE_ACT_SLOT_BYTES};
}
