#pragma once
#include "ggml-vulkan-common.h"
#include <cstdint>
#include <functional>
#include <unordered_map>
#include <utility>
#include <vector>

static constexpr size_t XE_ACT_SLOT_BYTES = 32768;

struct XePairHash {
    size_t operator()(const std::pair<const ggml_tensor*, const ggml_tensor*>& p) const noexcept {
        size_t h1 = std::hash<const void*>{}(p.first);
        size_t h2 = std::hash<const void*>{}(p.second);
        return h1 ^ (h2 * 0x9e3779b97f4a7c15ULL + (h1 << 6) + (h1 >> 2));
    }
};

struct XeQkvKey {
    const ggml_tensor* q;
    const ggml_tensor* v;
    const ggml_tensor* k;
    bool operator==(const XeQkvKey& o) const noexcept {
        return q == o.q && v == o.v && k == o.k;
    }
};

struct XeQkvHash {
    size_t operator()(const XeQkvKey& x) const noexcept {
        size_t h = std::hash<const void*>{}(x.q);
        h ^= std::hash<const void*>{}(x.v) * 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
        h ^= std::hash<const void*>{}(x.k) * 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
        return h;
    }
};

struct XeWeightSlot {
    vk_subbuffer sub{};
    bool ready = false;
};

struct XeContext : ggml_backend_vk_context {
    std::unordered_map<const ggml_tensor*, XeWeightSlot> packed;
    std::unordered_map<std::pair<const ggml_tensor*, const ggml_tensor*>, XeWeightSlot, XePairHash> packed_glu;
    std::unordered_map<XeQkvKey, vk_subbuffer, XeQkvHash> packed_qkv;
    std::vector<vk_buffer> arenas;
    vk_buffer arena;
    size_t used = 0;

    vk_buffer act_buf;
    const ggml_tensor* act_tensors[2] = {};
    const ggml_tensor* act_just_wrote = nullptr;
    uint32_t act_write_slot = 0;

    bool fused_l2_norm = false;
    float l2_scale = 1.0f;
    const ggml_tensor* gdn_norm_w = nullptr;
    const ggml_tensor* gdn_norm_z = nullptr;
    ggml_tensor* gdn_norm_dst = nullptr;
    bool gdn_apply_silu = false;
    bool fused_ssm_gate = false;
    ggml_tensor* recurrent_copy = nullptr;
    const ggml_tensor* draft_logits_tensor = nullptr;
    const ggml_tensor* draft_logits_pad = nullptr;
    uint32_t draft_prefix = 0;
};

bool xe_can_fuse_swiglu(ggml_backend_vk_context* ctx, const ggml_cgraph* graph, int index);
bool xe_can_fuse_qkv(ggml_backend_vk_context* ctx, const ggml_cgraph* graph, int index);
vk_subbuffer xe_interleaved_weights(ggml_backend_vk_context* ctx, const ggml_tensor* glu);
vk_subbuffer xe_qkv_weights(ggml_backend_vk_context* ctx, const ggml_tensor* q,
                            const ggml_tensor* v, const ggml_tensor* k);
void xe_prepare_weights(ggml_backend_vk_context* ctx, const ggml_cgraph* graph);

const ggml_tensor* xe_base_tensor(const ggml_tensor* t);
void xe_act_clear(ggml_backend_vk_context* ctx);
void xe_act_invalidate(ggml_backend_vk_context* ctx, const ggml_tensor* written);
void xe_act_step_end(ggml_backend_vk_context* ctx, const ggml_cgraph* cgraph, int node_idx);
bool xe_act_lookup(ggml_backend_vk_context* ctx, const ggml_tensor* t, vk_subbuffer& out);
vk_subbuffer xe_act_acquire(ggml_backend_vk_context* ctx, const ggml_tensor* dst, const ggml_tensor* avoid = nullptr);

extern const uint32_t xe_swiglu_shader[];
extern const size_t xe_swiglu_shader_size;
extern const uint32_t xe_qkv_shader[];
extern const size_t xe_qkv_shader_size;
extern const uint32_t xe_rms_q8_shader[];
extern const size_t xe_rms_q8_shader_size;
extern const uint32_t xe_fa_decode_shader[];
extern const size_t xe_fa_decode_shader_size;
extern const uint32_t xe_fa_reduce_shader[];
extern const size_t xe_fa_reduce_shader_size;

void xe_clear_step_fusions(ggml_backend_vk_context* ctx);
bool xe_can_fuse_l2_norm(ggml_backend_vk_context* ctx, const ggml_cgraph* graph, int index);
bool xe_can_fuse_gdn_norm_nodes(ggml_backend_vk_context* ctx, const ggml_cgraph* graph,
                                int idx_rms, int idx_m1, int idx_silu, int idx_m2,
                                const ggml_tensor** out_w = nullptr,
                                const ggml_tensor** out_z = nullptr,
                                ggml_tensor** out_dst = nullptr);
bool xe_can_fuse_gdn_norm(ggml_backend_vk_context* ctx, const ggml_cgraph* graph, int index);
bool xe_can_fuse_ssm_gate_nodes(ggml_backend_vk_context* ctx, const ggml_cgraph* graph,
                                int idx_add, int idx_sig, int idx_sp, int idx_mul);
bool xe_can_fuse_ssm_gate(ggml_backend_vk_context* ctx, const ggml_cgraph* graph, int index);
bool xe_can_fuse_gdn_cpy_nodes(ggml_backend_vk_context* ctx, const ggml_cgraph* graph, int idx_gdn, int idx_cpy);
bool xe_match_recurrent(ggml_backend_vk_context* ctx, const ggml_cgraph* graph, int index);
void xe_dispatch_recurrent(ggml_backend_vk_context* ctx, vk_context& subctx, ggml_tensor* node, ggml_tensor* last);

extern const uint32_t xe_l2_norm_shader[];
extern const size_t xe_l2_norm_shader_size;
extern const uint32_t xe_gdn_norm_q8_shader[];
extern const size_t xe_gdn_norm_q8_shader_size;
extern const uint32_t xe_sigmoid_mul_q8_shader[];
extern const size_t xe_sigmoid_mul_q8_shader_size;
extern const uint32_t xe_ssm_gate_shader[];
extern const size_t xe_ssm_gate_shader_size;
extern const uint32_t xe_gdn_shader[];
extern const size_t xe_gdn_shader_size;
extern const uint32_t xe_gdn_conv_silu_shader[];
extern const size_t xe_gdn_conv_silu_shader_size;
extern const uint32_t xe_topk_shortlist_shader[];
extern const size_t xe_topk_shortlist_shader_size;

struct vk_xe_l2_norm_pc {
    uint32_t ne1;
    uint32_t ne2;
    uint32_t ne3;
    uint32_t n_rows;
    uint32_t s_nb1;
    uint32_t s_nb2;
    uint32_t s_nb3;
    uint32_t d_nb1;
    uint32_t d_nb2;
    uint32_t d_nb3;
    float eps;
    float scale;
    uint32_t s_off;
    uint32_t d_off;
};

struct vk_xe_fa_decode_pc {
    uint32_t kv;
    uint32_t split_k;
    uint32_t flags;
    float scale;
    uint32_t q_head_vec4;
    uint32_t k_row_u32;
    uint32_t k_head_u32;
    uint32_t v_row_u32;
    uint32_t v_head_u32;
    uint32_t n_kv_heads;
};
bool xe_supported(const vk_device& device);
bool xe_eligible_weight(ggml_backend_vk_context* ctx, const ggml_tensor* weight);
bool xe_decode_matrix(ggml_backend_vk_context* ctx, const ggml_tensor* weight, const ggml_tensor* input);
vk_subbuffer xe_weights(ggml_backend_vk_context* ctx, const ggml_tensor* weight, vk_subbuffer source);
extern const uint32_t xe_shader[];
extern const size_t xe_shader_size;
uint32_t xe_rows();
