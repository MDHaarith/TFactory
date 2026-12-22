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
    vk_buffer prune_counters;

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
    const ggml_tensor* draft_logits_skipped_pad = nullptr;
    const ggml_tensor* tgt_logits_src = nullptr;
    const ggml_tensor* tgt_logits_skipped_pad = nullptr;
    uint32_t draft_prefix = 0;

    struct ConvReplayPlan {
        int idx_cat = -1;
        int idx_cpy = -1;
        int idx_cont = -1;
        int idx_conv = -1;
        int idx_silu = -1;
        const ggml_tensor* hist = nullptr;
        const ggml_tensor* qkv = nullptr;
        const ggml_tensor* w = nullptr;
        ggml_tensor* dst = nullptr;
        ggml_tensor* hist_dst = nullptr;
        uint32_t hist_start = 0;
    };
    std::vector<uint8_t> skip_nodes;
    std::vector<int> conv_replay_at;
    std::vector<ConvReplayPlan> conv_replay_plans;

    struct GdnStorePlan {
        const ggml_tensor* k = nullptr;
        const ggml_tensor* v = nullptr;
        const ggml_tensor* g = nullptr;
        const ggml_tensor* b = nullptr;
        ggml_tensor* spk_dst = nullptr;
        ggml_tensor* spv_dst = nullptr;
        ggml_tensor* spg_dst = nullptr;
        ggml_tensor* spb_dst = nullptr;
    };
    std::vector<int> gdn_store_at;
    std::vector<GdnStorePlan> gdn_store_plans;
    std::vector<const ggml_tensor*> last_graph_nodes;

    struct XeGraphStep {
        int16_t num_add = 0;
        uint16_t write_mask = 0;
        uint16_t elem_mask = 0;
        uint8_t topk_moe = 0;
        uint8_t rms_norm_mode = 0;
        bool topk_scale = false;
        bool topk_qsa = false;
        bool hc_post_gate = false;
        bool fused_l2_norm = false;
        float l2_scale = 1.0f;
        const ggml_tensor* gdn_norm_w = nullptr;
        const ggml_tensor* gdn_norm_z = nullptr;
        ggml_tensor* gdn_norm_dst = nullptr;
        bool gdn_apply_silu = false;
        bool fused_ssm_gate = false;
        ggml_tensor* recurrent_copy = nullptr;
        const char* fusion_string = nullptr;
        uint8_t sync_before = 0;
        bool valid = false;
    };
    struct XeGraphCacheEntry {
        std::vector<const ggml_tensor*> nodes;
        std::vector<uint8_t> skip_nodes;
        std::vector<int> conv_replay_at;
        std::vector<ConvReplayPlan> conv_replay_plans;
        std::vector<int> gdn_store_at;
        std::vector<GdnStorePlan> gdn_store_plans;
        std::vector<XeGraphStep> steps;
        size_t partials_size = 0;
        uint64_t epoch = 0;
        uint64_t sig = 0;
        bool weights_ready = false;
        bool fuse_ready = false;
        bool sync_ready = false;
        uint64_t lru = 0;
    };
    static constexpr int XE_GRAPH_CACHE_SIZE = 8;
    XeGraphCacheEntry graph_cache[XE_GRAPH_CACHE_SIZE];
    XeGraphCacheEntry* active_graph_cache = nullptr;
    XeGraphCacheEntry* active_cache_owner = nullptr;
    uint64_t graph_cache_clock = 0;
    uint64_t graph_epoch = 1;

    struct XeSyncSpan {
        const void* buf;
        size_t start;
        size_t end;
    };
    std::vector<XeSyncSpan> sync_reads;
    std::vector<XeSyncSpan> sync_writes;
    const void* write_bufs[8] = {};
    uint32_t n_write_bufs = 0;
    const void* read_bufs[8] = {};
    uint32_t n_read_bufs = 0;

    vk_buffer topk_scratch;
    const ggml_tensor* last_topk_tensor = nullptr;
    uint32_t last_topk_ncols = 0;
};

void xe_prepare_conv_replay(ggml_backend_vk_context* ctx, const ggml_cgraph* graph);
bool xe_should_skip_node(const ggml_backend_vk_context* ctx, int node_idx);
const XeContext::ConvReplayPlan* xe_get_conv_replay_plan(const ggml_backend_vk_context* ctx, int node_idx);
const XeContext::GdnStorePlan* xe_get_gdn_store_plan(const ggml_backend_vk_context* ctx, int node_idx);
bool xe_dispatch_conv_replay(ggml_backend_vk_context* ctx, vk_context& subctx, const ggml_cgraph* cgraph, int node_idx);
bool xe_dispatch_gdn_store(ggml_backend_vk_context* ctx, vk_context& subctx, const ggml_cgraph* cgraph, int node_idx);
bool xe_dispatch_argmax(ggml_backend_vk_context* ctx, vk_context& subctx, const ggml_tensor* src0, ggml_tensor* dst);
bool xe_maybe_skip_draft_pad(ggml_backend_vk_context* ctx, const ggml_cgraph* cgraph, int node_idx, const ggml_tensor* src0, ggml_tensor* dst);
const ggml_tensor* xe_remap_draft_logits_src(const ggml_backend_vk_context* ctx, const ggml_tensor* src0, ggml_tensor* scratch);
bool xe_dispatch_fa_decode_256(
    ggml_backend_vk_context* ctx, vk_context& subctx,
    const ggml_tensor* q, const ggml_tensor* k, const ggml_tensor* v,
    const ggml_tensor* mask, const ggml_tensor* sinks, ggml_tensor* dst,
    float scale, float max_bias, float logit_softcap,
    uint32_t HSK, uint32_t HSV, uint32_t KV, uint32_t N, uint32_t qk_ratio,
    const ggml_tensor* kv_rows, bool bias_indexed);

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
extern const uint32_t xe_gdn_conv_silu_replay_shader[];
extern const size_t xe_gdn_conv_silu_replay_shader_size;
extern const uint32_t xe_fa_decode_256_shader[];
extern const size_t xe_fa_decode_256_shader_size;
extern const uint32_t xe_fa_reduce_256_shader[];
extern const size_t xe_fa_reduce_256_shader_size;
extern const uint32_t xe_fa_prefill_256_shader[];
extern const size_t xe_fa_prefill_256_shader_size;
extern const uint32_t xe_gdn_store_shader[];
extern const size_t xe_gdn_store_shader_size;
extern const uint32_t xe_argmax_shader[];
extern const size_t xe_argmax_shader_size;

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
bool xe_use_lm_align(const ggml_tensor* weight);
bool xe_decode_matrix(ggml_backend_vk_context* ctx, const ggml_tensor* weight, const ggml_tensor* input);
vk_subbuffer xe_weights(ggml_backend_vk_context* ctx, const ggml_tensor* weight, vk_subbuffer source);
extern const uint32_t xe_shader[];
extern const size_t xe_shader_size;
extern const uint32_t xe_lm_topk_shader[];
extern const size_t xe_lm_topk_shader_size;
extern const uint32_t xe_lm_topk_merge_shader[];
extern const size_t xe_lm_topk_merge_shader_size;
__attribute__((visibility("default"))) void xe_set_host_topk_k(int k);
int  xe_get_host_topk_k();
bool xe_can_lmhead_topk(ggml_backend_vk_context* ctx, const ggml_cgraph* cgraph, int node_idx,
                        const ggml_tensor* src0, const ggml_tensor* src1, uint32_t fusion_flags);
vk_subbuffer xe_acquire_topk_scratch(ggml_backend_vk_context* ctx);
uint32_t xe_rows();

vk_subbuffer xe_prune_counters(ggml_backend_vk_context *ctx);
