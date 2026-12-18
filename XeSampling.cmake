# Reuse the exact llama-common build that the local CLI/server link against.
# Only the sampling and speculative translation units are replaced in TFactory's private library.
set(common_build "${LLAMA_DIR}/build/common")
set(common_obj "${common_build}/CMakeFiles/llama-common.dir")
file(GLOB_RECURSE common_objects CONFIGURE_DEPENDS "${common_obj}/*.cpp.o")
list(REMOVE_ITEM common_objects "${common_obj}/sampling.cpp.o" "${common_obj}/speculative.cpp.o")
file(STRINGS "${common_obj}/flags.make" common_defs REGEX "^CXX_DEFINES = ")
string(REPLACE "CXX_DEFINES = " "" common_defs "${common_defs}")
separate_arguments(common_defs UNIX_COMMAND "${common_defs}")
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${LLAMA_DIR}/common/sampling.cpp" "${LLAMA_DIR}/common/speculative.cpp" "${common_obj}/flags.make")
file(READ "${LLAMA_DIR}/common/sampling.cpp" sampler)
set(anchor "            cur.resize(n_vocab);")
string(FIND "${sampler}" "${anchor}" hit)
if(hit EQUAL -1 OR NOT common_objects)
    message(FATAL_ERROR "Expected llama.cpp b13156 common sampler and object files")
endif()
set(fast [=[            static const bool xe_prof = std::getenv("TF_XE_PROF") != nullptr;
            const auto xe_t0 = xe_prof ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
            auto xe_prof_done = [&](const char * tag) {
                if (!xe_prof) return;
                static std::atomic<uint64_t> tot_us{0}, cnt{0};
                static bool reg = (std::atexit([]() {
                    fprintf(stderr, "XE_PROF cpu_sample: %llu calls, %.2f ms\n",
                            (unsigned long long)cnt.load(), tot_us.load()/1000.0);
                }), true);
                (void)reg; (void)tag;
                tot_us += std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - xe_t0).count();
                cnt++;
            };
            int32_t suppressed = 0;
            llama_vocab_get_suppress_tokens(vocab, &suppressed);
            static const bool xe_no_fast = std::getenv("TF_NO_FAST_SAMPLER") != nullptr;
            static const bool xe_stock   = std::getenv("TFACTORY_STOCK") != nullptr;
            static const bool xe_trace   = std::getenv("TF_XE_TRACE") != nullptr;
            if (n_vocab == 248320 && !grmr && !rbudget && !params.backend_sampling &&
                llama_get_sampled_token_ith(ctx, idx) == LLAMA_TOKEN_NULL &&
                !params.ignore_eos && !suppressed && params.logit_bias.empty() &&
                !params.mirostat && !params.n_probs && !params.samplers.empty() &&
                !xe_no_fast && !xe_stock) {
                const auto first = params.samplers.front();
                bool compact = false;
                const uint32_t * raw_u = reinterpret_cast<const uint32_t *>(logits);
                if (raw_u[32] == 0x5845544bu && raw_u[33] == 0x3136544bu) {
                    const bool greedy_only = (params.samplers.size() == 1 && first == COMMON_SAMPLER_TYPE_TEMPERATURE &&
                                              params.temp == 0 && params.dynatemp_range == 0);
                    const size_t n_take = greedy_only ? 1u : 16u;
                    cur.resize(n_take);
                    for (size_t k = 0; k < n_take; ++k) {
                        float lv;
                        const uint32_t vb = raw_u[k * 2u];
                        std::memcpy(&lv, &vb, sizeof(float));
                        const int32_t tid = static_cast<int32_t>(raw_u[k * 2u + 1u]);
                        cur[k] = {tid, lv, 0.0f};
                    }
                    compact = true;
                } else if (params.samplers.size() == 1 && first == COMMON_SAMPLER_TYPE_TEMPERATURE &&
                    params.temp == 0 && params.dynatemp_range == 0) {
                    const int best = xe_argmax(logits, n_vocab);
                    if (best >= 0) {
                        cur.resize(1);
                        cur[0] = {best, logits[best], 0.0f};
                        compact = true;
                    }
                } else if (first == COMMON_SAMPLER_TYPE_TOP_K) {
                    compact = xe_top_candidates(logits, n_vocab, params.top_k, cur);
                }
                if (compact) {
                    static thread_local bool traced = false;
                    if (!traced && xe_trace) {
                        fprintf(stderr, "Xe sampler retained %zu of %d candidates\n", cur.size(), n_vocab);
                        traced = true;
                    }
                    cur_p = {cur.data(), cur.size(), -1, false};
                    xe_prof_done("compact");
                    return;
                }
            }
]=])
string(REPLACE "${anchor}" "${fast}${anchor}" sampler "${sampler}")

set(smpl_hdr_decl [=[extern void xe_set_host_topk_k(int k);
static std::atomic<int> g_xe_compat_samplers{0};
static std::atomic<int> g_xe_incompat_samplers{0};
static void xe_refresh_topk_mode() {
    static const bool use_fused = std::getenv("TF_XE_FUSED_TOPK") != nullptr && std::getenv("TFACTORY_STOCK") == nullptr;
    xe_set_host_topk_k((use_fused && g_xe_incompat_samplers.load() == 0 && g_xe_compat_samplers.load() > 0) ? 16 : 0);
}
]=])

set(smpl_field_anchor "    mutable int64_t t_total_us = 0;")
string(REPLACE "${smpl_field_anchor}"
"    mutable int64_t t_total_us = 0;\n    int xe_topk_state = 0;" sampler "${sampler}")

set(smpl_ret_anchor "    return result;\n}\n\nvoid common_sampler_free")
string(REPLACE "${smpl_ret_anchor}"
[=[    if (llama_vocab_n_tokens(vocab) == 248320) {
        int32_t sup = 0;
        llama_vocab_get_suppress_tokens(vocab, &sup);
        const bool base_ok = !result->grmr && !result->rbudget && !params.backend_sampling &&
                             !params.ignore_eos && !sup && params.logit_bias.empty() &&
                             !params.mirostat && !params.n_probs && !params.samplers.empty();
        const bool chain_ok = base_ok && (
            (params.samplers.size() == 1 && params.samplers.front() == COMMON_SAMPLER_TYPE_TEMPERATURE &&
             params.temp == 0 && params.dynatemp_range == 0) ||
            (params.samplers.front() == COMMON_SAMPLER_TYPE_TOP_K && params.top_k >= 1 && params.top_k <= 16));
        result->xe_topk_state = chain_ok ? 1 : -1;
        if (chain_ok) g_xe_compat_samplers++; else g_xe_incompat_samplers++;
        xe_refresh_topk_mode();
    }
    return result;
}

void common_sampler_free]=] sampler "${sampler}")

set(smpl_free_anchor "    llama_sampler_free(gsmpl->chain);\n\n    delete gsmpl;")
string(REPLACE "${smpl_free_anchor}"
[=[    llama_sampler_free(gsmpl->chain);

    if (gsmpl->xe_topk_state == 1) { g_xe_compat_samplers--; xe_refresh_topk_mode(); }
    else if (gsmpl->xe_topk_state == -1) { g_xe_incompat_samplers--; xe_refresh_topk_mode(); }
    delete gsmpl;]=] sampler "${sampler}")

file(CONFIGURE OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/xe-sampling.cpp"
     CONTENT "#include \"xe_candidates.hpp\"\n#include <chrono>\n#include <atomic>\n#include <cstring>\n@smpl_hdr_decl@@sampler@" @ONLY)
find_package(OpenSSL REQUIRED)
add_library(xe_common SHARED "${CMAKE_CURRENT_BINARY_DIR}/xe-sampling.cpp" ${common_objects})
target_include_directories(xe_common PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}" "${LLAMA_DIR}/common"
    "${LLAMA_DIR}/include" "${LLAMA_DIR}/ggml/include" "${LLAMA_DIR}/vendor")
target_compile_options(xe_common PRIVATE ${common_defs} -mavx2)
target_link_libraries(xe_common PRIVATE "${common_build}/libllama-common-base.a"
    "${LLAMA_DIR}/build/vendor/cpp-httplib/libcpp-httplib.a" "${LLAMA}" OpenSSL::SSL OpenSSL::Crypto
    "${GGML}" "${LIB_DIR}/libggml-cpu.so" xe_vulkan "${GGML_BASE}")
set_target_properties(xe_common PROPERTIES OUTPUT_NAME llama-common SOVERSION 1
    LIBRARY_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/xe")
add_dependencies(tfactory xe_common)

# For deterministic MTP, sample-and-match reads only the highest ranked
# proposal. Preserve all ten candidates for confidence and rejection sampling.
file(READ "${LLAMA_DIR}/common/speculative.cpp" spec)
set(anchor "struct common_speculative_impl_draft_mtp :")
string(FIND "${spec}" "${anchor}" start)
if(start EQUAL -1)
    message(FATAL_ERROR "Expected llama.cpp MTP implementation")
endif()
string(SUBSTRING "${spec}" 0 ${start} head)
string(SUBSTRING "${spec}" ${start} -1 tail)
set(anchor "                llama_sampler_chain_add(chain, llama_sampler_init_top_k(10));")
string(FIND "${tail}" "${anchor}" hit)
string(FIND "${tail}" "${anchor}" last REVERSE)
if(hit EQUAL -1 OR NOT hit EQUAL last)
    message(FATAL_ERROR "Expected a unique MTP backend top-k sampler")
endif()
set(masked_anchor "        llama_set_embeddings_nextn(ctx_dft, true, /*masked*/ true);")
string(FIND "${tail}" "${masked_anchor}" mhit)
if(mhit EQUAL -1)
    message(FATAL_ERROR "Expected llama_set_embeddings_nextn(ctx_dft) in draft_mtp")
endif()
string(REPLACE "${masked_anchor}"
[=[        static const bool xe_no_defer = std::getenv("TF_XE_NO_DEFER_CATCHUP") != nullptr;
        const bool xe_unmask_dft = !is_mem_shared && !chain_heads && n_seq == 1 && !xe_no_defer;
        llama_set_embeddings_nextn(ctx_dft, true, /*masked*/ !xe_unmask_dft);]=] tail "${tail}")

set(dft_lp_anchor "            int ret = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch.get());")
string(REPLACE "${dft_lp_anchor}"
[=[            static const bool xe_prof = std::getenv("TF_XE_PROF") != nullptr;
            const auto xe_lp0 = xe_prof ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
            int ret = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch.get());
            if (xe_prof) {
                const uint64_t us = std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - xe_lp0).count();
                static struct alignas(64) { uint64_t tot_us = 0, cnt = 0; } xe_lp;
                static bool reg = (std::atexit([]() {
                    fprintf(stderr, "XE_PROF draft_llama_process: %llu calls, %.2f ms\n",
                            (unsigned long long)xe_lp.cnt, xe_lp.tot_us/1000.0);
                }), true);
                (void)reg;
                xe_lp.tot_us += us;
                xe_lp.cnt++;
            }]=] tail "${tail}")

set(dft_entry_anchor "        auto & ctx_dft = params.ctx_dft;")
string(REPLACE "${dft_entry_anchor}"
[=[        static const int xe_prof_lvl = std::getenv("TF_XE_PROF") ? std::atoi(std::getenv("TF_XE_PROF")) : 0;
        const auto xe_rnd_dft0 = xe_prof_lvl ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        if (xe_prof_lvl && xe_prof_has_prev_dft) {
            xe_prof_last_ver_us = std::chrono::duration_cast<std::chrono::microseconds>(xe_rnd_dft0 - xe_prof_prev_dft1).count();
        }
        auto & ctx_dft = params.ctx_dft;]=] tail "${tail}")

set(dft_exit_anchor "        if (chain_heads) {\n            llama_set_nextn_layer_offset(ctx_dft, 0); // restore default for non-draft decodes")
string(REPLACE "${dft_exit_anchor}"
[=[        if (xe_prof_lvl) {
            const auto t1 = std::chrono::steady_clock::now();
            const uint64_t dft_us = std::chrono::duration_cast<std::chrono::microseconds>(t1 - xe_rnd_dft0).count();
            if (xe_prof_has_prev_dft) {
                const uint64_t tot_us = xe_prof_last_ver_us + dft_us;
                xe_prof_rounds++;
                xe_prof_ver_sum += xe_prof_last_ver_us;
                xe_prof_dft_sum += dft_us;
                xe_prof_tok_sum += xe_prof_last_emitted;
                if (xe_prof_lvl >= 2 && (xe_prof_rounds <= 20 || (xe_prof_rounds % 25) == 0)) {
                    fprintf(stderr, "XE_PROF round %llu: emitted=%u round=%.2f ms (verify=%.2f draft=%.2f)\n",
                            (unsigned long long)xe_prof_rounds, xe_prof_last_emitted, tot_us/1000.0,
                            xe_prof_last_ver_us/1000.0, dft_us/1000.0);
                }
            }
            xe_prof_prev_dft1 = t1;
            xe_prof_has_prev_dft = true;
            xe_prof_last_emitted = 1;
        }
        if (chain_heads) {
            llama_set_nextn_layer_offset(ctx_dft, 0); // restore default for non-draft decodes]=] tail "${tail}")

set(acc_anchor "        const int32_t n_rows = verify_h_rows[seq_id];")
string(REPLACE "${acc_anchor}"
[=[        if (seq_id == 0) {
            xe_prof_last_emitted = 1u + uint32_t(n_accepted);
        }
        const int32_t n_rows = verify_h_rows[seq_id];]=] tail "${tail}")

set(top_one [=[                static const bool xe_dft_prefix = std::getenv("TF_XE_DRAFT_PREFIX") != nullptr;
                static const bool xe_dft_top10  = std::getenv("TF_XE_DRAFT_TOP10") != nullptr;
                const bool single = xe_dft_prefix && !xe_dft_top10 && !this->params.probabilistic &&
                    this->params.p_min == 0.0f;
                llama_sampler_chain_add(chain, llama_sampler_init_top_k(single ? 1 : 10));]=])
string(REPLACE "${anchor}" "${top_one}" tail "${tail}")

# Defer non-shared single-sequence MTP catch-up into DRAFT_0 so ctx_dft avoids
# switching between n_outputs=0 and n_outputs=1 graph caches and skips one full submit.
set(defer_fields_anchor "    int32_t n_batch_tgt = 0;")
string(FIND "${tail}" "${defer_fields_anchor}" dhit)
string(FIND "${tail}" "${defer_fields_anchor}" dlast REVERSE)
if(dhit EQUAL -1 OR NOT dhit EQUAL dlast)
    message(FATAL_ERROR "Expected unique n_batch_tgt field in draft_mtp")
endif()
string(REPLACE "${defer_fields_anchor}"
[=[    int32_t n_batch_tgt = 0;
    bool xe_prof_has_prev_dft = false;
    std::chrono::steady_clock::time_point xe_prof_prev_dft1{};
    uint64_t xe_prof_last_ver_us = 0;
    uint32_t xe_prof_last_emitted = 1;
    uint64_t xe_prof_rounds = 0, xe_prof_ver_sum = 0, xe_prof_dft_sum = 0, xe_prof_tok_sum = 0;
    struct xe_prof_atexit_guard {
        uint64_t & r, & v, & d, & t;
        ~xe_prof_atexit_guard() {
            if (r > 0) {
                const double tot_ms = (v + d) / 1000.0;
                fprintf(stderr, "XE_PROF rounds=%llu tok=%llu (%.2f tok/rnd) round=%.2f ms (verify=%.2f ms, draft=%.2f ms) => %.2f TPS\n",
                        (unsigned long long)r, (unsigned long long)t, double(t)/r,
                        tot_ms / r, (v / 1000.0) / r, (d / 1000.0) / r,
                        tot_ms > 0.0 ? (t * 1000.0 / tot_ms) : 0.0);
            }
        }
    } xe_prof_report{xe_prof_rounds, xe_prof_ver_sum, xe_prof_dft_sum, xe_prof_tok_sum};
    struct xe_deferred_tok {
        llama_token id;
        llama_pos   pos;
    };
    bool xe_defer_active = false;
    std::vector<xe_deferred_tok> xe_defer_toks;
    std::vector<float> xe_defer_prev_h;
    int32_t xe_defer_row0 = -1;

    bool xe_flush_deferred() {
        if (!xe_defer_active) {
            return true;
        }
        xe_defer_active = false;
        if (xe_defer_toks.empty()) {
            return true;
        }
        auto * ctx_tgt = this->params.ctx_tgt;
        auto * ctx_dft = this->params.ctx_dft;
        const llama_pos dft_max = llama_memory_seq_pos_max(llama_get_memory(ctx_dft), 0);
        if (dft_max < 0 || dft_max + 1 != xe_defer_toks[0].pos) {
            xe_defer_toks.clear();
            return true;
        }
        batch.clear();
        llama_set_embeddings_nextn_rows(ctx_tgt, n_batch_tgt + 0, 1, xe_defer_prev_h.data());
        for (int32_t k = 0; k < (int32_t) xe_defer_toks.size(); ++k) {
            const int32_t idx = batch.add(xe_defer_toks[k].id, xe_defer_toks[k].pos, 0, false);
            batch.set_embd_state_row(idx, k == 0 ? n_batch_tgt + 0 : xe_defer_row0 + k - 1);
        }
        const int32_t rc = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch.get());
        xe_defer_toks.clear();
        return rc == 0;
    }]=] tail "${tail}")

set(begin_anchor [=[    void begin(llama_seq_id seq_id, const llama_tokens & prompt) override {
        // reset here rather than per round, or two identical requests differ]=])
string(FIND "${tail}" "${begin_anchor}" bhit)
if(bhit EQUAL -1)
    message(FATAL_ERROR "Expected unique begin() in draft_mtp")
endif()
string(REPLACE "${begin_anchor}"
[=[    void begin(llama_seq_id seq_id, const llama_tokens & prompt) override {
        xe_flush_deferred();
        // reset here rather than per round, or two identical requests differ]=] tail "${tail}")

set(proc_anchor [=[        // if kv is shared with target (e.g Gemma4), then we can skip this catch-up decode
        if (!is_mem_shared) {]=])
string(FIND "${tail}" "${proc_anchor}" phit)
if(phit EQUAL -1)
    message(FATAL_ERROR "Expected catch-up decode block in draft_mtp")
endif()
string(REPLACE "${proc_anchor}"
[=[        static const bool xe_no_defer = std::getenv("TF_XE_NO_DEFER_CATCHUP") != nullptr;
        bool can_defer = !is_mem_shared && dev_rows && !chain_heads && n_seq == 1 &&
            n_tokens >= 1 && n_tokens <= 8 && n_tokens <= n_batch_tgt &&
            i_batch_beg[0] == 0 && i_batch_end[0] == n_tokens - 1 &&
            !xe_no_defer;
        if (can_defer) {
            for (int k = 0; k < n_tokens; ++k) {
                const auto & t = batch_in.tokens[k];
                if (t.id == LLAMA_TOKEN_NULL || t.seq_id != 0 ||
                    t.pos[0] != batch_in.tokens[0].pos[0] + k) {
                    can_defer = false;
                    break;
                }
            }
        }
        if (xe_defer_active) {
            if (can_defer && !xe_defer_toks.empty() &&
                batch_in.tokens[0].pos[0] == xe_defer_toks[0].pos &&
                llama_memory_seq_pos_max(llama_get_memory(this->params.ctx_dft), 0) + 1 == xe_defer_toks[0].pos) {
                // Speculative replay after checkpoint restore: keep xe_defer_prev_h intact.
                xe_defer_toks.resize(n_tokens);
                for (int k = 0; k < n_tokens; ++k) {
                    xe_defer_toks[k] = { batch_in.tokens[k].id, batch_in.tokens[k].pos[0] };
                }
                xe_defer_row0 = 0;
                verify_h_rows[0] = n_tokens;
                verify_row0[0] = 0;
                llama_get_embeddings_nextn_rows(ctx_tgt, n_tokens - 1, 1, pending_h[0].data());
                return true;
            }
            if (!xe_flush_deferred()) {
                return false;
            }
        }
        if (can_defer && llama_memory_seq_pos_max(llama_get_memory(ctx_dft), 0) >= 0) {
            xe_defer_prev_h = pending_h[0];
            xe_defer_toks.resize(n_tokens);
            for (int k = 0; k < n_tokens; ++k) {
                xe_defer_toks[k] = { batch_in.tokens[k].id, batch_in.tokens[k].pos[0] };
            }
            xe_defer_row0 = 0;
            xe_defer_active = true;
            verify_h_rows[0] = n_tokens;
            verify_row0[0] = 0;
            llama_get_embeddings_nextn_rows(ctx_tgt, n_tokens - 1, 1, pending_h[0].data());
            return true;
        }

        // if kv is shared with target (e.g Gemma4), then we can skip this catch-up decode
        if (!is_mem_shared) {]=] tail "${tail}")

set(draft0_anchor [=[            const int32_t idx = batch.add(dp.id_last, dp.pos0, seq_id, true);
            batch.set_embd_state(idx, { pending_h[seq_id].data(), 1, (size_t) n_embd });

            i_last[seq_id] = idx;]=])
string(FIND "${tail}" "${draft0_anchor}" d0hit)
if(d0hit EQUAL -1)
    message(FATAL_ERROR "Expected draft0 batch.add block in draft_mtp")
endif()
string(REPLACE "${draft0_anchor}"
[=[            bool fused = false;
            if (xe_defer_active && seq_id == 0 && !chain_heads && !is_mem_shared && dev_rows) {
                int32_t m = 0;
                while (m < (int32_t) xe_defer_toks.size() && xe_defer_toks[m].pos < dp.pos0) {
                    ++m;
                }
                if (m > 0 && xe_defer_toks[0].pos + m == dp.pos0 && xe_defer_row0 >= 0) {
                    llama_set_embeddings_nextn_rows(this->params.ctx_tgt, n_batch_tgt + 0, 1, xe_defer_prev_h.data());
                    for (int32_t k = 0; k < m; ++k) {
                        const int32_t idx_c = batch.add(xe_defer_toks[k].id, xe_defer_toks[k].pos, 0, false);
                        batch.set_embd_state_row(idx_c, k == 0 ? n_batch_tgt + 0 : xe_defer_row0 + k - 1);
                    }
                    const int32_t idx = batch.add(dp.id_last, dp.pos0, 0, true);
                    batch.set_embd_state_row(idx, xe_defer_row0 + m - 1);
                    i_last[0] = idx;
                    xe_defer_active = false;
                    xe_defer_toks.clear();
                    fused = true;
                } else {
                    xe_flush_deferred();
                }
            }
            if (!fused) {
                const int32_t idx = batch.add(dp.id_last, dp.pos0, seq_id, true);
                batch.set_embd_state(idx, { pending_h[seq_id].data(), 1, (size_t) n_embd });

                i_last[seq_id] = idx;
            }]=] tail "${tail}")

set(state_anchor [=[    bool get_state(llama_seq_id seq_id, std::vector<uint8_t> & data) const override {
        if (seq_id < 0 || seq_id >= (llama_seq_id) n_seq) {
            return false;
        }

        const size_t row_bytes = (size_t) n_embd * sizeof(float);
        data.resize(row_bytes);
        std::memcpy(data.data(), pending_h[seq_id].data(), row_bytes);]=])
string(FIND "${tail}" "${state_anchor}" gshit)
if(gshit EQUAL -1)
    message(FATAL_ERROR "Expected unique get_state() in draft_mtp")
endif()
string(REPLACE "${state_anchor}"
[=[    bool get_state(llama_seq_id seq_id, std::vector<uint8_t> & data) const override {
        if (xe_defer_active) {
            const_cast<common_speculative_impl_draft_mtp *>(this)->xe_flush_deferred();
        }
        if (seq_id < 0 || seq_id >= (llama_seq_id) n_seq) {
            return false;
        }

        const size_t row_bytes = (size_t) n_embd * sizeof(float);
        data.resize(row_bytes);
        std::memcpy(data.data(), pending_h[seq_id].data(), row_bytes);]=] tail "${tail}")

set(setstate_anchor [=[    void set_state(llama_seq_id seq_id, const std::vector<uint8_t> & data) override {
        if (seq_id < 0 || seq_id >= (llama_seq_id) n_seq) {
            return;
        }

        const size_t row_bytes = (size_t) n_embd * sizeof(float);
        if (data.size() != row_bytes) {
            return;
        }
        std::memcpy(pending_h[seq_id].data(), data.data(), row_bytes);]=])
string(FIND "${tail}" "${setstate_anchor}" sshit)
if(sshit EQUAL -1)
    message(FATAL_ERROR "Expected unique set_state() in draft_mtp")
endif()
string(REPLACE "${setstate_anchor}"
[=[    void set_state(llama_seq_id seq_id, const std::vector<uint8_t> & data) override {
        xe_defer_active = false;
        xe_defer_toks.clear();
        if (seq_id < 0 || seq_id >= (llama_seq_id) n_seq) {
            return;
        }

        const size_t row_bytes = (size_t) n_embd * sizeof(float);
        if (data.size() != row_bytes) {
            return;
        }
        std::memcpy(pending_h[seq_id].data(), data.data(), row_bytes);]=] tail "${tail}")

# The caller truncates proposals to the remaining context / output budget.
# Avoid computing the discarded suffix; keep the normal minimum draft length.
set(depth_anchor "                if (params.n_max <= (int) result.size()) {")
string(FIND "${tail}" "${depth_anchor}" depth_hit)
string(FIND "${tail}" "${depth_anchor}" depth_last REVERSE)
if(depth_hit EQUAL -1 OR NOT depth_hit EQUAL depth_last)
    message(FATAL_ERROR "Expected a unique MTP draft limit check")
endif()
string(REPLACE "${depth_anchor}" [=[                const int drafted = (int) result.size();
                if (drafted >= params.n_max ||
                    (dp.n_max > 0 && drafted >= dp.n_max && drafted >= params.n_min &&
                     dp.result_q && n_seq == 1 && !chain_heads && std::getenv("TF_XE_DRAFT_PREFIX"))) {]=] tail "${tail}")

file(CONFIGURE OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/xe-spec.cpp"
     CONTENT "#include <cstdlib>\n#include <chrono>\n#include <atomic>\n@head@@tail@" @ONLY)
target_sources(xe_common PRIVATE "${CMAKE_CURRENT_BINARY_DIR}/xe-spec.cpp")
