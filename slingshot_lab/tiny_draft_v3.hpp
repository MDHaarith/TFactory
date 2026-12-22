#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#if defined(__AVX2__)
#include <immintrin.h>
#endif

namespace slingshot {

// L3-resident symmetric per-row INT8 RoPE causal Transformer drafter (XEDRAFT3).
// Designed for Intel i5-1155G7 / Iris Xe: ~10.5 MB, zero GPU contention, ~0.8 ms/token AVX2.
class TinyDraftV3 {
public:
    static constexpr std::size_t kMagicBytes = 8;
    static constexpr char kMagic[kMagicBytes + 1] = "XEDRAFT3";
    static constexpr uint32_t kMaxTokenId = 248045;
    static constexpr float kRmsEps = 1e-6f;
    static constexpr float kRopeTheta = 10000.0f;
    static constexpr int kMaxPropose = 7;

    struct QMat {
        uint32_t rows = 0;
        uint32_t cols = 0;
        std::vector<float> scale;
        std::vector<int8_t> q;
    };

    struct Block {
        std::vector<float> ln1, ln2;
        QMat wq, wk, wv, wo, wg, wd, wu;
    };

    explicit TinyDraftV3(const std::string &path)
        : token_to_class_(kMaxTokenId, 0) {
        std::ifstream in(path, std::ios::binary | std::ios::ate);
        if (!in) throw std::runtime_error("TinyDraftV3: failed to open " + path);
        const std::streampos end_pos = in.tellg();
        if (end_pos < static_cast<std::streampos>(kMagicBytes + 24)) {
            throw std::runtime_error("TinyDraftV3: truncated header");
        }
        const std::size_t sz = static_cast<std::size_t>(end_pos);
        in.seekg(0, std::ios::beg);
        std::vector<uint8_t> buf(sz);
        if (!in.read(reinterpret_cast<char *>(buf.data()), static_cast<std::streamsize>(sz))) {
            throw std::runtime_error("TinyDraftV3: read failed");
        }
        std::size_t off = 0;
        if (std::memcmp(buf.data(), kMagic, kMagicBytes) != 0) {
            throw std::runtime_error("TinyDraftV3: bad magic");
        }
        off += kMagicBytes;
        vocab_size_ = read_u32(buf, off);
        max_seq_len_ = read_u32(buf, off);
        d_model_ = read_u32(buf, off);
        n_layers_ = read_u32(buf, off);
        n_heads_ = read_u32(buf, off);
        d_ff_ = read_u32(buf, off);
        if (vocab_size_ < 8 || vocab_size_ > 65534 || max_seq_len_ < 2 || max_seq_len_ > 512 ||
            d_model_ < 8 || n_layers_ < 1 || n_layers_ > 8 || n_heads_ < 1 || (d_model_ % n_heads_) != 0) {
            throw std::runtime_error("TinyDraftV3: invalid dimensions");
        }
        head_dim_ = d_model_ / n_heads_;
        if ((head_dim_ % 2) != 0) throw std::runtime_error("TinyDraftV3: odd head_dim");
        classes_ = vocab_size_ + 1;
        unknown_class_ = static_cast<uint16_t>(vocab_size_);

        std::fill(token_to_class_.begin(), token_to_class_.end(), unknown_class_);
        class_to_token_.resize(vocab_size_);
        for (uint32_t i = 0; i < vocab_size_; ++i) {
            uint32_t id = read_u32(buf, off);
            if (id >= kMaxTokenId || token_to_class_[id] != unknown_class_) {
                throw std::runtime_error("TinyDraftV3: bad/duplicate token id");
            }
            token_to_class_[id] = static_cast<uint16_t>(i);
            class_to_token_[i] = static_cast<int32_t>(id);
        }

        blocks_.resize(n_layers_);
        for (uint32_t l = 0; l < n_layers_; ++l) {
            read_vec(buf, off, blocks_[l].ln1, d_model_);
            read_vec(buf, off, blocks_[l].ln2, d_model_);
        }
        read_vec(buf, off, ln_f_, d_model_);
        read_vec(buf, off, lm_bias_, classes_);

        read_qmat(buf, off, embed_, classes_, d_model_);
        for (uint32_t l = 0; l < n_layers_; ++l) {
            read_qmat(buf, off, blocks_[l].wq, d_model_, d_model_);
            read_qmat(buf, off, blocks_[l].wk, d_model_, d_model_);
            read_qmat(buf, off, blocks_[l].wv, d_model_, d_model_);
            read_qmat(buf, off, blocks_[l].wo, d_model_, d_model_);
            read_qmat(buf, off, blocks_[l].wg, d_ff_, d_model_);
            read_qmat(buf, off, blocks_[l].wd, d_model_, d_ff_);
            read_qmat(buf, off, blocks_[l].wu, d_ff_, d_model_);
        }
        if (off != buf.size()) throw std::runtime_error("TinyDraftV3: trailing bytes");

        // Precompute RoPE cos/sin tables (half-split neox style)
        const uint32_t d2 = head_dim_ / 2;
        cos_tab_.resize(size_t(max_seq_len_) * d2);
        sin_tab_.resize(size_t(max_seq_len_) * d2);
        for (uint32_t pos = 0; pos < max_seq_len_; ++pos) {
            for (uint32_t i = 0; i < d2; ++i) {
                float inv = 1.0f / std::pow(kRopeTheta, float(2 * i) / float(head_dim_));
                float ang = float(pos) * inv;
                cos_tab_[size_t(pos) * d2 + i] = std::cos(ang);
                sin_tab_[size_t(pos) * d2 + i] = std::sin(ang);
            }
        }
        reset_cache();
    }

    uint32_t vocab_size() const noexcept { return vocab_size_; }
    uint32_t max_seq_len() const noexcept { return max_seq_len_; }

    void reset_cache() const {
        const size_t stride = size_t(max_seq_len_) * d_model_;
        k_cache_.assign(size_t(n_layers_) * stride, 0.0f);
        v_cache_.assign(size_t(n_layers_) * stride, 0.0f);
        cached_ids_.clear();
        last_hidden_.assign(d_model_, 0.0f);
        has_last_hidden_ = false;
        h_.resize(d_model_);
        q_.resize(d_model_);
        k_.resize(d_model_);
        v_.resize(d_model_);
        a_.resize(d_model_);
        tmp_.resize(d_model_);
        gate_.resize(d_ff_);
        up_.resize(d_ff_);
        scores_.resize(max_seq_len_);
        logits_.resize(classes_);
    }

    // Full forward over tokens[0..T-1] (capped to last max_seq_len_), returns top-1 (tok_id, prob).
    std::pair<int32_t, float> predict_sequence(const std::vector<int32_t> &tokens) const {
        if (tokens.empty()) return {-1, 0.0f};
        const size_t start = tokens.size() > max_seq_len_ ? tokens.size() - max_seq_len_ : 0;
        const size_t n = tokens.size() - start;
        sync_prefix(tokens, start, n);
        const auto [cls, prob] = sample_head(last_hidden_);
        if (cls == unknown_class_) return {-1, prob};
        return {class_to_token_[cls], prob};
    }

    // Propose up to max_tokens speculative drafts autoregressively with incremental KV cache.
    std::vector<int32_t> propose(const std::vector<int32_t> &history,
                                 int32_t pending,
                                 int max_tokens,
                                 float min_prob) const {
        const int limit = std::clamp(max_tokens, 0, kMaxPropose);
        std::vector<int32_t> out;
        if (limit == 0 || std::isnan(min_prob) || min_prob == HUGE_VALF) return out;

        const size_t max_ctx = max_seq_len_ > static_cast<uint32_t>(limit)
                                   ? size_t(max_seq_len_ - limit)
                                   : size_t(max_seq_len_ - 1);
        std::vector<int32_t> seq;
        const size_t take_h = std::min(history.size(), max_ctx > 0 ? max_ctx - 1 : 0);
        seq.reserve(take_h + 1);
        for (size_t i = history.size() - take_h; i < history.size(); ++i) seq.push_back(history[i]);
        seq.push_back(pending);

        sync_prefix(seq, 0, seq.size());
        uint32_t pos = static_cast<uint32_t>(cached_ids_.size());
        // Work on local copy of hidden state so speculative draft steps never corrupt cached_ids_
        std::vector<float> cur_h = last_hidden_;
        for (int s = 0; s < limit && pos < max_seq_len_; ++s) {
            const auto [cls, prob] = sample_head(cur_h);
            if (cls == unknown_class_ || !(prob >= min_prob)) break;
            out.push_back(class_to_token_[cls]);
            if (s + 1 < limit) {
                step_hidden(cls, pos++, cur_h);
            }
        }
        return out;
    }

private:
    static uint32_t read_u32(const std::vector<uint8_t> &b, std::size_t &off) {
        if (off + 4 > b.size()) throw std::runtime_error("TinyDraftV3: EOF u32");
        uint32_t v = uint32_t(b[off]) | (uint32_t(b[off + 1]) << 8) |
                     (uint32_t(b[off + 2]) << 16) | (uint32_t(b[off + 3]) << 24);
        off += 4;
        return v;
    }
    static void read_vec(const std::vector<uint8_t> &b, std::size_t &off,
                         std::vector<float> &dst, uint32_t n) {
        const size_t bytes = size_t(n) * 4;
        if (off + bytes > b.size()) throw std::runtime_error("TinyDraftV3: EOF vec");
        dst.resize(n);
        std::memcpy(dst.data(), b.data() + off, bytes);
        off += bytes;
    }
    static void read_qmat(const std::vector<uint8_t> &b, std::size_t &off,
                          QMat &m, uint32_t exp_r, uint32_t exp_c) {
        m.rows = read_u32(b, off);
        m.cols = read_u32(b, off);
        if (m.rows != exp_r || m.cols != exp_c) throw std::runtime_error("TinyDraftV3: qmat shape mismatch");
        read_vec(b, off, m.scale, m.rows);
        const size_t nb = size_t(m.rows) * m.cols;
        if (off + nb > b.size()) throw std::runtime_error("TinyDraftV3: EOF qmat");
        m.q.resize(nb);
        std::memcpy(m.q.data(), b.data() + off, nb);
        off += nb;
    }

    uint16_t map_token(int32_t tid) const noexcept {
        if (tid < 0 || static_cast<uint32_t>(tid) >= kMaxTokenId) return unknown_class_;
        return token_to_class_[static_cast<size_t>(tid)];
    }

    static float dot_i8_f32(const int8_t *q, const float *x, uint32_t n) noexcept {
        uint32_t i = 0;
        float acc = 0.0f;
#if defined(__AVX2__)
        __m256 vsum = _mm256_setzero_ps();
        for (; i + 8 <= n; i += 8) {
            __m128i q8 = _mm_loadl_epi64(reinterpret_cast<const __m128i *>(q + i));
            __m256 qf = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q8));
            __m256 xf = _mm256_loadu_ps(x + i);
            vsum = _mm256_add_ps(vsum, _mm256_mul_ps(qf, xf));
        }
        __m128 lo = _mm256_castps256_ps128(vsum);
        __m128 hi = _mm256_extractf128_ps(vsum, 1);
        lo = _mm_add_ps(lo, hi);
        lo = _mm_add_ps(lo, _mm_movehl_ps(lo, lo));
        lo = _mm_add_ss(lo, _mm_shuffle_ps(lo, lo, 1));
        acc = _mm_cvtss_f32(lo);
#endif
        for (; i < n; ++i) acc += float(q[i]) * x[i];
        return acc;
    }

    static void matvec_i8(const QMat &m, const float *x, float *y) noexcept {
        for (uint32_t r = 0; r < m.rows; ++r) {
            y[r] = m.scale[r] * dot_i8_f32(m.q.data() + size_t(r) * m.cols, x, m.cols);
        }
    }

    static void rmsnorm(const float *x, const std::vector<float> &w, float *y, uint32_t n) noexcept {
        float ss = 0.0f;
        for (uint32_t i = 0; i < n; ++i) ss += x[i] * x[i];
        const float inv = 1.0f / std::sqrt(ss / float(n) + kRmsEps);
        for (uint32_t i = 0; i < n; ++i) y[i] = x[i] * inv * w[i];
    }

    void rope_inplace(float *vec, uint32_t pos) const noexcept {
        const uint32_t d2 = head_dim_ / 2;
        const float *cs = cos_tab_.data() + size_t(pos) * d2;
        const float *sn = sin_tab_.data() + size_t(pos) * d2;
        for (uint32_t h = 0; h < n_heads_; ++h) {
            float *vh = vec + size_t(h) * head_dim_;
            for (uint32_t i = 0; i < d2; ++i) {
                float x1 = vh[i], x2 = vh[i + d2];
                vh[i] = x1 * cs[i] - x2 * sn[i];
                vh[i + d2] = x2 * cs[i] + x1 * sn[i];
            }
        }
    }

    void sync_prefix(const std::vector<int32_t> &tokens, size_t start, size_t n) const {
        size_t lcp = 0;
        const size_t max_lcp = std::min(cached_ids_.size(), n);
        while (lcp < max_lcp && cached_ids_[lcp] == map_token(tokens[start + lcp])) ++lcp;
        if (lcp == n && has_last_hidden_ && cached_ids_.size() == n) {
            return;
        }
        // Only replay tokens strictly after the longest common prefix (KV cache entries < lcp remain valid!)
        cached_ids_.resize(lcp);
        if (lcp == n) {
            // Need last_hidden_ for position n-1; recompute just the final token
            if (n > 0) {
                uint16_t last_cls = map_token(tokens[start + n - 1]);
                step_hidden(last_cls, static_cast<uint32_t>(n - 1), last_hidden_);
                has_last_hidden_ = true;
            }
            return;
        }
        for (size_t pos = lcp; pos < n; ++pos) {
            uint16_t cls = map_token(tokens[start + pos]);
            step_hidden(cls, static_cast<uint32_t>(pos), last_hidden_);
            cached_ids_.push_back(cls);
        }
        has_last_hidden_ = true;
    }

    void step_hidden(uint16_t cls, uint32_t pos, std::vector<float> &x) const {
        const float es = embed_.scale[cls];
        const int8_t *eq = embed_.q.data() + size_t(cls) * d_model_;
        for (uint32_t i = 0; i < d_model_; ++i) x[i] = es * float(eq[i]);

        const float attn_scale = 1.0f / std::sqrt(float(head_dim_));
        const size_t layer_stride = size_t(max_seq_len_) * d_model_;

        for (uint32_t l = 0; l < n_layers_; ++l) {
            const Block &b = blocks_[l];
            rmsnorm(x.data(), b.ln1, h_.data(), d_model_);
            matvec_i8(b.wq, h_.data(), q_.data());
            matvec_i8(b.wk, h_.data(), k_.data());
            matvec_i8(b.wv, h_.data(), v_.data());
            rope_inplace(q_.data(), pos);
            rope_inplace(k_.data(), pos);

            float *kc = k_cache_.data() + size_t(l) * layer_stride;
            float *vc = v_cache_.data() + size_t(l) * layer_stride;
            std::memcpy(kc + size_t(pos) * d_model_, k_.data(), size_t(d_model_) * 4);
            std::memcpy(vc + size_t(pos) * d_model_, v_.data(), size_t(d_model_) * 4);

            for (uint32_t hd = 0; hd < n_heads_; ++hd) {
                const float *qh = q_.data() + size_t(hd) * head_dim_;
                float max_s = -1e30f;
                for (uint32_t t = 0; t <= pos; ++t) {
                    const float *kh = kc + size_t(t) * d_model_ + size_t(hd) * head_dim_;
                    float dot = 0.0f;
                    for (uint32_t i = 0; i < head_dim_; ++i) dot += qh[i] * kh[i];
                    float s = dot * attn_scale;
                    scores_[t] = s;
                    if (s > max_s) max_s = s;
                }
                float sum_e = 0.0f;
                for (uint32_t t = 0; t <= pos; ++t) {
                    float e = std::exp(scores_[t] - max_s);
                    scores_[t] = e;
                    sum_e += e;
                }
                const float inv_e = 1.0f / sum_e;
                float *ah = a_.data() + size_t(hd) * head_dim_;
                std::fill_n(ah, head_dim_, 0.0f);
                for (uint32_t t = 0; t <= pos; ++t) {
                    const float w = scores_[t] * inv_e;
                    const float *vh = vc + size_t(t) * d_model_ + size_t(hd) * head_dim_;
                    for (uint32_t i = 0; i < head_dim_; ++i) ah[i] += w * vh[i];
                }
            }
            matvec_i8(b.wo, a_.data(), tmp_.data());
            for (uint32_t i = 0; i < d_model_; ++i) x[i] += tmp_[i];

            rmsnorm(x.data(), b.ln2, h_.data(), d_model_);
            matvec_i8(b.wg, h_.data(), gate_.data());
            matvec_i8(b.wu, h_.data(), up_.data());
            for (uint32_t i = 0; i < d_ff_; ++i) {
                float g = gate_[i];
                gate_[i] = (g / (1.0f + std::exp(-g))) * up_[i];
            }
            matvec_i8(b.wd, gate_.data(), tmp_.data());
            for (uint32_t i = 0; i < d_model_; ++i) x[i] += tmp_[i];
        }
        rmsnorm(x.data(), ln_f_, tmp_.data(), d_model_);
        x.swap(tmp_);
    }

    std::pair<uint16_t, float> sample_head(const std::vector<float> &h) const {
        matvec_i8(embed_, h.data(), logits_.data());
        uint32_t best = 0;
        float best_v = logits_[0] + lm_bias_[0];
        logits_[0] = best_v;
        for (uint32_t i = 1; i < classes_; ++i) {
            float v = logits_[i] + lm_bias_[i];
            logits_[i] = v;
            if (v > best_v) { best_v = v; best = i; }
        }
        double sum_e = 0.0;
        for (uint32_t i = 0; i < classes_; ++i) {
            sum_e += std::exp(double(logits_[i]) - double(best_v));
        }
        return {static_cast<uint16_t>(best), static_cast<float>(1.0 / sum_e)};
    }

    uint32_t vocab_size_ = 0, max_seq_len_ = 0, d_model_ = 0, n_layers_ = 0, n_heads_ = 0, head_dim_ = 0, d_ff_ = 0;
    uint32_t classes_ = 0;
    uint16_t unknown_class_ = 0;
    std::vector<uint16_t> token_to_class_;
    std::vector<int32_t> class_to_token_;
    std::vector<float> ln_f_, lm_bias_, cos_tab_, sin_tab_;
    QMat embed_;
    std::vector<Block> blocks_;
    mutable std::vector<float> k_cache_, v_cache_, last_hidden_;
    mutable std::vector<uint16_t> cached_ids_;
    mutable bool has_last_hidden_ = false;
    mutable std::vector<float> h_, q_, k_, v_, a_, tmp_, gate_, up_, scores_, logits_;
};

} // namespace slingshot
