#pragma once

#include <algorithm>
#include <array>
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

class TinyDraft {
public:
    static constexpr std::size_t kMagicBytes = 8;
    static constexpr char kMagic[kMagicBytes + 1] = "XEDRAFT1";
    static constexpr char kMagicV2[kMagicBytes + 1] = "XEDRAFT2";
    static constexpr std::size_t kContextLen = 8;
    static constexpr std::size_t kVocabSize = 4096;
    static constexpr std::size_t kClasses = kVocabSize + 1;
    static constexpr uint16_t kUnknownClass = static_cast<uint16_t>(kVocabSize);
    static constexpr uint32_t kMaxTokenId = 248045;
    static constexpr std::size_t kEmbedDim = 48;
    static constexpr std::size_t kInputDim = kContextLen * kEmbedDim; // 384
    static constexpr std::size_t kHidden1Dim = 256;
    static constexpr std::size_t kHidden2Dim = 64;
    static constexpr int kMaxPropose = 7;
    static constexpr float kMaxAbsWeight = 100.0f;

    static constexpr std::size_t kEmbedCount = kClasses * kEmbedDim;
    static constexpr std::size_t kW1Count = kHidden1Dim * kInputDim;
    static constexpr std::size_t kB1Count = kHidden1Dim;
    static constexpr std::size_t kW2Count = kHidden2Dim * kHidden1Dim;
    static constexpr std::size_t kB2Count = kHidden2Dim;
    static constexpr std::size_t kWOutCount = kClasses * kHidden2Dim;
    static constexpr std::size_t kBOutCount = kClasses;
    static constexpr std::size_t kTotalFloats =
        kEmbedCount + kW1Count + kB1Count + kW2Count + kB2Count + kWOutCount + kBOutCount;
    static constexpr std::size_t kExpectedBytes =
        kMagicBytes + kVocabSize * sizeof(uint32_t) + kTotalFloats * sizeof(float);

    explicit TinyDraft(const std::string &path)
        : token_to_class_(kMaxTokenId, 0) {
        std::ifstream in(path, std::ios::binary | std::ios::ate);
        if (!in) {
            throw std::runtime_error("TinyDraft: failed to open " + path);
        }
        const std::streampos end_pos = in.tellg();
        if (end_pos < static_cast<std::streampos>(kMagicBytes)) {
            throw std::runtime_error("TinyDraft: invalid binary size");
        }
        const std::size_t file_bytes = static_cast<std::size_t>(end_pos);
        in.seekg(0, std::ios::beg);
        std::vector<uint8_t> buf(file_bytes);
        if (!in.read(reinterpret_cast<char *>(buf.data()),
                     static_cast<std::streamsize>(file_bytes))) {
            throw std::runtime_error("TinyDraft: failed to read file");
        }

        if (std::memcmp(buf.data(), kMagic, kMagicBytes) == 0) {
            load_v1(buf);
        } else if (std::memcmp(buf.data(), kMagicV2, kMagicBytes) == 0) {
            load_v2(buf);
        } else {
            throw std::runtime_error("TinyDraft: bad magic header");
        }
    }

    int version() const noexcept { return version_; }
    std::size_t context_len() const noexcept { return ctx_len_; }
    std::size_t vocab_size() const noexcept { return vocab_size_; }

    std::pair<int32_t, float> predict(const std::vector<int32_t> &history,
                                      int32_t pending) const {
        std::vector<uint16_t> ctx(ctx_len_);
        build_context(history, pending, ctx.data());
        const auto [cls, prob] = predict_class(ctx.data());
        if (cls == unknown_class_) {
            return {-1, prob};
        }
        return {class_to_token_[cls], prob};
    }

    std::vector<int32_t> propose(const std::vector<int32_t> &history,
                                 int32_t pending,
                                 int max_tokens,
                                 float min_prob) const {
        const int limit = std::clamp(max_tokens, 0, kMaxPropose);
        std::vector<int32_t> out;
        if (limit == 0 || std::isnan(min_prob) || min_prob == HUGE_VALF) {
            return out;
        }
        out.reserve(static_cast<std::size_t>(limit));

        std::vector<uint16_t> ctx(ctx_len_);
        build_context(history, pending, ctx.data());

        for (int step = 0; step < limit; ++step) {
            const auto [cls, prob] = predict_class(ctx.data());
            if (cls == unknown_class_ || !(prob >= min_prob)) {
                break;
            }
            out.push_back(class_to_token_[cls]);
            if (step + 1 < limit) {
                for (std::size_t i = 0; i + 1 < ctx_len_; ++i) {
                    ctx[i] = ctx[i + 1];
                }
                ctx[ctx_len_ - 1] = cls;
            }
        }
        return out;
    }

private:
    void load_v1(const std::vector<uint8_t> &buf) {
        if (buf.size() != kExpectedBytes) {
            throw std::runtime_error("TinyDraft: invalid binary size");
        }
        version_ = 1;
        vocab_size_ = kVocabSize;
        classes_ = kClasses;
        unknown_class_ = kUnknownClass;
        ctx_len_ = kContextLen;
        embed_dim_ = kEmbedDim;
        input_dim_ = kInputDim;
        h1_dim_ = kHidden1Dim;
        h2_dim_ = kHidden2Dim;

        std::fill(token_to_class_.begin(), token_to_class_.end(), unknown_class_);
        class_to_token_.resize(vocab_size_);

        std::size_t off = kMagicBytes;
        for (std::size_t i = 0; i < vocab_size_; ++i) {
            const uint32_t id = read_u32_le(buf.data() + off);
            off += sizeof(uint32_t);
            if (id >= kMaxTokenId) {
                throw std::runtime_error("TinyDraft: token ID out of range");
            }
            if (token_to_class_[id] != unknown_class_) {
                throw std::runtime_error("TinyDraft: duplicate token ID");
            }
            token_to_class_[id] = static_cast<uint16_t>(i);
            class_to_token_[i] = static_cast<int32_t>(id);
        }

        embed_.resize(classes_ * embed_dim_);
        w1_.resize(h1_dim_ * input_dim_);
        b1_.resize(h1_dim_);
        w2_.resize(h2_dim_ * h1_dim_);
        b2_.resize(h2_dim_);
        wout_f32_.resize(classes_ * h2_dim_);
        bout_.resize(classes_);

        read_floats_le(buf.data(), off, embed_);
        read_floats_le(buf.data(), off, w1_);
        read_floats_le(buf.data(), off, b1_);
        read_floats_le(buf.data(), off, w2_);
        read_floats_le(buf.data(), off, b2_);
        read_floats_le(buf.data(), off, wout_f32_);
        read_floats_le(buf.data(), off, bout_);
    }

    void load_v2(const std::vector<uint8_t> &buf) {
        constexpr std::size_t kHdrBytes = kMagicBytes + 5 * sizeof(uint32_t);
        if (buf.size() < kHdrBytes) {
            throw std::runtime_error("TinyDraft: truncated XEDRAFT2 header");
        }
        std::size_t off = kMagicBytes;
        const uint32_t vocab = read_u32_le(buf.data() + off); off += 4;
        const uint32_t ctx = read_u32_le(buf.data() + off); off += 4;
        const uint32_t edim = read_u32_le(buf.data() + off); off += 4;
        const uint32_t h1 = read_u32_le(buf.data() + off); off += 4;
        const uint32_t h2 = read_u32_le(buf.data() + off); off += 4;
        if (vocab < 16 || vocab > 65534 || ctx < 2 || ctx > 64 ||
            edim < 8 || edim > 512 || h1 < 8 || h1 > 2048 || h2 < 8 || h2 > 1024) {
            throw std::runtime_error("TinyDraft: invalid XEDRAFT2 dimensions");
        }
        version_ = 2;
        vocab_size_ = vocab;
        classes_ = vocab + 1;
        unknown_class_ = static_cast<uint16_t>(vocab);
        ctx_len_ = ctx;
        embed_dim_ = edim;
        input_dim_ = ctx_len_ * embed_dim_;
        h1_dim_ = h1;
        h2_dim_ = h2;

        const std::size_t expect =
            kHdrBytes +
            vocab_size_ * sizeof(uint32_t) +
            (classes_ * embed_dim_ + h1_dim_ * input_dim_ + h1_dim_ +
             h2_dim_ * h1_dim_ + h2_dim_ + classes_ + classes_) * sizeof(float) +
            classes_ * h2_dim_ * sizeof(int8_t);
        if (buf.size() != expect) {
            throw std::runtime_error("TinyDraft: invalid XEDRAFT2 binary size");
        }

        std::fill(token_to_class_.begin(), token_to_class_.end(), unknown_class_);
        class_to_token_.resize(vocab_size_);
        for (std::size_t i = 0; i < vocab_size_; ++i) {
            const uint32_t id = read_u32_le(buf.data() + off);
            off += sizeof(uint32_t);
            if (id >= kMaxTokenId) {
                throw std::runtime_error("TinyDraft: token ID out of range");
            }
            if (token_to_class_[id] != unknown_class_) {
                throw std::runtime_error("TinyDraft: duplicate token ID");
            }
            token_to_class_[id] = static_cast<uint16_t>(i);
            class_to_token_[i] = static_cast<int32_t>(id);
        }

        embed_.resize(classes_ * embed_dim_);
        w1_.resize(h1_dim_ * input_dim_);
        b1_.resize(h1_dim_);
        w2_.resize(h2_dim_ * h1_dim_);
        b2_.resize(h2_dim_);
        wout_scale_.resize(classes_);
        wout_q_.resize(classes_ * h2_dim_);
        bout_.resize(classes_);

        read_floats_le(buf.data(), off, embed_);
        read_floats_le(buf.data(), off, w1_);
        read_floats_le(buf.data(), off, b1_);
        read_floats_le(buf.data(), off, w2_);
        read_floats_le(buf.data(), off, b2_);
        read_floats_le(buf.data(), off, wout_scale_);
        std::memcpy(wout_q_.data(), buf.data() + off, wout_q_.size());
        off += wout_q_.size();
        read_floats_le(buf.data(), off, bout_);
    }

    static uint32_t read_u32_le(const uint8_t *p) noexcept {
        return static_cast<uint32_t>(p[0]) |
               (static_cast<uint32_t>(p[1]) << 8) |
               (static_cast<uint32_t>(p[2]) << 16) |
               (static_cast<uint32_t>(p[3]) << 24);
    }

    static void read_floats_le(const uint8_t *base,
                               std::size_t &off,
                               std::vector<float> &dst) {
        const std::size_t n = dst.size();
        for (std::size_t i = 0; i < n; ++i) {
            const uint32_t bits = read_u32_le(base + off);
            off += sizeof(uint32_t);
            float v = 0.0f;
            std::memcpy(&v, &bits, sizeof(float));
            if (!std::isfinite(v) || std::fabs(v) > kMaxAbsWeight) {
                throw std::runtime_error("TinyDraft: non-finite or out-of-bounds weight");
            }
            dst[i] = v;
        }
    }

    uint16_t map_token(int32_t token_id) const noexcept {
        if (token_id < 0 || static_cast<uint32_t>(token_id) >= kMaxTokenId) {
            return unknown_class_;
        }
        return token_to_class_[static_cast<std::size_t>(token_id)];
    }

    void build_context(const std::vector<int32_t> &history,
                       int32_t pending,
                       uint16_t *ctx) const noexcept {
        const std::size_t hist_slots = ctx_len_ - 1;
        const std::size_t hlen = history.size();
        const std::size_t take = std::min(hlen, hist_slots);
        const std::size_t pad = hist_slots - take;
        for (std::size_t i = 0; i < pad; ++i) {
            ctx[i] = unknown_class_;
        }
        const std::size_t start = hlen - take;
        for (std::size_t i = 0; i < take; ++i) {
            ctx[pad + i] = map_token(history[start + i]);
        }
        ctx[ctx_len_ - 1] = map_token(pending);
    }

    static float dot_f32(const float *a, const float *b, std::size_t n) noexcept {
        std::size_t i = 0;
        float acc = 0.0f;
#if defined(__AVX2__)
        __m256 vsum = _mm256_setzero_ps();
        for (; i + 8 <= n; i += 8) {
            __m256 va = _mm256_loadu_ps(a + i);
            __m256 vb = _mm256_loadu_ps(b + i);
            vsum = _mm256_add_ps(vsum, _mm256_mul_ps(va, vb));
        }
        __m128 lo = _mm256_castps256_ps128(vsum);
        __m128 hi = _mm256_extractf128_ps(vsum, 1);
        lo = _mm_add_ps(lo, hi);
        lo = _mm_add_ps(lo, _mm_movehl_ps(lo, lo));
        lo = _mm_add_ss(lo, _mm_shuffle_ps(lo, lo, 1));
        acc = _mm_cvtss_f32(lo);
#endif
        for (; i < n; ++i) {
            acc += a[i] * b[i];
        }
        return acc;
    }

    static float dot_i8_f32(const int8_t *q, const float *x, std::size_t n) noexcept {
        std::size_t i = 0;
        float acc = 0.0f;
#if defined(__AVX2__)
        __m256 vsum = _mm256_setzero_ps();
        for (; i + 8 <= n; i += 8) {
            __m128i q8 = _mm_loadl_epi64(reinterpret_cast<const __m128i *>(q + i));
            __m256i q32 = _mm256_cvtepi8_epi32(q8);
            __m256 qf = _mm256_cvtepi32_ps(q32);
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
        for (; i < n; ++i) {
            acc += static_cast<float>(q[i]) * x[i];
        }
        return acc;
    }

    std::pair<uint16_t, float> predict_class(const uint16_t *ctx) const noexcept {
        std::vector<float> x(input_dim_);
        const float *emb = embed_.data();
        for (std::size_t t = 0; t < ctx_len_; ++t) {
            const float *src = emb + static_cast<std::size_t>(ctx[t]) * embed_dim_;
            std::memcpy(x.data() + t * embed_dim_, src, embed_dim_ * sizeof(float));
        }

        std::vector<float> h1(h1_dim_);
        const float *w1 = w1_.data();
        const float *b1 = b1_.data();
        for (std::size_t i = 0; i < h1_dim_; ++i) {
            const float s = b1[i] + dot_f32(w1 + i * input_dim_, x.data(), input_dim_);
            h1[i] = s > 0.0f ? s : 0.0f;
        }

        std::vector<float> h2(h2_dim_);
        const float *w2 = w2_.data();
        const float *b2 = b2_.data();
        for (std::size_t i = 0; i < h2_dim_; ++i) {
            h2[i] = b2[i] + dot_f32(w2 + i * h1_dim_, h1.data(), h1_dim_);
        }

        std::vector<float> logits(classes_);
        const float *bout = bout_.data();
        if (version_ == 1) {
            const float *wout = wout_f32_.data();
            for (std::size_t i = 0; i < classes_; ++i) {
                logits[i] = bout[i] + dot_f32(wout + i * h2_dim_, h2.data(), h2_dim_);
            }
        } else {
            const int8_t *wout_q = wout_q_.data();
            const float *wout_s = wout_scale_.data();
            for (std::size_t i = 0; i < classes_; ++i) {
                logits[i] = bout[i] + wout_s[i] * dot_i8_f32(wout_q + i * h2_dim_, h2.data(), h2_dim_);
            }
        }

        std::size_t best_idx = 0;
        float best_val = logits[0];
        if (!std::isfinite(best_val)) {
            return {unknown_class_, 0.0f};
        }
        for (std::size_t i = 1; i < classes_; ++i) {
            const float v = logits[i];
            if (!std::isfinite(v)) {
                return {unknown_class_, 0.0f};
            }
            if (v > best_val) {
                best_val = v;
                best_idx = i;
            }
        }

        double sum_exp = 0.0;
        const double max_d = static_cast<double>(best_val);
        for (std::size_t i = 0; i < classes_; ++i) {
            sum_exp += std::exp(static_cast<double>(logits[i]) - max_d);
        }
        if (!std::isfinite(sum_exp) || sum_exp <= 0.0) {
            return {unknown_class_, 0.0f};
        }
        const float prob = static_cast<float>(1.0 / sum_exp);
        return {static_cast<uint16_t>(best_idx), prob};
    }

    int version_ = 1;
    std::size_t vocab_size_ = kVocabSize;
    std::size_t classes_ = kClasses;
    uint16_t unknown_class_ = kUnknownClass;
    std::size_t ctx_len_ = kContextLen;
    std::size_t embed_dim_ = kEmbedDim;
    std::size_t input_dim_ = kInputDim;
    std::size_t h1_dim_ = kHidden1Dim;
    std::size_t h2_dim_ = kHidden2Dim;

    std::vector<uint16_t> token_to_class_;
    std::vector<int32_t> class_to_token_;
    std::vector<float> embed_;
    std::vector<float> w1_;
    std::vector<float> b1_;
    std::vector<float> w2_;
    std::vector<float> b2_;
    std::vector<float> wout_f32_;
    std::vector<float> wout_scale_;
    std::vector<int8_t> wout_q_;
    std::vector<float> bout_;
};

} // namespace slingshot
