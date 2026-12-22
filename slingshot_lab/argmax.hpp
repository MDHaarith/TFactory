#pragma once

#include <cmath>
#include <cstdint>

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
#include <immintrin.h>
#define SLINGSHOT_HAS_X86_SIMD 1
#else
#define SLINGSHOT_HAS_X86_SIMD 0
#endif

namespace slingshot {

inline int32_t cpu_argmax_scalar(const float *logits, int32_t n, int &nonfinite) {
    int32_t best = 0;
    float bv = logits[0];
    if (!std::isfinite(bv)) nonfinite++;
    for (int32_t i = 1; i < n; ++i) {
        float v = logits[i];
        if (!std::isfinite(v)) {
            nonfinite++;
            continue;
        }
        if (!std::isfinite(bv) || v > bv) {
            bv = v;
            best = i;
        }
    }
    return best;
}

#if SLINGSHOT_HAS_X86_SIMD
__attribute__((target("avx2")))
inline int32_t cpu_argmax_avx2(const float *logits, int32_t n, int &nonfinite) {
    if (n < 8) {
        return cpu_argmax_scalar(logits, n, nonfinite);
    }
    const __m256i exp_mask = _mm256_set1_epi32(0x7f800000);
    __m256i bad = _mm256_setzero_si256();

    __m256 max_v = _mm256_loadu_ps(logits);
    __m256i max_i = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);
    __m256i cur_i = _mm256_setr_epi32(8, 9, 10, 11, 12, 13, 14, 15);
    const __m256i step_i = _mm256_set1_epi32(8);

    bad = _mm256_or_si256(
        bad, _mm256_cmpeq_epi32(_mm256_and_si256(_mm256_castps_si256(max_v), exp_mask), exp_mask));

    int32_t i = 8;
    for (; i + 8 <= n; i += 8) {
        const __m256 v = _mm256_loadu_ps(logits + i);
        const __m256i vi = _mm256_castps_si256(v);
        bad = _mm256_or_si256(
            bad, _mm256_cmpeq_epi32(_mm256_and_si256(vi, exp_mask), exp_mask));
        const __m256 gt = _mm256_cmp_ps(v, max_v, _CMP_GT_OQ);
        max_v = _mm256_blendv_ps(max_v, v, gt);
        max_i = _mm256_blendv_epi8(max_i, cur_i, _mm256_castps_si256(gt));
        cur_i = _mm256_add_epi32(cur_i, step_i);
    }

    if (!_mm256_testz_si256(bad, bad)) {
        return cpu_argmax_scalar(logits, n, nonfinite);
    }

    alignas(32) float val_arr[8];
    alignas(32) int32_t idx_arr[8];
    _mm256_store_ps(val_arr, max_v);
    _mm256_store_si256(reinterpret_cast<__m256i *>(idx_arr), max_i);

    int32_t best = idx_arr[0];
    float bv = val_arr[0];
    for (int l = 1; l < 8; ++l) {
        if (val_arr[l] > bv || (val_arr[l] == bv && idx_arr[l] < best)) {
            bv = val_arr[l];
            best = idx_arr[l];
        }
    }

    for (; i < n; ++i) {
        const float v = logits[i];
        if (!std::isfinite(v)) {
            return cpu_argmax_scalar(logits, n, nonfinite);
        }
        if (v > bv) {
            bv = v;
            best = i;
        }
    }
    return best;
}
#endif

inline int32_t cpu_argmax(const float *logits, int32_t n, int &nonfinite) {
#if SLINGSHOT_HAS_X86_SIMD
    static const bool has_avx2 = []() {
        return __builtin_cpu_supports("avx2");
    }();
    if (has_avx2) {
        return cpu_argmax_avx2(logits, n, nonfinite);
    }
#endif
    return cpu_argmax_scalar(logits, n, nonfinite);
}

} // namespace slingshot
