#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <functional>
#include <immintrin.h>
#include <vector>
#include <llama.h>

// Keep the first maximum on ties, matching llama.cpp's zero-temperature sampler.
// A nonfinite maximum or NaN asks the caller to take the reference path.
inline int xe_argmax(const float * x, int n) {
    const __m256 low = _mm256_set1_ps(-INFINITY);
    __m256 a = low, b = low, c = low, d = low, invalid = _mm256_setzero_ps();
    int i = 0;
    for (; i + 32 <= n; i += 32) {
        const auto update = [&](int offset, __m256 &peak) {
            const auto v = _mm256_loadu_ps(x+i+offset);
            invalid = _mm256_or_ps(invalid, _mm256_cmp_ps(v, v, _CMP_UNORD_Q));
            peak = _mm256_max_ps(peak, v);
        };
        update(0,a); update(8,b); update(16,c); update(24,d);
    }
    if (_mm256_movemask_ps(invalid)) return -1;
    alignas(32) float lanes[8];
    _mm256_store_ps(lanes, _mm256_max_ps(_mm256_max_ps(a,b), _mm256_max_ps(c,d)));
    float best = *std::max_element(lanes, lanes+8);
    for (; i < n; ++i) {
        if (std::isnan(x[i])) return -1;
        best = std::max(best, x[i]);
    }
    if (!std::isfinite(best)) return -1;
    const auto target = _mm256_set1_ps(best);
    for (i = 0; i + 8 <= n; i += 8) {
        const unsigned mask = _mm256_movemask_ps(_mm256_cmp_ps(_mm256_loadu_ps(x+i), target, _CMP_EQ_OQ));
        if (mask) return i + __builtin_ctz(mask);
    }
    for (; i < n; ++i) if (x[i] == best) return i;
    return -1;
}

// The kth largest prefix score is a lower bound on the final cutoff.
// Retain the entire prefix and all later scores that can beat or tie it.
// Original token order and the downstream partial_sort are preserved.
inline bool xe_top_candidates(const float * x, int n, int k, std::vector<llama_token_data> & out) {
    constexpr int seed = 2048;
    if (n < seed || k <= 0 || k > 128) return false;
    std::array<float, seed> tmp;
    for (int i = 0; i < seed; ++i) {
        if (std::isnan(x[i])) return false;
        tmp[i] = x[i];
    }
    std::nth_element(tmp.begin(), tmp.begin()+k-1, tmp.end(), std::greater<float>());
    const float cutoff = tmp[k-1];
    const auto threshold = _mm256_set1_ps(cutoff);
    out.resize(seed);
    for (int i = 0; i < seed; ++i) out[i] = {i,x[i],0};
    int i = seed;
    __m256 invalid = _mm256_setzero_ps();
    for (; i + 8 <= n; i += 8) {
        const auto v = _mm256_loadu_ps(x+i);
        invalid = _mm256_or_ps(invalid, _mm256_cmp_ps(v,v,_CMP_UNORD_Q));
        unsigned mask = _mm256_movemask_ps(_mm256_cmp_ps(v,threshold,_CMP_NLT_UQ));
        for (; mask; mask &= mask-1) {
            const int j = i + __builtin_ctz(mask);
            out.push_back({j,x[j],0});
        }
    }
    if (_mm256_movemask_ps(invalid)) return false;
    for (; i < n; ++i) {
        if (std::isnan(x[i])) return false;
        if (x[i] >= cutoff) out.push_back({i,x[i],0});
    }
    return true;
}
