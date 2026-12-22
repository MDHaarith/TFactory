#include "argmax.hpp"

#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <vector>

static void check_case(const char *name, const std::vector<float> &v) {
    int nf_scalar = 0;
    int nf_fast = 0;
    const int32_t n = static_cast<int32_t>(v.size());
    const int32_t got_scalar = slingshot::cpu_argmax_scalar(v.data(), n, nf_scalar);
    const int32_t got_fast = slingshot::cpu_argmax(v.data(), n, nf_fast);
    if (got_scalar != got_fast || nf_scalar != nf_fast) {
        std::fprintf(stderr, "FAIL %s: scalar=(%d, nf=%d) fast=(%d, nf=%d)\n",
                     name, got_scalar, nf_scalar, got_fast, nf_fast);
        std::abort();
    }
}

int main() {
    const float inf = std::numeric_limits<float>::infinity();
    const float nan = std::numeric_limits<float>::quiet_NaN();

    // Small / tail sizes
    check_case("len1_finite", {3.5f});
    check_case("len1_nan", {nan});
    check_case("len1_ninf", {-inf});
    check_case("len7_tie", {-2.0f, 1.0f, 1.0f, -5.0f, 1.0f, 0.0f, -1.0f});
    check_case("len8_neg", {-10.0f, -9.0f, -8.0f, -7.0f, -6.0f, -5.0f, -4.0f, -3.0f});

    // Signed zeros & first-index ties across SIMD lanes
    check_case("signed_zeros", {-0.0f, +0.0f, -0.0f, +0.0f, -0.0f, +0.0f, -0.0f, +0.0f, +0.0f, -0.0f});
    {
        std::vector<float> v(37, -1.0f);
        v[2] = 5.0f;
        v[9] = 5.0f;  // lower lane (1 < 2), higher index (9 > 2)
        v[16] = 5.0f; // lane 0, higher index
        v[36] = 5.0f; // tail
        check_case("cross_lane_tie", v);
    }
    {
        std::vector<float> v(37, -1.0f);
        v[35] = 42.0f; // tail max
        check_case("tail_max", v);
    }

    // Nonfinite: NaNs, +inf, -inf in SIMD body and tail
    {
        std::vector<float> v(35, 1.0f);
        v[0] = nan;
        v[10] = inf;
        v[20] = -inf;
        v[34] = nan; // tail nonfinite
        check_case("mixed_nonfinite", v);
    }
    {
        std::vector<float> v(24, 1.0f);
        v[23] = inf; // nonfinite only in tail
        check_case("tail_inf_only", v);
    }
    {
        std::vector<float> v(24, nan);
        check_case("all_nan", v);
    }
    {
        std::vector<float> v(24, -inf);
        v[5] = 0.0f;
        check_case("ninf_with_zero", v);
    }

    // Deterministic full-vocab check (248320)
    constexpr int32_t N = 248320;
    std::vector<float> logits(N);
    uint32_t rng = 0x12345678u;
    for (int32_t i = 0; i < N; ++i) {
        rng = rng * 1664525u + 1013904223u;
        logits[i] = (static_cast<float>(rng >> 8) / static_cast<float>(1u << 24)) * 20.0f - 10.0f;
    }
    logits[123457] = 12.5f;
    logits[200001] = 12.5f;
    check_case("vocab_248320_finite", logits);

    logits[248319] = nan;
    check_case("vocab_248320_tail_nan", logits);
    logits[248319] = 0.0f;

    // Tiny CPU-only timing on 248320 finite logits (100 reps, single thread)
    constexpr int REPS = 100;
    volatile int32_t sink = 0;
    volatile int nf_sink = 0;

    auto t0 = std::chrono::steady_clock::now();
    for (int r = 0; r < REPS; ++r) {
        int nf = 0;
        sink = slingshot::cpu_argmax_scalar(logits.data(), N, nf);
        nf_sink = nf;
    }
    const double scalar_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();

    auto t1 = std::chrono::steady_clock::now();
    for (int r = 0; r < REPS; ++r) {
        int nf = 0;
        sink = slingshot::cpu_argmax(logits.data(), N, nf);
        nf_sink = nf;
    }
    const double fast_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t1).count();

    std::printf("test_argmax PASS n=%d reps=%d scalar_ms=%.3f fast_ms=%.3f speedup=%.2fx sink=%d nf=%d\n",
                N, REPS, scalar_ms, fast_ms, fast_ms > 0.0 ? scalar_ms / fast_ms : 0.0,
                static_cast<int>(sink), static_cast<int>(nf_sink));
    return 0;
}
