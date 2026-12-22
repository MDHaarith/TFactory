#include "policy.hpp"

#include <cassert>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace {

template<class Fn>
void expect_invalid(Fn fn) {
    bool threw = false;
    try {
        fn();
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    assert(threw);
}

void observe_n(slingshot::WidthPolicy& p, int n, int requested, int visible, double ms) {
    for (int i = 0; i < n; ++i) p.observe(requested, visible, ms);
}

void test_mixed_wins_and_losses() {
    slingshot::WidthPolicy p(6, 10.0);
    assert(p.choose(10) == 4);

    // Loss 1: width 4 -> 3, losses = 1.
    observe_n(p, 16, 4, 4, 40.0);
    assert(p.choose(10) == 3);

    // Win (slow enough not to grow, fast enough to win): losses reset to 0.
    observe_n(p, 16, 3, 3, 29.0);
    assert(p.choose(10) == 3);

    // Loss after win: width 3 -> 2 (not sticky 1 because losses reset).
    observe_n(p, 16, 3, 3, 30.0);
    assert(p.choose(10) == 2);

    // Loss at width 2 -> sticky 1.
    observe_n(p, 16, 2, 2, 20.0);
    assert(p.choose(10) == 1);
}

void test_window_reset_and_ignored_width() {
    slingshot::WidthPolicy p(5, 10.0);
    assert(p.choose(10) == 4);

    // 15 fast observations and mismatched requested width do not trigger update.
    observe_n(p, 15, 4, 4, 20.0);
    p.observe(3, 3, 1.0);
    assert(p.choose(10) == 4);

    // 16th matching observation triggers growth 4 -> 5 and resets window.
    p.observe(4, 4, 20.0);
    assert(p.choose(10) == 5);

    // Old fast window must not bleed into next 15 slow observations.
    observe_n(p, 15, 5, 5, 60.0);
    assert(p.choose(10) == 5);
    p.observe(5, 5, 60.0);
    assert(p.choose(10) == 4);
}

void test_width_cap() {
    slingshot::WidthPolicy small(3, 10.0);
    assert(small.choose(10) == 3);
    observe_n(small, 32, 3, 3, 10.0);
    assert(small.choose(10) == 3);

    slingshot::WidthPolicy capped(5, 10.0);
    assert(capped.choose(10) == 4);
    observe_n(capped, 16, 4, 4, 30.0);
    assert(capped.choose(10) == 5);
    observe_n(capped, 32, 5, 5, 10.0);
    assert(capped.choose(10) == 5);
}

void test_sticky_fallback() {
    slingshot::WidthPolicy p(6, 10.0);
    assert(p.choose(10) == 4);

    // Two consecutive losses: 4 -> 3 -> 1 (sticky).
    observe_n(p, 16, 4, 4, 45.0);
    assert(p.choose(10) == 3);
    observe_n(p, 16, 3, 3, 35.0);
    assert(p.choose(10) == 1);

    // Subsequent fast full observations must not raise width above 1.
    observe_n(p, 64, 1, 1, 1.0);
    assert(p.choose(10) == 1);
}

void test_invalid_observations() {
    const double nan = std::numeric_limits<double>::quiet_NaN();
    const double inf = std::numeric_limits<double>::infinity();

    expect_invalid([] { slingshot::WidthPolicy(1, 10.0); });
    expect_invalid([] { slingshot::WidthPolicy(9, 10.0); });
    expect_invalid([&] { slingshot::WidthPolicy(4, nan); });
    expect_invalid([&] { slingshot::WidthPolicy(4, inf); });
    expect_invalid([] { slingshot::WidthPolicy(4, 0.0); });
    expect_invalid([] { slingshot::WidthPolicy(4, -1.0); });

    slingshot::WidthPolicy p(4, 10.0);
    expect_invalid([&] { p.observe(0, 0, 10.0); });
    expect_invalid([&] { p.observe(5, 1, 10.0); });
    expect_invalid([&] { p.observe(4, -1, 10.0); });
    expect_invalid([&] { p.observe(4, 5, 10.0); });
    expect_invalid([&] { p.observe(4, 4, nan); });
    expect_invalid([&] { p.observe(4, 4, inf); });
    expect_invalid([&] { p.observe(4, 4, 0.0); });
    expect_invalid([&] { p.observe(4, 4, -5.0); });
}

} // namespace

int main() {
    test_mixed_wins_and_losses();
    test_window_reset_and_ignored_width();
    test_width_cap();
    test_sticky_fallback();
    test_invalid_observations();
    return 0;
}
