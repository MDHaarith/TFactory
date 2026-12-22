#pragma once
#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace slingshot {
// Decisions are made before the noise graph. Width includes the pending target
// token. Serial rounds still inject that token's features into the drafter.
class WidthPolicy {
    const int ceiling;
    int width;
    double serial_ms, elapsed = 0;
    int samples = 0, emitted = 0, full = 0, losses = 0;
public:
    WidthPolicy(int limit, double reference_ms)
        : ceiling(limit), width(std::min(4, limit)), serial_ms(reference_ms) {
        if (limit < 2 || limit > 8 || !std::isfinite(reference_ms) || reference_ms <= 0)
            throw std::invalid_argument("bad width or serial latency");
    }
    int choose(int remaining) const { return std::min(width, remaining); }
    void observe(int requested, int visible, double ms) {
        if (requested < 1 || requested > ceiling || visible < 0 || visible > requested ||
            !std::isfinite(ms) || ms <= 0) throw std::invalid_argument("invalid round");
        if (width == 1 || requested != width) return; // fallback is sticky for this response
        elapsed += ms;
        emitted += visible;
        full += visible == width;
        if (++samples < 16) return;
        if (elapsed >= emitted * serial_ms) {
            width = ++losses >= 2 || width == 2 ? 1 : width - 1;
        } else {
            losses = 0;
            if (full >= 12 && elapsed < 0.9 * emitted * serial_ms && width < ceiling) ++width;
        }
        samples = emitted = full = 0;
        elapsed = 0;
    }
};

// The pending input plus accepted draft tokens belong to both caches. A
// replacement or bonus is visible but stays pending until the following round.
struct Decision {
    int accepted = 0;
    int bonus = -1;
    bool stop = false;
    int keep() const { return 1 + accepted; }
    int visible() const { return accepted + !stop; }
};
template<class Tokens, class Predict, class Stop>
Decision verify(const Tokens & draft, Predict predict, Stop is_stop) {
    Decision d;
    for (;;) {
        const int t = predict(d.accepted);
        if (is_stop(t)) { d.stop = true; d.bonus = t; return d; }
        if (d.accepted == int(draft.size()) || draft[d.accepted] != t) {
            d.bonus = t;
            return d;
        }
        ++d.accepted;
    }
}
}
