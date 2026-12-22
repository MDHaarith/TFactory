#include "tiny_draft.hpp"

#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using slingshot::TinyDraft;

struct Fixture {
    std::array<uint32_t, TinyDraft::kVocabSize> ids{};
    std::vector<float> embed;
    std::vector<float> w1;
    std::vector<float> b1;
    std::vector<float> w2;
    std::vector<float> b2;
    std::vector<float> wout;
    std::vector<float> bout;

    Fixture()
        : embed(TinyDraft::kEmbedCount, 0.0f),
          w1(TinyDraft::kW1Count, 0.0f),
          b1(TinyDraft::kB1Count, 0.0f),
          w2(TinyDraft::kW2Count, 0.0f),
          b2(TinyDraft::kB2Count, 0.0f),
          wout(TinyDraft::kWOutCount, 0.0f),
          bout(TinyDraft::kBOutCount, 0.0f) {
        for (std::size_t i = 0; i < TinyDraft::kVocabSize; ++i) {
            ids[i] = static_cast<uint32_t>(i + 10);
        }
    }

    static void append_u32(std::vector<uint8_t> &buf, uint32_t v) {
        buf.push_back(static_cast<uint8_t>(v & 0xffu));
        buf.push_back(static_cast<uint8_t>((v >> 8) & 0xffu));
        buf.push_back(static_cast<uint8_t>((v >> 16) & 0xffu));
        buf.push_back(static_cast<uint8_t>((v >> 24) & 0xffu));
    }

    static void append_f32(std::vector<uint8_t> &buf, float f) {
        uint32_t bits = 0;
        std::memcpy(&bits, &f, sizeof(bits));
        append_u32(buf, bits);
    }

    std::vector<uint8_t> serialize(const char *magic = "XEDRAFT1") const {
        std::vector<uint8_t> buf;
        buf.reserve(TinyDraft::kExpectedBytes);
        for (std::size_t i = 0; i < TinyDraft::kMagicBytes; ++i) {
            buf.push_back(static_cast<uint8_t>(magic[i]));
        }
        for (uint32_t id : ids) append_u32(buf, id);
        for (float v : embed) append_f32(buf, v);
        for (float v : w1) append_f32(buf, v);
        for (float v : b1) append_f32(buf, v);
        for (float v : w2) append_f32(buf, v);
        for (float v : b2) append_f32(buf, v);
        for (float v : wout) append_f32(buf, v);
        for (float v : bout) append_f32(buf, v);
        return buf;
    }
};

void write_bytes(const std::string &path, const std::vector<uint8_t> &bytes) {
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    assert(out.good());
    out.write(reinterpret_cast<const char *>(bytes.data()),
              static_cast<std::streamsize>(bytes.size()));
    assert(out.good());
}

void expect_load_throws(const std::string &path, const char *label) {
    bool threw = false;
    try {
        TinyDraft m(path);
        (void)m;
    } catch (const std::exception &) {
        threw = true;
    }
    if (!threw) {
        std::cerr << "FAIL: expected exception for " << label << "\n";
        std::exit(1);
    }
}

void test_malformed(const std::string &tmp_path) {
    // Missing file
    expect_load_throws(tmp_path + ".missing", "missing file");

    Fixture f;
    auto valid = f.serialize();

    // Wrong magic
    auto bad_magic = f.serialize("XEDRAFT0");
    write_bytes(tmp_path, bad_magic);
    expect_load_throws(tmp_path, "bad magic");

    // Truncated
    auto short_buf = valid;
    short_buf.pop_back();
    write_bytes(tmp_path, short_buf);
    expect_load_throws(tmp_path, "truncated");

    // Trailing byte
    auto long_buf = valid;
    long_buf.push_back(0);
    write_bytes(tmp_path, long_buf);
    expect_load_throws(tmp_path, "trailing byte");

    // Duplicate token ID
    {
        Fixture dup;
        dup.ids[5] = dup.ids[2];
        write_bytes(tmp_path, dup.serialize());
        expect_load_throws(tmp_path, "duplicate token id");
    }

    // Out-of-range token ID
    {
        Fixture oor;
        oor.ids[0] = TinyDraft::kMaxTokenId;
        write_bytes(tmp_path, oor.serialize());
        expect_load_throws(tmp_path, "out-of-range token id");
    }

    // NaN weight
    {
        Fixture nan_f;
        nan_f.bout[0] = std::numeric_limits<float>::quiet_NaN();
        write_bytes(tmp_path, nan_f.serialize());
        expect_load_throws(tmp_path, "NaN weight");
    }

    // Inf weight
    {
        Fixture inf_f;
        inf_f.w1[0] = std::numeric_limits<float>::infinity();
        write_bytes(tmp_path, inf_f.serialize());
        expect_load_throws(tmp_path, "Inf weight");
    }

    // Out-of-bounds weight
    {
        Fixture big_f;
        big_f.embed[0] = TinyDraft::kMaxAbsWeight + 1.0f;
        write_bytes(tmp_path, big_f.serialize());
        expect_load_throws(tmp_path, "excessive weight magnitude");
    }
}

void test_ties_and_unknown_abstain(const std::string &tmp_path) {
    // All zeros: tie across all 4097 classes -> class 0 wins (first index)
    {
        Fixture f;
        write_bytes(tmp_path, f.serialize());
        TinyDraft m(tmp_path);
        auto [tok, prob] = m.predict({}, 12345);
        assert(tok == static_cast<int32_t>(f.ids[0]));
        const float expected_p = 1.0f / static_cast<float>(TinyDraft::kClasses);
        assert(std::fabs(prob - expected_p) < 1e-6f);
    }

    // Unknown class wins -> abstain (-1)
    {
        Fixture f;
        f.bout[TinyDraft::kUnknownClass] = 20.0f;
        write_bytes(tmp_path, f.serialize());
        TinyDraft m(tmp_path);
        auto [tok, prob] = m.predict({10, 11}, 12);
        assert(tok == -1);
        assert(prob > 0.999f);
        auto drafted = m.propose({10, 11}, 12, 4, 0.0f);
        assert(drafted.empty());
    }
}

void test_mapping_context_order_and_linear_dense2(const std::string &tmp_path) {
    Fixture f;
    // Use embedding[class, 0] to encode distinct values; verify:
    //  - oldest-first order over last 8 tokens ending with pending
    //  - left padding with unknown class (4096)
    //  - negative / out-of-vocab / >=kMaxTokenId map to unknown
    //  - dense1 has ReLU, dense2 is LINEAR (negative values preserved!)
    f.embed[TinyDraft::kUnknownClass * TinyDraft::kEmbedDim + 0] = 0.0f;
    for (std::size_t c = 0; c < 4; ++c) {
        f.embed[c * TinyDraft::kEmbedDim + 0] = static_cast<float>(c + 1);
    }

    // Position t=0 (oldest) -> h1[0] via ReLU
    // Position t=7 (pending) -> h1[1] via ReLU
    f.w1[0 * TinyDraft::kInputDim + (0 * TinyDraft::kEmbedDim + 0)] = 1.0f;
    f.w1[1 * TinyDraft::kInputDim + (7 * TinyDraft::kEmbedDim + 0)] = 1.0f;

    // Position t=6 -> h1[2] with negative input test (ReLU kills it)
    f.w1[2 * TinyDraft::kInputDim + (6 * TinyDraft::kEmbedDim + 0)] = -1.0f;

    // dense2[0] = h1[0] - h1[1]  (LINEAR: can be negative!)
    f.w2[0 * TinyDraft::kHidden1Dim + 0] = 1.0f;
    f.w2[0 * TinyDraft::kHidden1Dim + 1] = -1.0f;
    f.w2[0 * TinyDraft::kHidden1Dim + 2] = 10.0f; // would dominate if ReLU hadn't zeroed h1[2]

    // out[0] = +20 * h2[0], out[1] = -20 * h2[0]
    // If h1[0] > h1[1] -> class 0 wins; if h1[0] < h1[1] -> class 1 wins.
    // This fails if dense2 had a ReLU (because negative h2[0] would become 0).
    f.wout[0 * TinyDraft::kHidden2Dim + 0] = 20.0f;
    f.wout[1 * TinyDraft::kHidden2Dim + 0] = -20.0f;

    write_bytes(tmp_path, f.serialize());
    TinyDraft m(tmp_path);

    // History length 9: oldest 2 (ids[3], ids[2]) dropped; slot 0 gets ids[1]=11 (val 2), pending gets ids[0]=10 (val 1)
    std::vector<int32_t> long_hist = {
        static_cast<int32_t>(f.ids[3]), static_cast<int32_t>(f.ids[2]), // dropped
        static_cast<int32_t>(f.ids[1]), // slot 0 -> val 2
        -5,                             // unmapped -> unknown
        999999,                         // >= kMaxTokenId -> unknown
        static_cast<int32_t>(f.ids[0]),
        static_cast<int32_t>(f.ids[0]),
        static_cast<int32_t>(f.ids[0]),
        static_cast<int32_t>(f.ids[2]), // slot 6 -> val 3 (killed by dense1 ReLU)
    };
    auto [tok_a, prob_a] = m.predict(long_hist, static_cast<int32_t>(f.ids[0])); // pending -> val 1
    assert(tok_a == static_cast<int32_t>(f.ids[0]));
    assert(prob_a > 0.99f);

    // Short history: left padded with unknown (val 0 at slot 0), pending = ids[1] (val 2 at slot 7)
    // h2[0] = 0 - 2 = -2 (negative, preserved because dense2 is linear) -> out[1] = +20 wins
    auto [tok_b, prob_b] = m.predict({static_cast<int32_t>(f.ids[2])},
                                     static_cast<int32_t>(f.ids[1]));
    assert(tok_b == static_cast<int32_t>(f.ids[1]));
    assert(prob_b > 0.99f);
}

void test_threshold_and_chained_proposals(const std::string &tmp_path) {
    Fixture f;
    // Build a deterministic chain based purely on the pending token (slot 7):
    //   class 0 -> class 1 (high conf)
    //   class 1 -> class 2 (high conf)
    //   class 2 -> class 3 (medium conf, ~0.73)
    //   class 3 -> unknown (class 4096, high conf)
    // Encode one-hot in embedding[c, c] for c in 0..3.
    for (std::size_t c = 0; c < 4; ++c) {
        f.embed[c * TinyDraft::kEmbedDim + c] = 1.0f;
        // Pass slot 7 dims 0..3 straight through dense1 -> dense2
        f.w1[c * TinyDraft::kInputDim + (7 * TinyDraft::kEmbedDim + c)] = 1.0f;
        f.w2[c * TinyDraft::kHidden1Dim + c] = 1.0f;
    }

    // Strongly suppress everything except targeted transitions via biases.
    for (std::size_t c = 0; c < TinyDraft::kClasses; ++c) {
        f.bout[c] = -10.0f;
    }
    f.wout[1 * TinyDraft::kHidden2Dim + 0] = 25.0f; // 0 -> 1
    f.wout[2 * TinyDraft::kHidden2Dim + 1] = 25.0f; // 1 -> 2
    // 2 -> 3 vs 4096: logit[3] = 1.0, logit[4096] = 0.0 (approx 0.73 vs 0.27)
    f.wout[3 * TinyDraft::kHidden2Dim + 2] = 11.0f;
    f.wout[TinyDraft::kUnknownClass * TinyDraft::kHidden2Dim + 2] = 10.0f;
    // 3 -> unknown
    f.wout[TinyDraft::kUnknownClass * TinyDraft::kHidden2Dim + 3] = 25.0f;

    write_bytes(tmp_path, f.serialize());
    TinyDraft m(tmp_path);

    const std::vector<int32_t> hist = {99999};
    const int32_t start = static_cast<int32_t>(f.ids[0]);

    // Low threshold: gets full chain 1, 2, 3 then stops on unknown
    auto d1 = m.propose(hist, start, 7, 0.5f);
    assert(d1.size() == 3);
    assert(d1[0] == static_cast<int32_t>(f.ids[1]));
    assert(d1[1] == static_cast<int32_t>(f.ids[2]));
    assert(d1[2] == static_cast<int32_t>(f.ids[3]));

    // Threshold 0.9: stops after 2 because 2->3 has prob ~0.73
    auto d2 = m.propose(hist, start, 7, 0.9f);
    assert(d2.size() == 2);
    assert(d2[0] == static_cast<int32_t>(f.ids[1]));
    assert(d2[1] == static_cast<int32_t>(f.ids[2]));

    // max_tokens = 0 returns empty
    auto d0 = m.propose(hist, start, 0, 0.0f);
    assert(d0.empty());

    // max_tokens = 1 returns single token
    auto d_one = m.propose(hist, start, 1, 0.5f);
    assert(d_one.size() == 1);
    assert(d_one[0] == static_cast<int32_t>(f.ids[1]));

    // Threshold > 1.0 rejects even the first token
    auto d_none = m.propose(hist, start, 7, 1.01f);
    assert(d_none.empty());

    // max_tokens clamped to 7 (even if caller passes > 7, still safe)
    auto d_clamp = m.propose(hist, start, 10, 0.5f);
    assert(d_clamp.size() == 3);

    // Ensure original history vector was never mutated
    assert(hist.size() == 1 && hist[0] == 99999);
}

} // namespace

int main() {
    const std::string tmp_path = "/tmp/opencode/tiny_draft_test.bin";
    test_malformed(tmp_path);
    test_ties_and_unknown_abstain(tmp_path);
    test_mapping_context_order_and_linear_dense2(tmp_path);
    test_threshold_and_chained_proposals(tmp_path);
    std::remove(tmp_path.c_str());
    std::cout << "PASS: test_tiny_draft\n";
    return 0;
}
