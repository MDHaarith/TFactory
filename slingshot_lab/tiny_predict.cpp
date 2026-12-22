#include "tiny_draft.hpp"

#include <chrono>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

int main(int argc, char **argv) {
    if (argc != 2) {
        std::cerr << "usage: " << (argc > 0 ? argv[0] : "tiny_predict") << " <draft.bin>\n";
        return 2;
    }

    try {
        slingshot::TinyDraft model(argv[1]);

        std::vector<std::pair<std::vector<int32_t>, int32_t>> inputs;
        std::string line;
        std::size_t line_no = 0;
        while (std::getline(std::cin, line)) {
            ++line_no;
            std::istringstream iss(line);
            std::vector<int64_t> ids;
            int64_t v = 0;
            while (iss >> v) {
                if (v < std::numeric_limits<int32_t>::min() ||
                    v > std::numeric_limits<int32_t>::max()) {
                    throw std::runtime_error("token ID out of int32 range at line " +
                                             std::to_string(line_no));
                }
                ids.push_back(v);
            }
            if (iss.fail() && !iss.eof()) {
                throw std::runtime_error("invalid integer token ID at line " +
                                         std::to_string(line_no));
            }
            if (ids.empty()) {
                continue;
            }
            const std::size_t ctx_len = model.context_len();
            if (ids.size() != ctx_len) {
                throw std::runtime_error("expected " + std::to_string(ctx_len) +
                                         " token IDs at line " + std::to_string(line_no));
            }
            std::vector<int32_t> history;
            history.reserve(ctx_len - 1);
            for (std::size_t i = 0; i + 1 < ctx_len; ++i) {
                history.push_back(static_cast<int32_t>(ids[i]));
            }
            inputs.emplace_back(std::move(history),
                                static_cast<int32_t>(ids[ctx_len - 1]));
        }

        std::vector<std::pair<int32_t, float>> outputs;
        outputs.reserve(inputs.size());

        const auto t0 = std::chrono::steady_clock::now();
        for (const auto &[history, pending] : inputs) {
            outputs.push_back(model.predict(history, pending));
        }
        const auto t1 = std::chrono::steady_clock::now();

        const double total_us =
            std::chrono::duration<double, std::micro>(t1 - t0).count();
        const double us_per_pred =
            inputs.empty() ? 0.0 : total_us / static_cast<double>(inputs.size());

        std::cout << std::setprecision(9);
        for (const auto &[tok, prob] : outputs) {
            std::cout << tok << ' ' << prob << '\n';
        }
        std::cerr << std::fixed << std::setprecision(3)
                  << "timing: count=" << inputs.size()
                  << " total_us=" << total_us
                  << " us_per_pred=" << us_per_pred << '\n';
        return 0;
    } catch (const std::exception &e) {
        std::cerr << "error: " << e.what() << '\n';
        return 1;
    }
}
