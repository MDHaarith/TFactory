#include "tiny_draft_v3.hpp"
#include <chrono>
#include <cstdio>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

int main(int argc, char **argv) try {
    if (argc != 2) {
        std::fprintf(stderr, "usage: tiny3_predict draft_v3.bin < token_lines.txt\n");
        return 2;
    }
    slingshot::TinyDraftV3 m(argv[1]);
    std::string line;
    std::vector<std::vector<int32_t>> seqs;
    while (std::getline(std::cin, line)) {
        std::istringstream iss(line);
        std::vector<int32_t> ids;
        int32_t v;
        while (iss >> v) ids.push_back(v);
        if (!ids.empty()) seqs.push_back(std::move(ids));
    }
    auto t0 = std::chrono::steady_clock::now();
    for (const auto &s : seqs) {
        auto [tok, prob] = m.predict_sequence(s);
        std::printf("%d %.9f\n", tok, prob);
    }
    double total_us = std::chrono::duration<double, std::micro>(
                          std::chrono::steady_clock::now() - t0).count();
    std::fprintf(stderr, "timing: count=%zu total_us=%.3f us_per_pred=%.3f\n",
                 seqs.size(), total_us, seqs.empty() ? 0.0 : total_us / double(seqs.size()));
    return 0;
} catch (const std::exception &e) {
    std::fprintf(stderr, "ERROR: %s\n", e.what());
    return 1;
}
