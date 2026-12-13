#include "thermwatch.hpp"
#include <nlohmann/json.hpp>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <fstream>

namespace {
constexpr const char* kStatePath = "/run/thermwatch/state.json";
constexpr double kMaxAgeSeconds = 5.0;
constexpr double kMBPerGB = 1000.0;
constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();

double readNumber(const nlohmann::json& obj, const char* key) {
    const auto it = obj.find(key);
    if (it == obj.end() || !it->is_number()) return kNaN;
    const double val = it->get<double>();
    return std::isfinite(val) ? val : kNaN;
}

double toGBs(double mbPerSec) {
    const double gbs = mbPerSec / kMBPerGB;
    return std::isfinite(gbs) ? gbs : kNaN;
}
} // namespace

ThermwatchSample readThermwatch() {
    try {
        std::ifstream file(kStatePath, std::ios::binary);
        if (!file) return {};
        const auto doc = nlohmann::json::parse(file, nullptr, false);
        if (file.bad() || doc.is_discarded() || !doc.is_object()) return {};

        const double t = readNumber(doc, "t");
        if (!std::isfinite(t)) return {};

        const double now = std::chrono::duration<double>(
            std::chrono::system_clock::now().time_since_epoch()).count();
        const double age = now - t;
        if (age < 0.0 || age > kMaxAgeSeconds) return {};

        ThermwatchSample sample;
        sample.timestamp = t;
        sample.watts = readNumber(doc, "cpu_w");

        const auto memIt = doc.find("memory");
        if (memIt != doc.end() && memIt->is_object()) {
            const auto bwIt = memIt->find("bw");
            if (bwIt != memIt->end() && bwIt->is_array() && !bwIt->empty()) {
                double readSum = 0.0;
                double writeSum = 0.0;
                bool allReads = true;
                bool allWrites = true;

                for (std::size_t i = 0; i < bwIt->size(); ++i) {
                    const auto& ch = (*bwIt)[i];
                    const double r = ch.is_object() ? readNumber(ch, "read") : kNaN;
                    const double w = ch.is_object() ? readNumber(ch, "write") : kNaN;

                    if (std::isfinite(r)) readSum += r;
                    else allReads = false;

                    if (std::isfinite(w)) writeSum += w;
                    else allWrites = false;

                    if (std::isfinite(r) && std::isfinite(w)) {
                        const double totalGBs = toGBs(r + w);
                        if (i == 0) sample.ch0GBs = totalGBs;
                        else if (i == 1) sample.ch1GBs = totalGBs;
                    }
                }

                if (allReads) sample.readGBs = toGBs(readSum);
                if (allWrites) sample.writeGBs = toGBs(writeSum);
            }
        }
        return sample;
    } catch (...) {
        return {};
    }
}
