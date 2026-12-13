#pragma once
#include <chrono>
#include <memory>
#include <string>

class Telemetry {
    struct State;
    std::unique_ptr<State> state;

public:
    explicit Telemetry(const std::string& path);
    ~Telemetry();
    void start(const char* phase);
    void progress(size_t completed);
    void stop();
    void report(const std::string& model, const std::string& device, bool stock,
                int context, int allocated, double kvMiB, bool halfKeys, bool halfValues,
                size_t prompts, int outputTokens,
                double setupSeconds, double prefill, double decode, double firstStep);
};
