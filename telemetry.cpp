#include "telemetry.hpp"
#include "thermwatch.hpp"
#include <nlohmann/json.hpp>
#include <algorithm>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <mutex>
#include <sstream>
#include <thread>
#include <sys/resource.h>
#include <unistd.h>

namespace {
using Json = nlohmann::json;
using Clock = std::chrono::steady_clock;
namespace fs = std::filesystem;
constexpr double missing = NAN;

double number(const fs::path& path) {
    double value;
    return std::ifstream(path) >> value ? value : missing;
}

std::string word(const fs::path& path) {
    std::string value;
    std::ifstream(path) >> value;
    return value;
}

struct Sensors {
    fs::path package, fan, gpu, hpFanMode, pl1;
    std::vector<fs::path> cores, drm;
    const fs::path cpu = "/sys/devices/system/cpu/cpu0";

    Sensors() {
        std::error_code ec;
        const fs::path mmio = "/sys/class/powercap/intel-rapl-mmio:0";
        if (word(mmio/"name") == "package-0" && word(mmio/"constraint_0_name") == "long_term")
            pl1 = mmio/"constraint_0_power_limit_uw";
        for (const auto& entry : fs::directory_iterator("/sys/class/hwmon", ec)) {
            auto dir = entry.path();
            auto name = word(dir/"name");
            if (name == "hp") hpFanMode = dir/"pwm1_enable";
            if (name == "hp" || (name == "hp_ec_fan" && fan.empty())) fan = dir/"fan1_input";
            if (name != "coretemp") continue;
            for (const auto& file : fs::directory_iterator(dir, ec)) {
                auto label = file.path().filename().string();
                if (!label.ends_with("_label")) continue;
                auto prefix = dir/label.substr(0, label.size()-5);
                if (word(file.path()) == "Package") package = prefix.string()+"input";
                if (word(file.path()) == "Core") cores.emplace_back(prefix.string()+"input");
            }
        }
        for (const auto& card : fs::directory_iterator("/sys/class/drm", ec)) {
            auto gt = card.path()/"gt/gt0";
            if (word(card.path()/"device/vendor") == "0x8086" && fs::exists(gt, ec)) gpu = gt;
        }
        // coretemp can cache a reading for a second. Prefer the package zone
        // for short spikes and retain coretemp as a fallback.
        for (const auto& zone : fs::directory_iterator("/sys/class/thermal", ec))
            if (word(zone.path()/"type") == "x86_pkg_temp") package = zone.path()/"temp";
        for (const auto& entry : fs::directory_iterator("/proc/self/fdinfo", ec)) {
            std::ifstream info(entry.path());
            for (std::string line; std::getline(info, line);)
                if (line.starts_with("drm-driver:") && line.ends_with("i915")) drm.push_back(entry.path());
        }
    }

    Json read() const {
        Json row;
        auto add = [&](const char* name, double value) {
            if (std::isfinite(value)) row[name] = value;
        };
        add("package_C", number(package)/1000);
        double hottest = missing;
        for (const auto& path : cores) hottest = std::fmax(hottest, number(path)/1000);
        add("hottest_core_C", hottest);
        add("fan_rpm", number(fan));
        if (!hpFanMode.empty()) add("hp_pwm1_enable", number(hpFanMode));
        if (!pl1.empty()) add("mmio_pl1_W", number(pl1)/1e6);
        add("cpu0_MHz", number(cpu/"cpufreq/scaling_cur_freq")/1000);
        add("package_events", number(cpu/"thermal_throttle/package_throttle_count"));
        add("package_throttle_ms", number(cpu/"thermal_throttle/package_throttle_total_time_ms"));
        if (!gpu.empty()) {
            add("gpu_MHz", number(gpu/"rps_act_freq_mhz"));
            for (auto reason : {"status", "thermal", "prochot", "pl1", "pl2"}) {
                auto field = std::string("throttle_reason_")+reason;
                add(("gpu_"+field).c_str(), number(gpu/field));
            }
        }
        double render = missing, resident = missing;
        for (const auto& path : drm) {
            std::ifstream info(path);
            for (std::string line; std::getline(info,line);) {
                if (!line.starts_with("drm-engine-render:") && !line.starts_with("drm-resident-system0:")) continue;
                std::istringstream fields(line);
                std::string key;
                double value;
                if (!(fields >> key >> value)) continue;
                auto& total = key == "drm-engine-render:" ? render : resident;
                total = std::isnan(total) ? value : total+value;
            }
        }
        add("render_ns", render);
        add("gpu_resident_MiB", resident/1024);
        double pages, rss;
        if (std::ifstream("/proc/self/statm") >> pages >> rss)
            add("rss_MiB", rss*sysconf(_SC_PAGESIZE)/1048576);
        std::ifstream mem("/proc/meminfo");
        std::string key, unit;
        double kb;
        while (mem >> key >> kb >> unit) {
            if (key == "MemAvailable:") add("available_GiB", kb/1048576);
            if (key == "SwapFree:") { add("swap_free_GiB", kb/1048576); break; }
        }
        rusage usage{};
        if (getrusage(RUSAGE_SELF, &usage) == 0) {
            add("process_cpu_s", usage.ru_utime.tv_sec + usage.ru_stime.tv_sec +
                (usage.ru_utime.tv_usec + usage.ru_stime.tv_usec)*1e-6);
        }
        return row;
    }
};

double delta(const Json& a, const Json& b, const char* key) {
    double value = b.value(key,missing)-a.value(key,missing);
    return value >= 0 ? value : missing;
}

void rates(Json& current, const Json& previous) {
    double dt = delta(previous,current,"elapsed_s");
    if (!(dt > 0)) return;
    current["package_events_s"] = delta(previous,current,"package_events")/dt;
    current["process_cpu_pct"] = delta(previous,current,"process_cpu_s")*100/dt;
    current["render_busy_pct"] = delta(previous,current,"render_ns")*1e-7/dt;
    current["completed_tokens_s"] = delta(previous,current,"tokens")/dt;
}

struct Stats {
    double sum = 0, peak = missing;
    int count = 0;
    void add(double value) {
        if (!std::isfinite(value)) return;
        sum += value;
        peak = std::fmax(peak,value);
        ++count;
    }
    double mean() const { return count ? sum/count : missing; }
};

Stats stats(const Json& rows, const char* key) {
    Stats result;
    for (const auto& row : rows) result.add(row.value(key, missing));
    return result;
}

std::string fmt(double value, int precision=1) {
    if (!std::isfinite(value)) return "n/a";
    std::ostringstream text;
    text << std::fixed << std::setprecision(precision) << value;
    return text.str();
}
} // namespace

struct Telemetry::State {
    Sensors sensors;
    Json phases = Json::object();
    Json* phase = nullptr;
    Clock::time_point begin;
    double epoch = 0, prevHelper = missing;
    std::atomic<size_t> completed{0};
    std::vector<double> completionTimes;
    std::condition_variable_any wake;
    std::mutex mutex;
    std::jthread worker;
    std::string path;

    void sample() {
        auto& rows = (*phase)["samples"];
        auto row = sensors.read();
        row["tokens"] = completed.load();
        row["elapsed_s"] = std::chrono::duration<double>(Clock::now()-begin).count();
        if (!rows.empty()) rates(row,rows.back());
        rows.push_back(std::move(row));

        // Each helper reading covers the previous two seconds. Keep each
        // completed interval once and exclude windows crossing phase boundaries.
        auto h = readThermwatch();
        if (!std::isfinite(h.timestamp) || h.timestamp == prevHelper) return;
        if (prevHelper >= epoch && h.timestamp > prevHelper && h.timestamp-prevHelper < 3.5) {
            (*phase)["thermwatch"].push_back({
                {"start_s",prevHelper-epoch}, {"end_s",h.timestamp-epoch},
                {"package_W",h.watts}, {"read_GBs",h.readGBs}, {"write_GBs",h.writeGBs},
                {"total_GBs",h.readGBs+h.writeGBs}, {"channel0_GBs",h.ch0GBs}, {"channel1_GBs",h.ch1GBs}
            });
        }
        prevHelper = h.timestamp;
    }
};

Telemetry::Telemetry(const std::string& path) : state(std::make_unique<State>()) {
    state->path = path;
}
Telemetry::~Telemetry() = default;

void Telemetry::start(const char* phase) {
    auto& s = *state;
    s.phase = &s.phases[phase];
    if (s.phase->is_null()) *s.phase = {{"samples",Json::array()}, {"thermwatch",Json::array()}};
    s.completed = 0;
    s.completionTimes.clear();
    s.prevHelper = missing;
    s.begin = Clock::now();
    s.epoch = std::chrono::duration<double>(std::chrono::system_clock::now().time_since_epoch()).count();
    s.sample();
    s.worker = std::jthread([&s](std::stop_token stop) {
        std::unique_lock lock(s.mutex);
        while (!stop.stop_requested()) {
            s.wake.wait_for(lock,stop,std::chrono::milliseconds(100),[]{ return false; });
            if (!stop.stop_requested()) s.sample();
        }
    });
}

void Telemetry::progress(size_t completed) {
    state->completionTimes.push_back(std::chrono::duration<double>(Clock::now()-state->begin).count());
    state->completed = completed;
}

void Telemetry::stop() {
    auto& s = *state;
    s.worker.request_stop();
    s.worker.join();
    s.sample();
    (*s.phase)["unix_start_s"] = s.epoch;
}

void Telemetry::report(const std::string& model, const std::string& device, bool stock,
                       int context, int allocated, double kvMiB, bool halfKeys, bool halfValues,
                       size_t prompts, int outputTokens,
                       double setupSeconds, double prefill, double decode, double firstStep) {
    auto& s = *state;
    Json report = {{"model",model}, {"device",device}, {"stock",stock},
                   {"context_capacity",context}, {"context_allocated",allocated}, {"kv_payload_MiB",kvMiB},
                   {"key_cache",halfKeys ? "F16" : "Q8_0"}, {"value_cache",halfValues ? "F16" : "Q8_0"},
                   {"prompts",prompts}, {"output_tokens",outputTokens}, {"setup_s",setupSeconds},
                   {"time_to_first_token_s",outputTokens ? setupSeconds + prefill : missing},
                   {"prefill_s",prefill}, {"decode_s",decode}, {"first_decode_s",firstStep},
                   {"sample_interval_ms",100}, {"thermwatch_scope","system-wide, complete windows only"}};
    if (const char* prefix = std::getenv("TF_XE_VOCAB_PREFIX")) {
        report["approximate_vocab_prefix"] = std::atoi(prefix);
        report["approximate_vocab_tail"] = 512;
    }
    std::cerr << "Setup " << fmt(setupSeconds,3) << " s | time to first token "
              << fmt(report["time_to_first_token_s"].get<double>(),3) << " s\n";
    for (const char* name : {"prefill","decode"}) {
        auto& phase = s.phases[name];
        auto& rows = phase["samples"];
        auto& windows = phase["thermwatch"];
        const auto& first = rows.front();
        const auto& last = rows.back();
        const double seconds = delta(first,last,"elapsed_s");
        const double events = delta(first,last,"package_events");
        const double throttleMs = delta(first,last,"package_throttle_ms");
        double rate = events/seconds;
        auto temp = stats(rows,"package_C");
        auto gpu = stats(rows,"gpu_MHz");
        auto fan = stats(rows,"fan_rpm");
        auto bandwidth = stats(windows,"total_GBs");
        auto power = stats(windows,"package_W");
        auto reads = stats(windows,"read_GBs");
        auto writes = stats(windows,"write_GBs");
        double busy = delta(first,last,"render_ns")*1e-7/seconds;
        double cpu = delta(first,last,"process_cpu_s")*100/seconds;
        double tokens = last.at("tokens");
        double duration = name == std::string_view("prefill") ? prefill : decode;
        auto& summary = phase["summary"];
        summary = {{"seconds",duration}, {"tokens",tokens}, {"tokens_s",duration > 0 ? tokens/duration : missing},
                   {"sensor_seconds",seconds}, {"package_events",events}, {"package_events_s",rate},
                   {"package_throttle_ms",throttleMs}, {"render_busy_pct",busy}, {"process_cpu_pct",cpu}};
        if (name == std::string_view("decode") && prompts == 1 && tokens > 1) {
            summary["steady_tokens_s"] = (tokens-1)/(decode-firstStep);
            summary["mean_ms_per_token"] = 1000*decode/tokens;
            std::vector<double> gaps;
            for (size_t i = 1; i < s.completionTimes.size(); ++i)
                gaps.push_back((s.completionTimes[i]-s.completionTimes[i-1])*1000);
            phase["subsequent_token_gaps_ms"] = gaps;
            std::sort(gaps.begin(),gaps.end());
            summary["gap_p50_ms"] = gaps[(gaps.size()-1)/2];
            summary["gap_p95_ms"] = gaps[static_cast<size_t>(std::ceil(0.95*gaps.size()))-1];
            summary["gap_max_ms"] = gaps.back();
            std::cerr << "Steady token gap median/p95/max " << fmt(summary["gap_p50_ms"]) << "/"
                      << fmt(summary["gap_p95_ms"]) << "/" << fmt(gaps.back()) << " ms\n";
        }
        for (auto field : {"package_C","hottest_core_C","gpu_MHz","cpu0_MHz","fan_rpm","mmio_pl1_W",
                           "gpu_resident_MiB","rss_MiB","available_GiB"}) {
            auto values = stats(rows,field);
            summary[field] = {{"mean",values.mean()}, {"peak",values.peak}};
        }
        for (auto field : {"total_GBs","read_GBs","write_GBs","channel0_GBs","channel1_GBs","package_W"}) {
            auto values = stats(windows,field);
            summary[field] = {{"mean",values.mean()}, {"peak",values.peak}};
        }
        std::cerr << name << " | package avg/peak " << fmt(temp.mean()) << "/" << fmt(temp.peak)
                  << " C | " << fmt(events,0) << " throttles (" << fmt(rate) << "/s, "
                  << fmt(throttleMs,0) << " ms) | fan peak " << fmt(fan.peak,0) << " RPM\n"
                  << "  GPU avg/peak " << fmt(gpu.mean(),0) << "/" << fmt(gpu.peak,0)
                  << " MHz | render busy " << fmt(busy) << "% | process CPU " << fmt(cpu)
                  << "% | peak RSS " << fmt(stats(rows,"rss_MiB").peak,0)
                  << " MiB | GPU resident peak " << fmt(stats(rows,"gpu_resident_MiB").peak,0) << " MiB\n";
        if (windows.empty()) {
            std::cerr << "  RAM bandwidth and package power unavailable (no complete Thermwatch interval)\n";
        } else {
            std::cerr << "  System RAM read/write " << fmt(reads.mean(),2) << "/" << fmt(writes.mean(),2)
                      << " GB/s | total avg/peak " << fmt(bandwidth.mean(),2) << "/" << fmt(bandwidth.peak,2)
                      << " GB/s | package avg/peak " << fmt(power.mean()) << "/" << fmt(power.peak)
                      << " W (" << windows.size() << " intervals)\n";
        }
    }
    if (s.path.empty()) return;
    report["phases"] = std::move(s.phases);
    std::string data = report.dump(2) + "\n";
    FILE* output = std::fopen(s.path.c_str(),"wx");
    if (!output) throw std::runtime_error("Cannot create metrics file (use a new path): " + s.path);
    bool written = std::fwrite(data.data(),1,data.size(),output) == data.size();
    if (std::fclose(output) != 0 || !written) {
        std::remove(s.path.c_str());
        throw std::runtime_error("Incomplete metrics file: " + s.path);
    }
    std::cerr << "Metrics saved to " << s.path << '\n';
}
