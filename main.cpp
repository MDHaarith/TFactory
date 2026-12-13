#include "model.hpp"
#include "batch.hpp"
#include "telemetry.hpp"
#include <bit>
#include <ggml-backend.h>
#include <ggml-vulkan.h>
#include <immintrin.h>
#include <array>
#include <charconv>
#include <cstdlib>
#include <initializer_list>
#include <iterator>
#include <string_view>
#include <unistd.h>

namespace {
constexpr int minContext = 10240;
constexpr int maxContext = 32768;
static_assert(minContext % 256 == 0 && minContext <= maxContext);
using Sampler = std::unique_ptr<llama_sampler, decltype(&llama_sampler_free)>;

struct Options {
    std::string path;
    std::string metrics;
    std::string kv = "auto";
    std::vector<std::string> prompts;
    int limit = 64;
    bool check = false;
    bool stock = false;
};

Options parse(int argc, char** argv) {
    Options opt;
    const char* home = std::getenv("HOME");
    opt.path = std::string(home ? home : ".") + "/models/Qwen3-0.6B-Q8_0.gguf";
    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--check") opt.check = true;
        else if (arg == "--stock") opt.stock = true;
        else if (arg == "--model" && i+1 < argc) opt.path = argv[++i];
        else if (arg == "--kv" && i+1 < argc) {
            opt.kv = argv[++i];
            if (opt.kv != "auto" && opt.kv != "f16" && opt.kv != "q8" && opt.kv != "mixed")
                throw std::runtime_error("--kv accepts auto, f16, mixed or q8");
        }
        else if (arg == "--metrics" && i+1 < argc) {
            opt.metrics = argv[++i];
            if (opt.metrics.empty() || std::filesystem::exists(opt.metrics))
                throw std::runtime_error("Provide a new file path for --metrics");
        }
        else if (arg == "--tokens" && i+1 < argc) {
            std::string_view value = argv[++i];
            auto end = value.data() + value.size();
            auto [ptr, error] = std::from_chars(value.data(), end, opt.limit);
            if (error != std::errc{} || ptr != end || opt.limit < 1 || opt.limit > maxContext)
                throw std::runtime_error("Invalid token count");
        } else if (arg == "--help" || arg == "-h") {
            std::cout << "tfactory [serve|chat] [options...]\n"
                         "tfactory [--model GGUF] [--tokens N] [--metrics FILE] [--check] [--stock] \"prompt\" [\"prompt\" ...]\n"
                         "  serve  start OpenAI-compatible HTTP server at http://127.0.0.1:8080/v1\n"
                         "  chat   launch interactive chat (default when run with no arguments on a terminal)\n"
                         "--kv auto|f16|mixed|q8 selects KV format (allocates >= 10K / 10240 up to 32K).\n"
                         "--metrics writes phase summaries and timestamped sensor readings to a new JSON file.\n"
                         "Qwen3-0.6B or Qwen3.5-0.8B Q8_0 GGUF. Use - for stdin. --stock selects stock llama.cpp.\n";
            std::exit(0);
        } else if (arg == "-") {
            opt.prompts.emplace_back(std::istreambuf_iterator<char>(std::cin), std::istreambuf_iterator<char>());
        } else if (!arg.starts_with("--")) opt.prompts.push_back(arg);
        else throw std::runtime_error("Invalid argument. See --help");
    }
    if (opt.prompts.empty() || opt.prompts.size() > 32 || (opt.check && opt.prompts.size() != 1))
        throw std::runtime_error("Provide 1–32 prompts, serve, chat, or one with --check");
    for (const auto& text : opt.prompts)
        if (text.empty() || text.size() > 1024*1024) throw std::runtime_error("Invalid prompt size");
    return opt;
}

ggml_backend_dev_t iris() {
    auto backend = ggml_backend_vk_reg();
    for (size_t i = 0; backend && i < ggml_backend_reg_dev_count(backend); ++i) {
        auto device = ggml_backend_reg_dev_get(backend, i);
        std::string_view description = ggml_backend_dev_description(device);
        if (description.find("Iris") != std::string_view::npos)
            return device;
    }
    throw std::runtime_error("Iris Xe unavailable in llama.cpp Vulkan backend");
}

Model load(const std::string& path, ggml_backend_dev_t device, int expectedVocab) {
    auto params = llama_model_default_params();
    ggml_backend_dev_t devices[] = {device, nullptr};
    params.devices = devices;
    params.n_gpu_layers = device ? 99 : 0;
    Model model(llama_model_load_from_file(path.c_str(), params), llama_model_free);
    if (!model || llama_vocab_n_tokens(llama_model_get_vocab(model.get())) != expectedVocab ||
        llama_model_n_ctx_train(model.get()) < maxContext)
        throw std::runtime_error("Expected supported Qwen3/Qwen3.5 model with 32K context support");
    return model;
}

Context makeContext(llama_model* model, int capacity, bool cpu, int sequences = 1,
                    ggml_type keyCache = GGML_TYPE_F16, ggml_type valueCache = GGML_TYPE_F16) {
    auto params = llama_context_default_params();
    params.n_ctx = capacity;
    params.n_seq_max = sequences;
    params.kv_unified = true;
    params.n_outputs_max = sequences;
    params.n_batch = 1024;
    params.n_ubatch = 512;
    params.n_threads = cpu ? 4 : 1;
    params.n_threads_batch = 4;
    params.op_offload = params.offload_kqv = !cpu;
    if (!cpu) {
        params.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
        params.type_k = keyCache;
        params.type_v = valueCache;
    }
    Context ctx(llama_init_from_model(model, params), llama_free);
    if (!ctx || llama_n_ctx_seq(ctx.get()) < static_cast<uint32_t>(capacity))
        throw std::runtime_error("Could not allocate requested context");
    return ctx;
}

// Reduce the original scores directly. A second pass finds the first matching
// index so ties resolve in vocabulary order, as in llama.cpp's greedy sampler.
llama_token greedy(const float* scores, int vocabSize) {
    if (vocabSize <= 0 || vocabSize % 32 != 0)
        throw std::runtime_error("Unsupported vocabulary size");
    // Independent accumulators avoid a large loop-carried dependency chain.
    __m256 a = _mm256_loadu_ps(scores);
    __m256 b = _mm256_loadu_ps(scores+8);
    __m256 c = _mm256_loadu_ps(scores+16);
    __m256 d = _mm256_loadu_ps(scores+24);
    for (int i = 32; i < vocabSize; i += 32) {
        a = _mm256_max_ps(a, _mm256_loadu_ps(scores + i));
        b = _mm256_max_ps(b, _mm256_loadu_ps(scores + i + 8));
        c = _mm256_max_ps(c, _mm256_loadu_ps(scores + i + 16));
        d = _mm256_max_ps(d, _mm256_loadu_ps(scores + i + 24));
    }
    __m256 best = _mm256_max_ps(_mm256_max_ps(a,b), _mm256_max_ps(c,d));
    alignas(32) std::array<float, 8> lanes;
    _mm256_store_ps(lanes.data(), best);
    float peak = *std::max_element(lanes.begin(), lanes.end());
    if (!std::isfinite(peak)) throw std::runtime_error("Invalid logits");
    __m256 target = _mm256_set1_ps(peak);
    for (int i = 0; i < vocabSize; i += 8) {
        auto equal = _mm256_cmp_ps(_mm256_loadu_ps(scores + i), target, _CMP_EQ_OQ);
        unsigned mask = _mm256_movemask_ps(equal);
        if (mask) return i + std::countr_zero(mask);
    }
    throw std::runtime_error("Missing maximum logit");
}

const float* logits(llama_context* ctx, int index = -1) {
    const float* scores = llama_get_logits_ith(ctx, index);
    if (!scores) throw std::runtime_error("Missing model output");
    return scores;
}

struct Request {
    std::vector<llama_token> prompt;
    std::string answer;
    int outputIndex = -1;
    llama_token next = LLAMA_TOKEN_NULL;
};

void checkReference(const Options& opt, const Weights& weights, const Request& request, const float* scores) {
    auto reference = load(opt.path, nullptr, weights.vocabSize);
    auto cpu = makeContext(reference.get(), std::max(512, int(request.prompt.size())), true);
    TokenBatch batch(cpu.get());
    for (size_t i = 0; i < request.prompt.size(); ++i) {
        if (batch.full()) batch.submit();
        batch.add(0, request.prompt[i], i, i+1 == request.prompt.size());
    }
    batch.submit();
    checkLogits(logits(cpu.get()), {scores, static_cast<size_t>(weights.vocabSize)});
    if (greedy(scores, weights.vocabSize) != std::max_element(scores, scores + weights.vocabSize) - scores)
        throw std::runtime_error("AVX2 token selection disagrees with reference");
}

void run(const Options& opt) {
    const auto launch = Clock::now();
    Weights weights(opt.path);
    auto device = iris();
    auto model = load(opt.path, device, weights.vocabSize);
    auto vocab = llama_model_get_vocab(model.get());
    std::vector<Request> requests(opt.prompts.size());
    size_t promptSize = 0;
    for (size_t i = 0; i < requests.size(); ++i) {
        requests[i].prompt = tokenize(vocab, opt.prompts[i]);
        promptSize += requests[i].prompt.size();
    }
    const size_t budget = promptSize + requests.size()*opt.limit;
    if (budget > maxContext)
        throw std::runtime_error("32768-token context exceeded, including output budgets");

    // Allocate at least 10K context (10240 tokens) by default, growing by
    // 256-token attention pages up to 32K when the request budget exceeds 10K.
    int capacity = opt.stock ? maxContext : int(std::max<size_t>(minContext, (budget + 255) / 256 * 256));
    std::string kv = opt.kv;
    if (kv == "auto") {
        if (weights.isQwen35) kv = "f16";
        else if (opt.stock || !weights.isQ8) kv = "mixed";
        else kv = budget <= 512 ? "f16" : "q8";
    }
    auto key = kv == "q8" ? GGML_TYPE_Q8_0 : GGML_TYPE_F16;
    auto value = kv == "f16" ? GGML_TYPE_F16 : GGML_TYPE_Q8_0;
    auto ctx = makeContext(model.get(), capacity, false, requests.size(), key, value);
    auto allocated = llama_n_ctx_seq(ctx.get());
    double kvMiB = double(allocated)*weights.kvLayers*(ggml_row_size(key,weights.kvWidth)+ggml_row_size(value,weights.kvWidth))/1048576;
    TokenBatch batch(ctx.get());
    Sampler sampler(nullptr, llama_sampler_free);
    if (opt.stock) {
        sampler.reset(llama_sampler_chain_init(llama_sampler_chain_default_params()));
        llama_sampler_chain_add(sampler.get(), llama_sampler_init_greedy());
    }
    std::cerr << ggml_backend_dev_description(device) << " | llama.cpp "
              << (opt.stock ? "stock" : "optimized") << (weights.isQ8 ? " Q8_0" : " Q4_0")
              << " | " << weights.arch
              << " | KV " << ggml_type_name(key) << "/" << ggml_type_name(value) << " " << kvMiB << " MiB"
              << " | context " << allocated << " allocated / " << maxContext << " max | prompts " << requests.size() << '\n';
    // Collect completed outputs before the next submission replaces the logits.
    auto submit = [&] {
        batch.submit();
        for (auto& request : requests) {
            int index = request.outputIndex;
            if (index < 0) continue;
            if (opt.stock) request.next = llama_sampler_sample(sampler.get(), ctx.get(), index);
            else request.next = greedy(logits(ctx.get(), index), weights.vocabSize);
            request.outputIndex = -1;
        }
    };
    Telemetry telemetry(opt.metrics);
    telemetry.start("prefill");
    auto start = Clock::now();
    const double setup = std::chrono::duration<double>(start-launch).count();
    size_t submitted = 0;
    for (size_t seq = 0; seq < requests.size(); ++seq) {
        auto& request = requests[seq];
        for (size_t i = 0; i < request.prompt.size(); ++i) {
            if (batch.full()) {
                submit();
                llama_synchronize(ctx.get());
                telemetry.progress(submitted);
            }
            bool last = i+1 == request.prompt.size();
            int index = batch.add(seq, request.prompt[i], i, last);
            ++submitted;
            if (last) request.outputIndex = index;
        }
    }
    submit();
    const double prefill = std::chrono::duration<double>(Clock::now()-start).count();
    telemetry.progress(promptSize);
    telemetry.stop();
    std::vector<float> promptScores, decodeScores;
    if (opt.check) {
        auto scores = logits(ctx.get());
        promptScores.assign(scores, scores + weights.vocabSize);
    }

    const llama_token firstToken = requests.front().next;
    int decoded = 0;
    int generated = 0;
    double firstStep = 0;
    telemetry.start("decode");
    start = Clock::now();
    for (int step = 0; step < opt.limit; ++step) {
        for (size_t seq = 0; seq < requests.size(); ++seq) {
            auto& request = requests[seq];
            auto token = request.next;
            if (llama_vocab_is_eog(vocab, token)) continue;
            char piece[1024];
            int n = llama_token_to_piece(vocab, token, piece, sizeof(piece), 0, false);
            if (n < 0) throw std::runtime_error("Token piece too long");
            if (requests.size() == 1) std::cout.write(piece, n).flush();
            else request.answer.append(piece, n);
            if (step > 0) telemetry.progress(++decoded);
            ++generated;
            if (step+1 < opt.limit)
                request.outputIndex = batch.add(seq, token, request.prompt.size()+step, true);
        }
        if (batch.empty()) break;
        submit();
        if (step == 0 && requests.size() == 1) {
            auto now = Clock::now();
            firstStep = std::chrono::duration<double>(now-start).count();
            if (opt.check) {
                auto scores = logits(ctx.get());
                decodeScores.assign(scores, scores + weights.vocabSize);
            }
        }
    }
    double elapsed = std::chrono::duration<double>(Clock::now()-start).count();
    telemetry.stop();
    if (opt.check) {
        checkReference(opt, weights, requests.front(), promptScores.data());
        if (!decodeScores.empty()) {
            auto extended = requests.front();
            extended.prompt.push_back(firstToken);
            checkReference(opt, weights, extended, decodeScores.data());
        }
    }
    if (requests.size() > 1) {
        for (size_t i = 0; i < requests.size(); ++i)
            std::cout << (i ? "\n\n" : "") << "[" << i+1 << "] " << requests[i].answer;
    }
    std::cout << '\n' << std::flush;
    std::cerr << promptSize << " prompt tokens in " << prefill << " s (" << promptSize/prefill
              << " tok/s) | " << generated << " output tokens";
    if (decoded) std::cerr << " | " << decoded/elapsed << (requests.size() > 1 ? " aggregate tok/s" : " tok/s");
    if (requests.size() == 1 && decoded > 1)
        std::cerr << " | first decode " << firstStep << " s | subsequent "
                  << (decoded-1)/(elapsed-firstStep) << " tok/s";
    std::cerr << '\n';
    telemetry.report(std::filesystem::path(opt.path).filename().string(),
                     ggml_backend_dev_description(device), opt.stock, maxContext, allocated, kvMiB,
                     key == GGML_TYPE_F16, value == GGML_TYPE_F16, requests.size(), generated,
                     setup, prefill, elapsed, firstStep);
}
[[noreturn]] void launchTool(bool serve, int argc, char** argv) {
    bool stock = false;
    bool helpOnly = false;
    std::vector<std::string> userArgs;
    for (int i = 2; i < argc; ++i) {
        std::string_view arg = argv[i];
        if (arg == "--stock") {
            stock = true;
            continue;
        }
        if (arg == "--help" || arg == "-h") helpOnly = true;
        userArgs.emplace_back(arg);
    }

    auto hasFlag = [&](std::initializer_list<const char*> flags) {
        for (const auto& a : userArgs) {
            for (const char* f : flags) {
                if (a == f) return true;
            }
        }
        return false;
    };

    const char* home = std::getenv("HOME");
    std::string modelPath = std::string(home ? home : ".") + "/models/Qwen3-0.6B-Q8_0.gguf";
    for (size_t i = 0; i + 1 < userArgs.size(); ++i) {
        if (userArgs[i] == "-m" || userArgs[i] == "--model") {
            modelPath = userArgs[i + 1];
        }
    }
    bool qwen35 = false;
    try {
        if (std::filesystem::exists(modelPath)) {
            qwen35 = Weights(modelPath).isQwen35;
        }
    } catch (...) {
    }
    const char* defaultKv = qwen35 ? "f16" : "q8_0";
    const std::string binPath = std::string(TF_LLAMA_BIN_DIR) + "/" + (serve ? "llama-server" : "llama-cli");

    std::vector<std::string> args = {binPath};
    if (!helpOnly) {
        auto addDefault = [&](std::initializer_list<const char*> flags, std::initializer_list<std::string> vals) {
            if (hasFlag(flags)) return;
            for (const auto& v : vals) args.push_back(v);
        };
        addDefault({"-m", "--model"}, {"-m", modelPath});
        addDefault({"-ngl", "--gpu-layers"}, {"-ngl", "99"});
        addDefault({"-fa", "--flash-attn"}, {"-fa", "on"});
        addDefault({"-c", "--ctx-size"}, {"-c", std::to_string(minContext)});
        addDefault({"-t", "--threads"}, {"-t", "1"});
        addDefault({"-tb", "--threads-batch"}, {"-tb", "4"});
        addDefault({"-ctk", "--cache-type-k"}, {"-ctk", defaultKv});
        addDefault({"-ctv", "--cache-type-v"}, {"-ctv", defaultKv});
        addDefault({"-rea", "--reasoning"}, {"--reasoning", "off"});
        addDefault({"--temp"}, {"--temp", "0.7"});
        addDefault({"--top-p"}, {"--top-p", "0.8"});
        addDefault({"--top-k"}, {"--top-k", "20"});
        if (serve) {
            addDefault({"-np", "--parallel"}, {"-np", "1"});
            addDefault({"-kvu", "--kv-unified", "-no-kvu", "--no-kv-unified"}, {"-kvu"});
            addDefault({"--host"}, {"--host", "127.0.0.1"});
            addDefault({"--port"}, {"--port", "8080"});
        }
    }
    args.insert(args.end(), userArgs.begin(), userArgs.end());

    if (stock) {
        setenv("TFACTORY_STOCK", "1", 1);
    } else {
        unsetenv("TFACTORY_STOCK");
        const char* existing = std::getenv("LD_LIBRARY_PATH");
        std::string ld = TF_XE_LIB_DIR;
        if (existing && *existing) {
            ld += ':';
            ld += existing;
        }
        setenv("LD_LIBRARY_PATH", ld.c_str(), 1);
    }

    std::vector<char*> cArgs;
    cArgs.reserve(args.size() + 1);
    for (auto& a : args) cArgs.push_back(a.data());
    cArgs.push_back(nullptr);
    execv(binPath.c_str(), cArgs.data());
    throw std::runtime_error("Cannot launch " + binPath);
}
} // namespace

int main(int argc, char** argv) try {
    if ((argc == 1 && isatty(STDIN_FILENO)) ||
        (argc >= 2 && (std::string_view(argv[1]) == "serve" || std::string_view(argv[1]) == "chat"))) {
        const bool serve = argc >= 2 && std::string_view(argv[1]) == "serve";
        launchTool(serve, argc, argv);
    }
    auto options = parse(argc, argv);
    if (options.stock) setenv("TFACTORY_STOCK", "1", 1);
    else unsetenv("TFACTORY_STOCK");
    llama_log_set([](ggml_log_level level, const char* message, void*) {
        if (level == GGML_LOG_LEVEL_ERROR) std::cerr << message;
    }, nullptr);
    llama_backend_init();
    run(options);
    llama_backend_free();
    return 0;
} catch (const std::exception& e) {
    std::cerr << "tfactory: " << e.what() << '\n';
    return 1;
}
