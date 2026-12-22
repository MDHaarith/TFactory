#include "batch.hpp"

#include <ggml-backend.h>
#include <ggml-vulkan.h>
#include <llama.h>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <memory>
#include <stdexcept>
#include <string_view>
#include <vector>

namespace {
template<typename T>
void write(std::ostream & out, const T * values, size_t count) {
    if (!out.write(reinterpret_cast<const char *>(values), count * sizeof(T))) {
        throw std::runtime_error("Cannot write logit capture");
    }
}

template<typename T>
void read(std::istream & in, T * values, size_t count) {
    if (!in.read(reinterpret_cast<char *>(values), count * sizeof(T))) {
        throw std::runtime_error("Incomplete logit capture");
    }
}

double cosine(const float * a, const float * b, size_t n) {
    double ab = 0, aa = 0, bb = 0;
    for (size_t i = 0; i < n; ++i) {
        const double u = a[i], v = b[i];
        ab += u * v;
        aa += u * u;
        bb += v * v;
    }
    return ab / std::sqrt(aa * bb);
}

struct Trace {
    std::ostream & out;
    std::string_view prefix;
    bool active = true;
};

bool trace_tensor(ggml_tensor * tensor, bool ask, void * userdata) {
    auto & trace = *static_cast<Trace *>(userdata);
    if (ask) {
        return trace.active && tensor->type == GGML_TYPE_F32 && ggml_is_contiguous(tensor) &&
               std::string_view(tensor->name).starts_with(trace.prefix);
    }
    std::vector<float> values(ggml_nelements(tensor));
    ggml_backend_tensor_get(tensor, values.data(), 0, ggml_nbytes(tensor));
    const uint32_t size = values.size();
    trace.out.write(tensor->name, sizeof(tensor->name));
    write(trace.out, &size, 1);
    write(trace.out, values.data(), values.size());
    return true;
}
} // namespace

int main(int argc, char ** argv) try {
    if (argc < 11) {
        throw std::runtime_error(
            "usage: xe_qwen4_parity cpu|vulkan BACKEND_DIR TOKENS CAPTURE REFERENCE|- "
            "SPLIT1 SPLIT2 SPLIT3 PLE PROMPT_FILE [PROMPT_FILE...]");
    }
    const std::string_view backend = argv[1];
    const bool gpu = backend == "vulkan";
    if (!gpu && backend != "cpu") {
        throw std::runtime_error("Expected cpu or vulkan");
    }
    const int32_t steps = std::stoi(argv[3]);
    if (steps < 1 || steps >= 8192) {
        throw std::runtime_error("Expected between 1 and 8191 steps");
    }
    const std::string_view reference_path = argv[5];
    std::ifstream reference;
    if (reference_path != "-") {
        reference.open(argv[5], std::ios::binary);
        if (!reference || (std::filesystem::exists(argv[4]) && std::filesystem::equivalent(argv[4], argv[5]))) {
            throw std::runtime_error("Expected an existing, separate reference capture");
        }
    }
    std::ofstream capture(argv[4], std::ios::binary);

    llama_backend_init();
    ggml_backend_load_all_from_path(argv[2]);
    ggml_backend_dev_t devices[] = {nullptr, nullptr};
    if (gpu) {
        auto reg = ggml_backend_vk_reg();
        ggml_backend_register(reg);
        for (size_t i = 0; i < ggml_backend_reg_dev_count(reg); ++i) {
            const auto device = ggml_backend_reg_dev_get(reg, i);
            if (std::string_view(ggml_backend_dev_description(device)).find("Iris") != std::string_view::npos) {
                devices[0] = device;
                break;
            }
        }
        if (!devices[0]) {
            throw std::runtime_error("Iris Xe Vulkan device unavailable");
        }
    }
    auto mp = llama_model_default_params();
    mp.devices = devices;
    mp.n_gpu_layers = gpu ? 99 : 0;
    mp.load_mode = LLAMA_LOAD_MODE_MMAP;
    const char * shards[] = {argv[6], argv[7], argv[8], argv[9]};
    std::unique_ptr<llama_model, decltype(&llama_model_free)> model(
        llama_model_load_from_splits(shards, 4, mp), llama_model_free);
    if (!model || llama_model_n_layer(model.get()) != 40) {
        throw std::runtime_error("Expected the 40-block Qwen4 model");
    }
    const auto * vocab = llama_model_get_vocab(model.get());
    const int32_t vocab_size = llama_vocab_n_tokens(vocab);
    const int32_t prompt_count = argc - 10;
    const int32_t header[] = {vocab_size, steps, prompt_count};
    write(capture, header, 3);
    if (reference.is_open()) {
        int32_t expected[3];
        read(reference, expected, 3);
        if (!std::equal(std::begin(header), std::end(header), expected)) {
            throw std::runtime_error("Reference vocabulary, step count, or prompt count differs");
        }
    }
    auto cp = llama_context_default_params();
    cp.n_ctx = 8192;
    cp.n_batch = 2048;
    cp.n_ubatch = 512;
    cp.n_seq_max = 1;
    cp.n_outputs_max = 1;
    cp.kv_unified = true;
    cp.n_threads = cp.n_threads_batch = 4;
    cp.offload_kqv = cp.op_offload = gpu;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    cp.type_k = cp.type_v = GGML_TYPE_F16;
    std::ofstream trace_file;
    Trace trace{trace_file, {}};
    if (const char * prefix = std::getenv("TF_QWEN4_TRACE_PREFIX")) {
        if (!*prefix) {
            throw std::runtime_error("Tensor trace requires a non-empty name prefix");
        }
        // Asking the scheduler to expose intermediates can change fusion.
        std::cerr << "Tensor tracing is diagnostic; do not use this capture as a stock reference.\n";
        trace_file.open(std::string(argv[4]) + ".trace", std::ios::binary);
        trace.prefix = prefix;
        cp.cb_eval = trace_tensor;
        cp.cb_eval_user_data = &trace;
    }
    std::unique_ptr<llama_context, decltype(&llama_free)> ctx(llama_init_from_model(model.get(), cp), llama_free);
    if (!ctx) {
        throw std::runtime_error("Could not initialize context");
    }
    TokenBatch batch(ctx.get());
    bool greedy_parity = true;
    double min_cosine = 1;
    for (int32_t i = 0; i < prompt_count; ++i) {
        std::ifstream file(argv[i + 10], std::ios::binary);
        if (!file) {
            throw std::runtime_error("Cannot read rendered prompt");
        }
        const std::string prompt{std::istreambuf_iterator<char>(file), {}};
        std::vector<llama_token> tokens(prompt.size() + 8);
        const int32_t count = llama_tokenize(vocab, prompt.data(), prompt.size(), tokens.data(), tokens.size(), true, true);
        if (count <= 0 || count > static_cast<int32_t>(llama_n_ubatch(ctx.get())) ||
            count + steps > static_cast<int32_t>(llama_n_ctx_seq(ctx.get()))) {
            throw std::runtime_error("Invalid prompt length for one-batch prefill");
        }
        tokens.resize(count);
        std::cout << "prompt=" << i << " prompt_tokens=" << count << '\n';
        write(capture, &count, 1);
        write(capture, tokens.data(), tokens.size());
        if (reference.is_open()) {
            int32_t expected_count;
            read(reference, &expected_count, 1);
            if (expected_count != count) {
                throw std::runtime_error("Reference prompt length differs");
            }
            std::vector<llama_token> expected(count);
            read(reference, expected.data(), expected.size());
            if (expected != tokens) {
                throw std::runtime_error("Reference prompt tokens differ");
            }
        }
        llama_memory_clear(llama_get_memory(ctx.get()), true);
        trace.active = i == 0;
        for (int32_t pos = 0; pos < count; ++pos) {
            batch.add(0, tokens[pos], pos, pos == count - 1);
        }
        llama_token input = LLAMA_TOKEN_NULL;
        std::vector<float> expected_logits(vocab_size);
        for (int32_t step = 0; step < steps; ++step) {
            batch.submit();
            const float * logits = llama_get_logits_ith(ctx.get(), -1);
            if (!logits || !std::all_of(logits, logits + vocab_size, [](float v) { return std::isfinite(v); })) {
                throw std::runtime_error("Missing or non-finite logits");
            }
            trace.active = false;
            const llama_token best = std::max_element(logits, logits + vocab_size) - logits;
            write(capture, &best, 1);
            write(capture, logits, vocab_size);
            input = best;
            if (reference.is_open()) {
                read(reference, &input, 1);
                read(reference, expected_logits.data(), expected_logits.size());
                const double similarity = cosine(logits, expected_logits.data(), vocab_size);
                if (!std::isfinite(similarity)) {
                    throw std::runtime_error("Invalid reference or zero-norm logits");
                }
                min_cosine = std::min(min_cosine, similarity);
                greedy_parity &= best == input;
                std::cout << "prompt=" << i << " step=" << step << " cosine=" << similarity
                          << " reference_token=" << input << " actual_token=" << best << '\n';
            }
            // Teacher force the reference token so every comparison has the same prefix.
            if (step + 1 < steps) {
                batch.add(0, input, count + step, true);
            }
        }
    }
    if (reference.is_open()) {
        std::cout << "min_cosine=" << min_cosine
                  << " greedy_parity=" << (greedy_parity ? "PASS" : "FAIL") << '\n';
    }
    return greedy_parity && min_cosine >= 0.999 ? 0 : 2;
} catch (const std::exception & error) {
    std::cerr << error.what() << '\n';
    return 1;
}
