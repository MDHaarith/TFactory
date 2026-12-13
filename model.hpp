#pragma once
#include <gguf.h>
#include <llama.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <iostream>
#include <memory>
#include <span>
#include <stdexcept>
#include <vector>

namespace {
constexpr int width = 1024;
constexpr int layers = 28;
constexpr int vocabSize = 151936;
using Model = std::unique_ptr<llama_model, decltype(&llama_model_free)>;
using Context = std::unique_ptr<llama_context, decltype(&llama_free)>;
using Clock = std::chrono::steady_clock;

struct Weights {
    std::unique_ptr<gguf_context, decltype(&gguf_free)> file;
    size_t start = 0;
    size_t bytes = 0;
    bool isQ8 = false;

    explicit Weights(const std::string& path)
        : file(gguf_init_from_file(path.c_str(), {true, nullptr}), gguf_free) {
        if (!file) throw std::runtime_error("Cannot read GGUF metadata");
        auto* g = file.get();
        auto architecture = gguf_find_key(g, "general.architecture");
        if (architecture < 0 || gguf_get_kv_type(g, architecture) != GGUF_TYPE_STRING ||
            std::string(gguf_get_val_str(g, architecture)) != "qwen3" ||
            gguf_get_n_tensors(g) != layers * 11 + 2)
            throw std::runtime_error("Expected Qwen3-0.6B Q4_0 or Q8_0 GGUF");
        auto check = [g](const char* key, uint32_t value) {
            auto id = gguf_find_key(g, key);
            if (id < 0 || gguf_get_kv_type(g, id) != GGUF_TYPE_UINT32 ||
                gguf_get_val_u32(g, id) != value)
                throw std::runtime_error(std::string("Unexpected model setting: ") + key);
        };
        check("qwen3.block_count", layers);
        check("qwen3.embedding_length", width);
        check("qwen3.feed_forward_length", 3072);
        check("qwen3.attention.head_count", 16);
        check("qwen3.attention.head_count_kv", 8);
        check("qwen3.attention.key_length", 128);
        check("qwen3.attention.value_length", 128);
        auto checkFloat = [g](const char* key, float value) {
            auto id = gguf_find_key(g, key);
            if (id < 0 || gguf_get_kv_type(g, id) != GGUF_TYPE_FLOAT32 ||
                gguf_get_val_f32(g, id) != value)
                throw std::runtime_error(std::string("Unexpected model setting: ") + key);
        };
        checkFloat("qwen3.rope.freq_base", 1000000.0f);
        checkFloat("qwen3.attention.layer_norm_rms_epsilon", 1e-6f);
        auto probe = gguf_find_tensor(g, "blk.0.attn_q.weight");
        if (probe < 0) throw std::runtime_error("Missing tensor: blk.0.attn_q");
        const ggml_type matrixType = gguf_get_tensor_type(g, probe);
        if (matrixType != GGML_TYPE_Q4_0 && matrixType != GGML_TYPE_Q8_0)
            throw std::runtime_error("Unsupported tensor layout: blk.0.attn_q");
        isQ8 = matrixType == GGML_TYPE_Q8_0;
        start = gguf_get_data_offset(g);
        auto size = std::filesystem::file_size(path);
        const size_t maxBytes = (isQ8 ? 700ULL : 400ULL) * 1024 * 1024;
        if (start >= size || size - start > maxBytes)
            throw std::runtime_error(isQ8 ? "Invalid size for Qwen3-0.6B Q8_0"
                                          : "Invalid size for Qwen3-0.6B Q4_0");
        bytes = size - start;
        validateTensor("token_embd", isQ8 ? GGML_TYPE_Q8_0 : GGML_TYPE_Q6_K, width, vocabSize);
        validateTensor("output_norm", GGML_TYPE_F32, width);
        for (int layer = 0; layer < layers; ++layer) {
            const std::string prefix = "blk." + std::to_string(layer) + ".";
            validateTensor(prefix + "attn_norm", GGML_TYPE_F32, width);
            validateTensor(prefix + "attn_q", matrixType, width, 2048);
            validateTensor(prefix + "attn_k", matrixType, width, 1024);
            validateTensor(prefix + "attn_v", matrixType, width, 1024);
            validateTensor(prefix + "attn_q_norm", GGML_TYPE_F32, 128);
            validateTensor(prefix + "attn_k_norm", GGML_TYPE_F32, 128);
            validateTensor(prefix + "attn_output", matrixType, 2048, width);
            validateTensor(prefix + "ffn_norm", GGML_TYPE_F32, width);
            validateTensor(prefix + "ffn_gate", matrixType, width, 3072);
            validateTensor(prefix + "ffn_up", matrixType, width, 3072);
            validateTensor(prefix + "ffn_down", matrixType, 3072, width);
        }
    }

    void validateTensor(const std::string& name, ggml_type type, int cols, int rows = 1) const {
        auto* g = file.get();
        auto id = gguf_find_tensor(g, (name + ".weight").c_str());
        if (id < 0) throw std::runtime_error("Missing tensor: " + name);
        auto shape = gguf_get_tensor_ne(g, id);
        const size_t offset = gguf_get_tensor_offset(g, id);
        const size_t tbytes = gguf_get_tensor_size(g, id);
        if (gguf_get_tensor_type(g, id) != type || shape[0] != cols || shape[1] != rows ||
            shape[2] != 1 || shape[3] != 1 || offset % 32 ||
            offset > bytes || tbytes > bytes - offset)
            throw std::runtime_error("Unsupported tensor layout: " + name);
    }
};

std::vector<llama_token> tokenize(const llama_vocab* vocab, const std::string& prompt) {
    std::vector<llama_token> result;
    auto append = [&](const std::string& text, bool special) {
        auto start = result.size();
        result.resize(start + text.size() + 8);
        int n = llama_tokenize(vocab, text.data(), text.size(), result.data()+start,
                               result.size()-start, false, special);
        if (n < 0) throw std::runtime_error("Tokenization failed");
        result.resize(start + n);
    };
    append("<|im_start|>user\n", true);
    append(prompt, false);
    append("<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n", true);
    return result;
}
void checkLogits(const float* reference, std::span<const float> actual) {
    double dot = 0, a = 0, b = 0;
    for (int i = 0; i < vocabSize; ++i) {
        dot += actual[i] * reference[i];
        a += actual[i] * actual[i];
        b += reference[i] * reference[i];
    }
    double cosine = dot / std::sqrt(a*b);
    auto cpu = std::max_element(reference, reference + vocabSize) - reference;
    auto xe = std::max_element(actual.begin(), actual.end()) - actual.begin();
    std::cerr << "Logit cosine " << cosine << " | CPU top " << cpu << " | Xe top " << xe << '\n';
    if (!(cosine >= 0.99)) throw std::runtime_error("Logit check failed");
}

} // namespace
