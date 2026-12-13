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
using Model = std::unique_ptr<llama_model, decltype(&llama_model_free)>;
using Context = std::unique_ptr<llama_context, decltype(&llama_free)>;
using Clock = std::chrono::steady_clock;

struct Weights {
    std::unique_ptr<gguf_context, decltype(&gguf_free)> file;
    std::string arch;
    size_t start = 0;
    size_t bytes = 0;
    int layers = 0;
    int kvLayers = 0;
    int kvWidth = 0;
    int vocabSize = 0;
    bool isQ8 = false;
    bool isQwen35 = false;

    explicit Weights(const std::string& path)
        : file(gguf_init_from_file(path.c_str(), {true, nullptr}), gguf_free) {
        if (!file) throw std::runtime_error("Cannot read GGUF metadata");
        auto* g = file.get();
        auto architecture = gguf_find_key(g, "general.architecture");
        if (architecture < 0 || gguf_get_kv_type(g, architecture) != GGUF_TYPE_STRING)
            throw std::runtime_error("Missing general.architecture in GGUF");
        arch = gguf_get_val_str(g, architecture);

        auto check = [g](const char* key, uint32_t value) {
            auto id = gguf_find_key(g, key);
            if (id < 0 || gguf_get_kv_type(g, id) != GGUF_TYPE_UINT32 ||
                gguf_get_val_u32(g, id) != value)
                throw std::runtime_error(std::string("Unexpected model setting: ") + key);
        };
        auto checkFloat = [g](const char* key, float value) {
            auto id = gguf_find_key(g, key);
            if (id < 0 || gguf_get_kv_type(g, id) != GGUF_TYPE_FLOAT32 ||
                gguf_get_val_f32(g, id) != value)
                throw std::runtime_error(std::string("Unexpected model setting: ") + key);
        };

        start = gguf_get_data_offset(g);
        const auto size = std::filesystem::file_size(path);
        if (start >= size) throw std::runtime_error("Invalid GGUF data offset");
        bytes = size - start;

        if (arch == "qwen3") {
            layers = 28;
            kvLayers = 28;
            kvWidth = 1024;
            vocabSize = 151936;
            if (gguf_get_n_tensors(g) != layers * 11 + 2)
                throw std::runtime_error("Expected Qwen3-0.6B Q4_0 or Q8_0 GGUF");
            check("qwen3.block_count", layers);
            check("qwen3.embedding_length", width);
            check("qwen3.feed_forward_length", 3072);
            check("qwen3.attention.head_count", 16);
            check("qwen3.attention.head_count_kv", 8);
            check("qwen3.attention.key_length", 128);
            check("qwen3.attention.value_length", 128);
            checkFloat("qwen3.rope.freq_base", 1000000.0f);
            checkFloat("qwen3.attention.layer_norm_rms_epsilon", 1e-6f);
            auto probe = gguf_find_tensor(g, "blk.0.attn_q.weight");
            if (probe < 0) throw std::runtime_error("Missing tensor: blk.0.attn_q");
            const ggml_type matrixType = gguf_get_tensor_type(g, probe);
            if (matrixType != GGML_TYPE_Q4_0 && matrixType != GGML_TYPE_Q8_0)
                throw std::runtime_error("Unsupported tensor layout: blk.0.attn_q");
            isQ8 = matrixType == GGML_TYPE_Q8_0;
            const size_t maxBytes = (isQ8 ? 700ULL : 400ULL) * 1024 * 1024;
            if (bytes > maxBytes)
                throw std::runtime_error(isQ8 ? "Invalid size for Qwen3-0.6B Q8_0"
                                              : "Invalid size for Qwen3-0.6B Q4_0");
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
        } else if (arch == "qwen35") {
            isQwen35 = true;
            layers = 24;
            kvLayers = 6;
            kvWidth = 512;
            vocabSize = 248320;
            auto bc = gguf_find_key(g, "qwen35.block_count");
            if (bc < 0 || gguf_get_kv_type(g, bc) != GGUF_TYPE_UINT32 ||
                (gguf_get_val_u32(g, bc) != 24u && gguf_get_val_u32(g, bc) != 25u))
                throw std::runtime_error("Expected Qwen3.5-0.8B block_count 24 or 25");
            check("qwen35.embedding_length", width);
            check("qwen35.feed_forward_length", 3584);
            check("qwen35.attention.head_count", 8);
            check("qwen35.attention.head_count_kv", 2);
            check("qwen35.attention.key_length", 256);
            check("qwen35.attention.value_length", 256);
            check("qwen35.rope.dimension_count", 64);
            check("qwen35.ssm.conv_kernel", 4);
            check("qwen35.ssm.state_size", 128);
            check("qwen35.ssm.group_count", 16);
            check("qwen35.ssm.time_step_rank", 16);
            check("qwen35.ssm.inner_size", 2048);
            check("qwen35.full_attention_interval", 4);
            checkFloat("qwen35.rope.freq_base", 10000000.0f);
            checkFloat("qwen35.attention.layer_norm_rms_epsilon", 1e-6f);
            auto probe = gguf_find_tensor(g, "blk.0.ffn_gate.weight");
            if (probe < 0) throw std::runtime_error("Missing tensor: blk.0.ffn_gate");
            const ggml_type matrixType = gguf_get_tensor_type(g, probe);
            if (matrixType != GGML_TYPE_Q4_0 && matrixType != GGML_TYPE_Q8_0)
                throw std::runtime_error("Unsupported tensor layout: blk.0.ffn_gate");
            isQ8 = matrixType == GGML_TYPE_Q8_0;
            const size_t maxBytes = (isQ8 ? 950ULL : 600ULL) * 1024 * 1024;
            if (bytes > maxBytes)
                throw std::runtime_error("Invalid size for Qwen3.5-0.8B GGUF");
            validateTensor("token_embd", matrixType, width, vocabSize);
            validateTensor("output_norm", GGML_TYPE_F32, width);
            for (int layer = 0; layer < layers; ++layer) {
                const std::string prefix = "blk." + std::to_string(layer) + ".";
                validateTensor(prefix + "attn_norm", GGML_TYPE_F32, width);
                validateTensor(prefix + "post_attention_norm", GGML_TYPE_F32, width);
                if ((layer + 1) % 4 == 0) {
                    validateTensor(prefix + "attn_q", matrixType, width, 4096);
                    validateTensor(prefix + "attn_k", matrixType, width, 512);
                    validateTensor(prefix + "attn_v", matrixType, width, 512);
                    validateTensor(prefix + "attn_q_norm", GGML_TYPE_F32, 256);
                    validateTensor(prefix + "attn_k_norm", GGML_TYPE_F32, 256);
                    validateTensor(prefix + "attn_output", matrixType, 2048, width);
                } else {
                    validateRawTensor(prefix + "ssm_a", GGML_TYPE_F32, 16);
                    validateRawTensor(prefix + "ssm_dt.bias", GGML_TYPE_F32, 16);
                    validateTensor(prefix + "ssm_conv1d", GGML_TYPE_F32, 4, 6144);
                    validateTensor(prefix + "ssm_beta_alpha", matrixType, width, 32);
                    validateTensor(prefix + "attn_qkv_gate", matrixType, width, 8192);
                    validateTensor(prefix + "ssm_norm", GGML_TYPE_F32, 128);
                    validateTensor(prefix + "ssm_out", matrixType, 2048, width);
                }
                validateTensor(prefix + "ffn_gate", matrixType, width, 3584);
                validateTensor(prefix + "ffn_up", matrixType, width, 3584);
                validateTensor(prefix + "ffn_down", matrixType, 3584, width);
            }
        } else {
            throw std::runtime_error("Expected qwen3 (0.6B) or qwen35 (0.8B) GGUF, got: " + arch);
        }
    }

    void validateRawTensor(const std::string& fullName, ggml_type type, int cols, int rows = 1) const {
        auto* g = file.get();
        auto id = gguf_find_tensor(g, fullName.c_str());
        if (id < 0) throw std::runtime_error("Missing tensor: " + fullName);
        auto shape = gguf_get_tensor_ne(g, id);
        const size_t offset = gguf_get_tensor_offset(g, id);
        const size_t tbytes = gguf_get_tensor_size(g, id);
        if (gguf_get_tensor_type(g, id) != type || shape[0] != cols || shape[1] != rows ||
            shape[2] != 1 || shape[3] != 1 || offset % 32 ||
            offset > bytes || tbytes > bytes - offset)
            throw std::runtime_error("Unsupported tensor layout: " + fullName);
    }

    void validateTensor(const std::string& name, ggml_type type, int cols, int rows = 1) const {
        validateRawTensor(name + ".weight", type, cols, rows);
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
    const size_t n = actual.size();
    double dot = 0, a = 0, b = 0;
    for (size_t i = 0; i < n; ++i) {
        dot += actual[i] * reference[i];
        a += actual[i] * actual[i];
        b += reference[i] * reference[i];
    }
    double cosine = dot / std::sqrt(a*b);
    auto cpu = std::max_element(reference, reference + n) - reference;
    auto xe = std::max_element(actual.begin(), actual.end()) - actual.begin();
    std::cerr << "Logit cosine " << cosine << " | CPU top " << cpu << " | Xe top " << xe << '\n';
    if (!(cosine >= 0.99)) throw std::runtime_error("Logit check failed");
}

} // namespace
