#pragma once
#include <llama.h>
#include <memory>
#include <stdexcept>
#include <string>

// One reusable batch for prefill and decode. Output indices refer to the
// original batch entries, including prompt tokens without requested logits.
class TokenBatch {
    llama_context* ctx;
    std::unique_ptr<llama_batch_ext, decltype(&llama_batch_ext_free)> batch;
    uint32_t count = 0;

public:
    explicit TokenBatch(llama_context* context)
        : ctx(context), batch(llama_batch_ext_init(context), llama_batch_ext_free) {
        if (!batch) throw std::runtime_error("Failed to initialize token batch");
    }

    bool full() const { return count == llama_n_batch(ctx); }
    bool empty() const { return count == 0; }

    int add(llama_seq_id seq, llama_token token, llama_pos pos, bool output) {
        if (pos < 0 || static_cast<uint32_t>(pos) >= llama_n_ctx_seq(ctx))
            throw std::runtime_error("Token position exceeds context");
        int index = llama_batch_ext_add_token(batch.get(), seq, token);
        if (index < 0 || !llama_batch_ext_set_pos(batch.get(), index, &pos) ||
            (output && !llama_batch_ext_set_output_logits(batch.get(), index, true)))
            throw std::runtime_error("Cannot add token to batch");
        ++count;
        return index;
    }

    void submit() {
        int rc = llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get());
        if (rc) throw std::runtime_error("llama_process failed with status " + std::to_string(rc));
        llama_batch_ext_clear(batch.get());
        count = 0;
    }
};
