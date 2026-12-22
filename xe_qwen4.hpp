#pragma once

// Unused F64 entries in the pinned backend's Q8_1 table. No device ABI change.
enum xe_qwen4_slot { XE_QWEN4_HEAD = 4, XE_QWEN4_GATE_UP, XE_QWEN4_DOWN, XE_QWEN4_GDN };

static vk_pipeline & xe_qwen4_pipeline(const vk_device & device, xe_qwen4_slot slot) {
    return device->pipeline_dequant_mul_mat_vec_q8_1_f32[DMMV_WG_SIZE_LARGE][GGML_TYPE_F64][slot];
}

static void xe_qwen4_trace(xe_qwen4_slot slot, const vk_pipeline & pipeline) {
    static const bool enabled = std::getenv("TF_XE_TRACE") != nullptr;
    static std::once_flag traced[XE_QWEN4_GDN - XE_QWEN4_HEAD + 1];
    if (enabled) {
        std::call_once(traced[slot - XE_QWEN4_HEAD], [&] {
            GGML_LOG_INFO("Xe Qwen4: dispatching %s\n", pipeline->name.c_str());
        });
    }
}

static const uint32_t xe_qwen4_q2[] = {
#include "xe_qwen4_q2.inc"
};
static const uint32_t xe_qwen4_q3[] = {
#include "xe_qwen4_q3.inc"
};
static const uint32_t xe_qwen4_q4[] = {
#include "xe_qwen4_q4.inc"
};
static const uint32_t xe_qwen4_q6[] = {
#include "xe_qwen4_q6.inc"
};

