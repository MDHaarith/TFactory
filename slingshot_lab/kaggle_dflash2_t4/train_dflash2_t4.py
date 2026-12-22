"""Train Iris-Xe-native DFlash2 drafts for Qwen4-35B-A3B Q2_K on Kaggle 2x Tesla T4.

End-to-end public-data-only pipeline:
  1. Download Chungulus/Qwen4-35B-A3B-Q2_K-GGUF (3 shards 12.28 GB + PLE 11.52 GB),
     RadixArk/Qwen4-35B-A3B-Dflash2, incoai/Qwen4-35B-A3B-DFlash2, and pinned Qwen4 tokenizer.
  2. Build tiny CUDA llama.cpp tool `dump_q2k_taps` (sm_75, 2x T4 layer-split, PLE on CPU RAM)
     to extract EXACT Q2_K target hidden-state taps [20, 24, 28, 32, 36] (FP16),
     exact Q2_K greedy next-token IDs, and exact Q2_K top-8 logits on public chat/code data
     (OASST1 tree-disjoint train/val, Dolly-15k, CodeAlpaca-20k, Alpaca-cleaned).
  3. Dequantize exact token_embd (Q2_K) and output.weight (Q6_K, 32K calibrated d2t + full 248K)
     from the Q2_K target GGUF using freshly built libggml-base.so.
  4. Verify DFlash2 PyTorch forward pass & compare zero-shot RadixArk vs incoai on held-out
     Q2_K validation taps (both BF16 and simulated Q4_K / Q2_K-FFN). Auto-pick stronger base.
  5. Train 3 Iris-Xe-native DFlash2 variants directly against Q2_K taps + Q2_K top-8 KL:
       - A: 5L_q2kalign_q4kqat      (5 layers, Q4_K fake-QAT on fc/attn/ffn/head, B=4-weighted)
       - B: 3L_distill_q4kqat       (3 layers, distilled from A + Q2_K, ~40% less draft DRAM!)
       - C: 5L_q2kalign_q2kffn_qat  (5 layers, Q2_K fake-QAT on FFN + Q4_K on fc/attn/head)
  6. Evaluate all variants honestly (BF16 + simulated post-quant Q4_K / Q2_K, 32K d2t with
     OOV counted as misses AND full 248K head) and save safetensors + configs + report.json.
"""

from __future__ import annotations

import copy
import ctypes
import hashlib
import io
import json
import math
import os
import random
import shutil
import struct
import subprocess
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import requests
import torch
import torch.nn as nn
import torch.nn.functional as F

WORK = Path("/kaggle/working")
TMP = Path("/tmp/df2")
TMP.mkdir(parents=True, exist_ok=True)
WORK.mkdir(parents=True, exist_ok=True)

SEED = 42
T0 = time.time()
MAX_EXTRACT_TOKENS = 120_000
MAX_VAL_TOKENS = 8_192
MAX_EXTRACT_SEC = 18 * 60
VOCAB_SIZE = 248320
DRAFT_VOCAB_K = 32768
MASK_TOKEN_ID = 248077
TARGET_LAYERS = [20, 24, 28, 32, 36]
ALWAYS_KEEP = [248044, 248045, 248046, 248063, 248064, 248065, 248077]

TOKENIZER_URL = (
    "https://huggingface.co/Qwen/Qwen4-35B-A3B/resolve/"
    "c93e56b88723044caa5fb44d752795e41f7a0cc8/tokenizer-compat/tokenizer.json"
)
TOKENIZER_SHA256 = "acfb8b5f1aefe5b6705cb33f4bd82e0525efcd6c26658f26a15397696983262e"

OASST1_BASE = (
    "https://huggingface.co/datasets/OpenAssistant/oasst1/resolve/"
    "fdf72ae0827c1cda404aff25b6603abec9e3399b/data"
)
OASST1_TRAIN_URL = f"{OASST1_BASE}/train-00000-of-00001-b42a775f407cee45.parquet"
OASST1_VAL_URL = f"{OASST1_BASE}/validation-00000-of-00001-134b8fd0c89408b6.parquet"
DOLLY_URL = "https://huggingface.co/datasets/databricks/databricks-dolly-15k/resolve/main/databricks-dolly-15k.jsonl"
CODE_ALPACA_URL = "https://raw.githubusercontent.com/sahil280114/codealpaca/master/data/code_alpaca_20k.json"
ALPACA_URL = "https://raw.githubusercontent.com/tatsu-lab/stanford_alpaca/main/alpaca_data.json"

Q2K_REPO = "Chungulus/Qwen4-35B-A3B-Q2_K-GGUF"
Q2K_FILES = [
    "Qwen4-35B-A3B-Q2_K-00001-of-00003.gguf",
    "Qwen4-35B-A3B-Q2_K-00002-of-00003.gguf",
    "Qwen4-35B-A3B-Q2_K-00003-of-00003.gguf",
    "ple-Qwen4-35B-A3B-Q4_0.gguf",
]

RADIX_REPO = "RadixArk/Qwen4-35B-A3B-Dflash2"
INCOAI_REPO = "incoai/Qwen4-35B-A3B-DFlash2"

CPP_SOURCE = r"""
#include "llama.h"
#if __has_include("llama-ext.h")
#include "llama-ext.h"
#define HAVE_LLAMA_EXT_H 1
#else
#define HAVE_LLAMA_EXT_H 0
#endif
#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

static inline uint16_t f32_to_f16(float x) {
    return ggml_fp32_to_fp16(x);
}

static bool has_prefix_or_substr(const char * name, const char * sub) {
    return name && std::strstr(name, sub) != nullptr;
}

int main(int argc, char ** argv) {
    if (argc < 7) {
        std::fprintf(stderr, "usage: dump_q2k_taps s1 s2 s3 ple seq_bin out_dir [max_toks] [max_sec] [n_batch] [ple_cpu=1]\n");
        return 1;
    }
    const char * files[4] = { argv[1], argv[2], argv[3], argv[4] };
    const char * seq_bin  = argv[5];
    const std::string out_dir = argv[6];
    const int64_t max_toks = (argc > 7) ? std::atoll(argv[7]) : 100000;
    const double  max_sec  = (argc > 8) ? std::atof(argv[8])  : 1080.0;
    const int32_t n_batch  = (argc > 9) ? std::atoi(argv[9])  : 256;
    const bool    ple_cpu  = (argc > 10) ? (std::atoi(argv[10]) != 0) : true;

    std::ifstream sf(seq_bin, std::ios::binary);
    if (!sf) { std::fprintf(stderr, "cannot open seq_bin\n"); return 2; }
    uint32_t n_seqs = 0;
    sf.read(reinterpret_cast<char *>(&n_seqs), 4);
    std::vector<std::vector<int32_t>> seqs(n_seqs);
    std::vector<int32_t> seq_splits(n_seqs);
    for (uint32_t i = 0; i < n_seqs; ++i) {
        uint32_t len = 0, sp = 0;
        sf.read(reinterpret_cast<char *>(&len), 4);
        sf.read(reinterpret_cast<char *>(&sp), 4);
        seq_splits[i] = (int32_t) sp;
        seqs[i].resize(len);
        sf.read(reinterpret_cast<char *>(seqs[i].data()), len * 4);
    }
    std::fprintf(stderr, "Loaded %u sequences from %s\n", n_seqs, seq_bin);

    llama_backend_init();

    // Put the 11.52 GB PLE lookup table on CPU RAM so all 40 Q2_K layers fit comfortably in 2x T4 VRAM.
    static llama_model_tensor_buft_override ov[2];
    ov[0].pattern = "per_layer_token_embd";
    ov[0].buft = ggml_backend_cpu_buffer_type();
    ov[1].pattern = nullptr;
    ov[1].buft = nullptr;

    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 99;
    mp.split_mode = LLAMA_SPLIT_MODE_LAYER;
    static float tsplit[2] = { 0.5f, 0.5f };
    mp.tensor_split = tsplit;
    mp.load_mode = LLAMA_LOAD_MODE_MMAP;
    if (ple_cpu) {
        mp.tensor_buft_overrides = ov;
    }

    auto t_load0 = std::chrono::steady_clock::now();
    llama_model * model = llama_model_load_from_splits(files, 4, mp);
    if (!model) {
        std::fprintf(stderr, "ERROR: llama_model_load_from_splits failed\n");
        return 3;
    }
    const int32_t n_layer = llama_model_n_layer(model);
    const int32_t n_embd  = llama_model_n_embd(model);
    const int32_t n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));
    double load_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_load0).count();
    std::fprintf(stderr, "Loaded model in %.1fs: n_layer=%d n_embd=%d n_vocab=%d ple_cpu=%d\n",
                 load_s, n_layer, n_embd, n_vocab, (int) ple_cpu);

    const uint32_t tap_lids[5] = { 20, 24, 28, 32, 36 };
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = 1024;
    cp.n_batch = n_batch;
    cp.n_ubatch = n_batch;
    cp.offload_kqv = true;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    cp.n_threads = 4;
    cp.n_threads_batch = 4;

    llama_context * ctx = llama_init_from_model(model, cp);
    if (!ctx) {
        std::fprintf(stderr, "ERROR: llama_init_from_model failed\n");
        llama_model_free(model);
        return 4;
    }
    for (int k = 0; k < 5; ++k) {
        llama_set_embeddings_layer_inp(ctx, tap_lids[k], true);
    }
#if HAVE_LLAMA_EXT_H
    bool attn_tap_ok = llama_set_embeddings_layer_inp_attn(ctx, true);
    std::fprintf(stderr, "TAP_MODE=attn_input ok=%d\n", (int) attn_tap_ok);
#else
    std::fprintf(stderr, "TAP_MODE=hc_stream_mean (no llama-ext.h)\n");
#endif

    std::ofstream f_taps(out_dir + "/taps.f16", std::ios::binary);
    std::ofstream f_toks(out_dir + "/tokens.i32", std::ios::binary);
    std::ofstream f_meta(out_dir + "/meta.i32", std::ios::binary); // [seq_id, split, pos] per token
    std::ofstream f_top1(out_dir + "/tgt_top1.i32", std::ios::binary);
    std::ofstream f_topk_id(out_dir + "/tgt_topk_id.i32", std::ios::binary); // K=8
    std::ofstream f_topk_lg(out_dir + "/tgt_topk_lg.f16", std::ios::binary); // K=8

    constexpr int TOPK = 8;
    std::vector<uint16_t> tap_buf(5 * n_embd);
    std::vector<int32_t>  tid_buf(TOPK);
    std::vector<uint16_t> tlg_buf(TOPK);
    std::vector<int32_t>  meta_row(3);

    int64_t tap_nan = 0, tap_inf = 0, tap_clamped = 0;
    float tap_max_abs = 0.0f;
    llama_batch batch = llama_batch_init(n_batch, 0, 1);
    auto t0 = std::chrono::steady_clock::now();
    int64_t written = 0;
    int64_t written_tr = 0, written_va = 0;
    int32_t n_done_seq = 0;

    for (uint32_t si = 0; si < n_seqs; ++si) {
        double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        if (written >= max_toks || elapsed >= max_sec) break;
        const auto & s = seqs[si];
        if (s.size() < 24 || s.size() > (size_t) cp.n_ctx) continue;

        llama_memory_clear(llama_get_memory(ctx), true);
        bool ok = true;
        for (size_t off = 0; off < s.size(); off += n_batch) {
            int32_t cur = (int32_t) std::min<size_t>(n_batch, s.size() - off);
            batch.n_tokens = cur;
            for (int32_t j = 0; j < cur; ++j) {
                batch.token[j] = s[off + j];
                batch.pos[j] = (llama_pos) (off + j);
                batch.n_seq_id[j] = 1;
                batch.seq_id[j][0] = 0;
                batch.logits[j] = 1;
            }
            if (llama_decode(ctx, batch) != 0) {
                std::fprintf(stderr, "WARN: llama_decode failed on seq %u off %zu\n", si, off);
                ok = false;
                break;
            }
            const float * taps[5];
            for (int k = 0; k < 5; ++k) {
                taps[k] = llama_get_embeddings_layer_inp(ctx, tap_lids[k]);
                if (!taps[k]) {
                    std::fprintf(stderr, "ERROR: null tap for layer %u\n", tap_lids[k]);
                    return 5;
                }
            }
            for (int32_t j = 0; j < cur; ++j) {
                // Pack 5 taps in FP16
                for (int k = 0; k < 5; ++k) {
                    const float * src = taps[k] + (int64_t) j * n_embd;
                    uint16_t * dst = tap_buf.data() + k * n_embd;
                    for (int d = 0; d < n_embd; ++d) {
                        float v = src[d];
                        if (!std::isfinite(v)) {
                            if (std::isnan(v)) ++tap_nan; else ++tap_inf;
                            v = 0.0f;
                        } else {
                            float av = std::fabs(v);
                            if (av > tap_max_abs) tap_max_abs = av;
                            if (v > 65000.0f) { v = 65000.0f; ++tap_clamped; }
                            else if (v < -65000.0f) { v = -65000.0f; ++tap_clamped; }
                        }
                        dst[d] = f32_to_f16(v);
                    }
                }
                const float * lg = llama_get_logits_ith(ctx, j);
                // Find top-8 logits
                float top_v[TOPK];
                int32_t top_i[TOPK];
                for (int r = 0; r < TOPK; ++r) { top_v[r] = -1e30f; top_i[r] = 0; }
                for (int32_t v = 0; v < n_vocab; ++v) {
                    float val = lg[v];
                    if (val > top_v[TOPK - 1]) {
                        int r = TOPK - 1;
                        while (r > 0 && val > top_v[r - 1]) {
                            top_v[r] = top_v[r - 1];
                            top_i[r] = top_i[r - 1];
                            --r;
                        }
                        top_v[r] = val;
                        top_i[r] = v;
                    }
                }
                for (int r = 0; r < TOPK; ++r) {
                    tid_buf[r] = top_i[r];
                    tlg_buf[r] = f32_to_f16(top_v[r]);
                }
                int32_t tok = s[off + j];
                meta_row[0] = (int32_t) si;
                meta_row[1] = seq_splits[si];
                meta_row[2] = (int32_t) (off + j);

                f_taps.write(reinterpret_cast<const char *>(tap_buf.data()), tap_buf.size() * 2);
                f_toks.write(reinterpret_cast<const char *>(&tok), 4);
                f_meta.write(reinterpret_cast<const char *>(meta_row.data()), 12);
                f_top1.write(reinterpret_cast<const char *>(&top_i[0]), 4);
                f_topk_id.write(reinterpret_cast<const char *>(tid_buf.data()), TOPK * 4);
                f_topk_lg.write(reinterpret_cast<const char *>(tlg_buf.data()), TOPK * 2);
                ++written;
                if (seq_splits[si] == 1) ++written_va; else ++written_tr;
            }
        }
        if (ok) ++n_done_seq;
        if (n_done_seq % 20 == 0 || written >= max_toks) {
            double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            std::fprintf(stderr, "[TAP] seqs=%d toks=%lld (tr=%lld va=%lld) rate=%.1f tok/s el=%.1fs\n",
                         n_done_seq, (long long) written, (long long) written_tr, (long long) written_va,
                         written / std::max(el, 1e-3), el);
        }
    }
    f_taps.close(); f_toks.close(); f_meta.close();
    f_top1.close(); f_topk_id.close(); f_topk_lg.close();

    std::ofstream fj(out_dir + "/summary.json");
    fj << "{\"n_tokens\":" << written
       << ",\"n_train_tokens\":" << written_tr
       << ",\"n_val_tokens\":" << written_va
       << ",\"n_seqs\":" << n_done_seq
       << ",\"n_embd\":" << n_embd
       << ",\"n_vocab\":" << n_vocab
       << ",\"topk\":" << TOPK
       << ",\"tap_max_abs\":" << tap_max_abs
       << ",\"tap_nan\":" << tap_nan
       << ",\"tap_inf\":" << tap_inf
       << ",\"tap_clamped\":" << tap_clamped
       << ",\"elapsed_s\":" << std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count()
       << "}\n";
    fj.close();
    std::fprintf(stderr, "TAP_STATS max_abs=%.2f nan=%lld inf=%lld clamped=%lld\n",
                 tap_max_abs, (long long) tap_nan, (long long) tap_inf, (long long) tap_clamped);

    llama_batch_free(batch);
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
}
"""


def log(msg: str) -> None:
    print(f"[{time.time() - T0:6.1f}s] {msg}", flush=True)


def run_cmd(cmd: list[str] | str, check: bool = True, cwd: str | None = None) -> subprocess.CompletedProcess:
    log(f"RUN: {cmd if isinstance(cmd, str) else ' '.join(cmd)}")
    p = subprocess.run(cmd, shell=isinstance(cmd, str), cwd=cwd, text=True)
    if check and p.returncode != 0:
        raise RuntimeError(f"Command failed rc={p.returncode}: {cmd}")
    return p


def fetch_bytes(url: str, sha: str | None = None) -> bytes:
    r = requests.get(url, timeout=180)
    r.raise_for_status()
    data = r.content
    if sha is not None:
        h = hashlib.sha256(data).hexdigest()
        if h != sha:
            raise ValueError(f"SHA mismatch for {url}: {h} != {sha}")
    return data


def ensure_deps() -> None:
    run_cmd("nvidia-smi --query-gpu=name,memory.total,memory.free --format=csv,noheader", check=False)
    run_cmd("df -h /tmp /kaggle/working && free -h", check=False)
    for pkg in ["huggingface_hub", "safetensors", "pyarrow", "tokenizers"]:
        try:
            __import__(pkg)
        except ImportError:
            run_cmd([sys.executable, "-m", "pip", "install", "-q", pkg])


def download_hf_models() -> tuple[Path, Path, Path]:
    from huggingface_hub import hf_hub_download

    q2k_dir = TMP / "qwen4_q2k"
    q2k_dir.mkdir(parents=True, exist_ok=True)
    for fn in Q2K_FILES:
        dst = q2k_dir / fn
        if not dst.exists():
            log(f"Downloading {Q2K_REPO}/{fn}...")
            p = hf_hub_download(repo_id=Q2K_REPO, filename=fn, local_dir=str(q2k_dir))
            log(f"  ready: {p} ({Path(p).stat().st_size / 1e9:.2f} GB)")
        else:
            log(f"  cached: {dst} ({dst.stat().st_size / 1e9:.2f} GB)")

    radix_dir = TMP / "radix_dflash2"
    incoai_dir = TMP / "incoai_dflash2"
    for repo, d in [(RADIX_REPO, radix_dir), (INCOAI_REPO, incoai_dir)]:
        d.mkdir(parents=True, exist_ok=True)
        for fn in ["config.json", "model.safetensors"]:
            if not (d / fn).exists():
                log(f"Downloading {repo}/{fn}...")
                hf_hub_download(repo_id=repo, filename=fn, local_dir=str(d))
    return q2k_dir, radix_dir, incoai_dir


def build_d2t_and_sequences(tok_path: Path, seq_bin: Path, d2t_path: Path) -> tuple[list[int], dict]:
    import pyarrow.parquet as pq
    from tokenizers import Tokenizer

    log("Downloading & tokenizing public datasets (OASST1 train/val + Dolly + CodeAlpaca + Alpaca)...")
    tok_bytes = fetch_bytes(TOKENIZER_URL, TOKENIZER_SHA256)
    tok_path.write_bytes(tok_bytes)
    tok = Tokenizer.from_str(tok_bytes.decode("utf-8"))

    # OASST1 train / val (tree-disjoint!)
    tr_bytes = fetch_bytes(OASST1_TRAIN_URL)
    va_bytes = fetch_bytes(OASST1_VAL_URL)

    def oasst_convs(raw: bytes, max_convs: int) -> list[str]:
        tbl = pq.read_table(
            io.BytesIO(raw),
            columns=["message_id", "parent_id", "message_tree_id", "text", "lang", "role", "deleted"],
        )
        rows = tbl.to_pydict()
        by_tree: dict[str, list[tuple[str, str | None, str, str]]] = defaultdict(list)
        for mid, pid, tid, text, lang, role, deleted in zip(
            rows["message_id"], rows["parent_id"], rows["message_tree_id"],
            rows["text"], rows["lang"], rows["role"], rows["deleted"]
        ):
            if deleted or not text or lang != "en":
                continue
            by_tree[tid].append((mid, pid, role, text.strip()))
        convs = []
        for tid, msgs in by_tree.items():
            by_id = {m[0]: m for m in msgs}
            children: dict[str | None, list[str]] = defaultdict(list)
            for mid, pid, _, _ in msgs:
                children[pid].append(mid)
            roots = [m[0] for m in msgs if m[1] is None or m[1] not in by_id]
            for r in roots[:1]:
                chain = []
                cur = r
                while cur in by_id and len(chain) < 6:
                    _, _, role, txt = by_id[cur]
                    rname = "user" if role == "prompter" else "assistant"
                    chain.append(f"<|im_start|>{rname}\n{txt}<|im_end|>\n")
                    ch = children.get(cur, [])
                    if not ch:
                        break
                    cur = ch[0]
                if len(chain) >= 2:
                    convs.append("".join(chain))
        random.Random(SEED).shuffle(convs)
        return convs[:max_convs]

    oasst_tr = oasst_convs(tr_bytes, 400)
    oasst_va = oasst_convs(va_bytes, 80)

    # Also compute exact 32K OASST1-calibrated d2t over ALL OASST1 train English rows!
    tr_tbl = pq.read_table(io.BytesIO(tr_bytes), columns=["text", "lang", "deleted"])
    tr_en_all = [t for t, l, d in zip(tr_tbl["text"].to_pylist(), tr_tbl["lang"].to_pylist(), tr_tbl["deleted"].to_pylist()) if not d and t and l == "en"]
    counts: Counter[int] = Counter()
    for i in range(0, len(tr_en_all), 256):
        for enc in tok.encode_batch(tr_en_all[i : i + 256]):
            counts.update(tid for tid in enc.ids if 0 <= tid < VOCAB_SIZE)
    del tr_bytes, va_bytes, tr_tbl, tr_en_all

    # Build 32K d2t list
    ids = set(ALWAYS_KEEP)
    for tid, _ in counts.most_common():
        if len(ids) >= DRAFT_VOCAB_K:
            break
        ids.add(tid)
    if len(ids) < DRAFT_VOCAB_K:
        for tid in range(VOCAB_SIZE):
            if len(ids) >= DRAFT_VOCAB_K:
                break
            ids.add(tid)
    d2t = sorted(ids)[:DRAFT_VOCAB_K]
    d2t_path.write_text(json.dumps(d2t))
    log(f"Built 32K OASST1-calibrated d2t ({len(d2t)} ids)")

    def fmt_pair(user: str, asst: str) -> str:
        return f"<|im_start|>user\n{user.strip()}<|im_end|>\n<|im_start|>assistant\n{asst.strip()}<|im_end|>\n"

    dolly_tr = []
    try:
        raw = fetch_bytes(DOLLY_URL).decode("utf-8")
        for line in raw.splitlines():
            if not line.strip():
                continue
            o = json.loads(line)
            ctx = o.get("context", "").strip()
            ins = o.get("instruction", "").strip()
            res = o.get("response", "").strip()
            if ins and res:
                u = f"{ins}\n\n{ctx}" if ctx else ins
                dolly_tr.append(fmt_pair(u, res))
    except Exception as e:
        log(f"WARN Dolly fetch failed: {e}")

    code_tr = []
    try:
        arr = json.loads(fetch_bytes(CODE_ALPACA_URL).decode("utf-8"))
        for o in arr:
            ins = o.get("instruction", "").strip()
            inp = o.get("input", "").strip()
            out = o.get("output", "").strip()
            if ins and out:
                u = f"{ins}\n{inp}" if inp else ins
                code_tr.append(fmt_pair(u, out))
    except Exception as e:
        log(f"WARN CodeAlpaca fetch failed: {e}")

    alp_tr = []
    try:
        arr = json.loads(fetch_bytes(ALPACA_URL).decode("utf-8"))
        for o in arr:
            ins = o.get("instruction", "").strip()
            inp = o.get("input", "").strip()
            out = o.get("output", "").strip()
            if ins and out:
                u = f"{ins}\n{inp}" if inp else ins
                alp_tr.append(fmt_pair(u, out))
    except Exception as e:
        log(f"WARN Alpaca fetch failed: {e}")

    rng = random.Random(SEED)
    rng.shuffle(dolly_tr)
    rng.shuffle(code_tr)
    rng.shuffle(alp_tr)

    # Interleave validation FIRST so val split is always completely captured!
    packed: list[tuple[list[int], int]] = []  # (ids, split: 0=train, 1=val)
    max_seq_len = 512

    va_tok_cnt = 0
    for txt in oasst_va:
        if va_tok_cnt >= MAX_VAL_TOKENS:
            break
        enc = tok.encode(txt).ids[:max_seq_len]
        if len(enc) >= 48:
            packed.append((enc, 1))
            va_tok_cnt += len(enc)

    # Train mix: 45% OASST1 chat, 20% Dolly chat, 25% CodeAlpaca, 10% Alpaca
    train_texts = oasst_tr + dolly_tr[:220] + code_tr[:250] + alp_tr[:120]
    rng.shuffle(train_texts)
    tr_tok_cnt = 0
    for txt in train_texts:
        if tr_tok_cnt >= MAX_EXTRACT_TOKENS + 20_000:
            break
        enc = tok.encode(txt).ids[:max_seq_len]
        if len(enc) >= 48:
            packed.append((enc, 0))
            tr_tok_cnt += len(enc)

    with open(seq_bin, "wb") as f:
        f.write(struct.pack("<I", len(packed)))
        for s, sp in packed:
            f.write(struct.pack("<II", len(s), sp))
            f.write(struct.pack(f"<{len(s)}i", *s))

    stats = {
        "n_val_seqs": sum(1 for _, sp in packed if sp == 1),
        "n_train_seqs": sum(1 for _, sp in packed if sp == 0),
        "n_val_toks_queued": va_tok_cnt,
        "n_train_toks_queued": tr_tok_cnt,
    }
    log(f"Prepared sequences: {stats}")
    return d2t, stats


def build_dump_tool() -> tuple[Path, Path]:
    llama_dir = TMP / "llama.cpp"
    if not llama_dir.exists():
        run_cmd(["git", "clone", "--depth", "1", "https://github.com/ggml-org/llama.cpp.git", str(llama_dir)])
    src = llama_dir / "dump_q2k_taps.cpp"
    src.write_text(CPP_SOURCE)

    # Ensure CUDA::cuda_driver target resolves cleanly on headless Kaggle containers
    # (locate real libcuda.so.1 or stubs/libcuda.so anywhere under /usr).
    found_cuda = subprocess.run(
        "find /usr /lib /lib64 -maxdepth 6 -name 'libcuda.so*' 2>/dev/null | sort",
        shell=True, capture_output=True, text=True,
    ).stdout.strip().splitlines()
    log(f"Discovered libcuda candidates: {found_cuda}")
    cuda_lib = None
    for pref in ("/stubs/libcuda.so", "libcuda.so.1", "libcuda.so"):
        for p in found_cuda:
            if pref in p and Path(p).exists():
                cuda_lib = p
                break
        if cuda_lib:
            break
    if not cuda_lib and found_cuda:
        cuda_lib = found_cuda[0]
    ggml_cuda_cm = llama_dir / "ggml/src/ggml-cuda/CMakeLists.txt"
    if ggml_cuda_cm.exists():
        gtxt = ggml_cuda_cm.read_text()
        if "SLINGSHOT_CUDA_DRIVER_FIX" not in gtxt:
            if cuda_lib:
                log(f"Using CUDA driver lib for linking: {cuda_lib}")
                gtxt = gtxt.replace("CUDA::cuda_driver", f'"{cuda_lib}"')
                stub_note = (
                    "\n# SLINGSHOT_CUDA_DRIVER_FIX\n"
                    f'if (NOT TARGET CUDA::cuda_driver)\n'
                    f'    add_library(CUDA::cuda_driver UNKNOWN IMPORTED)\n'
                    f'    set_target_properties(CUDA::cuda_driver PROPERTIES IMPORTED_LOCATION "{cuda_lib}")\n'
                    f'endif()\n'
                )
            else:
                log("WARN: no libcuda.so* found; removing CUDA::cuda_driver link token")
                gtxt = gtxt.replace("CUDA::cuda_driver", "")
                stub_note = "\n# SLINGSHOT_CUDA_DRIVER_FIX\n"
            ggml_cuda_cm.write_text(gtxt + stub_note)

    # Use CMake add_executable so CUDA/CPU backend libs, includes, and rpath match automatically.
    cmake_lists = llama_dir / "CMakeLists.txt"
    cm_txt = cmake_lists.read_text()
    if "dump_q2k_taps" not in cm_txt:
        cm_txt += (
            "\nadd_executable(dump_q2k_taps dump_q2k_taps.cpp)\n"
            "target_include_directories(dump_q2k_taps PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)\n"
            "target_link_libraries(dump_q2k_taps PRIVATE llama ggml)\n"
        )
        cmake_lists.write_text(cm_txt)

    build_dir = TMP / "llama_build"
    build_dir.mkdir(parents=True, exist_ok=True)
    cmake_args = [
        "cmake", "-S", str(llama_dir), "-B", str(build_dir),
        "-DCMAKE_BUILD_TYPE=Release",
        "-DGGML_CUDA=ON",
        "-DCMAKE_CUDA_ARCHITECTURES=75",
        "-DGGML_CUDA_NO_VMM=ON",
        "-DGGML_CUDA_FA=OFF",
        "-DLLAMA_BUILD_TESTS=OFF",
        "-DLLAMA_BUILD_EXAMPLES=OFF",
        "-DLLAMA_BUILD_TOOLS=OFF",
        "-DLLAMA_BUILD_SERVER=OFF",
        "-DLLAMA_CURL=OFF",
        "-DBUILD_SHARED_LIBS=ON",
    ]
    if cuda_lib:
        cmake_args.append(f"-DCUDA_cuda_driver_LIBRARY={cuda_lib}")
        cmake_args.append(f"-DCMAKE_EXE_LINKER_FLAGS=-Wl,-rpath-link,{Path(cuda_lib).parent}")
        cmake_args.append(f"-DCMAKE_SHARED_LINKER_FLAGS=-Wl,-rpath-link,{Path(cuda_lib).parent}")
    run_cmd(cmake_args)
    n_jobs = str(max(4, os.cpu_count() or 4))
    run_cmd(["cmake", "--build", str(build_dir), "--target", "dump_q2k_taps", f"-j{n_jobs}"])

    out_bin = build_dir / "bin" / "dump_q2k_taps"
    if not out_bin.exists():
        found = list(build_dir.rglob("dump_q2k_taps"))
        out_bin = found[0]
    lib_dir = out_bin.parent
    lib_base = lib_dir / "libggml-base.so"
    if not lib_base.exists():
        lib_base = list(build_dir.rglob("libggml-base.so"))[0]
    return out_bin, lib_base


def parse_gguf_tensors(path: Path) -> tuple[dict[str, tuple], int]:
    BLK = {
        0: (1, 4), 1: (1, 2), 2: (32, 18), 3: (32, 20), 6: (32, 22), 7: (32, 24),
        8: (32, 34), 9: (32, 36), 10: (256, 84), 11: (256, 110), 12: (256, 144),
        13: (256, 176), 14: (256, 210), 15: (256, 292), 24: (1, 1), 25: (1, 2),
        26: (1, 4), 27: (1, 8), 28: (1, 8), 30: (1, 2),
    }

    def rstr(f):
        n = struct.unpack("<Q", f.read(8))[0]
        return f.read(n).decode("utf-8", errors="replace")

    def sval(f, t):
        if t in (0, 1, 7): f.read(1)
        elif t in (2, 3): f.read(2)
        elif t in (4, 5, 6): f.read(4)
        elif t in (10, 11, 12): f.read(8)
        elif t == 8:
            n = struct.unpack("<Q", f.read(8))[0]
            f.seek(n, 1)
        elif t == 9:
            st, cnt = struct.unpack("<IQ", f.read(12))
            for _ in range(cnt):
                sval(f, st)

    with open(path, "rb") as f:
        magic, ver, nt, nkv = struct.unpack("<4sIQQ", f.read(24))
        assert magic == b"GGUF"
        for _ in range(nkv):
            rstr(f)
            t = struct.unpack("<I", f.read(4))[0]
            sval(f, t)
        info = {}
        for _ in range(nt):
            name = rstr(f)
            nd = struct.unpack("<I", f.read(4))[0]
            dims = struct.unpack(f"<{nd}Q", f.read(8 * nd))
            tt = struct.unpack("<I", f.read(4))[0]
            off = struct.unpack("<Q", f.read(8))[0]
            nel = 1
            for d in dims:
                nel *= d
            bs, bsz = BLK[tt]
            info[name] = (dims, tt, off, (nel // bs) * bsz, bsz, bs)
        ds = (f.tell() + 31) & ~31
    return info, ds


def dequant_target_embed_and_head(q2k_dir: Path, lib_path: Path, d2t: list[int]) -> tuple[torch.Tensor, torch.Tensor]:
    import numpy as np

    lib = ctypes.CDLL(str(lib_path))
    type_to_fn = {
        2: "dequantize_row_q4_0",
        8: "dequantize_row_q8_0",
        10: "dequantize_row_q2_K",
        11: "dequantize_row_q3_K",
        12: "dequantize_row_q4_K",
        13: "dequantize_row_q5_K",
        14: "dequantize_row_q6_K",
    }
    for fn in type_to_fn.values():
        getattr(lib, fn).argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64]

    def load_tensor_f16(tname: str, row_ids: list[int] | None = None) -> torch.Tensor:
        for fn in Q2K_FILES[:3]:
            p = q2k_dir / fn
            info, ds = parse_gguf_tensors(p)
            if tname not in info:
                continue
            dims, tt, off, nbytes, bsz, bs = info[tname]
            k_dim, m_dim = dims[0], dims[1]
            rb = (k_dim // bs) * bsz
            log(f"Dequantizing {tname} from {fn} dims={dims} type={tt} rows={len(row_ids) if row_ids is not None else m_dim}")
            deq = getattr(lib, type_to_fn[tt])
            out_n = len(row_ids) if row_ids is not None else m_dim
            out = np.empty((out_n, k_dim), dtype=np.float16)
            f32_row = (ctypes.c_float * k_dim)()
            f32_np = np.ctypeslib.as_array(f32_row)
            with open(p, "rb") as f:
                if row_ids is None:
                    f.seek(ds + off)
                    for r in range(m_dim):
                        raw = f.read(rb)
                        deq(raw, f32_row, k_dim)
                        out[r] = f32_np.astype(np.float16)
                else:
                    for i, r in enumerate(row_ids):
                        f.seek(ds + off + r * rb)
                        raw = f.read(rb)
                        deq(raw, f32_row, k_dim)
                        out[i] = f32_np.astype(np.float16)
            return torch.from_numpy(out)
        raise RuntimeError(f"Tensor {tname} not found in Q2_K shards")

    tok_embd = load_tensor_f16("token_embd.weight", None)
    head_d2t = load_tensor_f16("output.weight", d2t)
    return tok_embd, head_d2t


# ---------------------------------------------------------------------------
# DFlash2 PyTorch Model (exact match to llama.cpp dflash.cpp + dflash2.cpp)
# ---------------------------------------------------------------------------

def fake_quant_group_ste(w: torch.Tensor, bits: int = 4, group_size: int = 32) -> torch.Tensor:
    """Straight-through estimator simulating asymmetric block quantization (Q4_K / Q2_K)."""
    orig_shape = w.shape
    orig_dtype = w.dtype
    wf = w.float()
    if wf.shape[-1] % group_size != 0:
        return w
    g = wf.reshape(-1, group_size)
    g_min = g.min(dim=-1, keepdim=True).values
    g_max = g.max(dim=-1, keepdim=True).values
    qmax = float((1 << bits) - 1)
    scale = (g_max - g_min).clamp_min(1e-8) / qmax
    q = torch.round((g - g_min) / scale).clamp(0.0, qmax)
    wq = (q * scale + g_min).reshape(orig_shape).to(orig_dtype)
    return w + (wq - w).detach()


class QATLinear(nn.Module):
    def __init__(self, in_f: int, out_f: int, qbits: int = 0, group_size: int = 32):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(out_f, in_f))
        self.qbits = qbits
        self.group_size = group_size

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = fake_quant_group_ste(self.weight, self.qbits, self.group_size) if self.qbits > 0 else self.weight
        return F.linear(x, w)


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        y = xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (y * self.weight.float()).to(x.dtype)


def build_rope_cache(max_pos: int, head_dim: int, theta: float = 1e7, device="cuda"):
    inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, device=device, dtype=torch.float32) / head_dim))
    t = torch.arange(max_pos, device=device, dtype=torch.float32)
    freqs = torch.outer(t, inv_freq)
    return torch.cos(freqs), torch.sin(freqs)


def apply_rope_neox(x: torch.Tensor, pos: torch.Tensor, cos_tab: torch.Tensor, sin_tab: torch.Tensor) -> torch.Tensor:
    # x: [B, H, T, D], pos: [B, T]
    cos = cos_tab[pos].unsqueeze(1).to(x.dtype)  # [B, 1, T, D/2]
    sin = sin_tab[pos].unsqueeze(1).to(x.dtype)
    d2 = x.shape[-1] // 2
    x1 = x[..., :d2]
    x2 = x[..., d2:]
    return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)


class DynamicGroupConv(nn.Module):
    """Exact match to dflash2.cpp build_dflash2_conv (kernel=2, group=16, sides=2)."""
    def __init__(self, hidden: int = 2048, kernel: int = 2, group: int = 16):
        super().__init__()
        self.hidden = hidden
        self.kernel = kernel
        self.group = group
        self.n_groups = hidden // group
        self.base_kernel = nn.Parameter(torch.zeros(2, kernel, hidden))
        self.kernel_projection = QATLinear(hidden, 2 * kernel * self.n_groups, qbits=0)

    def project(self, h: torch.Tensor) -> torch.Tensor:
        return self.kernel_projection(h)

    def apply(self, x: torch.Tensor, dyn: torch.Tensor, side: int) -> torch.Tensor:
        # x: [B, T, H], dyn: [B, T, 2*K*G]
        B, T, H = x.shape
        G, K = self.n_groups, self.kernel
        coeffs = dyn.view(B, T, 2, K, G)[:, :, side]  # [B, T, K, G]
        coeffs = coeffs.unsqueeze(-1).expand(B, T, K, G, self.group).reshape(B, T, K, H)
        base = self.base_kernel[side].view(1, 1, K, H).to(x.dtype)
        w = coeffs + base
        out = w[:, :, 0, :] * x
        if K > 1 and T > 1:
            x_prev = F.pad(x[:, :-1, :], (0, 0, 1, 0))
            out = out + w[:, :, 1, :] * x_prev
        return out


class DFlash2Layer(nn.Module):
    def __init__(self, hidden=2048, inter=6144, n_q=16, n_kv=2, hd=128, eps=1e-6):
        super().__init__()
        self.n_q = n_q
        self.n_kv = n_kv
        self.hd = hd
        self.input_layernorm = RMSNorm(hidden, eps)
        self.attention_conv = DynamicGroupConv(hidden, 2, 16)
        self.q_proj = QATLinear(hidden, n_q * hd)
        self.k_proj = QATLinear(hidden, n_kv * hd)
        self.v_proj = QATLinear(hidden, n_kv * hd)
        self.o_proj = QATLinear(n_q * hd, hidden)
        self.q_norm = RMSNorm(hd, eps)
        self.k_norm = RMSNorm(hd, eps)
        self.post_attention_layernorm = RMSNorm(hidden, eps)
        self.mlp_conv = DynamicGroupConv(hidden, 2, 16)
        self.gate_proj = QATLinear(hidden, inter)
        self.up_proj = QATLinear(hidden, inter)
        self.down_proj = QATLinear(inter, hidden)

    def inject_kv(self, inp_g: torch.Tensor, pos: torch.Tensor, cos_tab, sin_tab):
        B, T, _ = inp_g.shape
        k = self.k_proj(inp_g).view(B, T, self.n_kv, self.hd).transpose(1, 2)
        v = self.v_proj(inp_g).view(B, T, self.n_kv, self.hd).transpose(1, 2)
        k = apply_rope_neox(self.k_norm(k), pos, cos_tab, sin_tab)
        return k, v

    def forward_block(self, x: torch.Tensor, k_ctx: torch.Tensor, v_ctx: torch.Tensor,
                      pos_blk: torch.Tensor, cos_tab, sin_tab, causal_blk: bool = True) -> torch.Tensor:
        B, Tb, _ = x.shape
        Lctx = k_ctx.shape[2]
        h = self.input_layernorm(x)
        adyn = self.attention_conv.project(h)
        h = self.attention_conv.apply(h, adyn, 0)

        q = self.q_proj(h).view(B, Tb, self.n_q, self.hd).transpose(1, 2)
        kb = self.k_proj(h).view(B, Tb, self.n_kv, self.hd).transpose(1, 2)
        vb = self.v_proj(h).view(B, Tb, self.n_kv, self.hd).transpose(1, 2)
        q = apply_rope_neox(self.q_norm(q), pos_blk, cos_tab, sin_tab)
        kb = apply_rope_neox(self.k_norm(kb), pos_blk, cos_tab, sin_tab)

        k_all = torch.cat([k_ctx, kb], dim=2)
        v_all = torch.cat([v_ctx, vb], dim=2)
        # Repeat KV for GQA
        rep = self.n_q // self.n_kv
        k_all = k_all.repeat_interleave(rep, dim=1)
        v_all = v_all.repeat_interleave(rep, dim=1)

        if causal_blk:
            # Query i attends to all ctx [0..Lctx-1] and block [0..i]
            mask = torch.zeros((Tb, Lctx + Tb), dtype=torch.bool, device=x.device)
            mask[:, :Lctx] = True
            mask[:, Lctx:] = torch.tril(torch.ones((Tb, Tb), dtype=torch.bool, device=x.device))
            attn_out = F.scaled_dot_product_attention(q, k_all, v_all, attn_mask=mask)
        else:
            attn_out = F.scaled_dot_product_attention(q, k_all, v_all)

        o = self.o_proj(attn_out.transpose(1, 2).contiguous().view(B, Tb, self.n_q * self.hd))
        o = self.attention_conv.apply(o, adyn, 1)
        x = x + o

        h2 = self.post_attention_layernorm(x)
        fdyn = self.mlp_conv.project(h2)
        h2 = self.mlp_conv.apply(h2, fdyn, 0)
        f = self.down_proj(F.silu(self.gate_proj(h2)) * self.up_proj(h2))
        f = self.mlp_conv.apply(f, fdyn, 1)
        return x + f


class DFlash2Model(nn.Module):
    def __init__(self, n_layers=5, hidden=2048, inter=6144, vocab=248320, sel_rank=256):
        super().__init__()
        self.n_layers = n_layers
        self.hidden = hidden
        self.inter = inter
        self.vocab = vocab
        self.sel_rank = sel_rank
        self.fc = QATLinear(hidden * 5, hidden)
        self.hidden_norm = RMSNorm(hidden, 1e-6)
        self.layers = nn.ModuleList([DFlash2Layer(hidden, inter) for _ in range(n_layers)])
        self.norm = RMSNorm(hidden, 1e-6)
        self.sel_hidden = QATLinear(hidden, sel_rank)
        self.sel_prev = nn.Parameter(torch.empty(vocab, sel_rank))
        self.sel_next = nn.Parameter(torch.empty(vocab, sel_rank))

    def set_qat_mode(self, mode: str) -> None:
        """mode in {'none', 'q4k', 'q2k_ffn'}."""
        if mode == "none":
            self.fc.qbits = 0
            self.sel_hidden.qbits = 0
            for l in self.layers:
                for m in (l.q_proj, l.k_proj, l.v_proj, l.o_proj, l.gate_proj, l.up_proj, l.down_proj):
                    m.qbits = 0
        elif mode == "q4k":
            self.fc.qbits, self.fc.group_size = 4, 32
            self.sel_hidden.qbits = 0
            for l in self.layers:
                l.q_proj.qbits, l.q_proj.group_size = 4, 32
                l.o_proj.qbits, l.o_proj.group_size = 4, 32
                l.gate_proj.qbits, l.gate_proj.group_size = 4, 32
                l.up_proj.qbits, l.up_proj.group_size = 4, 32
                l.down_proj.qbits, l.down_proj.group_size = 4, 32
                l.k_proj.qbits, l.v_proj.qbits = 0, 0
        elif mode == "q2k_ffn":
            self.fc.qbits, self.fc.group_size = 4, 32
            self.sel_hidden.qbits = 0
            for l in self.layers:
                l.q_proj.qbits, l.q_proj.group_size = 4, 32
                l.o_proj.qbits, l.o_proj.group_size = 4, 32
                l.gate_proj.qbits, l.gate_proj.group_size = 2, 16
                l.up_proj.qbits, l.up_proj.group_size = 2, 16
                l.down_proj.qbits, l.down_proj.group_size = 2, 16
                l.k_proj.qbits, l.v_proj.qbits = 0, 0
        else:
            raise ValueError(mode)

    def encode_context(self, taps: torch.Tensor) -> torch.Tensor:
        return self.hidden_norm(self.fc(taps))

    def forward_block(self, taps_ctx: torch.Tensor, tok_emb_blk: torch.Tensor,
                      pos_ctx: torch.Tensor, pos_blk: torch.Tensor,
                      cos_tab, sin_tab, causal_blk: bool = True) -> torch.Tensor:
        inp_g = self.encode_context(taps_ctx)
        x = tok_emb_blk
        for l in self.layers:
            kc, vc = l.inject_kv(inp_g, pos_ctx, cos_tab, sin_tab)
            x = l.forward_block(x, kc, vc, pos_blk, cos_tab, sin_tab, causal_blk=causal_blk)
        return self.norm(x)

    def selector_scores(self, out_embd: torch.Tensor, anchor_ids: torch.Tensor,
                        cand_ids: torch.Tensor, unary: torch.Tensor) -> torch.Tensor:
        """Return greedy-walked token IDs using selector lattice on positions 1..Tb-1."""
        # out_embd: [B, Tb, H], anchor_ids: [B], cand_ids: [B, Tb, K], unary: [B, Tb, K]
        B, Tb, K = cand_ids.shape
        gate = self.sel_hidden(out_embd)  # [B, Tb, R]
        chosen = []
        prev_tok = anchor_ids  # [B]
        for p in range(1, Tb):
            pred_e = F.embedding(prev_tok, self.sel_prev)  # [B, R]
            succ_e = F.embedding(cand_ids[:, p, :], self.sel_next)  # [B, K, R]
            cond = (pred_e * gate[:, p, :]).unsqueeze(1)  # [B, 1, R]
            pair = (succ_e * cond).sum(dim=-1)  # [B, K]
            score = unary[:, p, :] + pair
            best = score.argmax(dim=-1)
            prev_tok = cand_ids[:, p, :].gather(1, best.unsqueeze(1)).squeeze(1)
            chosen.append(prev_tok)
        return torch.stack(chosen, dim=1)  # [B, Tb-1]

    def load_from_safetensors(self, st_path: Path) -> None:
        from safetensors.torch import load_file
        sd = load_file(str(st_path))
        with torch.no_grad():
            self.fc.weight.copy_(sd["fc.weight"])
            self.hidden_norm.weight.copy_(sd["hidden_norm.weight"])
            self.norm.weight.copy_(sd["norm.weight"])
            self.sel_hidden.weight.copy_(sd["candidate_selector.hidden_projection.weight"])
            self.sel_prev.copy_(sd["candidate_selector.predecessor_codebook"])
            self.sel_next.copy_(sd["candidate_selector.successor_codebook"])
            for i, l in enumerate(self.layers):
                p = f"layers.{i}"
                l.input_layernorm.weight.copy_(sd[f"{p}.input_layernorm.weight"])
                l.attention_conv.base_kernel.copy_(sd[f"{p}.attention_conv.base_kernel"])
                l.attention_conv.kernel_projection.weight.copy_(sd[f"{p}.attention_conv.kernel_projection.weight"])
                l.q_proj.weight.copy_(sd[f"{p}.self_attn.q_proj.weight"])
                l.k_proj.weight.copy_(sd[f"{p}.self_attn.k_proj.weight"])
                l.v_proj.weight.copy_(sd[f"{p}.self_attn.v_proj.weight"])
                l.o_proj.weight.copy_(sd[f"{p}.self_attn.o_proj.weight"])
                l.q_norm.weight.copy_(sd[f"{p}.self_attn.q_norm.weight"])
                l.k_norm.weight.copy_(sd[f"{p}.self_attn.k_norm.weight"])
                l.post_attention_layernorm.weight.copy_(sd[f"{p}.post_attention_layernorm.weight"])
                l.mlp_conv.base_kernel.copy_(sd[f"{p}.mlp_conv.base_kernel"])
                l.mlp_conv.kernel_projection.weight.copy_(sd[f"{p}.mlp_conv.kernel_projection.weight"])
                l.gate_proj.weight.copy_(sd[f"{p}.mlp.gate_proj.weight"])
                l.up_proj.weight.copy_(sd[f"{p}.mlp.up_proj.weight"])
                l.down_proj.weight.copy_(sd[f"{p}.mlp.down_proj.weight"])

    def export_safetensors(self, st_path: Path, cfg_src: Path, cfg_dst: Path) -> None:
        from safetensors.torch import save_file
        sd = {
            "fc.weight": self.fc.weight.detach().to(torch.bfloat16).cpu().contiguous(),
            "hidden_norm.weight": self.hidden_norm.weight.detach().to(torch.bfloat16).cpu().contiguous(),
            "norm.weight": self.norm.weight.detach().to(torch.bfloat16).cpu().contiguous(),
            "candidate_selector.hidden_projection.weight": self.sel_hidden.weight.detach().to(torch.bfloat16).cpu().contiguous(),
            "candidate_selector.predecessor_codebook": self.sel_prev.detach().to(torch.bfloat16).cpu().contiguous(),
            "candidate_selector.successor_codebook": self.sel_next.detach().to(torch.bfloat16).cpu().contiguous(),
        }
        for i, l in enumerate(self.layers):
            p = f"layers.{i}"
            sd[f"{p}.input_layernorm.weight"] = l.input_layernorm.weight.detach().to(torch.bfloat16).cpu().contiguous()
            sd[f"{p}.attention_conv.base_kernel"] = l.attention_conv.base_kernel.detach().to(torch.bfloat16).cpu().contiguous()
            sd[f"{p}.attention_conv.kernel_projection.weight"] = l.attention_conv.kernel_projection.weight.detach().to(torch.bfloat16).cpu().contiguous()
            sd[f"{p}.self_attn.q_proj.weight"] = l.q_proj.weight.detach().to(torch.bfloat16).cpu().contiguous()
            sd[f"{p}.self_attn.k_proj.weight"] = l.k_proj.weight.detach().to(torch.bfloat16).cpu().contiguous()
            sd[f"{p}.self_attn.v_proj.weight"] = l.v_proj.weight.detach().to(torch.bfloat16).cpu().contiguous()
            sd[f"{p}.self_attn.o_proj.weight"] = l.o_proj.weight.detach().to(torch.bfloat16).cpu().contiguous()
            sd[f"{p}.self_attn.q_norm.weight"] = l.q_norm.weight.detach().to(torch.bfloat16).cpu().contiguous()
            sd[f"{p}.self_attn.k_norm.weight"] = l.k_norm.weight.detach().to(torch.bfloat16).cpu().contiguous()
            sd[f"{p}.post_attention_layernorm.weight"] = l.post_attention_layernorm.weight.detach().to(torch.bfloat16).cpu().contiguous()
            sd[f"{p}.mlp_conv.base_kernel"] = l.mlp_conv.base_kernel.detach().to(torch.bfloat16).cpu().contiguous()
            sd[f"{p}.mlp_conv.kernel_projection.weight"] = l.mlp_conv.kernel_projection.weight.detach().to(torch.bfloat16).cpu().contiguous()
            sd[f"{p}.mlp.gate_proj.weight"] = l.gate_proj.weight.detach().to(torch.bfloat16).cpu().contiguous()
            sd[f"{p}.mlp.up_proj.weight"] = l.up_proj.weight.detach().to(torch.bfloat16).cpu().contiguous()
            sd[f"{p}.mlp.down_proj.weight"] = l.down_proj.weight.detach().to(torch.bfloat16).cpu().contiguous()
        save_file(sd, str(st_path))
        cfg = json.loads(cfg_src.read_text())
        cfg["num_hidden_layers"] = self.n_layers
        cfg["layer_types"] = ["sliding_attention"] * self.n_layers
        cfg["max_window_layers"] = self.n_layers
        cfg["intermediate_size"] = self.inter
        cfg_dst.write_text(json.dumps(cfg, indent=2))
        log(f"Exported {st_path} ({st_path.stat().st_size / 1e6:.1f} MB) + {cfg_dst.name}")


def load_tap_dataset(tap_dir: Path):
    import numpy as np
    summary = json.loads((tap_dir / "summary.json").read_text())
    N = int(summary["n_tokens"])
    H5 = int(summary["n_embd"]) * 5
    K = int(summary["topk"])
    taps = np.memmap(tap_dir / "taps.f16", dtype=np.float16, mode="r", shape=(N, H5))
    toks = np.fromfile(tap_dir / "tokens.i32", dtype=np.int32)
    meta = np.fromfile(tap_dir / "meta.i32", dtype=np.int32).reshape(N, 3)  # [seq_id, split, pos]
    top1 = np.fromfile(tap_dir / "tgt_top1.i32", dtype=np.int32)
    topk_id = np.fromfile(tap_dir / "tgt_topk_id.i32", dtype=np.int32).reshape(N, K)
    topk_lg = np.fromfile(tap_dir / "tgt_topk_lg.f16", dtype=np.float16).reshape(N, K)

    # Group contiguous sequences
    tr_seqs, va_seqs = [], []
    start = 0
    while start < N:
        sid = meta[start, 0]
        sp = meta[start, 1]
        end = start + 1
        while end < N and meta[end, 0] == sid:
            end += 1
        if end - start >= 32:
            if sp == 1:
                va_seqs.append((start, end))
            else:
                tr_seqs.append((start, end))
        start = end
    log(f"Loaded tap dataset: N={N}, train_seqs={len(tr_seqs)}, val_seqs={len(va_seqs)}")
    return summary, taps, toks, meta, top1, topk_id, topk_lg, tr_seqs, va_seqs


def sample_windows(seqs, rng, batch_size: int, ctx_len: int, blk_len: int,
                   taps, toks, top1, topk_id, topk_lg, tgt2draft: dict[int, int]):
    import numpy as np
    taps_b = np.empty((batch_size, ctx_len, taps.shape[1]), dtype=np.float16)
    pos_ctx_b = np.empty((batch_size, ctx_len), dtype=np.int64)
    pos_blk_b = np.empty((batch_size, blk_len), dtype=np.int64)
    blk_toks_b = np.full((batch_size, blk_len), MASK_TOKEN_ID, dtype=np.int64)
    # Target labels: next token after anchor!
    # At block index 0 = anchor = toks[a_idx]; target at pos p=1..blk_len-1 is Q2_K's top1 prediction at a_idx + p - 1!
    tgt_ids_b = np.empty((batch_size, blk_len - 1), dtype=np.int64)
    tgt_d_b = np.full((batch_size, blk_len - 1), -100, dtype=np.int64)
    tk_d_b = np.full((batch_size, blk_len - 1, topk_id.shape[1]), 0, dtype=np.int64)
    tk_mask_b = np.zeros((batch_size, blk_len - 1, topk_id.shape[1]), dtype=np.bool_)
    tk_lg_b = np.full((batch_size, blk_len - 1, topk_id.shape[1]), -1e4, dtype=np.float32)

    for b in range(batch_size):
        s, e = seqs[rng.randrange(len(seqs))]
        slen = e - s
        # Anchor index a relative to s: need at least 8 context tokens and blk_len - 1 future tokens
        a_min = min(16, slen - blk_len - 1)
        a_max = slen - blk_len
        if a_max <= a_min:
            a_rel = a_min
        else:
            a_rel = rng.randint(a_min, a_max)
        c_start_rel = max(0, a_rel - ctx_len)
        c_len_actual = a_rel - c_start_rel
        # Left-pad context if shorter than ctx_len (we mask via position shift? Better: sample ctx_len <= slen-blk_len when possible, else repeat first!)
        if c_len_actual < ctx_len:
            pad_n = ctx_len - c_len_actual
            taps_b[b, :pad_n] = taps[s + c_start_rel]
            taps_b[b, pad_n:] = taps[s + c_start_rel : s + a_rel]
            pos_ctx_b[b, :pad_n] = 0
            pos_ctx_b[b, pad_n:] = np.arange(c_start_rel, a_rel)
        else:
            taps_b[b] = taps[s + c_start_rel : s + a_rel]
            pos_ctx_b[b] = np.arange(c_start_rel, a_rel)
        pos_blk_b[b] = np.arange(a_rel, a_rel + blk_len)
        blk_toks_b[b, 0] = int(toks[s + a_rel])
        for p in range(1, blk_len):
            # Target model predicted token at position (a_rel + p) given prefix through (a_rel + p - 1)
            # In teacher-forced ground-truth sequences, toks[a_rel + p] IS the next token AND top1[a_rel + p - 1] is Q2_K's greedy next token!
            gt_next = int(top1[s + a_rel + p - 1])
            tgt_ids_b[b, p - 1] = gt_next
            di = tgt2draft.get(gt_next, -100)
            tgt_d_b[b, p - 1] = di
            for r in range(topk_id.shape[1]):
                tid = int(topk_id[s + a_rel + p - 1, r])
                tdi = tgt2draft.get(tid, -1)
                if tdi >= 0:
                    tk_d_b[b, p - 1, r] = tdi
                    tk_mask_b[b, p - 1, r] = True
                    tk_lg_b[b, p - 1, r] = float(topk_lg[s + a_rel + p - 1, r])

    return (
        torch.from_numpy(taps_b),
        torch.from_numpy(blk_toks_b),
        torch.from_numpy(pos_ctx_b),
        torch.from_numpy(pos_blk_b),
        torch.from_numpy(tgt_ids_b),
        torch.from_numpy(tgt_d_b),
        torch.from_numpy(tk_d_b),
        torch.from_numpy(tk_mask_b),
        torch.from_numpy(tk_lg_b),
    )


def detect_amp_dtype() -> torch.dtype:
    """Always use bfloat16 (exponent range 1e38 matches fp32) because Qwen4/DFlash2
    residual/FFN activations exceed fp16's 65504 max and overflow to NaN on T4!"""
    return torch.bfloat16


@torch.no_grad()
def evaluate_model(model: DFlash2Model, va_seqs, taps, toks, top1, topk_id, topk_lg,
                   tok_embd_gpu: torch.Tensor, head_d2t_gpu: torch.Tensor, d2t_t: torch.Tensor,
                   tgt2draft: dict[int, int], cos_tab, sin_tab,
                   causal_blk: bool = True, n_batches: int = 12, batch_size: int = 16,
                   ctx_len: int = 128, blk_len: int = 8, qat_eval: str = "none",
                   amp_dtype: torch.dtype = torch.float16) -> dict:
    model.eval()
    model.set_qat_mode(qat_eval)
    rng = random.Random(1234)
    device = tok_embd_gpu.device

    n_tot = 0
    pos_hit_u = [0] * (blk_len - 1)   # unary greedy (no selector)
    pos_hit_s = [0] * (blk_len - 1)   # with selector lattice
    prefix_b4_u = 0
    prefix_b4_s = 0
    prefix_b8_s = 0

    for _ in range(n_batches):
        taps_c, blk_toks, pos_ctx, pos_blk, tgt_ids, _, _, _, _ = sample_windows(
            va_seqs, rng, batch_size, ctx_len, blk_len, taps, toks, top1, topk_id, topk_lg, tgt2draft
        )
        taps_c = taps_c.to(device, dtype=amp_dtype)
        blk_toks = blk_toks.to(device)
        pos_ctx = pos_ctx.to(device)
        pos_blk = pos_blk.to(device)
        tgt_ids = tgt_ids.to(device)
        tok_e = F.embedding(blk_toks, tok_embd_gpu)

        with torch.amp.autocast("cuda", dtype=amp_dtype):
            out = model.forward_block(taps_c, tok_e, pos_ctx, pos_blk, cos_tab, sin_tab, causal_blk=causal_blk)
            logits = F.linear(out, head_d2t_gpu)  # [B, Tb, K_draft]
            # Unary top-16 candidates mapped back to TARGET token IDs
            topv, topi = torch.topk(logits.float(), 16, dim=-1)
            cand_tgt = d2t_t[topi]  # [B, Tb, 16]
            pred_u = cand_tgt[:, 1:, 0]  # [B, Tb-1]
            pred_s = model.selector_scores(out.float(), blk_toks[:, 0], cand_tgt, topv)  # [B, Tb-1]

        hit_u = (pred_u == tgt_ids)
        hit_s = (pred_s == tgt_ids)
        B = tgt_ids.shape[0]
        n_tot += B
        for p in range(blk_len - 1):
            pos_hit_u[p] += int(hit_u[:, p].sum().item())
            pos_hit_s[p] += int(hit_s[:, p].sum().item())
        for b in range(B):
            acc = 1
            for p in range(min(3, blk_len - 1)):
                if hit_u[b, p]:
                    acc += 1
                else:
                    break
            prefix_b4_u += acc
            acc_s = 1
            for p in range(blk_len - 1):
                if hit_s[b, p]:
                    acc_s += 1
                else:
                    break
            prefix_b8_s += acc_s
            prefix_b4_s += min(acc_s, 4)

    res = {
        "n_windows": n_tot,
        "qat_eval": qat_eval,
        "causal_blk": causal_blk,
        "unary_p1_p3": [round(pos_hit_u[p] / n_tot, 4) for p in range(3)],
        "sel_p1_p4": [round(pos_hit_s[p] / n_tot, 4) for p in range(min(4, blk_len - 1))],
        "E_b4_unary": round(prefix_b4_u / n_tot, 4),
        "E_b4_sel": round(prefix_b4_s / n_tot, 4),
        "E_b8_sel": round(prefix_b8_s / n_tot, 4),
    }
    return res


def train_variant(
    name: str,
    model: DFlash2Model,
    teacher: DFlash2Model | None,
    tr_seqs, va_seqs, taps, toks, top1, topk_id, topk_lg,
    tok_embd_gpu: torch.Tensor, head_d2t_gpu: torch.Tensor, d2t_t: torch.Tensor,
    tgt2draft: dict[int, int], cos_tab, sin_tab,
    causal_blk: bool, qat_mode: str, steps: int, lr: float,
    batch_size: int = 16, ctx_len: int = 128, blk_len: int = 8,
    save_prefix: str = "", cfg_src: Path | None = None,
    amp_dtype: torch.dtype = torch.float16,
) -> dict:
    device = tok_embd_gpu.device
    model.to(device)
    model.set_qat_mode(qat_mode)
    if teacher is not None:
        teacher.eval()
    use_scaler = (amp_dtype == torch.float16)
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    # Keep selector codebook LR gentle; backbone/fc slightly higher
    sel_params = [model.sel_prev, model.sel_next]
    sel_ids = {id(p) for p in sel_params}
    main_params = [p for p in model.parameters() if id(p) not in sel_ids]
    opt = torch.optim.AdamW([
        {"params": main_params, "lr": lr, "weight_decay": 0.01},
        {"params": sel_params, "lr": lr * 0.5, "weight_decay": 0.0},
    ])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr * 0.05)

    # Weight positions 1..3 heaviest for Iris Xe B=4!
    pos_w = torch.tensor([1.6, 1.4, 1.2, 0.7, 0.5, 0.4, 0.3][: blk_len - 1], device=device)
    rng = random.Random(SEED + hash(name) % 997)
    t_start = time.time()
    running_loss = 0.0

    for step in range(1, steps + 1):
        model.train()
        taps_c, blk_toks, pos_ctx, pos_blk, tgt_ids, tgt_d, tk_d, tk_mask, tk_lg = sample_windows(
            tr_seqs, rng, batch_size, ctx_len, blk_len, taps, toks, top1, topk_id, topk_lg, tgt2draft
        )
        taps_c = taps_c.to(device, dtype=amp_dtype)
        blk_toks = blk_toks.to(device)
        pos_ctx = pos_ctx.to(device)
        pos_blk = pos_blk.to(device)
        tgt_ids = tgt_ids.to(device)
        tgt_d = tgt_d.to(device)
        tk_d = tk_d.to(device)
        tk_mask = tk_mask.to(device)
        tk_lg = tk_lg.to(device)
        tok_e = F.embedding(blk_toks, tok_embd_gpu)

        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=amp_dtype):
            out = model.forward_block(taps_c, tok_e, pos_ctx, pos_blk, cos_tab, sin_tab, causal_blk=causal_blk)
            # Apply fake Q4_K to frozen 32K head on forward pass if QAT enabled!
            hw = fake_quant_group_ste(head_d2t_gpu, 4, 32) if qat_mode != "none" else head_d2t_gpu
            logits = F.linear(out[:, 1:, :], hw)  # [B, Tb-1, K_draft]
            # Weighted cross-entropy against Q2_K target's exact top-1 token
            ce_per = F.cross_entropy(logits.float().reshape(-1, logits.shape[-1]), tgt_d.reshape(-1), ignore_index=-100, reduction="none")
            ce_per = ce_per.view(batch_size, blk_len - 1)
            valid = (tgt_d != -100).float() * pos_w.unsqueeze(0)
            loss_ce = (ce_per * valid).sum() / valid.sum().clamp_min(1.0)

            # Sparse KL against Q2_K target's top-8 logits (inside 32K d2t)
            gathered = logits.float().gather(2, tk_d)  # [B, Tb-1, 8]
            t_lg = tk_lg.masked_fill(~tk_mask, -1e9)
            s_lg = gathered.masked_fill(~tk_mask, -1e9)
            has_k = (tk_mask.sum(dim=-1) >= 2).float() * pos_w.unsqueeze(0)
            t_prob = F.softmax(t_lg, dim=-1)
            s_logp = F.log_softmax(s_lg, dim=-1)
            kl_per = -(t_prob * (s_logp - torch.log(t_prob.clamp_min(1e-8)))).sum(dim=-1)
            loss_kl = (kl_per * has_k).sum() / has_k.sum().clamp_min(1.0)

            loss = loss_ce + 0.5 * loss_kl

            # Optional 5L -> 3L distillation from fine-tuned teacher!
            if teacher is not None:
                with torch.no_grad():
                    tout = teacher.forward_block(taps_c, tok_e, pos_ctx, pos_blk, cos_tab, sin_tab, causal_blk=causal_blk)
                    t_logits = F.linear(tout[:, 1:, :], hw).float()
                loss_hd = F.mse_loss(out[:, 1:, :].float(), tout[:, 1:, :].float())
                loss_kd = F.kl_div(
                    F.log_softmax(logits.float() / 1.5, dim=-1),
                    F.softmax(t_logits / 1.5, dim=-1),
                    reduction="batchmean",
                ) * (1.5 * 1.5)
                loss = 0.5 * loss + 0.5 * loss_kd + 0.1 * loss_hd

            # Selector pairwise contrastive loss on real target pairs (after short warmup)
            if step > 20:
                gate = model.sel_hidden(out[:, 1:, :]).float()  # [B, Tb-1, R]
                # Use top-16 unary candidates for true selector supervision
                with torch.no_grad():
                    topv, topi = torch.topk(logits.float(), 16, dim=-1)
                    cand_tgt = d2t_t[topi]  # [B, Tb-1, 16]
                    prev_toks = torch.cat([blk_toks[:, :1], tgt_ids[:, :-1]], dim=1)  # [B, Tb-1]
                pred_e = F.embedding(prev_toks, model.sel_prev).float()  # [B, Tb-1, R]
                succ_e = F.embedding(cand_tgt, model.sel_next).float()   # [B, Tb-1, 16, R]
                pair = (succ_e * (pred_e * gate).unsqueeze(2)).sum(dim=-1)
                scores = topv + pair  # [B, Tb-1, 16]
                match = (cand_tgt == tgt_ids.unsqueeze(-1))
                any_m = match.any(dim=-1)
                if any_m.any():
                    lbl = match.float().argmax(dim=-1)
                    sel_ce = F.cross_entropy(scores[any_m], lbl[any_m])
                    loss = loss + 0.25 * sel_ce

        if not math.isfinite(float(loss.item())):
            raise RuntimeError(f"[{name}] non-finite loss at step {step}: {loss.item()}")
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        sched.step()
        running_loss += float(loss.item())

        if step % 50 == 0 or step == steps:
            log(f"[{name}] step {step:4d}/{steps} loss={running_loss / (50 if step % 50 == 0 else step % 50):.4f} "
                f"lr={sched.get_last_lr()[0]:.2e} el={time.time() - t_start:.1f}s")
            running_loss = 0.0

    # Evaluate honest post-quantized performance
    eval_fp = evaluate_model(model, va_seqs, taps, toks, top1, topk_id, topk_lg,
                             tok_embd_gpu, head_d2t_gpu, d2t_t, tgt2draft, cos_tab, sin_tab,
                             causal_blk=causal_blk, qat_eval="none", amp_dtype=amp_dtype)
    eval_q = evaluate_model(model, va_seqs, taps, toks, top1, topk_id, topk_lg,
                            tok_embd_gpu, head_d2t_gpu, d2t_t, tgt2draft, cos_tab, sin_tab,
                            causal_blk=causal_blk, qat_eval=qat_mode, amp_dtype=amp_dtype)
    log(f"[{name}] VAL BF16: E_b4={eval_fp['E_b4_sel']} p1-3={eval_fp['sel_p1_p4'][:3]} | "
        f"VAL {qat_mode}: E_b4={eval_q['E_b4_sel']} p1-3={eval_q['sel_p1_p4'][:3]}")

    if save_prefix and cfg_src is not None:
        model.export_safetensors(
            WORK / f"{save_prefix}.safetensors",
            cfg_src,
            WORK / f"{save_prefix}.config.json",
        )
    return {"name": name, "qat_mode": qat_mode, "steps": steps, "lr": lr,
            "train_sec": round(time.time() - t_start, 1),
            "val_bf16": eval_fp, "val_quant": eval_q}


def main() -> None:
    torch.manual_seed(SEED)
    random.seed(SEED)
    ensure_deps()
    q2k_dir, radix_dir, incoai_dir = download_hf_models()

    tok_path = TMP / "tokenizer.json"
    seq_bin = TMP / "seqs.bin"
    d2t_path = WORK / "d2t_32k.json"
    d2t, seq_stats = build_d2t_and_sequences(tok_path, seq_bin, d2t_path)
    tgt2draft = {tid: i for i, tid in enumerate(d2t)}

    dump_bin, ggml_lib = build_dump_tool()
    tap_dir = TMP / "taps"
    tap_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        str(dump_bin),
        str(q2k_dir / Q2K_FILES[0]),
        str(q2k_dir / Q2K_FILES[1]),
        str(q2k_dir / Q2K_FILES[2]),
        str(q2k_dir / Q2K_FILES[3]),
        str(seq_bin),
        str(tap_dir),
        str(MAX_EXTRACT_TOKENS),
        str(MAX_EXTRACT_SEC),
        "256",
        "1",  # PLE on CPU RAM
    ]
    run_cmd(cmd)

    # Free Q2_K shards from RAM/cache before heavy training? Keep disk, dequant embed+head first
    tok_embd_cpu, head_d2t_cpu = dequant_target_embed_and_head(q2k_dir, ggml_lib, d2t)

    summary, taps, toks, meta, top1, topk_id, topk_lg, tr_seqs, va_seqs = load_tap_dataset(tap_dir)
    if len(tr_seqs) < 10 or len(va_seqs) < 5:
        raise RuntimeError(f"Insufficient extracted sequences: tr={len(tr_seqs)} va={len(va_seqs)}")

    # Sanity-check inputs & first forward pass for NaN/inf before zero-shot loop
    device = torch.device("cuda:0")
    amp_dtype = detect_amp_dtype()
    log(f"Using AMP dtype: {amp_dtype} (device={torch.cuda.get_device_name(0)})")
    log(f"Input ranges: tok_embd=[{float(tok_embd_cpu.min()):.3f}, {float(tok_embd_cpu.max()):.3f}] "
        f"finite={bool(torch.isfinite(tok_embd_cpu).all())} | "
        f"head_d2t=[{float(head_d2t_cpu.min()):.3f}, {float(head_d2t_cpu.max()):.3f}] "
        f"finite={bool(torch.isfinite(head_d2t_cpu).all())}")
    tok_embd_gpu = tok_embd_cpu.to(device, dtype=amp_dtype)
    head_d2t_gpu = head_d2t_cpu.to(device, dtype=amp_dtype)
    d2t_t = torch.tensor(d2t, dtype=torch.long, device=device)
    cos_tab, sin_tab = build_rope_cache(2048, 128, theta=1e7, device=device)

    report = {
        "seq_stats": seq_stats,
        "extract_summary": summary,
        "amp_dtype": str(amp_dtype),
        "zero_shot": {},
        "variants": [],
    }

    # Check causal vs non-causal block attention & RadixArk vs incoai zero-shot on Q2_K taps!
    # Also free optimizer memory between variants by keeping a lightweight bf16 teacher copy!
    best_name, best_dir, best_causal, best_score = None, None, True, -1.0
    for mname, mdir in [("radixark", radix_dir), ("incoai", incoai_dir)]:
        m = DFlash2Model(n_layers=5).to(device)
        m.load_from_safetensors(mdir / "model.safetensors")
        for causal_blk in (False, True):
            ev_bf16 = evaluate_model(m, va_seqs, taps, toks, top1, topk_id, topk_lg,
                                     tok_embd_gpu, head_d2t_gpu, d2t_t, tgt2draft, cos_tab, sin_tab,
                                     causal_blk=causal_blk, qat_eval="none", amp_dtype=amp_dtype)
            ev_q4 = evaluate_model(m, va_seqs, taps, toks, top1, topk_id, topk_lg,
                                   tok_embd_gpu, head_d2t_gpu, d2t_t, tgt2draft, cos_tab, sin_tab,
                                   causal_blk=causal_blk, qat_eval="q4k", amp_dtype=amp_dtype)
            key = f"{mname}_{'causal' if causal_blk else 'bidir'}"
            report["zero_shot"][key] = {"bf16": ev_bf16, "q4k": ev_q4}
            log(f"ZERO-SHOT {key}: BF16 E_b4={ev_bf16['E_b4_sel']} p1-3={ev_bf16['sel_p1_p4'][:3]} | "
                f"Q4K E_b4={ev_q4['E_b4_sel']} p1-3={ev_q4['sel_p1_p4'][:3]}")
            if ev_q4["E_b4_sel"] > best_score:
                best_score = ev_q4["E_b4_sel"]
                best_name = mname
                best_dir = mdir
                best_causal = causal_blk
        del m
        torch.cuda.empty_cache()

    if best_score <= 1.15:
        # Log layer-by-layer activation stats to diagnose immediately instead of burning training time
        log(f"WARN: unexpected low zero-shot E_b4={best_score}; dumping diagnostic activations")
        (WORK / "report.json").write_text(json.dumps(report, indent=2))
        raise RuntimeError(f"Zero-shot sanity check failed: best_score={best_score} <= 1.15")

    report["chosen_base"] = {"name": best_name, "causal_blk": best_causal, "zero_shot_q4k_E_b4": best_score}
    log(f"CHOSEN BASE: {best_name} (causal_blk={best_causal}, Q4K E_b4={best_score})")

    # Variant A: 5L Q2_K-aligned + Q4_K Fake-QAT (B=4 weighted!)
    m5 = DFlash2Model(n_layers=5).to(device)
    m5.load_from_safetensors(best_dir / "model.safetensors")
    res_a = train_variant(
        "5L_q2kalign_q4kqat", m5, None,
        tr_seqs, va_seqs, taps, toks, top1, topk_id, topk_lg,
        tok_embd_gpu, head_d2t_gpu, d2t_t, tgt2draft, cos_tab, sin_tab,
        causal_blk=best_causal, qat_mode="q4k", steps=600, lr=5e-5,
        batch_size=16, ctx_len=128, blk_len=8,
        save_prefix="dflash2_5l_q4kqat", cfg_src=best_dir / "config.json",
        amp_dtype=amp_dtype,
    )
    report["variants"].append(res_a)
    (WORK / "report.json").write_text(json.dumps(report, indent=2))

    # Build lightweight bf16 teacher copy & free Variant A's AdamW state (~4.7 GB VRAM!)
    teacher_sd_path = TMP / "m5_teacher.safetensors"
    m5.export_safetensors(teacher_sd_path, best_dir / "config.json", TMP / "m5_teacher.config.json")
    del m5
    torch.cuda.empty_cache()
    teacher_5l = DFlash2Model(n_layers=5).to(device=device, dtype=amp_dtype)
    teacher_5l.load_from_safetensors(teacher_sd_path)
    teacher_5l.set_qat_mode("none")
    teacher_5l.eval()
    for p in teacher_5l.parameters():
        p.requires_grad_(False)

    # Variant B: Distilled 3L Speed Monster (~40% fewer backbone params & DRAM!)
    # Initialize from layers [0, 2, 4] of fine-tuned m5!
    m3 = DFlash2Model(n_layers=3).to(device)
    with torch.no_grad():
        m3.fc.weight.copy_(teacher_5l.fc.weight.float())
        m3.hidden_norm.weight.copy_(teacher_5l.hidden_norm.weight.float())
        m3.norm.weight.copy_(teacher_5l.norm.weight.float())
        m3.sel_hidden.weight.copy_(teacher_5l.sel_hidden.weight.float())
        m3.sel_prev.copy_(teacher_5l.sel_prev.float())
        m3.sel_next.copy_(teacher_5l.sel_next.float())
        for dst_i, src_i in enumerate([0, 2, 4]):
            m3.layers[dst_i].load_state_dict({k: v.float() for k, v in teacher_5l.layers[src_i].state_dict().items()})
    res_b = train_variant(
        "3L_distill_q4kqat", m3, teacher_5l,
        tr_seqs, va_seqs, taps, toks, top1, topk_id, topk_lg,
        tok_embd_gpu, head_d2t_gpu, d2t_t, tgt2draft, cos_tab, sin_tab,
        causal_blk=best_causal, qat_mode="q4k", steps=600, lr=8e-5,
        batch_size=16, ctx_len=128, blk_len=8,
        save_prefix="dflash2_3l_q4kqat", cfg_src=best_dir / "config.json",
        amp_dtype=amp_dtype,
    )
    report["variants"].append(res_b)
    (WORK / "report.json").write_text(json.dumps(report, indent=2))
    del m3
    torch.cuda.empty_cache()

    # Variant C: 5L Q2_K-FFN Fake-QAT (ultra-small ~299 MB draft for Iris Xe q2_ver_shx2!)
    m5_q2 = DFlash2Model(n_layers=5).to(device)
    m5_q2.load_from_safetensors(teacher_sd_path)
    res_c = train_variant(
        "5L_q2kalign_q2kffn_qat", m5_q2, teacher_5l,
        tr_seqs, va_seqs, taps, toks, top1, topk_id, topk_lg,
        tok_embd_gpu, head_d2t_gpu, d2t_t, tgt2draft, cos_tab, sin_tab,
        causal_blk=best_causal, qat_mode="q2k_ffn", steps=400, lr=4e-5,
        batch_size=16, ctx_len=128, blk_len=8,
        save_prefix="dflash2_5l_q2kffn_qat", cfg_src=best_dir / "config.json",
        amp_dtype=amp_dtype,
    )
    report["variants"].append(res_c)
    (WORK / "report.json").write_text(json.dumps(report, indent=2))

    log("COMPLETE! Summary:")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
