# TFactory Test & Benchmark Log

**Hardware & OS:** Intel Core i5-1155G7 (4 cores / 8 threads) · Intel Iris Xe Graphics (Tiger Lake GT2, 80 EUs, 1,350 MHz max clock) · 24 GB DDR4-3200 (`8 GB SK Hynix + 16 GB Micron`, asymmetric dual-channel `51.2 GB/s` theoretical peak on first 16 GB, `41.7 GB/s` measured GPU read ceiling) · Fedora Linux.  
**Target Model:** `Qwen3-0.6B` (`1,024` hidden, `28` layers, `16` Q heads / `8` KV heads, head dim `128`, `32,768` native context).

---

## 1. Pre-TFactory Baselines (`llama.cpp` / OpenVINO / CPU)

From initial hardware & runtime diagnosis (`Qwen3-0.6B` across clocks and backends, plus `Qwen3-4B-Instruct-2507-Q4_0` at 600 MHz):

| Setup | Prompt (tok/s) | Decode (tok/s) | Peak Temp | Throttles |
|---|---:|---:|---:|---:|
| `qwen` CLI (`Q4_0`, 8K ctx, 1,350 MHz) | — | 45.7 | — | — |
| GPU 600 MHz, `Q4_0`, FA on | 570 | 28.8 | 77 °C | 0 |
| GPU 600 MHz, `Q4_K_M` | 493 | 26.4 | 75 °C | 0 |
| GPU 600 MHz, `Q6_K` | 381 | 20.2 | 76 °C | 0 |
| GPU 600 MHz, `Q8_0` | 448 | 16.3 | 79 °C | 0 |
| GPU 600 MHz, `Q4_0`, FA off | 596 | 27.7 | 77 °C | 0 |
| GPU 800 MHz, `Q4_0` | 757 | 35.9 | 82 °C | 0 |
| GPU 1,000 MHz, `Q4_0` | 935 | 41.4 | 95 °C | +36 |
| GPU 1,350 MHz, `Q4_0` | 922 ± 50 | 43.9 | 94 °C | +786 |
| OpenVINO INT4, GPU 600 MHz | 742 | 24.5 | 80 °C | 0 |
| OpenVINO INT4, CPU | 280 | 32.7 | 80 °C | 0 |
| CPU only, `Q4_0` | 463* | 37.8 | 81 °C | 0 |
| CPU only, `Q8_0` | 371* | 34.0 | 83 °C | 0 |

*\*CPU prompt-processing numbers may include GPU batch offload from the stock `llama.cpp` build.*

- **600 MHz RAM traffic:** `0.6B Q4_0` `28.3 tok/s` (`12.6 GB/s`); `4B Q4_0` `5.1 tok/s` (`13.5 GB/s`).
- **Stock `llama.cpp b13156` flag sweep (`0.6B @ 800 MHz` / `4B @ 600 MHz` decode tok/s):**
  - Stock: `36.5` / `5.50`
  - Force integer dot: `22.6` / `4.55`
  - 1 row/WG: `35.3` / `5.06`
  - 4 rows/WG: `35.9` / `5.05`
  - Integer dot + 4 rows: `26.6` / `4.69`
  - Prefer system memory: `36.6` / `4.43`
  - Operation fusion off: `35.9` / `4.88`
  - Force Xe FA: `36.3` / `4.54`
  - Graph ordering off: `36.1` / `4.88`

---

## 2. Phase 1: Custom Standalone Vulkan Prototype (`tfactory-xe`, Retired)

Tested on `Qwen3-0.6B Q4_0` with a `2,048`-token context (`378 MiB` GPU allocation):

- **Short-run generation:** `25.75 tok/s` (`99.93%` CPU logit cosine similarity; longer run `23.2 tok/s`).
- **First kernel optimization correctness check:** `0.9988` CPU cosine similarity.
- **Thermally paced generation:** `14.46 tok/s` (`0` throttling events).

---

## 3. Phase 2: Initial `llama.cpp` Vulkan Workgroup & Q8_0 Tuning (`32K` Context)

### Q4_0 (`1,350 MHz`, `32,768` context, `128` output tokens)

| Variant | Generation Speed |
|---|---:|
| Stock `llama.cpp` | 43.74 tok/s |
| Optimized run 1 | 48.40 tok/s |
| Optimized run 2 | 47.22 tok/s |
| Optimized run 3 | 46.45 tok/s |
| **Optimized 3-run average** | **47.36 tok/s** (+8.3%) |

All three runs produced identical output to stock `llama.cpp`.

### Initial Q8_0 (Pre-Custom Packed Kernels & Batch Experiments)

| Workload | Prefill | Decode |
|---|---:|---:|
| Single short prompt | 248 tok/s | 27.10 tok/s |
| Single 528-token prompt | 595 tok/s | 23.4 tok/s |
| 8 parallel prompts (aggregate) | 775 tok/s | 107.8 tok/s |
| 16 parallel prompts (aggregate) | 889 tok/s | 138.2 tok/s |

### First Custom `xe_q8` Packed Weight Kernel (`Qwen3-0.6B Q8_0`, `32K` context)

- **Early layout (without wide loads):** `31.4 tok/s` incl. packing (`33.9 tok/s` after packing).
- **Wide-load layout:** `37.1 tok/s` incl. packing (3-run average `35.47 tok/s` incl. packing, `38.49 tok/s` after packing, **`40.40 tok/s` peak**; `+30.9%` vs `27.10 tok/s`; `+604 MiB` packed weights; both CPU reference checks passed).

---

## 4. Phase 3: Telemetry Runs (`32,768` Allocated KV, Prior to Dynamic Sizing & Full Fusion)

| Metric | Short Run 1 (`36 + 128`) | Short Run 2 (`build/short-test.json`) | Long Run (`2,801 + 256`) |
|---|---:|---:|---:|
| Setup | 2.499 s | 2.615 s | 2.528 s |
| Time to first token | 2.704 s | 2.851 s | 19.618 s |
| Prefill | 175.54 tok/s (0.205 s) | 152.54 tok/s (0.236 s) | 163.90 tok/s (17.090 s) |
| Decode overall / steady | 33.48 / 36.03 tok/s | 33.16 / 35.97 tok/s | 25.12 / 25.82 tok/s |
| Token gap (p50 / p95 / max) | 26.9 / 31.9 / 66.6 ms | — | 37.9 / 42.9 / 85.0 ms |
| Prefill temp (avg / peak) | 73.7 / 76.0 °C | 64.0 / 64.0 °C | 93.6 / 97.0 °C |
| Decode temp (avg / peak) | 91.0 / 96.0 °C | 84.5 / 94.0 °C | 94.1 / 96.0 °C |
| Throttles (prefill / decode) | 0/s / 69.3/s (490 ms) | 0/s / 62.1/s (273 ms) | 73.7/s (3,099 ms) / 87.9/s (2,505 ms) |
| GPU clock (prefill / decode avg) | 817 / 959 MHz | 88 / 1,061 MHz | 1,072 / 904 MHz |
| Decode RAM BW (read / write / total) | 25.90 / 0.56 / 26.45 GB/s | 26.19 / 0.84 / 27.03 GB/s | 27.90 / 0.57 / 28.47 GB/s |
| Decode ch0 / ch1 RAM BW | 8.85 / 17.60 GB/s | 9.21 / 17.82 GB/s | 9.81 / 18.66 GB/s |
| Package power (prefill / decode) | — / 20.9 W | — / 20.7 W | 19.7 W / 19.4 W |
| GPU resident peak (decode) | 5,083 MiB | 5,083 MiB | 5,085 MiB |

---

## 5. Phase 4: Fused Kernels, Ping-Pong `act_buf`, Arena Packing & Dynamic KV (`256`-Page Sizing)

- **Pre-cleanup peak Q8_0 (`128` tokens, with trace instrumentation):** `44.74 tok/s` subsequent (`22.2 ms` median gap, `1,105 MHz` GPU avg, `90.1%` render busy).
- **Clean build `ctest` (3/3 passed in `7.66 s`):** `xe_q8_decode` (`2.99 s`), `xe_logits` (`2.98 s`), `xe_independent_prompts` (`1.69 s`).
- **Steady kernel profile (`15` prompt + `4` decode, tokens 3 & 4):** `20.44 ms` and `20.48 ms` GPU compute per token, **0 `quantize_q8_1` dispatches** (`XE_Q8_QKV` `3.47 ms`, `XE_Q8_SWIGLU` `5.33 ms`, `FLASH_ATTN_EXT` `1.12 ms`, `MUL_MAT_VEC(151936x1024)` `4.90 ms`).

### Short & Long Benchmarks (`256`-Page Sizing, `32K` Max)

| Run | Context Alloc / KV | Setup | Prefill | Decode Overall / Subseq | Token Gap (p50/p95/max) | Throttles (decode) | GPU Avg | RAM BW | GPU Peak |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Short Opt (`--check`, 15+128) | 256 / `f16/f16` 28 MiB | 0.933 s | 56.26 tok/s | 41.58 / 42.74 tok/s | 23.1 / 25.9 / 29.8 ms | 65.8/s (263 ms) | 1,131 MHz | 31.27 GB/s | 1,440 MiB |
| Short `--stock` (15+128) | 32,768 / `f16/q8_0` 2,744 MiB | 2.207 s | 91.58 tok/s | 26.26 / 26.27 tok/s | 38.9 / 40.8 / 41.5 ms | 77.9/s (564 ms) | 976 MHz | 18.53 GB/s | 3,640 MiB |
| Short `--kv q8 --check` (15+64) | 256 / `q8_0/q8_0` 14.9 MiB | 0.903 s | 59.67 tok/s | 39.80 / 41.77 tok/s | 23.7 / 27.9 / 29.4 ms | 49.2/s (124 ms) | 1,032 MHz | — | 1,432 MiB |
| Short `--kv mixed --check` (15+64) | 256 / `f16/q8_0` 21.4 MiB | 0.926 s | 62.14 tok/s | 41.27 / 43.69 tok/s | 22.9 / 24.1 / 24.4 ms | 54.3/s (113 ms) | 1,062 MHz | — | 1,436 MiB |
| Long Opt (2,012+128) | 2,304 / `q8_0/q8_0` 133.9 MiB | 0.950 s | 338.91 tok/s | 30.19 / 30.77 tok/s | 32.5 / 36.1 / 39.0 ms | 71.3/s (428 ms) | 879 MHz | 26.64 GB/s | 1,580 MiB |
| Long `--stock` (2,012+64) | 32,768 / `f16/q8_0` 2,744 MiB | 2.197 s | 153.29 tok/s | 10.21 / 10.21 tok/s | 95.4 / 117.9 / 121.3 ms | 0.0/s (pre 79.6/s) | 428 MHz | 10.01 GB/s | 3,642 MiB |

- **`--check` CPU logit cosines (`256` ctx):** `--kv auto/f16` `0.999844` & `0.999901`; `--kv q8` `0.999674` & `0.999844`; `--kv mixed` `0.999813` & `0.999892` (all matching CPU top tokens `38409` / `374`).
- **2K Q8 KV prefill optimization:** Enabling `xe_q8_prefill` + `dequant_q8_0` + `FA_COOPMAT1` raised 2K Q8 prefill from `151.7 tok/s` to **338.91 tok/s** (`2.23×`).

### Cool-Start Unthrottled Runs (`54 °C` Starting Package Temp, `15 + 64`)

- **Q8_0 (`256` alloc, `f16/f16 28 MiB`):** `0` throttles (`60.5 -> 90 °C`, `1,256 MHz` avg / `1,350 MHz` across steady tokens `1..63`), Setup `1.015 s`, prefill `59.12 tok/s`, decode **`41.59 tok/s` overall / `43.74 tok/s` subsequent** (`22.7/24.1/25.9 ms` gap; `1.309 s` GPU render busy for `62` tokens = `47.36 tok/s` GPU-only).
- **Q4_0 (`256` alloc, `f16/q8_0 21.4 MiB`):** `14` end-of-run throttles (`10.8/s`, `25 ms`, `1,136 MHz` avg), Setup `0.925 s`, prefill **`196.00 tok/s`**, decode **`48.75 tok/s` overall / `49.03 tok/s` subsequent** (`20.3/21.2/21.8 ms` gap, `549 MiB` GPU peak).

---

## 6. Phase 5: Default `10K` (`10,240`) Context, Dead-Code Cleanup & Server/Launcher Verification

Clean `Release` build after removing the legacy standalone prototype and unused helpers, with `minContext = 10240` (`10K` minimum default / `32,768` max):

- **`ctest` (`Release` clean build):** **3/3 passed (`9.50 s` total)** — `xe_q8_decode` (`3.61 s`), `xe_logits` (`3.65 s`), `xe_independent_prompts` (`2.24 s`).

| Run (`10K+` Default Context) | Context / KV | Setup | Prefill | Decode Overall / Subseq | Token Gap (p50/p95/max) | Throttles | GPU Avg | GPU Peak |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `--check --tokens 128` (`--kv auto`) | 10,240 / `f16/f16` 1,120 MiB | 1.357 s | 51.79 tok/s | 39.83 / 40.87 tok/s | 24.4 / 25.7 / 27.0 ms | 10.0/s (39 ms) | 1,209 MHz | 2,569 MiB |
| Post-cleanup `--check --tokens 64` | 10,240 / `f16/f16` 1,120 MiB | 1.399 s | 50.85 tok/s | 38.71 / 40.64 tok/s | 24.4 / 26.0 / 26.7 ms | 0.0/s (0 ms) | 1,097 MHz | 2,569 MiB |
| `--kv q8 --tokens 128` (`94` tok EOG) | 10,240 / `q8_0/q8_0` 595 MiB | 1.141 s | 54.91 tok/s | 40.14 / 41.48 tok/s | 23.8 / 24.6 / 26.2 ms | 2.2/s (5 ms) | 1,171 MHz | 2,050 MiB |
| `--kv q8 --check --tokens 64` | 10,240 / `q8_0/q8_0` 595 MiB | 1.138 s | 55.21 tok/s | 38.31 / 40.19 tok/s | 24.3 / 27.4 / 32.3 ms | 0.0/s (0 ms) | 1,097 MHz | 2,050 MiB |
| `--kv mixed --check --tokens 64` | 10,240 / `f16/q8_0` 857.5 MiB | 1.244 s | 51.24 tok/s | 38.58 / 40.52 tok/s | 24.4 / 26.3 / 30.7 ms | 0.0/s (0 ms) | 874 MHz | 2,311 MiB |
| `--tokens 12000` scaling test (`1` tok) | 12,032 / `q8_0/q8_0` 699.1 MiB | 1.187 s | 82.16 tok/s | — | — | 0.0/s (0 ms) | 450 MHz | 2,158 MiB |

- **10K `--check` cosines:** `--kv auto/f16` `0.999844` / `0.999901`; `--kv q8` `0.999674` / `0.999844`; `--kv mixed` `0.999813` / `0.999892`.
- **Launcher & OpenAI HTTP server (`tfactory serve` / `tfactory chat`):**
  - Installed at `~/.local/bin/tfactory`.
  - `tfactory chat --help` verified clean exit (`0`).
  - `tfactory serve --port 18090` verified `build/xe/libggml-vulkan.so.1` loaded in `/proc/<pid>/maps`, `n_slots = 1, n_ctx_slot = 10240, kv_unified = 'true'`.
  - HTTP `/v1/chat/completions` (`95` generated tokens on `"Explain gravity"`): **`131.15 tok/s`** prompt eval and **`37.09 tok/s`** decode under warm test sequence (`40.36 tok/s` measured earlier on `-np 1 -t 1 -tb 4` from cool start).

---

## 7. Phase 6: `Qwen3.5-0.8B` (`qwen35`) Hybrid Gated DeltaNet + CPU/GPU Batching

**Second Target Model:** `Qwen3.5-0.8B` (`784.52 MiB`, `772.85M` params, `qwen35` architecture: `1,024` hidden, `3,584` FFN, `24` main layers = `18` Gated DeltaNet linear-attention layers + `6` full-attention layers [`8` Q heads / `2` KV heads, `256` head dim], `248,320` tied vocab, `262,144` native context). Exported from local HF cache to `/home/mdhaarith/models/Qwen3.5-0.8B-Q8_0.gguf`.

### A. KV Cache & Custom Shader Optimization (`llama-bench -p 128 -n 64`, `1` thread)

| Variant | KV Format (`10K` MiB) | `pp128` (tok/s) | `tg64` (tok/s) | Speedup vs Stock |
|---|---|---:|---:|---:|
| Stock `llama.cpp` | `q8_0/q8_0` | 539.60 | 18.66 | baseline |
| Existing `XeVulkan` (`pre-qwen35`) | `q8_0/q8_0` | 596.60 | 29.63 | +58.8% |
| Existing `XeVulkan` (`pre-qwen35`) | `f16/f16` (120 MiB) | 677.47 | 30.68 | +64.4% |
| `Qwen3.5` Fusions (`xe_l2_norm`, `xe_gdn_norm_q8` + `SILU`, `xe_sigmoid_mul_q8`, `xe_ssm_gate`) | `f16/f16` (120 MiB) | 578.87–695.90 | **33.27–34.67** | **+78.3% to +85.8%** |
| Regression check (`Qwen3-0.6B`, final clean build) | `f16/f16` | **871.61 ± 109.81** | **43.20 ± 2.44** | — |

- **`f16/f16` KV default on `qwen35`:** With only `6` full-attention layers (`512` KV width), `f16/f16` uses **`120 MiB`** at `10,240` tokens (`384 MiB` at `32K`) and eliminates Hadamard rotations + `q8_0` KV dequant (`+156 tok/s` prefill over `q8_0/q8_0`).
- **Final `GGML_VK_PERF_LOGGER=1` decode profile (`26.11 ms` GPU step time):**
  - `XE_L2_NORM` (`RMS_NORM(128,16) + SCALE`): `36/36` (`2.86 us` avg, `103.0 us` total vs `515 us` unfused).
  - `XE_GDN_NORM` (`RMS_NORM(128,16) + MUL + SILU(z) + MUL + Q8_1_X4`): `18/18` (`4.88 us` avg, `87.8 us` total vs `~370 us` + `18` `SILU` + `18` `quantize_q8_1`).
  - `XE_SSM_GATE` (`ADD + SIGMOID + SOFTPLUS + MUL`): `18/18` (`3.06 us` avg, `55.0 us` total vs `224.3 us` unfused).
  - `SIGMOID_MUL` (`xe_sigmoid_mul_q8` emitting `Q8_1_X4`): `6/6` (`5.98 us` avg, `35.9 us` total).
  - **0 `quantize_q8_1` dispatches**, `0 SILU_MUL`, `0 SOFTPLUS_MUL`, `0 SIGMOID`.
  - Workgroup threshold `ne01 >= 8192` (`xe_q8_lmhead` `{8,1,1}` on `m=8192` `attn_qkv_gate` and `m=248320` LM head) beat `ne01 > 8192` (`34.06` vs `33.70 tok/s` `tg64`; `668.3` vs `613.0 tok/s` `pp128`).

### B. `tfactory` End-to-End `Qwen3.5-0.8B` (`10K` Context vs `--stock`)

| Run | Context / KV | Prefill | Decode Overall / Subseq | Token Gap (p50/p95/max) | Throttles | GPU Avg | RAM BW / Power |
|---|---|---:|---:|---:|---:|---:|---:|
| `tfactory` Optimized (`128` tok) | 10,240 / `f16/f16` 120 MiB | 69.85 tok/s | **33.00 / 33.92 tok/s** | 29.5 / 30.6 / 31.2 ms | 51.7/s (258 ms) | 1,114 MHz | 31.13 GB/s / 20.4 W |
| `tfactory --stock` (`128` tok) | 32,768 / `f16/f16` 384 MiB | 139.02 tok/s | 20.47 / 20.47 tok/s | 49.8 / 51.8 / 52.3 ms | 68.5/s (616 ms) | 909 MHz | 19.81 GB/s / 18.8 W |
| `Qwen3-0.6B` clean verify (`64` tok) | 10,240 / `f16/f16` 1,120 MiB | 67.02 tok/s | **38.43 / 40.50 tok/s** | 24.5 / 26.5 / 31.9 ms | 0.0/s (0 ms) | 961 MHz | — |

### C. CPU + GPU & Multi-Prompt Batching Experiments (`Qwen3.5-0.8B Q8_0`)

All CPU+GPU split configurations were benchmarked empirically against `100%` GPU execution and reverted when slower:

1. **Layer / Embedding Split (`llama-bench`, 4 CPU threads):**
   - `-ngl 99` (all GPU): `pp128 = 695.90 tok/s`, **`tg64 = 34.67 tok/s`**.
   - `-ngl 24` (`token_embd` on CPU): `pp128 = 668.15 tok/s`, `tg64 = 33.03 tok/s`.
   - `-ngl 0` (CPU only): `pp128 = 248.22 tok/s`, `pp512 = 443.59 tok/s`, `tg64 = 24.68 tok/s` (vs GPU `pp512 = 512.04 tok/s`).
2. **Intra-Op Concurrent LM-Head Split (GPU + 4-Thread AVX-512 VNNI on `248320×1024`, `tfactory --tokens 128`):**
   - Passing correctness check (`cosine 0.999744` prefill / `0.999594` decode), but waking 4 CPU cores for AVX-512 VNNI shared package power (`~19.7–20.5 W`) and DDR4 bandwidth with Iris Xe:
   - `0%` CPU (`100%` GPU): **`32.58 tok/s`** (`33.44` subseq, `1,064 MHz` GPU avg, `43.3/s` throttles, `30.86 GB/s` BW; `llama-bench` `34.06 tok/s`).
   - `5%` CPU + `95%` GPU: `31.78 tok/s` (`32.71` subseq, `920 MHz` GPU avg, `58.8/s` throttles, `30.74 GB/s` BW).
   - `10%` CPU + `90%` GPU: `29.03 tok/s` (`29.88` subseq, `875 MHz` GPU avg, `69.9/s` throttles, `28.98 GB/s` BW; `llama-bench` `32.96 tok/s`).
3. **Multi-Prompt Batching (`TokenBatch` on GPU vs Concurrent GPU+CPU Prompt Split):**
   - GPU `TokenBatch` unified (`2` prompts × 64): **`39.79 tok/s` aggregate** (`115.0 tok/s` prefill, `20.68 GB/s` BW).
   - GPU `TokenBatch` unified (`4` prompts × 64): **`55.12–61.16 tok/s` aggregate** (`190.1–191.2 tok/s` prefill, **`6.184 s` wall**, `886 MHz` GPU avg, `18.64 GB/s` BW, `68.4/s` throttles).
   - Concurrent `3` GPU + `1` CPU (`llama-cli -ngl 0 -t 4`): **`7.583 s` wall** (`gpu_wall=6.838 s` @ `40.15 tok/s` + CPU `14.4 tok/s`, GPU dropped to `728 MHz`, throttles doubled to `133.8/s`, RAM BW rose to `25.79 GB/s` from duplicate weight reads).
   - GPU `TokenBatch` unified (`8` prompts × 64): **`75.35 tok/s` aggregate** (`315.2 tok/s` prefill, `932 MHz` GPU avg, `15.36 GB/s` BW).

### D. Final Clean Build Verification (`Release`)

- **`ctest`:** **5/5 passed (`16.23 s` total)** — `xe_q8_decode` (`3.62 s`), `xe_logits` (`3.64 s`), `xe_independent_prompts` (`2.27 s`), `xe_qwen35_logits` (`4.42 s`, cosine `0.999744` / `0.999594`, CPU top `11751` / `248046`), `xe_qwen35_batch` (`2.27 s`).
- **`tfactory serve --model ~/models/Qwen3.5-0.8B-Q8_0.gguf --port 18091`:** Verified `build/xe/libggml-vulkan.so.1` loaded, `n_slots = 1, n_ctx_slot = 10240, kv_unified = 'true'`, valid `/v1/chat/completions` (`"Paris"`), clean teardown.

## Qwen3.5 recurrent Vulkan fusion on Iris Xe, 2026-12-13

Qwen3.5-0.8B-Q8_0, one sequence, 10,240 allocated context, 32,768 maximum, F16 K and V. Compared the previous TFactory Vulkan library with the updated build in A/B/B/A order. Each process loaded the same 106-token game-engine guide prompt and generated 128 tokens. Timing includes the first decode. Each backend reproduced its own output, but wording diverged between builds.

| Build | Prompt tok/s | Decode tok/s | Package peak °C | Package throttle events/s |
| --- | ---: | ---: | ---: | ---: |
| Previous A | 235.53 | 29.35 | 96 | 55.0 |
| Updated A | 244.17 | 31.90 | 96 | 51.2 |
| Updated B | 223.71 | 32.34 | 96 | 52.7 |
| Previous B | 247.69 | 29.23 | 96 | 62.1 |

The updated build averaged 32.12 tok/s versus 29.29 (+9.7%). Prefill averaged 233.94 versus 241.61 tok/s. Two runs each under variable thermal conditions cannot establish a prefill improvement. The comparison includes all shader changes. Set `TF_NO_RECURRENT_FUSION=1` to isolate the new recurrent fusions.

After tightening the attention view guard, Vulkan profiling still showed 18 XE_GDN_STATE and 18 XE_CONV_SILU dispatches per decode step. Direct writes remove a 1 MiB state copy per recurrent layer, or 18 MiB of copy payload per step. This is a logical copy size, not a measured DRAM traffic reduction.

A 512-token run of the final build reached 28.30 decode tok/s and 247.74 prompt tok/s. During decode the package averaged 91.1 °C and peaked at 96 °C, with 920 throttle events (50.9/s, 1,536 ms total). Average GPU clock was 846 MHz. Eight complete Thermwatch intervals averaged 26.94 GB/s reads, 1.02 GB/s writes and 18.7 W package power. Median, p95 and maximum steady token gaps were 30.0, 48.3 and 338.5 ms.

All six CTest cases passed. The 16-token recurrence test reached 0.999849 final CPU/Xe logit cosine. The temporary single-slot chat server returned Paris then Tokyo and reused 20 prompt tokens on the follow-up.

## Iris Xe fence waits and maximum fan, 2026-12-13

The optimized Intel UMA path blocks on the final Vulkan fence and skips the extra near-completion submission. Set `TF_XE_SPIN_WAIT=1` to restore the previous wait behavior. Optimized chat and serve default to zero worker polling unless polling flags are supplied. Telemetry records HP fan mode and the MMIO long-term package power limit where available. The application never writes these controls. The fan was set separately through HP WMI for this session.

Two runs of the same 106-token prompt generated identical 512-token output with F16 KV and 10,240 allocated context. Both recorded maximum mode, 4,352 RPM and a 13.5 W MMIO long-term setting throughout decode. The spin run came first, followed by 25 seconds idle and the blocking run.

| Wait | Prompt tok/s | Decode tok/s | CPU % | Mean/peak °C | Events/s | Throttled ms | p95 gap ms | RAM GB/s | Package W |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Spin | 254.07 | 31.34 | 63.05 | 93.08 / 97 | 61.69 | 2023 | 40.02 | 30.03 | 19.06 |
| Blocking | 246.65 | 31.57 | 21.51 | 93.45 / 96 | 66.97 | 1492 | 33.67 | 30.14 | 18.99 |

The paired run showed shorter total throttle duration and more frequent events. It does not establish lower mean temperatures or a sustained speed gain. A separate blocking run under power limiting reached 23.48 tok/s and 35.47 events/s. An experimental adaptive pause reached 22.62 tok/s and 3,980 ms throttled, so it was removed. All six tests and a two-turn HTTP chat with 20 cached tokens passed.

## Optional vocabulary restriction on Qwen3.5-0.8B Q8_0

`--fast-vocab N` is approximate. It retains IDs [0, N) and [247808, 248320), including the end-of-turn ID 248046. The optimized single-vector projection masks all omitted logits with negative infinity. Full-vocabulary input embeddings, Q8_0 weights and context capacity are unchanged. Multi-vector projections can still use the full vocabulary. The default remains full vocabulary. Rare terms, identifiers and multilingual text may degrade. Output differed from the full-vocabulary run.

Tested with the same 106-token game engine guide prompt, 512 output tokens, one sequence, F16 KV, 10,240 allocated context, 32,768 maximum. All rates are decode only.

| Mode | Prompt tok/s | Decode tok/s |
| --- | ---: | ---: |
| Previous full CLI | 246.65 | 31.57 |
| CLI, prefix 32768 | 246.16 | 43.98 |
| CLI, prefix 65536 under power limiting | 247.35 | 23.02 |
| HTTP, prefix 32768, request temperature 0, default sampler chain | 398.56 | 35.58 |
| HTTP, prefix 32768, temperature sampler only, temperature 0 | 394.64 | 40.69 |
| HTTP repeat with same settings | 389.28 | 40.90 |

The two temperature-only server runs returned byte-identical text. The CLI 32768 run averaged 92.7 °C, peaked at 96 °C and reported 71.6 package throttle events/s. Fan mode remained maximum while the tachometer reported 3840 RPM. Thermal conditions vary and these are individual runs. All seven tests passed, including retained-logit CPU comparisons, masked-logit checks and end-of-turn selection.

Run the measured HTTP configuration with:

```sh
tfactory serve --model ~/models/Qwen3.5-0.8B-Q8_0.gguf --fast-vocab 32768 --temp 0 --samplers temperature
```

Use `chat` in place of `serve` for terminal chat. Omit `--fast-vocab 32768` to restore all output IDs.

## Full-vocabulary verification with the built-in Qwen3.5 MTP layer

Use `tfactory chat --model ~/models/Qwen3.5-0.8B-Q8_0.gguf --draft-vocab 16384 --temp 0 --samplers temperature` or replace `chat` with `serve`. This requires a Qwen3.5 file with the additional MTP block. The installed GGUF has that block. This option selects draft-mtp and defaults to two proposals, configurable with `--spec-draft-n-max`. It cannot be combined with `--fast-vocab`. The default invocation stays unchanged.

Only the MTP projection takes the prefix and final 512 IDs. Vulkan tracing confirmed masked drafts, a full 248,320-row verification projection and an unrestricted single-token fallback. Two to four contiguous columns use specialized packed Q8_0 kernels for matrix projections, QKV and SwiGLU, sharing weight reads within one response. Set `TF_XE_NO_VERIFY_KERNELS=1` to disable the multi-column specialization for comparison. The target can select any token. Different floating-point reductions and sampling paths can still produce different text.

All eight tests passed. The new test compared each position in consecutive groups of 2, 3, 4 and 1 tokens to CPU logits. All ten top IDs matched and minimum cosine was 0.999271.

Single HTTP prompt, temperature 0, one slot, 106 prompt tokens. F16 KV unless indicated. Measurements use the server's generated-token rate. GPU clocks are sampled estimates and varied with power limits. Each row is one run, so small differences are inconclusive.

| Configuration | Generated | Decode tok/s | Prompt tok/s | Draft accepted | Mean GPU MHz |
| --- | ---: | ---: | ---: | ---: | ---: |
| 32768 draft prefix, one proposal | 128 | 38.67 | 256.3 | 53/74 | 1071 |
| 32768 draft prefix, two proposals | 128 | 40.19 | 264.3 | 65/122 | 1094 |
| 32768 draft prefix, three proposals | 128 | 38.06 | 259.2 | 71/168 | 953 |
| Full draft, two proposals | 128 | 33.66 | 264.0 | 68/116 | 1005 |
| N-gram lookup | 128 | 32.26 | 327.1 | — | 978 |
| GPU sampling | 128 | 23.97 | 307.0 | — | 739 |
| GPU sampling, restricted 32768 target | 128 | 31.89 | 280.6 | — | 630 |
| Restricted 16384 target | 128 | 34.47 | 333.8 | — | 721 |
| 16384 draft, Q8 KV | 128 | 40.50 | 27.9 | 66/119 | 1009 |
| 16384 draft, minimum probability 0.3 | 192 | 29.75 | 256.6 | 97/159 | 558 |
| 8192 draft | 192 | 36.39 | 254.1 | 91/199 | 800 |
| 4096 draft | 192 | 17.68 | 224.5 | 89/203 | 348 |
| 16384 draft | 512 | 34.78 | 252.1 | 258/506 | 826 |
| 32768 draft | 512 | 24.21 | 264.3 | 266/490 | 550 |
| Restricted 16384 target | 512 | 30.79 | 353.2 | — | 569 |

Coding HTTP prompt (59 tokens, single HTML Three.js task, temperature 0, one slot, F16 KV, fan at 4,352 RPM, 13.5 W MMIO long-term setting):

| Configuration | Generated | Decode tok/s | Prompt tok/s | Draft accepted | Mean GPU MHz |
| --- | ---: | ---: | ---: | ---: | ---: |
| Full target baseline | 512 | 31.88 | 232.34 | — | 1001 |
| 16384 draft, two proposals | 512 | 47.35 | 178.78 | 307/406 | 955 |
| 16384 draft, three proposals | 512 | 50.15 | 179.22 | 343/501 | 917 |
| 16384 draft, two proposals | 1024 | 40.46 | 178.45 | 601/843 | 833 |
| 16384 draft, three proposals | 1024 | 38.89 | 167.50 | 687/1002 | 697 |

Multi-column verify fusions (`MUL_MAT_ADD` for `n = 2..4`, `XE_GDN_NORM` on all 18 recurrent layers, `SIGMOID_MUL` for `n = 2..4`) + `top_k` ordered before `penalties` (`--samplers "top_k;...;penalties;temperature"` to avoid 248,320-entry CPU hash scans and break the `temp = 0` `baseMat39..62` repetition loop, same coding HTTP prompt, thinking off unless noted):

| Configuration | Generated | Decode tok/s | Prompt tok/s | Draft accepted | Mean GPU MHz |
| --- | ---: | ---: | ---: | ---: | ---: |
| 16384 draft, three proposals, temperature 0, temperature sampler only | 512 | 56.06 | 181.91 | 349/483 | — |
| 16384 draft, three proposals, `top_k=16` before `penalties` (`repeat=1.1`, `presence=0.4`), temperature 0 | 512 | 48.08 | 174.52 | 323/564 | — |
| 16384 draft, two proposals, `top_k=16` before `penalties` (`repeat=1.1`, `presence=0.4`), `temp=0.7`, `top_p=0.8` | 512 | 54.53 | 180.41 | 313/395 | — |
| 16384 draft, two proposals, `top_k=16` before `penalties` (`repeat=1.1`, `presence=0.4`), temp 0, thinking on | 1536 | 28.46 | 179.77 | 755/1558 | — |

GDN replay fusion (`XE_GDN_STATE` with `graph_optimize` pull eliminating 18 MiB state copies across all 18 layers), `xe_topk_shortlist` (`17`-workgroup draft shortlist `TOP_K`), `Q8_1` `sum_q * d` fix, `n = 1..8` multi-column verification support, and updated default `--spec-draft-n-max 3` for `--draft-vocab 16384` (all 8 CTests passed in 32.42 s; CLI `n_draft = 2/3/4/5` single-turn sweep at `temp=0`, 512 tokens, thinking off: `54.7 / 55.4 / 51.3 / 48.0 tok/s`):

| Configuration | Generated | Decode tok/s | Prompt tok/s | Draft accepted | Mean GPU MHz |
| --- | ---: | ---: | ---: | ---: | ---: |
| HTTP, 16384 draft, three proposals, `temp=0`, `samplers=temperature`, thinking off | 512 | 59.20 | 95.62 | 353/471 | — |
| HTTP, 16384 draft, three proposals, default chat (`temp=0.7`, `top_k=16;top_p=0.8;min_p;penalties;temperature`), thinking off | 512 | 58.00 | 91.24 | 341/509 | — |
| HTTP, 16384 draft, three proposals, default chat (`reasoning_budget_tokens=768`), thinking on | 1536 | 41.11 | — | 898/1909 | — |
