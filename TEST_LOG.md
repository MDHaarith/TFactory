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

## Qwen3.5 0.8B Q8_0 code-edit acceleration

Use `tfactory serve --model ~/models/Qwen3.5-0.8B-Q8_0.gguf --draft-lookup --temp 0 --samplers temperature` for the measured sampling configuration. The same option works in chat. Omit the sampler overrides to retain the usual repetition controls. Lookup is optional. The launcher selects llama.cpp ngram-simple with an eight-token match and up to 32 proposed tokens, then draft-mtp on misses. The MTP proposal prefix defaults to 16384 plus the final 512 IDs. The verifier retains the full vocabulary. Use `--spec-ngram-simple-size-n` and `--spec-ngram-simple-size-m` to override match and proposal lengths. In this llama.cpp build the proposal length must be at least the match length for lookup to work.

Single HTTP request per run, thinking disabled, 15,360 context, greedy decoding. The HTML edit prompt contained 616 tokens and requested changes to the title and background color. Both final runs produced 526 byte-identical output tokens, including an unrequested change to the visible heading. The edit was substantially a copy task. Timings exclude server startup.

| Mode | Decode tok/s | Prompt tok/s | Prompt + decode s | Draft accepted | Peak package °C |
| --- | ---: | ---: | ---: | ---: | ---: |
| Lookup + MTP | 94.02 | 423.90 | 7.04 | 493/580 | 96 |
| MTP only | 51.87 | 411.44 | 11.62 | 379/438 | 97 |

Earlier edit tests with 32, 64 and 96 proposed tokens measured 89.76, 66.10 and 60.37 tok/s respectively. GPU clocks varied. The fresh 512-token coding prompt measured 54.23 tok/s before the GPU shortlist change, 52.90 after it, and 32.87 with lookup during a later power-limited run at 504 MHz average. No general generation gain established. The shortlist kernel retains unchanged per-lane maxima and alternates shared-memory banks. All eight CTests passed, including CPU logit comparisons across 36 positions spanning widths 1–8.

## Full-vocabulary CPU sampling on Iris Xe

TFactory builds a private llama-common library alongside its Vulkan backend.
The AVX2 sampler scans all 248,320 target scores before passing either the
first maximum (temperature alone at zero) or a candidate subset to the
original top-k sampler. Top-k keeps ties and preserves token order. The
reference path handles grammar, bias, reasoning budgets and probability
requests. Set `TF_NO_FAST_SAMPLER=1` to disable the shortcut or
`TF_XE_TRACE=1` to print the first compacted candidate count.

Fresh single-request Qwen3.5-0.8B Q8_0 HTTP tests. Each generated 512 tokens
with thinking disabled. Each used three MTP proposals with `--draft-vocab
16384` unless indicated. No prompt lookup, prefix cache reuse or parallel
requests. Context is allocated capacity. The code prompt had 59 tokens and
the beginner game engine guide had 106. Rates exclude model loading and
report prefill separately. GPU clocks and package power limits varied
between runs, so the speed difference cannot be attributed to sampling alone.

| Task and sampling | Context | Generation tok/s | Prefill tok/s | Accepted drafts | Peak °C |
| --- | ---: | ---: | ---: | ---: | ---: |
| Code, original greedy | 15360 | 51.24 | 170.95 | 349/483 | 96 |
| Code, AVX2 greedy | 15360 | 60.41 | 173.92 | 349/483 | 97 |
| Code, AVX2 greedy | 32768 | 57.25 | 159.97 | 349/483 | 96 |
| Guide, AVX2 greedy | 32768 | 45.17 | 252.17 | 303/621 | 96 |
| Code, four proposals, AVX2 greedy | 32768 | 50.10 | 170.50 | 367/573 | 96 |
| Code, chat defaults, seed 42, power limited | 32768 | 29.29 | 171.30 | 342/506 | 96 |
| Code, chat defaults, seed 42, cooled | 32768 | 54.83 | 175.93 | 342/506 | 96 |
| Code, AVX2 greedy repeat | 32768 | 60.34 | 168.80 | 349/483 | 96 |

The three optimized three-proposal greedy code outputs matched the original
byte for byte. The two default chat code outputs also matched each other.
The GPU averaged 465 MHz during the hot chat run and 1062 MHz after cooling.
The four-proposal text differed starting at byte 1591. A separate 160-token
temperature 0.7 guide check without MTP matched byte for byte with the fast
sampler enabled and disabled (seed 42).

To use the 32K greedy configuration in chat, run
`tfactory chat --model ~/models/Qwen3.5-0.8B-Q8_0.gguf -c 32768 --draft-vocab 16384 --temp 0 --samplers temperature`.
This skips repetition penalties. Remove the last two options for regular chat.

## Paired Q8 projections and single-candidate MTP

Single fresh 59-token coding prompt, 512 generated tokens, Qwen3.5-0.8B
Q8_0, 32,768 context capacity, three draft tokens, 16,384 draft prefix,
no lookup, thinking disabled. The chat runs used seed 42 and temperature
0.7. Each retained configuration reproduced the corresponding earlier
greedy or chat output byte for byte. Timing varies with thermal conditions.

| Configuration | Generation tok/s | Prefill tok/s | Draft accepted | Mean GPU MHz | Peak °C |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original greedy, same session | 59.26 | 169.82 | 349/483 | 1173 | 97 |
| Paired projections, greedy | 59.47 | 120.72 | 349/483 | 1029 | 96 |
| Paired + top-1, greedy | 58.58 | 171.85 | 349/483 | 991 | 96 |
| Paired + top-1, greedy after cooling | 60.01 | 162.01 | 349/483 | 1043 | 97 |
| Paired + top-1, chat | 53.94 | 178.27 | 342/506 | 900 | 96 |
| Paired + top-1, chat after cooling | 57.00 | 174.70 | 342/506 | 1080 | 97 |

The paired GPU kernel bypasses the tile loop at width 1024. The MTP backend
selects a single candidate when drafting deterministically with no confidence
threshold. The target retains all 248,320 logits. Set `TF_XE_DRAFT_TOP10=1`
to restore ten backend candidates. Probabilistic and confidence-based drafts
retain the original ten. The earlier 32K greedy peak of 60.34 remains higher.
The cooled chat measurement rose from 54.83 to 57.00 with a small change in
mean GPU clock. More repeats would be needed to isolate the effect of code.

Discarded experiments included a single-subgroup row reduction (52.58 tok/s)
and an adaptive draft cutoff (59.52 greedy at 0.60, 59.42 chat at 0.35).
The adaptive cutoff changed the text, including repeated color entries.
An 8192 draft prefix gave 54.81 tok/s with 337 of 519 proposals accepted.


## 9. Iris Xe 32K Single-Prompt Qwen3.5-0.8B Q8_0 Optimization Pass (Full Vocab, `-np 1`)

### Changes Implemented
1. **GDN Recurrent Convolution & Store Fusion:**
   - Added [`xe_gdn_conv_silu_replay.comp`](xe_gdn_conv_silu_replay.comp) and `xe_prepare_conv_replay` / `xe_dispatch_conv_replay` in [`xe_decode.cpp`](xe_decode.cpp) / [`xe_decode.cmake`](xe_decode.cmake), fusing `CONCAT + CPY + TRANSPOSE + CONT + SSM_CONV + SILU` into a single pass across all 18 GDN layers.
   - Added [`xe_gdn_store.comp`](xe_gdn_store.comp) and `xe_dispatch_gdn_store` (`xe_decode.cpp`) to coalesce the four per-layer `cache_sp{k,v,gb}` `CPY` dispatches into one dispatch (`CPY` count reduced `72 -> 18` in verify graphs).
2. **Draft `PAD` Bypass & Target Backend-Sampling `PAD` + Argmax Optimization:**
   - Extended `xe_maybe_skip_draft_pad` / `xe_remap_draft_logits_src` (`xe_decode.cpp`) to skip `GGML_OP_PAD` when consumers are draft `TOP_K` (`<= 16`) or target `ARGMAX` + `GET_ROWS` (`-bs`), cutting target `PAD` (`~235 us -> 0` GPU work).
   - Added 2-stage multi-WG [`xe_argmax.comp`](xe_argmax.comp) (`256`-wide Stage 0 + Stage 1 with `required_subgroup_size = 32`), wired via `xe_dispatch_argmax` (`GGML_OP_ARGMAX`).
3. **Iris Xe `HSK=256, HSV=256, GQA=4` Flash-Attention Decode:**
   - Added [`xe_fa_decode_256.comp`](xe_fa_decode_256.comp) and [`xe_fa_reduce_256.comp`](xe_fa_reduce_256.comp) (`required_subgroup_size = 32`, `shQ` in SLM, `kv_rows` support for `kv_unified=true`, `split_k = 1` for `KV <= 256` and `8..64` for `KV > 256`).
4. **SLM Activation Caching in `xe_swiglu.comp`, `xe_q8.comp`, and `xe_qkv.comp`:**
   - Reduced [`xe_swiglu.comp`](xe_swiglu.comp) from `512` threads/WG (`32` subgroups) to `128` threads/WG (`8` subgroups, `4` rows/subgroup) with cooperative `smem_b` SLM caching for `N_COLS > 1` (`XE_Q8_SWIGLU` `n=4` verify dropped from `436.9 us -> 261.2-308.5 us`).
   - Added `constant_id`-sized `smem_b` SLM caching in [`xe_q8.comp`](xe_q8.comp) (`K_PAIRS != 0`, `stride_d <= 32768`: `m=8192` `n=4` dropped from `460.8 us -> 301.6-385.1 us`, while leaving `lm_head m=248320` streaming and `K_PAIRS=0` with 16B SLM) and [`xe_qkv.comp`](xe_qkv.comp).
5. **Deferred MTP Catch-up Fusion (`XeSampling.cmake`):**
   - Patched `common_speculative_impl_draft_mtp` in [`XeSampling.cmake`](XeSampling.cmake) to defer decode `process()` catch-up batches (`1..8` tokens) and fuse them with `DRAFT_0` (`[t_0..t_{m-1}, dp.id_last]`, `logits[m]=true`) while unmasking `ctx_dft` `h_nextn` extraction (`masked = false`), eliminating `ctx_dft` catch-up submissions (`prof_round`: `proc_catchup` `count=35 -> 1`). Toggleable via `TF_XE_NO_DEFER_CATCHUP=1`.

### Verified Results (`~/models/Qwen3.5-0.8B-Q8_0.gguf`, full `248,320` target vocab, `-c 32768 --draft-vocab 16384`, `-np 1`)

| Benchmark | Conditions | Sustained TPS | `tg_3s` Peak | PP (tok/s) | Accepted / Drafted | Mean GPU / Power / Peak Temp |
|---|---|---:|---:|---:|---:|---|
| Baseline `base_check` (`code08.sh`, `512` tok) | `52°C` start, `19.0W` | `65.11` | `71.91` | — | — | `1082 MHz`, `19.0W` |
| **Final `code08.sh` (`512` tok)** | `54°C` start, `19.0W` | **`66.15`** | **`73.84`** (`0-3s`) | `175.23` | `348/486` (`71.6%`) | `924 MHz` mean (`1150-1350 MHz` active), `19.0W`, `97.0°C` |
| **Final `code08.sh` (`256` tok, warm)** | `59°C` start, `13.5W` PL | **`70.47`** | **`72.28`** | `175.66` | `180/222` (`81.1%`) | `1117 MHz`, `13.5W`, `95.0°C` |
| **Final `code08.sh` (`1024` tok sustained)** | `56°C` start, `19.0->16.9W` | **`61.37`** | **`73.77`** (`0-3s`) | `167.02` | `687/1007` (`68.2%`) | `1071 MHz`, `16.875W` end, `97.0°C` |
| **Final `normalcode.sh` (`512` tok, `temp=0.7`)** | `54°C` start, `19.0W` | **`62.39`** | **`72.47`** (`0-3s`) | `175.84` | `341/509` (`67.0%`) | `989 MHz`, `19.0W`, `97.0°C` |
| Long-context `sweep08.py` (`9,241`-tok code prompt, `256` gen) | `66.6s` prefill, `13.5W` PL | `17.00` | `18.37` | `138.72` | `121/398` (`30.4%`) | `751 MHz`, `13.5W`, `86.0°C` |

- **Test Suite (`ctest --test-dir build --output-on-failure`):** `10/10` passed (`41.71s`, `xe_candidates` through `xe_qwen35_batch`).
- **Correctness / Parity:** Greedy 512-token output (`build/final_code512.out`, `1639` chars) is 100% byte-identical to baseline `build/base_check.out`; sampled `normalcode.sh` (`128` tok) and greedy `code08.sh` (`64` tok) verified byte-identical with deferred catch-up on vs `TF_XE_NO_DEFER_CATCHUP=1`.
- **Thermal / Power Note:** i5-1155G7 Iris Xe hits `95–97°C` within `~3s` under sustained 100% GPU decode, stepping PL1 down from `19.0W` to `13.5W–16.875W` (`~54.7–63.9 t/s` post-3s `tg_3s` vs `~72.5–73.8 t/s` initial 3s burst).

---

## 10. Iris Xe 32K Long-Context & Agentic Tool-Use Optimization Pass (`Qwen3.5-0.8B-Q8_0`, `-np 1`)

### Root Causes Profiled (`GGML_VK_PERF_LOGGER=1`, `3,480`-token prompt)
- Mesa ANV on Tiger Lake GT2 reports `matrix cores: none` (`coopmat_support = false`), disabling llama.cpp's `xe_fa_opt` and falling back to scalar `flash_attn.comp` (`disable_subgroups = true`, `Br = 8`, `shmem_staging = 0`, no GQA folding) at `12–29 GFLOPS/s` (`544.3 ms`/layer at `KV=3584`), causing `66–102 s` prefill that thermally saturated the laptop before decode.
- `xe_fa_decode_256.comp` (`SIMD32`) spilled registers for `N_TOK = 2..4` (`~70` scalar regs vs `32`-reg SIMD32 budget) and rejected compute-graph `q`/`dst` tensors when `offset % 16 != 0`.
- `xe_q8.comp` restricted `smem_b` SLM caching to `stride_d <= 32768`, forcing `lm_head` (`m=248320, n=3..4`) to stream `data_b` from global memory (`23–29 ms`).
- `XeSampling.cmake` `xe_flush_deferred()` could flush stale deferred tokens from a prior request after `slot.mem.seq_rm(0, -1)` cleared `ctx_dft` (`cache_prompt=false`), triggering an M-RoPE position mismatch (`HTTP 500`).

### Changes Implemented
1. **Custom Iris Xe `HSK=256, HSV=256, GQA=4` Prefill FlashAttention ([`xe_fa_prefill_256.comp`](xe_fa_prefill_256.comp)):**
   - Added `SIMD16`, `512`-thread (`BT = 8` tokens × `4` Q heads = `32` Q-rows sharing `shK`/`shV`, `BC = 16`, `f16vec4` Q*K, `exp2` via `LOG2E`, causal block skip via `subgroupAny`, 4-byte `q`/`dst` alignment via `q_base_f`/`dst_base_f`, and `split_k` fallback for `N = 5..79`). Toggleable via `TF_NO_XE_FA_256_PREFILL=1`.
2. **Spill-Free `SIMD16` Multi-Token FA256 Decode & 4B Alignment ([`xe_fa_decode_256.comp`](xe_fa_decode_256.comp), [`xe_fa_reduce_256.comp`](xe_fa_reduce_256.comp)):**
   - Switched `N_TOK = 2..4` in [`xe_fa_decode_256.comp`](xe_fa_decode_256.comp) to `SIMD16` (`1` `(qh, t)` pair per subgroup, `BC = 8`, `exp2` via `LOG2E`, `split_k <= 32`), and added `q_base_f`/`dst_base_f` 4-byte offset support across decode, prefill, and reduce ([`xe_decode.cpp`](xe_decode.cpp), [`xe_decode.cmake`](xe_decode.cmake)).
3. **Full-Vocab `lm_head` SLM Caching ([`xe_q8.comp`](xe_q8.comp)):**
   - Removed the `stride_d <= 32768` gate on `use_slm` for `N_COLS > 1` (while guarding `(p.fusion_flags & 0x200u) == 0u`), cutting `lm_head m=248320, n=4` from `29.00 ms` (`70.1 GFLOPS/s`) to `6.88 ms` (`295.6 GFLOPS/s`).
4. **Deferred-MTP Cache Reset Guard ([`XeSampling.cmake`](XeSampling.cmake)):**
   - Guarded `xe_flush_deferred()` and replay checks against `llama_memory_seq_pos_max(ctx_dft, 0) + 1 != xe_defer_toks[0].pos` so non-cached (`cache_prompt=false`) or prefix-invalidated requests cleanly discard stale deferred tokens.

### Measured Results (`~/models/Qwen3.5-0.8B-Q8_0.gguf`, full `248,320` vocab, `-c 32768 --draft-vocab 16384`, `13.5W` PL1)

| Benchmark | Conditions | Prompt (tok/s) | TTFT | Gen (tok/s) | Accepted / Drafted | Mean GPU / Peak Temp / Throttles |
|---|---|---:|---:|---:|---:|---|
| 3.5K Profile Baseline (`3,482+16`) | `GGML_VK_PERF_LOGGER=1` | `95.95–107.44` | `32.41–36.29 s` | `26.28` | `9/14` | `500–750 MHz`, `96–97°C` |
| **3.5K Profile Optimized (`3,480+16`)** | `GGML_VK_PERF_LOGGER=1` | **`377.54–379.36`** | **`9.17–9.22 s`** | **`41.25`** | `9/15` | `900–950 MHz`, `95°C` |
| 9.2K Fresh Baseline (`9,209+256`) | Hot (`392 MHz`), `13.5W` | `89.80` | `102.54 s` | `8.35` | `134/361` (`37.1%`) | `392 MHz`, `99.0°C`, `+2840` |
| **9.2K Fresh Optimized (`9,179+256`)** | Hot (`382 MHz`), `13.5W` | **`166.85`** | **`55.01 s`** | **`21.57`** | `143/334` (`42.8%`) | `382 MHz`, `96.0°C`, `+918` |
| **Short `code08.sh` (`512` tok greedy)** | `13.5W` PL1 | `175.57` | — | **`74.67`** | `354/470` (`75.3%`) | `982 MHz`, `96.0°C` |
| **Short `normalcode.sh` (`512` tok chat)** | `13.5W` PL1, `temp=0.7` | `166.59` | — | **`73.24`** | `357/459` (`77.8%`) | `983 MHz`, `95.0°C` |

**Shared-Prefix Multi-Turn Tool Use (`9.2K` Context + Tools, `cache_prompt=True`, `enable_thinking=False`):**

| Turn | State (`cache_n` / new `prompt_n`) | Prompt (tok/s) | TTFT | Gen (tok/s) | Accepted / Drafted | Mean GPU / Peak Temp / Throttles |
|---|---|---:|---:|---:|---:|---|
| Turn 1 | **Fresh** (`0` / `9,267`) | `213.76` | `43.35 s` | `48.34` (`57` tok) | `40/48` (`83.3%`) | `775 MHz`, `97.0°C`, `+1584` |
| Turn 2 | **Cached** (`9,263` / `1,067`) | `154.42` | `6.91 s` | `52.65` (`42` tok) | `30/33` (`90.9%`) | `838 MHz`, `87.0°C`, `+0` |
| Turn 3 | **Cached** (`10,326` / `141`) | `157.66` | `0.89 s` | `22.40` (`141` tok) | `74/198` (`37.4%`) | `406 MHz`, `88.0°C`, `+0` |
| Turn 4 | **Cached** (`10,463` / `181`) | `146.33` | `1.24 s` | `28.90` (`39` tok) | `22/51` (`43.1%`) | `421 MHz`, `86.0°C`, `+0` |

**Varied Offline Tool-Calling Suite (`10` Fresh Cases, `cache_prompt=False`, `7` Tool + `3` No-Tool):**
- **Accuracy:** `10/10` exact tool match, `10/10` full argument / no-tool validation pass (`get_weather`, `read_file`, `search_code`, `calculate`, `lookup_order`, `create_event`, `replace_text`, plus 3 no-tool / unavailable-tool cases).
- **Speed:** `mean_pp = 305.1 tok/s`, `mean_tps = 46.39 tok/s` (`52.68–68.76 tok/s` pre-throttle on cases 1–6; `12.48–41.30 tok/s` under `95–97°C` throttling on cases 7–10).

### Verification, Commands & Limitations
- **CTest (`ctest --test-dir build --output-on-failure`):** `10/10` passed (`38.72 s`).
- **CPU Parity:** `xe_qwen35_logits` cosines `0.999817` / `0.99969` (CPU top `11751`/`248046` match); `xe_qwen35_recurrence` cosines `0.999749` / `0.999714` / `0.999817` (CPU top `57044`/`52701`/`310` match). Note: `512`-token `code08.sh` / `normalcode.sh` prose diverges from earlier `build/final_code512.out` / `build/final_norm512.out` due to FP16 Q*K and `exp2` rounding differences while maintaining `0.9997+` CPU logit cosine.
- **Limitations:** i5-1155G7 remains thermally bounded at `13.5W` PL1 (`95–99°C`, GPU clocks stepping to `382–421 MHz` during sustained long-context decode); at `~30–39 GB/s` DDR4 bandwidth, full-vocab `248,320`-row `lm_head` + `791 MB` target verify weights bound sustained long-context decode once `FA256` and `lm_head` hit memory/ALU efficiency limits.
- **Usable Commands:**
  ```sh
  ./build/tfactory serve --model ~/models/Qwen3.5-0.8B-Q8_0.gguf -c 32768 --draft-vocab 16384 --temp 0 --samplers temperature
  ./build/tfactory chat --model ~/models/Qwen3.5-0.8B-Q8_0.gguf -c 32768 --draft-vocab 16384
  ctest --test-dir build --output-on-failure
  ```

---

## 11. Hydrogen Takeover Investigation, Power/Thermal Diagnosis, Parity Fixes & Story Profiling (`Qwen3.5-0.8B-Q8_0`)

### Power Limit & Thermwatch Investigation
- **Thermwatch is telemetry-only:** `thermwatch-helper.service` (`/usr/local/libexec/thermwatch-helper`, `ProtectSystem=strict`, `ReadWritePaths=/run/thermwatch /var/lib/thermwatch`, `thermwatch.cpp`, `telemetry.cpp`) only reads RAPL, IMC, NVMe SMART, and battery state into `/run/thermwatch/state.json`. It does not write power or frequency limits.
- The installed `cpu-cap.service` explicitly writes the 1.3 GHz CPU cap. The MMIO package limit was 13.5 W under the Performance, Balanced and Power Saver profiles. Thermald was active. The process or firmware that originally selected 13.5 W remains unconfirmed.

### Changes Implemented, Regressions Diagnosed & Reverted
1. **Kept CPU & GPU Changes ([`xe_decode.hpp`](xe_decode.hpp), [`xe_decode.cpp`](xe_decode.cpp), [`xe_decode.cmake`](xe_decode.cmake), [`xe_pack.hpp`](xe_pack.hpp), [`xe_q8.comp`](xe_q8.comp)):**
   - Vectorized `xe_hash_graph` with SSE4.2 4-lane `_mm_crc32_u64`, expanded `XE_GRAPH_CACHE_SIZE` to `8`, cached `sync_before` per graph step, and bypassed `ggml_vk_host_get` lock acquisition for device-local buffers.
   - Added 64B-aligned K=1024 split packing (`xe_pack_q8_rows_1024_aligned`) extended cleanly to `m=8192` (`ne[1] >= 8192`) alongside `lm_head`, and added `K_PAIRS=0` `k=2048` / `k=3584` dispatch paths (`xe_q8_k2048_n*`, `xe_q8_k3584_n*`).
2. **P0 Regression Fixed (`token 248320` abort in [`build/storychat.err`](build/storychat.err)):**
   - `xe_use_lm_align` (`>= 1024`) aligned `wq` (`4096x1024`) inside QKV triples while `wk/wv` (`512x1024`) and `xe_qkv.comp` used non-aligned layout, producing NaNs that triggered `xe_topk_shortlist.comp`'s `248320` sentinel. Raised threshold to `weight->ne[1] >= 8192` and guarded QKV triples explicitly in Pass 2 (`xe_prepare_weights`).
3. **Experimental Regressions Tested & Reverted:**
   - `K_PAIRS == 2` (`xe_head_al_n1..4`) regressed `lm_head` and `m=8192` by `+18–32%` in `GGML_VK_PERF_LOGGER=1` profiling (`10,418–12,276 us` vs `8,310–8,978 us` for `lm_head m=248320 n=4`), and was removed.
   - `256`-thread `r_iters=2` `xe_swiglu.comp` with split interleaved packing regressed `XE_Q8_SWIGLU` (`8,202–8,670 us` vs `6,729.5 us` baseline) and caused `normalcode.sh` sampled output divergence (`310/601` accepted vs `358/458`), so `xe_swiglu.comp` and `xe_pack_q8_interleaved` were reverted cleanly.

### Measured Results (`-c 32768 --draft-vocab 16384`, full `248,320` vocab, `temp=0.7`, `seed=42`)

| Benchmark | Notes | Prompt (tok/s) | Gen (tok/s) | Accepted / Drafted | Mean GPU / Power / Peak Temp |
|---|---|---:|---:|---:|---|
| Historical best `sw_256` (`normalcode.sh`, 512) | 19 W prior run | `186.43` | `88.10` | `358/458` (`3.34` tok/rnd) | `1138 MHz`, `19.0 W`, `95.0°C` |
| `hydro19` (`normalcode.sh`, 512) | Parent 19 W trial | `116.88` | `64.87` | `358/458` (`3.34` tok/rnd) | `942 MHz`, `19.0 W`, `96.0°C` |
| `base_h0` (`normalcode.sh`, 512) | Pre-edit `13.5 W` (`61°C` start) | `148.87` | `70.81` | `358/458` (`3.34` tok/rnd) | `967 MHz`, `13.5 W`, `96.0°C` |
| `prof_nc0` (`normalcode.sh`, `TF_XE_PROF=1`) | Pre-edit (`64°C` start) | `169.88` | `70.84` | `358/458` (`71.02` rnd TPS) | `1014 MHz`, `13.5 W`, `95.0°C` |
| `prof_nc1` (Phase A CPU edits, warm) | Post-compile warm | `168.25` | `68.86` (`77.86` 3s) | `358/458` (`DIFF_EXIT=0`) | `999 MHz`, `13.5 W`, `96.0°C` |
| `bench_b1_clean` (after final revert, heat-soaked) | `DIFF_EXIT=0` vs `hydro19.out` | `159.69` | `66.61` | `358/458` (`3.34` tok/rnd) | `1039 MHz`, `19.0 W`, `97.0°C` |
| `storyunaligned` (`chat_trace.py`, `hi` + 1000-tok story) | Parent opt-out replay (`13.5 W`) | — | `18.73` (`58.7s`) | `1.70 tok/rnd` (`592` rnd) | `488 MHz` (`last20s 337`), `pl1=385`, `14.46 W` |
| `story_n3` (`chat_trace.py`, current kept binary) | `--spec-draft-n-max 3` | `86.9` | **`20.63`** (`56.2s`) | `1.62 tok/rnd` (`623` rnd) | `705 MHz` (`last20s 468`), `pl1=203`, `15.78 W` |

- **Verification Status:** `ctest --test-dir build --output-on-failure` passed **10/10 (`42.75 s`)** after the `xe_use_lm_align >= 8192` + Pass 2 QKV guard fix (before reverting `K_PAIRS=2` and `xe_swiglu`); after the final `xe_swiglu`/`K_PAIRS=2` revert, `bench_b1_clean` matched `hydro19.out` byte-for-byte (`DIFF_EXIT=0`) and `story_n3` completed cleanly (CTest was not re-run after handoff of `main.cpp` and `build/` to parent).

### Key Bottlenecks & Unimplemented Next Opportunities Identified
1. **Graph cache.** The Vulkan optimization hook advances the graph epoch. In this llama.cpp checkout the scheduler reset and graph allocation in `llama-context.cpp` occur in the rebuild branch only. The timing totals do not establish a cache hit rate. Keep invalidation until direct hit counters and buffer lifetime tests justify changing it.
2. **Sustained `13.5 W` PL1 & Prose Acceptance Wall (`story_n3`):** After the initial `~26 s` RAPL window (`~19–21 W`, `94–96°C` thermal flag), sustained `13.5 W` PL1 drops GPU clocks from `916–1350 MHz` to `250–500 MHz` (`last20s = 468 MHz` at `78–80°C`). Fixed `--spec-draft-n-max 3` runs `3.00` draft passes/round (`1,872` calls, `2.53 s` CPU + `1.69 s` graph compute) despite `1.62 tok/rnd` prose acceptance; adaptive draft depth, `QKV`/`k=2048`/`k=3584` 64B pair-alignment, and reducing `10.1` submits/round remain key wins toward higher sustained TPS.


## Conversation mode on Iris Xe

Run `tfactory chat --conversation` for Qwen3.5-0.8B Q8_0, 32,768 context capacity, two probabilistically sampled MTP proposals, a 16,384-token draft prefix plus 512 tail IDs and full target verification. Temperature stays at 0.7. Explicit draft depth, draft sampler and context flags take precedence. Prompt lookup is incompatible. A different draft sampler consumes randomness differently, so fixed-seed output can change.

On AC with the 13.5 W MMIO limit, each fresh CLI session used seed 42, thinking off and a single conversation. After “hi”, the two substantive prompts were “Explain why the sky is blue in three sentences for a curious ten-year-old.” and “What changes at sunset? Give a short answer.” Each run started at 68°C. Runs used the order shown.

| Run | Greeting tok/s | Explanation tok/s | Follow-up tok/s |
|---|---:|---:|---:|
| Conversation 1 | 44.8 | 35.5 | 36.2 |
| Original 1 | 54.8 | 35.8 | 31.7 |
| Original 2 | 54.1 | 35.5 | 31.5 |
| Conversation 2 | 49.6 | 39.9 | 33.4 |

The four substantive per-turn rates averaged 33.6 tok/s originally and 36.25 tok/s with the preset (unweighted). There were factual errors in both modes. The greeting got slower. On “Generate me a 1000Tokens story” after “hi”, generation reached 20.6 tok/s originally and 21.0 tok/s with two probabilistic proposals. The latter session recorded PL1 in 185 of 264 samples including startup. A separate dinner question went from 32.5 to 38.2 tok/s. These are workload-specific results. The 60 tok/s conversational target is still open.

## Full-reply conversation retest

Qwen3.5-0.8B Q8_0, 32K capacity, full target vocabulary, temperature 0.7, single CLI conversation with thinking off and no prompt lookup. The 13.5 W MMIO limit was active in the four runs below. Each session started between 67 and 68 °C. Numbers are CLI generation rates over complete turns, excluding prefill and model loading. The three prompts follow one another in the same session.

```sh
printf '%s\n' 'I have a free evening and want to learn a new skill. What would you suggest? Keep it short.' 'What can I do with just a pencil and paper? Give me one exercise.' 'How will I know if I am improving?' /exit |
  TF_XE_PROF=1 build/tfactory chat --conversation --simple-io --seed 73 -n 160 --spec-draft-n-max 2
```

| Draft limit | First reply | Exercise | Follow-up | Tokens per verification round |
|---|---:|---:|---:|---:|
| 2 | 37.6 | 41.7 | 38.3 | 1.74 |
| 1 | 38.2 | 44.1 | 32.6 | 1.45 |
| 1 | 37.4 | 43.9 | 38.0 | 1.45 |
| 2 | 36.1 | 42.7 | 40.0 | 1.74 |

Mean per-turn rates were 39.4 tok/s at depth two and 39.03 tok/s at depth one. The difference is small relative to variability. The two depths produce different sampled text. Retained the original depth of two.

Increasing the draft vocabulary to 32,768 or 49,152, matching draft repetition penalties, varying depth according to probability, and changing Vulkan submission frequency gave no consistent advantage on the sky/sunset exchange. Stopping at a proposed end token changed later fixed-seed text, so that experiment was removed. The final build generated the same three replies as the starting build in that exchange. The two substantive final rates were 39.0 and 39.1 tok/s.

The one retained MTP change respects a positive per-request remaining draft budget before computing extra proposals. This only saves work near a token or context limit. There is no measured increase in steady-state conversation throughput from that change.

Final story replay (seed 42, “hi” then “Generate me a 1000Tokens story”, 1,000-token limit) measured 23.2 tok/s generation and 90.6 tok/s prompt processing. Peak package temperature was 96°C and 157 of 242 session samples reported PL1. Reply text matched the earlier 21.0 tok/s replay with timings removed. Both sessions made 1,108 draft calls, so the difference cannot be attributed to the budget optimization. All 13 CTests passed, including a three-token limit with a three-proposal maximum that issued just one draft call.

## Open-ended conversation, 13.5 W MMIO limit

The terminal-only conversation path now uses one CPU batch worker for both the target and MTP, disables idle polling for the draft and skips the empty warm-up evaluation. This defers some work to the first prompt. The server and original chat mode retain their prior settings. The model remains Qwen3.5-0.8B Q8_0, full target vocabulary, temperature 0.7 and 32K context capacity. No prompt lookup or parallel streams.

Reproduce with `python3 bench_chat.py build/open_new --seed 479 --seed 811`. To compare against prior settings use `python3 bench_chat.py build/open_old --seed 811 --seed 479 --warmup -tb 4 -tbd 4`. The CLI defaults for draft polling already follow the zero polling setting. Supply your own prompts with `--prompts FILE --seed 123` (one user message per line). Each case gets a new process and retains its own conversation between turns. Outputs, prompts and timing samples are saved locally in the specified directory.

| Seed and pass | Previous first / follow-up tok/s | Updated first / follow-up tok/s |
|---|---:|---:|
| 479 A | 47.0 / 15.0 | 45.2 / 39.9 |
| 811 A | 44.5 / 21.6 | 39.4 / 25.3 |
| 479 B | 46.4 / 37.1 | 47.8 / 29.9 |
| 811 B | 43.2 / 34.8 | 42.9 / 42.8 |

Two distinct conversations, two runs each, 192-token cap per turn. Timing lines excluded, answers matched byte for byte between settings. Equal-weight generation means across the eight turns were 36.20 and 39.15 tok/s. Follow-ups averaged 27.125 and 34.475, first replies 45.275 and 43.825. PL1 samples varied substantially across runs. Starting temperatures ranged from 66 to 68°C. With only two seeds and variable throttling the gain may not generalize. The earlier draft-temperature experiment was removed.

Separate short, naturally ended gift-advice conversation (seed 917, 1,024-token cap, no PL1 samples) ran at 46.0 / 41.9 tok/s before and 44.3 / 39.9 after. Both sessions took about 7.2 seconds including startup. Prompt processing on the first turn fell from 128.5 to 67.0 tok/s with deferred warm-up. The 60 tok/s goal remains unmet.

## Active pruning and profile search

On the Iris Xe, `tfactory rsi tune --rounds 2` tested relative activation thresholds 50 and 25 per mille on the 3,584-channel down projection. The dense CPU/Vulkan minimum logit cosine was 0.999540. The two pruned runs reached 0.995268 and 0.999532 with matching top tokens on the CPU reference probe. Both changed the first fixed-seed conversation's output hash, so neither proceeded to the second pair. No pruning profile was promoted. The GGUF is unchanged and active threshold remains zero. See [RSI.md](RSI.md) for rollback and provider usage.
