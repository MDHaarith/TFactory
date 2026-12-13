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
