# slingshot_lab

Local, bounded greedy diagnostic harness for `xe_chat`.
See [run.py](run.py) and [xe_chat.cpp](xe_chat.cpp) for full behavior.
This README documents usage only and makes no deployment or GPU performance claims.

## Build and Expected Layout

From the repository root, `make -j1 -C slingshot_lab all test` builds the runner and runs offline tests. `make -j1 -C slingshot_lab shader` builds and checks the optional width-six shader. Both use the existing isolated lab:

- Binary: `~/.cache/q4xe/slingshot_lab_build/xe_chat`
- Backend libs: `~/.cache/q4xe/slingshot_llama/build/bin`
- Target shards: `~/models/qwen4-q2k/Qwen4-35B-A3B-Q2_K-0000{1,2,3}-of-00003.gguf` and `ple-Qwen4-35B-A3B-Q4_0.gguf`
- Draft model: `~/models/dflash2-qwen4/dflash2-qwen4-q8_0-attn.gguf`
- Prompts: `~/.cache/q4xe/p1/df2_chat_{ord1,ord2,ord3,ord4,code_nr}.txt`
- Shaders under `~/.cache/q4xe/deep/`: `q2_2d_nofm_r8_m4k4.spv`, `q3_grp_shx_k8.spv`, `q2_ver_shx_s16.spv`, `q2_vsm_r1s4.spv`, `q3_ver_v3.spv`, `q4_ver_v3_nt4.spv`, `q6_ver_v3.spv` (`--w6` swaps `Q4V` to `projection/q4_ver_v3_w6.spv`)

## Dry Preflight

`--bounded-load` selects the [private streaming loader](stream/README.md) after `python3 slingshot_lab/stream/build_stream.py`. It handles the three target shards in reads of up to 4 MiB. PLE and the draft are excluded from cache advice. Linux may retain pages despite the advice. This changes file reads only; Vulkan can still allocate its full weight buffer upfront. Default runs use the original library.

The original memory-mapped loader tripped the system memory pressure guard during startup. The direct-I/O candidate requests unbuffered reads for active weights while retaining lazy mappings for PLE. An accepted file open alone cannot establish physical I/O behavior. Check the loader progress, cgroup file and anonymous memory, swap rates and system PSI together. Each guard failure stops the suite pending review; retain its sentinel with the evidence before starting a corrected experiment.

Without `--run`, [run.py](run.py) verifies required files and runs `readiness()` without loading any model:

```bash
python3 slingshot_lab/run.py
```

Readiness checks that `suite.abort` is absent, `qwen4-gpu.service` (`--user`) is `inactive`, no competing lab workers (`deep_decode`, `dflash2_bench`, `ver_bench`, `xe_chat`) or resident `llama-server` (>128 MiB RSS) exist, `MemAvailable >= 16384` MiB, `MemFree >= 12288` MiB, finite `0 <= PSI mem some avg10 <= 100` (telemetry retained; experimental `< 1` cutoff removed), and `gpu_guard.GuardEvaluator().check_startup(...)` passes. The launcher also checks direct I/O opens on all model files. Exits `0` on pass or `99` with `BLOCKED: <reason>`.

The 12 GiB free RAM threshold is a conservative startup policy for this experiment. Linux includes reclaimable cache in `MemAvailable`; the first direct-I/O run began with only 1,226 MiB free and tripped the PSI guard during rapid shared-memory allocation. Below 3,072 MiB free during loading, the progress callback attempts to pace transfers at 600 MiB/s. This is a best-effort rate between callbacks, not a hard cap on driver allocations. The guard remains active throughout.

## Single Guarded Test

```bash
python3 slingshot_lab/run.py --run --prompt ord1 --width 1 --count 24
```

[run.py](run.py) strips inherited `DEEP_*`, `GGML_*`, `LLAMA_*`, `SLINGSHOT_*`, `LD_*`, and `VK_*` env vars, writes evidence under `~/.cache/q4xe/slingshot_lab_build/<prompt>-b<width>-<time_ns>` (mode `0700`, including `tokens.txt`), and executes `xe_chat` inside:

```text
systemd-run --user --scope --unit=slingshot-xe-lab \
  -p MemoryHigh=14G -p MemoryMax=15G -p MemorySwapMax=128M \
  python3 -B slingshot_lab/gpu_guard.py --max-sec 60 --min-mem-mb 2048 \
  --label chat --out-dir <out> --suite-abort-file ~/.cache/q4xe/slingshot_lab_build/suite.abort -- ...
```

## Paired Control vs External Gold Timing

- **Paired control** (`--width > 1` without `--gold`): [xe_chat.cpp](xe_chat.cpp) runs a serial greedy control pass on `ctx_tgt` with the same taps, rollback allocation, weights, and dispatch, prints `DF2_CONTROL`, clears target memory, then runs speculative prefill and decode. With `--adaptive`, `WidthPolicy` is initialized from `serial_ms / scored`. Gold is never fed to the draft model.
- **External gold** (`--gold <path>`): sets `DEEP_GOLD` and `DEEP_REQUIRE_GOLD=1`, validates `#hash=<hex>`, `#stop=length|eog`, token count, and prompt hash match, and skips the paired control pass. With `--adaptive`, `WidthPolicy` calibrates on the first 4 serial emissions (`rounds == 3`).
- `DF2_TIMING` reports `paired`, `adaptive`, and `start_to_first_or_stop_ms`. Any token or stop mismatch prints `DF2_DIVERGENCE` and exits `2`.

## Trace Extraction

[run.py](run.py) enables `DEEP_DFLASH_TRACE=1` and `DEEP_OUT_TOKS=<out>/tokens.txt`. Extract structured records from stderr:

- `DF2_META`: geometry, `prompt_hash`, load times, initial telemetry.
- `DF2_FLAGS`: active `DEEP_*`, `GGML_VK_*`, and `LLAMA_DFLASH*` variables.
- `DF2_CONTROL`: paired baseline (`visible`, `steps`, `gen_steps`, `decode_ms`, `stop`, `prefill_ms`).
- `DF2_TIMING`: `paired`, `adaptive`, `start_to_first_or_stop_ms`.
- `DF2_PREFILL`: flushed after candidate prefill with `n`, `tgt_ms`, `tgt_pps`, `dft_ms`, `comb_pps`.
- `DF2_PROGRESS`: flushed every 8 completed decode rounds with `rounds`, `visible`, `gen_steps`, `elapsed_ms`, and partial `decode_tps` (same accounting as `DF2_SUMMARY`).
- `DF2_WIDTH` / `DF2_ROUND`: per-round requested width, `noise_rows`, `verified`, `emitted`, `wall_ms`, and `d_ms`/`v_ms`/`a_ms`/`i_ms`.
- `DF2_DIVERGENCE`: first mismatch details on exit `2`.
- `DF2_SUMMARY`: `status` (`PASS`/`FAIL`/`UNTESTED`), `E`, `T_ms`, `deficit_40tps_ms`, `decode_tps`, phase totals, `gold_mis`, `gold_first`, final telemetry.
- `DF2_ACCPOS` / `DF2_REJHIST`: per-position accept rate and rejection histogram (speculative runs only).
- `tokens.txt`: `#hash=<hex> #stop=<length|eog>` header followed by generated token IDs.

## Flags

`run.py` CLI:

- `--run`: run guarded diagnostic (default: dry preflight only).
- `--prompt`: `ord1`, `ord2`, `ord3`, `ord4`, `code_nr` (default `ord1`).
- `--width`: `1..8` (default `1`; passes `max_draft = width - 1`).
- `--count`: `1..128` (default `24`).
- `--adaptive`: sets `SLINGSHOT_ADAPTIVE=1` (requires `width > 1`).
- `--qsa-rows`: opt-in `DEEP_QSA_ROWS=1` for native Vulkan `ggml_internal_top_k_rows` (requires `~/.cache/q4xe/deep/top_k_rows_{i32,f16,f32}.spv`; does not set `DEEP_QSA_MASK_OPT`).
- `--serial-diag`: retains original V3 serial diagnostic settings (`DEEP_SERIAL_DIAG=1`, `DEEP_TAP_MODE=attn_input`, `DEEP_RS_SEQ=7`; requires `width == 1`). Default `width == 1` omits serial feature capture and sets `DEEP_RS_SEQ=0`.
- `--w6`: uses `projection/q4_ver_v3_w6.spv` for `Q4V` (requires `width` `5` or `6`).
- `--gold <path>`: external serial token file.

Key `xe_chat.cpp` env vars:

- Enforced: `DEEP_STRICT=1`, `GGML_VK_MAX_NODES_PER_SUBMIT=100`; `DEEP_IGNORE_EOG`, `DEEP_TOKENS`, and `DEEP_NO_DRAFT` are rejected.
- Set by `run.py`: `DEEP_CTX=4096`, `DEEP_CHUNK=128`, `DEEP_RS_SEQ=7` (`0` for default `width == 1`), `DEEP_QUIET=1`, `DEEP_DFLASH_TRACE=1`, `DEEP_OUT_TOKS`, shader/tuning flags (`NORM`, `FAST3`, `VERIFY`, `PREFILL_NORM`, `GRP_ID`, `Q2_ROWS=32`, `Q3_ROWS=16`, `FA_FP32`, `GRP_VER`, `SMART_VER`, `MATCH_Q2GO`, `Q2V_HC`, `Q2V_SG=8`, `Q2V_SM_ROWS=1`, `Q2V_SM_SG=16`, `Q3V_SG=16`, `Q4V_ROWS=16`, `Q4V_SG=8`, `Q6V_SG=16`), `LLAMA_DFLASH2_SKIP_ANCHOR=1`, `SLINGSHOT_ISOLATED=1`, `SLINGSHOT_STREAM=1`. `--width 1 --serial-diag` adds `DEEP_SERIAL_DIAG=1`, `DEEP_TAP_MODE=attn_input`, and keeps `DEEP_RS_SEQ=7`.
- `xe_chat.cpp` uses runtime-dispatched AVX2 full-vocab argmax (`argmax.hpp`, exact scalar fallback for nonfinite vectors, no fast math) and skips per-chunk host `llama_synchronize` on no-logit intermediate chunks during genuine target-only prefill (keeping final sync and per-chunk sync for diagnostic/speculation). `DF2_SUMMARY` includes `prefill_pps`.
- Optional in `xe_chat.cpp`: `DEEP_THREADS` (`1`), `DEEP_THREADS_BATCH` (`4`), `DEEP_TOKEN_IDS`, `DEEP_DFLASH_PMIN` (`0.0`), `DEEP_DUMP_LOGITS`.

## Limits

- `run.py`: `--width 1..8`, `--count 1..128`, `MemoryHigh=14G`, `MemoryMax=15G`, `MemorySwapMax=128M`, `--max-sec 60`, `--min-mem-mb 2048`, startup `MemAvailable >= 16384` MiB.
- `xe_chat.cpp`: `count 1..22528`, `max_draft 0..7`, `DEEP_CTX <= 22528` (min `1024`), `DEEP_CHUNK <= 128`, `prompt + count + max_draft + 8 <= max_ctx`, `n_layer == 40`, `n_vocab == 248320`, draft `dflash.target_feature_tap == "attn_input"`, Vulkan device description containing `Iris`.

## Current Limitations

- Hardcoded local `~/.cache/q4xe` and `~/models/` paths, Qwen4 40-layer target, `attn_input` DFlash2 draft, and Intel Iris Xe Vulkan device.
- Single-sequence (`n_seq_max=1`), greedy-only, serialized behind `slingshot-xe-lab` and worker/service readiness checks.
- No build script is documented here; `xe_chat` must already exist at `~/.cache/q4xe/slingshot_lab_build/xe_chat`.
- No runtime execution, deployment, or GPU validation was performed while writing this file.
