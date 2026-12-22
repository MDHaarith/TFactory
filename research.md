# TFactory Research & Experiment Report

**Last updated:** `2026-12-22`  
**Scope:** Full record of architecture work, shader sweeps, Kaggle jobs, speculative-decoding experiments, live-service debugging, failures, aborts, archived artifacts, and verified results across **Qwen3-0.6B**, **Qwen3.5-0.8B**, and **Qwen4-35B-A3B (`Q2_K`)** on Intel Iris Xe.  
**Prior thread covered:** [Check the Session running QWEN 4 from opencode](t3-thread://v2/36aa9947-3fe9-4a10-b217-137f37c1d8df/2c06e94e-69b0-4751-b55a-a51135fe4cef) (runs `1`–`136`, continuing stopped OpenCode session `ses_d7084ab2fffeRGyX92f14gWrfh` / `witty-moon`).  
**Companion docs:** [TEST_LOG.md](TEST_LOG.md) · [RSI.md](RSI.md) · [QWEN4_PERFORMANCE_PLAN.md](QWEN4_PERFORMANCE_PLAN.md) · [QWEN4_LAB_RESULTS.md](QWEN4_LAB_RESULTS.md) · [QWEN4_MOONSHOT_ANALYSIS.md](QWEN4_MOONSHOT_ANALYSIS.md) · [QWEN4_MOBIINFER_PLAN.md](QWEN4_MOBIINFER_PLAN.md) · [PROJECT_INTER_DIMENSIONAL_SLINGSHOT.md](PROJECT_INTER_DIMENSIONAL_SLINGSHOT.md) · [archived/README.md](archived/README.md) · [archived/MANIFEST.tsv](archived/MANIFEST.tsv) · [archived/reports/chat_audit_2c06e94e.md](archived/reports/chat_audit_2c06e94e.md) · [archived/reports/raw_logs_audit_20261222.md](archived/reports/raw_logs_audit_20261222.md)

---

## 1. Executive Summary

| Track / Model | Target Goal | Best Verified Result | Status |
|---|---|---|---|
| **Qwen3-0.6B** (`Q4_0` / `Q8_0`, `10K` ctx) | Fast local Iris Xe decode | `Q8_0`: **`40.14` / `41.48` tok/s** subseq (`10K`, `q8_0/q8_0`); `43.74` subseq (`256` ctx cool); `Q4_0`: **`48.75` / `49.03` tok/s** (`256` ctx cool) | Working baseline |
| **Qwen3.5-0.8B** (`Q8_0`, `32K` ctx, full `248,320` vocab) | `60` tok/s conversational | Code greedy: **`74.67` tok/s** (`code08.sh`); code chat (`temp=0.7`): **`73.24` tok/s** (`normalcode.sh`); HTML edit (lookup+MTP): **`94.02` tok/s**; open-ended conversation (`13.5 W`): **`39.15` tok/s** mean; 1K story: **`23.2` tok/s** | Code goal met; **60 TPS chat OPEN** |
| **Qwen4-35B-A3B `Q2_K`** (`ord1`, greedy, `4K` ctx, `slingshot_lab`) | Sustained **`40` visible TPS** through `20K` ctx | **`16.93 TPS` `PASS`** (`17.84 TPS` @ `r=8`, `E=2.556`, `T_ms=150.93`, `gold_mis=0`, `0` hangs; `29.44 TPS` peak single round; serial improved `10.96 → 12.52 TPS`; prefill `23.67 → 46.04 PPS` peak) | **`40 TPS` OPEN** (`deficit_40tps_ms = 87.04 ms`) |
| **Qwen4-35B-A3B `Q2_K`** (`qwen4-gpu.service` live chat) | Stable coherent local chat | Service upgraded via [20-slingshot.conf](/home/mdhaarith/.config/systemd/user/qwen4-gpu.service.d/20-slingshot.conf): `6.83 → 9.45–14.13 TPS` (`temperature=0`), **but stopped after uncovering a real Vulkan GPU numerical corruption bug** vs CPU (`-ngl 0`) | **BLOCKED / OPEN BISECT** |

---

## 2. Hardware, Memory & Storage Envelope (Measured)

| Resource | Specification / Measured Limit | Notes |
|---|---|---|
| **CPU** | Intel Core i5-1155G7 (Tiger Lake, 4C / 8T, AVX-512 VNNI) | `cpu-cap.service` caps CPU at 1.3 GHz when installed; shared package power with iGPU |
| **GPU** | Intel Iris Xe Graphics (TGL GT2, 80 EUs, `rps_max/boost = 1350 MHz`) | **No matrix cores** (`coopmat_support = false` under Mesa ANV); integer dot products supported |
| **RAM** | `23,660 MiB` DDR4-3200 (`8 GB SK Hynix + 16 GB Micron`, asymmetric dual-channel) | Theoretical peak **`51.2 GB/s`** on first 16 GB; raw `bw.comp` streaming ceiling `32.25 GB/s` @ 1100 MHz; sustained `q4_ver_v4` hits **`40.9 GB/s` med / `44.1 GB/s` min** (`78%–86%` of wire peak) |
| **Power / Thermal** | Observed PL1: `19.0 W` (32 s tau) on Dec 21–22 runs; `13.5 W` MMIO limit in earlier Qwen3.5/Qwen4 runs | Hits `95–97°C` within seconds at 100% GPU load; drops GPU clocks to `260–500 MHz` under `13.5 W` PL1 |
| **NVMe (`WD Green SN350 500GB`)** | Cold random expert reads (`336–440 KiB`, `O_DIRECT`): `0.32 GB/s` (1T), `0.86 GB/s` (4T), **`1.24 GB/s` (8T)**; buffered `pread`: `1.97 GB/s` (8T) | **~20×–32× slower** than DDR4-3200; full-miss `B=4` round (`~990 MB`) takes **`799 ms`** (`O_DIRECT` 8T) vs ~`25 ms` DDR4 |
| **Qwen4 `Q2_K` shard breakdown** | `_exps` MoE tensors: **`10.859 GiB`** (`11.66 GB`, `88.7%`); dense backbone: `0.838 GiB`; `lm_head`: `0.389 GiB`; `token_embd`: `0.155 GiB` | Total active shards 1–3: **`12.241 GiB`** (+ lazy `ple-Qwen4-35B-A3B-Q4_0.gguf` `11 GiB` on disk, not loaded into RAM) |
| **Physical DDR4 floor (`B=4`)** | ~`2.3–2.6 GB` active weights read per `B=4` verify pass | `~58–66 ms` raw floor at `40 GB/s`; **40 TPS requires `T ≤ 25 × E`** (`≤ 100 ms` total at `E=4`) |

---

## 3. Chronological Work Log (Dec 13 – Dec 22, 2026)

### Phase A — TFactory Qwen3-0.6B & Qwen3.5-0.8B (Dec 13 – Dec 19; details in [TEST_LOG.md](TEST_LOG.md))
- Built custom packed `Q8_0` Iris Xe Vulkan kernels (`xe_q8.comp`, `xe_qkv.comp`, `xe_swiglu.comp`, `xe_rms_q8.comp`), dynamic `256`-page KV sizing, `10K` default context, and `tfactory serve/chat` launcher.
- Added `Qwen3.5-0.8B` hybrid Gated DeltaNet fusions (`xe_l2_norm.comp`, `xe_gdn_norm_q8.comp`, `xe_sigmoid_mul_q8.comp`, `xe_ssm_gate.comp`, `xe_gdn.comp`, `xe_gdn_conv_silu_replay.comp`, `xe_gdn_store.comp`), 2-stage `xe_argmax.comp`, `HSK=256 / GQA=4` FlashAttention (`xe_fa_decode_256.comp`, `xe_fa_prefill_256.comp`, `xe_fa_reduce_256.comp`), `lm_head` SLM caching, draft `PAD` bypass, `xe_topk_shortlist.comp`, AVX2 full-vocab CPU sampler, and deferred MTP catch-up fusion (`XeSampling.cmake`).
- Verified `Qwen3.5-0.8B` tool-calling suite: **`10/10` exact tool match & argument pass** (`mean_pp=305.1`, `mean_tps=46.39`).
- Tested bounded single-parameter activation pruning controller ([rsi.py](rsi.py), [RSI.md](RSI.md)): neither threshold `50` nor `25` per mille promoted because both changed fixed-seed conversation outputs (`active` remains `0`).
- Ran Kaggle `10,000`-config pruning sweep ([kaggle_pruning/](kaggle_pruning/)): completed **`10,000/10,000`** in `282.9 s` (`4,505` screen-eligible, `1,171` pass `4/4` holdout top-1; best `early=14, late=53`, `0.41%` blocks pruned). Not promoted locally.
- Attempted Kaggle `20,000`-config RSI sweep (now archived at [archived/kaggle_rsi20k/](archived/kaggle_rsi20k/)): **failed with CUDA OOM** (`894 MiB` on `14.56 GiB` T4, `0` rows).
- Built `ui/architecture/` (`TFactory · Architecture Explorer`) and `validation/qwen4-parity.cpp` + `validation/qwen4-speed.py` for Qwen4 bring-up.
- **Reverted Qwen3.5 regressions:** `K_PAIRS=2` (`+18–32%` slower `lm_head`/`m=8192`), `256`-thread `r_iters=2` `xe_swiglu` + split interleaved packing (`8,202–8,670 us` vs `6,729.5 us` + output divergence), adaptive CPU pause (`22.62 TPS`, `3,980 ms` throttled), adaptive MTP cutoff, single-subgroup row reduction (`52.58 TPS`), and CPU+GPU intra-op LM-head split (`32.58` GPU-only vs `31.78` @ 5% CPU vs `29.03` @ 10% CPU due to shared power/DDR4).

### Phase B — Qwen4-35B-A3B `Q2_K` Rescue & First Wave of Custom Xe Kernels (Dec 20, chat runs 1–47)
- Picked up stopped OpenCode session `ses_d7084ab2fffeRGyX92f14gWrfh` (`witty-moon`), which had died with HTTP `429` (`opencode/deepseek-v4.1-flash-free`) while inspecting `TF_XE_QWEN4_EXPERTS=1`.
- **Three root causes found immediately:**
  1. Stock `mul_mat_vecq_funcs.glsl` used 2-byte `data_a_packed16` loads for 110-byte `Q3_K` blocks (and 210-byte `Q6_K`), dragging `Q3_K` to `4.5–7.0 GB/s` (`21–40 GFLOPS/s`, ~`43 ms/tok`).
  2. `ggml_vk_should_use_mmvq` disabled `Q8_1` MMVQ for `k < 2048` on Intel Xe1, forcing routed/shared down (`Q3_K, k=512`) and HC up (`Q2_K, k=256`) onto the slow float-activation path.
  3. Missing SLM `Q8_1` caching (`SHX=1`) and duplicate `qs`/`ql` reads capped stock `Q4_K`/`Q2_K`/`Q6_K` at `15–24 GB/s`.
- Landed 11 custom aligned-`uvec4` + `SHX=1` kernels + fixed `DEEP_Q2ID` guard in `xe_qwen4.cmake` (`11/11` `disp=YES`, `relL2 = 7.3e-8 – 2.3e-7`, `cos = 1.00000000`) + fixed `TF_XE_QWEN4_EXPERTS` assertion crash + wired pure-SIMD16 fused router+top-8 (`rtk_win.spv`, `id_ok=1, maxerr=2.98e-08`).
- `task-483` (`1,784`-tok teacher-forced eval, `tf_eval_big.txt`): proved earlier `+5.94%` 128-tok shift was noise — `nh` `PPL=14.1864` (`5.453 TPS`, `8.24 TPS/GHz`), `mmvq` `13.4786` (`5.209`), **`fast2` `13.6023` (`+0.74σ` vs `mmvq`, `8.068 TPS @ 583 MHz = 13.84 TPS/GHz`)**, **`fast3` `13.7317` (`+1.40σ`, `14.97 TPS/GHz`)**. `steady_fast3_sub512` hit `11.564 TPS` burst (`11.91 TPS/GHz`); `dd_prose_serial` hit `11.791 TPS`.
- `task-564` checkpointing win (`copy_p w4`): `full` (`69.2 MB`, `107.53 ms`, `10.831 TPS`) → `reuse` (`47.53 ms`, `11.688`) → `partial` (`15.98 ms`, `11.976`) → **`device` (`756 B`, `6.56 ms`, `12.645 TPS`)**, `4/4` forced rejections exact. `ver_copy_w7_dev` reached `17.684 TPS`.
- Grouped MoE prefill breakthrough (`parity_grp.cpp`: `q2_b64 cos=0.999987820`, `q3_b64 cos=0.999987595`, `deep_norm_m cos=1.000000000`; `q3 SHX=1 TK=8`: `59.67 → 67.77 TPS`, `TK=16` spilled `36.05`): `q2_grp_tk8 + q3_grp_shx_k8` hit `70.15–70.27 TPS` (vs stock `bn=64` `48.27`/`27.14`), `copy_p` `4.84 → 8.66` output TPS (`1.79×`); `q2_2d_r8_m4k4` hit `75.39 TPS` (`q2_K` `2,249.6 → 1,455.3 ms`); **`q2_2d_nofm_r8_m4k4` (`FACTOR_M=0`) hit `83.91 PPS`** (`6,101.5 ms`, beating `FACTOR_M=1` `82.25/79.98`).
- First `5K` (`ctx=8192`: `113.0 s`, `45.31 PPS`, `10.5–11.4 TPS`) and `10K` (`ctx=12288`: `301.5 s`, `8.88 TPS`) populated contexts (`13.7 GiB` RAM, `0 B` swap). Native rollback (`llama_memory_seq_rm`) measured **`0.015–0.032 ms`** (`>200×` faster than `device`, `>3,500×` vs `full`).
- **Phase 1 ceiling (`task-948`, `B=1..8`, `n=512`)**: prose `B=1` `85.70 ms` (`11.67`), `B=3` `171.83` (`17.46`), `B=5` `220.99` (`22.63`), `B=6` `243.97` (`24.59`), `B=8` `291.94 ms` (**`27.40` ideal TPS even with free 100% drafts**); code `B=8` `303.91 ms` (`26.32`).
- **Phase 3 LES offline routing trace (`task-980`, `nr_prose`, `512` tok, 40L, past-only)**: distinct experts `B=1` `7.8/256`, `B=3` `15.2` (`1.55×`), `B=5` `20.7` (`1.89×`), `B=6` `23.0` (`2.04×`), `B=8` `27.2` (`2.30×`), `B=64` `80.1` (`6.25×`), `B=512` `171.0` (`23.41×`); online `prev+lag1 Q=4` only `31.6%` hit / `63.2%` prec (`107.0` useful vs `62.4` wasted `MiB/tok`).
- `task-938` isolated `next=51393 → 78` shift (`cos=0.94469, maxd=4.368`) on `copy_p.txt` specifically to `DEEP_PREFILL_NORM=1` (`-108.5 ms`), while `DEEP_RS_SEQ=7` was bit-identical (`cos=1.000000000`).
- Burst decode jumped **`7.65 → 10.58 → 11.79 TPS`**, PL1-throttled sustained decode jumped **`5.19 → 7.90 → 8.07 TPS`**.
- Archived checkpoints under `~/.cache/q4xe/archive/`: `ver3_20261220_2139`, `grp_70tps_20261220`, `grp_75tps_20261220`, `grp_84pps_20261220`.

### Phase C — Correctness Audit, Layer-Diff Root Cause, Long Context & Safety Supervisor (Dec 21, chat runs 48–109)
- Audited `guard_s1..s32` under [PROJECT_INTER_DIMENSIONAL_SLINGSHOT.md](PROJECT_INTER_DIMENSIONAL_SLINGSHOT.md): initial audit found **`24 FAIL`, `20 UNTESTED`, `0 PASS`** among 44 guarded live summaries, and the unguarded record run reached `97°C` (`17.1%` thermal samples).
- **Exact root cause of `pos=512` (`680 → 4265`) and `pos=526` (`11540 → 3136`) mismatches:** Layer-by-layer diff (`cmp_layers`) showed Layers 0–2 and Layer 3 inputs matched to `rel <= 4.3e-7` (`maxd = 0.00000`, `indexer_top_k-3 diff = 0/192`), then **`node_666` (`FLASH_ATTN_EXT`) spiked `10,000×` to `rel = 1.09e-3` (`maxd = 0.00443`)** because stock Vulkan `FA_SCALAR` (`disable_subgroups=true`) used `block_rows=1, block_cols=64` for `n_rows=1` vs `block_rows=8, block_cols=32` for `n_rows=8` with `f16` accumulation. Wired **`DEEP_FA_F32ACC=1` + `DEEP_FA_BC32=1`** (`DEEP_FA_FP32=1`), which dropped `ffn_moe_out-3` error **`1.191e-2 → 3.259e-7`** (`+0.8%` prefill, `-2.3%` decode: `10.05 → 9.82 TPS`), leaving only `linear_attn_out-8` `5.37e-5` (`cos=0.9959`).
- Astra caught and corrected `smart_b8.log` (`30.95 TPS` claim → `3.88 TPS` failed run with `41/48` zero-accept rounds); Helium fixed `verify.hpp` `total_gold` bounds bug & `RouteTrace` numbering, built `nr_16k.txt` (`83,958` words).
- **`task-1919` A/B/B/A (`B=8`, `n=512`, `0` mis):** rejected `q6_ver_pack.spv` (`DEEP_PACK_Q6=1`: `315.2 vs 295.8 ms`, `+6.6%`, `+417 MiB` device buffer); verified `DEEP_DEV_ARGMAX=1` exact (`0` mismatches on 64 positions, `-6 ms` median).
- **`task-1927` `10,240`-token (`10,190+50`) `turn2` reuse:** cold `352,165.2 ms` (`7.04 TPS`) vs warm **`2,292.5 ms`** (**`153.6×` faster TTFT**, `325.8 MiB` state, `8.73 TPS`).
- **PR `#33695` `attn_input` breakthrough (`task-2059`):** isolated `slingshot_llama` runtime **doubled code `E` (`2.646 → 5.292`, `p1: 68.8% → 95.8%`, `p2: 50.0% → 87.5%`, `p4: 10.4% → 58.3%`, `a7: 0% → 29.2%`, `chat_code_nr` `13.71 TPS` FAIL `58/69`)** with zero training (`chat_math_nr` `E=3.432`, `9.54 TPS`).
- **`task-2059` stability incident & fix:** 3 `i915 rcs0` preemption-timeout GPU hangs (`15:11:34` 5K QSA, `15:18:30` 15K, `15:32:20` 20K; `7,500 ms` timeout, `2,500 ms` heartbeat, `1 ms` timeslice) occurred while `GGML_VK_MAX_NODES_PER_SUBMIT` was overridden from default `100 → 512`. Restoring `100` (`DEEP_CHUNK=128`) eliminated hangs and ran `8.8%` faster (`1110.5 vs 1218.1 ms`). `task-2299` proved `eq_no_q4v_B5` (`pos=518→15, 543→653`) is deterministic FP32 rounding, not a GPU race.
- `task-2715` isolated old **`xe_topk_moe.spv`** as causing `pos=512, 513, 518` regressions (replaced later by `topk_moe_1r16.spv`). Initial `Q4_0` draft quantization fell off `Q8_0` Xe kernels (`prefill_dft_ms: 56.5 → 232.5 ms`, `inject_ms: 204.1 → 1289.2 ms`); native `I32 d2t` in `dflash2.cpp` cut `splits: 4 → 2` and `draft_ms: 1489.0 → 1199.2 ms` (`-19.5%`).
- `q4_ver_v4.comp` promoted (`0.000e+00`, `0` spills, `691K → 377K` cyc, `1.34×` on `M=12288 K=2048 B=4`: `673.1 → 504.0 us`, `21.03 → 28.09 GB/s`); `q6_ver_v4.comp` (`-14.4%` cyc, fixed `sw_idx=4`) trailed `q6_ver_v3` median (`14.77 vs 14.32 ms` target; `1.56 vs 1.49 ms` / `36.94 GB/s` draft).
- Implemented native `DEEP_QSA_ROWS=1` (`top_k_rows_{i32,f16,f32}.spv`), keeping `15K` populated serial needle working (`guard_s25_longctx/needle_15k_qsa.output.log`: **`25.83` fresh PPS, `7.77` serial TPS, `mis=0, fb=0`**, partial needle retrieval). `5K` cold took `141.006 s` vs `1.855 s` restored (`5,070` cached + `50` fresh). `20K` allocation succeeded (`ctx_20k_alloc.log`) but only ingested `512` tokens.
- Built [slingshot_lab/](slingshot_lab/) (with 10+4 delegated Helium subagents): strict [gpu_guard.py](slingshot_lab/gpu_guard.py) (start `≤80°C`, stop `≥95°C`, 6× thermal throttle, 3× `≥16 MiB/s` sustained swap, PSI/cgroup events), [run.py](slingshot_lab/run.py), [xe_chat.cpp](slingshot_lab/xe_chat.cpp), AVX2 [argmax.hpp](slingshot_lab/argmax.hpp) (`4.07×` faster: `84.0 → 20.6 ms` / 100 reps), [policy.hpp](slingshot_lab/policy.hpp), [analysis/s2a_analyze.py](slingshot_lab/analysis/s2a_analyze.py), [projection/](slingshot_lab/projection/) (`q3_short`, `q4_ver_v3_w6`), and [stream/](slingshot_lab/stream/) (opt-in `4 MiB` `O_DIRECT` + `mincore()` + `POSIX_FADV_DONTNEED` chunked shard streaming fixing Btrfs `compress=zstd` caching where `RWF_DONTCACHE` returns `EOPNOTSUPP`, after `12.5 GiB` shmem alloc tripped the old `1%` PSI cutoff at `1.71%`; experimental `1%` PSI cutoff removed). First strict-guard `ord1-b1` pass: **`11.74 TPS`, `35.33 PPS`, `0.21 ms/tok` AVX2 argmax, `0` hangs**.

### Phase D — Draft Compression, Tiny Drafts (v1–v3), `Q4_K` DFlash2 & MoE SLM Shaders (Dec 21–22, chat runs 110–127)
- Verified `32K` OASST1-calibrated `I32 d2t` cut `draft_ms` by **`-35%`** at matched PL1 load (`guard_s14`).
- Quantized DFlash2 from `Q8_0` (`464 MB`) → `Q4_K` attn (`352 MB`, `prof-b4-new`: `ffn_gate/up` `6.95 → 2.84 ms` = `2.45×`, `attn_q/out` `2.85 → 1.11 ms` = `2.57×`, draft GPU `19.63 → 15.53 ms`) → `Q4_K` full (`342 MB`, `DEEP_Q4V_WIDE_K=1`) → **`Q4_K` all** incl. `32K` head (`340.55 MB` decimal / `325 MiB`).
- Trained 3 lightweight CPU-side drafts on Kaggle (`OASST1` tree-disjoint, `213.5K` val tokens): `XEDRAFT1` (CPU + 2× T4), `XEDRAFT2` (16K vocab, int8 `wout`, 2× T4), `XEDRAFT3` (32K vocab, 2L RoPE transformer, int8, 2× T4 → `BEST_CPU_DRAFT.bin`). See §5 table.
- Built [expert_cache/expert_cache.hpp](slingshot_lab/expert_cache/expert_cache.hpp) (standalone C++17 `ExpertLRUCache` with 4096B-aligned pool + async prefetch pool for the `10.859 GiB` `_exps` tensors; NOT wired into `run.py` fast path because NVMe is `20×–32×` slower than DDR4).
- Landed zero-spill MoE SLM kernels (`q2_slm_r16_m2_fm0`, `q3_slm_r16_m2`, `topk_moe_1r16`) using deterministic `spv_stats.cpp` + `grp_check.cpp`.

### Phase E — Kaggle DFlash2 `Q2_K`-Alignment Runs (v2–v5), Live `ord1-b4` Shootout & Promotion (Dec 22, chat runs 124–132)
- Debugged Kaggle `slingshot-qwen4-dflash2-dual-t4` (2× T4) through v2 (`libcuda.so` CMake error) → v3 (`use_mmap` compile error) → v4 (`fp16` NaN overflow + wrong `hc_stream_mean` tap) → **v5 (`COMPLETE & VALID`, `bfloat16`, `attn_input`, `120,138` exact `Q2_K` tokens, `tap_max_abs=16.23, nan=0, inf=0, clamped=0`)**.
- Built pure-Python stdlib+`ctypes` GGUF converter [convert_df2_to_gguf.py](slingshot_lab/kaggle_dflash2_t4/convert_df2_to_gguf.py); converted all 3 v5 checkpoints + `incoai/Qwen4-35B-A3B-DFlash2` (`calib32k I32 d2t`, `Q4_K` head, `causal=1`).
- Freed `~41.5 GiB` page cache via `posix_fadvise(POSIX_FADV_DONTNEED)` (no sudo, no apps killed) so strict `MemFree ≥ 12,288 MiB` passed.
- Isolated **`Q2V_8K=1` / `Q2V_512=1`** as causing a `0.10`-logit near-tie flip at index 11 (`14204` vs `6557`); removed them from [run.py](slingshot_lab/run.py).
- Ran full apples-to-apples `ord1-b4` shootout (`s7_gold_ord1_24.txt`, strict `gpu_guard.py`): **`dflash2-qwen4-q4k-all-calib32k-i32.gguf` won at `16.93 TPS` `PASS` (`17.84 @ r=8`, `E=2.556`, `gold_mis=0`)** and was promoted to `BEST_GPU_DRAFT.gguf` (ahead of `v5-5l-q4kqat` at `16.15`, `incoai` at `15.65`, and `v5-5l-q2kffn-qat` at `15.54`).

### Phase F — Live `qwen4-gpu.service` Chat Upgrade & Vulkan Numerical Corruption Bisect (Dec 22, chat runs 133–136)
- Started [qwen4-gpu.service](/home/mdhaarith/.config/systemd/user/qwen4-gpu.service): old config used Dec 15 `llama-server` + Dec 19 `TFactory/build/xe/libggml-vulkan.so` with **no `DEEP_*` shaders, no `DEEP_FA_FP32=1`, no DFlash2, `14G/15G` cap** → `6.83 TPS` and degenerated into gibberish even at `temp=0`.
- Added drop-in [20-slingshot.conf](/home/mdhaarith/.config/systemd/user/qwen4-gpu.service.d/20-slingshot.conf) (`slingshot_llama`, `deepbuild/xe`, zero-spill `DEEP_*` stack + `DEEP_FA_FP32=1`, `BEST_GPU_DRAFT.gguf` `n_max=3`, `-ctxcp 4 --cache-ram 512`, `MemoryHigh=16G / MemoryMax=17G`):
  - Capital of France: `7.24 → 14.13 TPS` (`22.05 PPS` prefill, `4/9` accepted).
  - Lighthouse story: `6.83` (gibberish) → `9.45 TPS` (`28.13 PPS`, coherent).
  - Refrigerator 100-tok: `12.07 TPS` (`28.54 PPS`, coherent, `50/144` accepted).
  - Fresh Lena rain 100-word: `12.12 TPS` (`29.9 PPS`, coherent).
  - Live client logs (tasks `177`, `284`, `391`) dropped to `7.82–8.21 TPS` (`mean acc len = 1.55–1.60`) and reproduced severe quote-loop degeneration (`" ¿" " her" " she" " " ...`); note that the client also sent back prior garbled history (`task.n_tokens=340`, `temp=1.0, repeat_penalty=1.0`).
- **Critical finding on fresh `temp=0` `photosynthesis` prompt:**
  - **CPU (`-ngl 0`, `temp=0`):** clean, accurate textbook prose (`"Photosynthesis is the process by which plants convert light into chemical energy. It occurs in two main stages..."`) — proves **the `Q2_K` weights are healthy**.
  - **GPU (both Dec 19 and Dec 22 `libggml-vulkan.so`, `temp=0`):** broken grammar (`"the chlorophyll demonstrates the light as two an form of energy... And now that plant uses the carbon it has just looked at"`).
  - **Partial bisect (`task-542`):** `deepbuild/xe` with ALL custom `DEEP_*` shaders and `dflash2` **OFF** (only `DEEP_FA_FP32=1`) gave the **exact same clean opening** as CPU, though stock Vulkan still drifted around token ~55.
  - **`task-549` (2-case bisect: SAFE Vulkan vs all-`DEEP_*` no-`dflash2`) was interrupted** by user (`cancel akl clear ram`), leaving `qwen4-gpu.service` stopped (`inactive (dead)`). **This bisect remains OPEN.**

---

## 4. Iris Xe Shader & Kernel Engineering Results

### A. Kept Zero-Spill Winning Kernels (wired in [slingshot_lab/run.py](slingshot_lab/run.py))

| Shader | Role / Hook | vs Prior | IGC `Ins` | IGC `Cyc` | Spills / Scratch | Parity | Microbench / Live Gain |
|---|---|---|---:|---:|---:|---:|---:|
| `q2_slm_r16_m2_fm0.spv` | `DEEP_Q2GRP` (`Q2_ROWS=32, sg=8`) | `q2_2d_nofm_r8_m4k4` | `1,834 → 1,092` (**-40.5%**) | `752,382 → 524,860` (**-30.2%**) | `0 / 0 B` | `0.000e+00` | `grp_bench` `406.1 → 288.9 us` (**-28.9%**, min `204.4 us`) |
| `q3_slm_r16_m2.spv` | `DEEP_Q3GRP` (`Q3_ROWS=32, sg=8`) | `q3_2d_r32_m2k4` | `2,052 → 1,310` (**-36.2%**) | `979,192 → 832,392` (**-15.0%**) | `0 / 0 B` | `0.000e+00` | `grp_bench` `395.5 → 357.3 us` (**-9.7%**) |
| `topk_moe_1r16.spv` | `DEEP_TOPK_MOE` (`sg=16`, `Regs=93`) | Upstream `topk_moe_256` (`sg=32`) | `3,441 → 461` (**-86.6%**) | `96,733 → 29,184` (**-69.8%**) | **`139 → 0` / `2,048 → 0 B`** | `3.02e-08`, `id_bad=0` | `topk_bench` `115.52 → 34.27 us` (min `31.09`; vs `fast16` `38.33 us`, `40×: 1.53 → 1.37 ms`; **`3.37×`** vs upstream) |
| `q4_ver_v4.spv` | `DEEP_Q4V` (`ROWS=16, sg=8, WIDE_K=1`) | Stock `Q4_K` / `v3` | — | — | `0` | `0.000e+00` | **`40.9 GB/s` med / `44.1 GB/s` min** on `32768×2048` |
| `q3_ver_v3.spv` | `DEEP_Q3V` (`sg=16, r16`) | Stock `data_a_packed16` | — | — | `0` | verified | Beat `sg=8` (`304.9 vs 356.7 us` on `2048×4096`; `65.6 vs 81.5 us` on `2048×512`) |
| `q3_vsm_v4_r4s4.spv` | `DEEP_Q3V_SM` (`ROWS=4, sg=8`) | `r8s2` | — | — | `0` | verified | **`-19.9%`** norm in `prof-b4-new` (`3.61 → 2.89 ms`) |
| `q2_ver_shx2_r8.spv` | `DEEP_Q2V` (`ROWS=8, sg=8`) | `q2_ver_shx_s16` | — | — | `0 / 0 B` | `bad=0` | `M=64, 512, 2048, 8192` |
| `q2_vsm_v4_r8s4.spv` | `DEEP_Q2V_SM` (`ROWS=8, sg=8`) | `q2_vsm_r1s4` | — | — | `0` | `bad=0` | Active in `run.py` |
| `q2_ver_k256_r32.spv` | `DEEP_Q2V_K256` (`ROWS=32, sg=8`, `B≤4`) | Generic `Q2_K` | — | — | `0` | verified | Active for `width ≤ 4` |
| `q6_ver_v3.spv` | `DEEP_Q6V` (`sg=16`) | Stock `Q6_K` | — | — | `0` | verified | `30.3 GB/s` class; widened for `32K/64K` `d2t` |
| `q4_ver_v3_w6.spv` | Optional `--w6` (`slingshot_lab/projection/`) | `MAX_NT=4` V3 | — | — | *offline only* | Bit-exact Python sim | Reduces `B=5/6` weight passes `2 → 1`; **unbenchmarked on GPU** |
| `q3_short.spv` | Optional `--q3-short` (`slingshot_lab/projection/`) | — | — | — | *offline only* | `1,216` outputs bit-exact | **Unbenchmarked on live GPU** |

### B. Discarded / Regressed Shader Experiments (Do Not Re-Enable Without New Evidence)

| Experiment | Outcome | Why Rejected |
|---|---|---|
| `q2_moe_swiglu` (interleaved gate+up) | `14.8 GB/s` vs `26.9 GB/s` (`q2id_win`) | Interleaving broke occupancy/bandwidth despite `maxerr=1.67e-06` |
| `REUSE=2/4` (`q4_reuse`, etc.) | `679–803 us` vs `452 us` (`31.3 → 17.6–20.9 GB/s`) | Jumping across rows broke coalescing and raised register pressure across Q4_K/Q6_K/Q2_K |
| `q4_ver_v5` (zero-SLM, zero-barrier) | `2,225 us` vs `989.6 us` (**`2.25×` slower**) | Global activation reads starved Iris Xe L1/L3 weight read queue |
| `q4_ver_b2` (2-block-amortized SLM) | `603–653 vs 599 us` (`12288×2048`), `384 vs 317` (`6144×2048`), `364 vs 323` (`2048×6144`) | Tied/lost to `q4_ver_v4` |
| `q4_ver_t8` (`TPR=8, ROWS=8`) | `722 vs 601`, `412 vs 316`, `454 vs 324 us` | Slower across all shapes (`maxrel=7.69e-07`) |
| `q3_ver_v4` (1-block `uvec4` SLM) | `307.1 vs 303.4 us` (`2048×4096`), `105.3 vs 68.3 us` (`2048×512`) | Fewer cycles (`629K` vs `1.74M`) but halved barrier amortization |
| `q6_ver_pack.spv` (`DEEP_PACK_Q6=1`) | `315.2 vs 295.8 ms` (`+6.6%`) + `417 MiB` device buffer | Regressed `B=8` `vtime` A/B/B/A (`task-1919`) |
| `q4_v2` / `q6_v2` (wide GRF) | `42.4 → 77.3–152.2 ms`, `28.9 → 65.7–160.7 ms` | Hit Intel GRF register-spill cliff |
| `q6_ver_v4.comp` | `14.77 vs 14.32 ms` target; `1.56 vs 1.49 ms` draft | `-14.4%` cyc but trailed `q6_ver_v3` median |
| `xe_topk_moe.spv` (old v4) | Failed `pos=512, 513, 518` (`bis_v3_plus_tmoe`) | Isolated regression (`task-2715`); replaced by `topk_moe_1r16.spv` |
| `TK=16` (`q3_grouped_id.comp`) | `36.05 TPS` vs `67.77 TPS` (`TK=8`) | Register spills (`task-772`) |
| `q2_2d_fm_r16_m4k4` (`FACTOR_M=1`) | Reverted to `nofm` (`Q2_ROWS=32`) | Regressed in prior A/B comparisons (`82.25/79.98 vs 83.65/83.91 PPS`) |
| **`Q2V_8K=1` / `Q2V_512=1`** | Caused `index=11` flip (`14204` @ `21.885` vs `6557` @ `21.783`) | Disabling them restored exact match to `s7_gold_ord1_24.txt` past index 11 through 15 |
| `xe_head_al_n1..4` (`K_PAIRS=2`, Qwen3.5) | `+18–32%` slower (`10,418–12,276 us` vs `8,310–8,978 us`) | Regressed `lm_head` and `m=8192` |
| `256`-thread `r_iters=2` `xe_swiglu` (Qwen3.5) | `8,202–8,670 us` vs `6,729.5 us` + output divergence | `310/601` accepted vs `358/458` |
| `DEEP_WY_GDN` / aggressive `FA8` / packed `Q6` | Disabled / kept off | Preemption hangs (`nr15k_fa8`) or accuracy/speed regressions |

---

## 5. Kaggle Experiments & Draft Models

### A. Tiny CPU-Side Drafts (`OASST1` tree-disjoint val, `213.5K` tokens)

| Draft | Source / Hardware | Format & Size | AVX2 Speed | `top1` (all / known) | `p≥0.5` cov / prec | `p≥0.8` cov / prec | Status |
|---|---|---:|---:|---:|---:|---:|---|
| `XEDRAFT1` CPU | `kaggle_draft/` | `MLP f32`, `2.33 MB`, 4K | `0.179 ms` | `0.151 / 0.182` | `7.56% / 65.5%` | `2.35% / 85.4%` | Valid |
| `XEDRAFT1` T4 | `kaggle_draft_t4/` (2× T4, `105.7 s`) | `MLP f32`, `2.33 MB`, 4K | `0.179 ms` | `0.175 / 0.211` | `10.50% / 65.3%` | `3.27% / 84.7%` | Valid (`ord1-b4`: `12.58 TPS`, `E=1.045`) |
| `XEDRAFT2` T4 | `kaggle_draft_v2/` (2× T4, `503.9 s`) | `MLP i8`, `7.87 MB`, 16K | `0.99 ms` | `0.241 / 0.258` | `14.45% / 66.9%` | `4.45% / 86.6%` | Valid (`+0.00015` nats i8, `10/10` parity `2.44e-06`) |
| **`XEDRAFT3` T4** | `kaggle_draft_v3/` (2× T4, `1,095.1 s`) | `2L RoPE i8`, `10.39 MB`, 32K | `4.09 ms` (`~3.4 ms` inc) | **`0.302 / 0.310`** | **`22.34% / 67.7%`** | **`8.06% / 86.1%`** | **`BEST_CPU_DRAFT.bin`** |

### B. Kaggle DFlash2 `Q2_K`-Alignment Pipeline (`mdhaarith/slingshot-qwen4-dflash2-dual-t4`, 2× T4)

| Version | Outcome | Exact Finding / Metrics |
|---|---|---|
| v2 | **FAILED** (build) | `CUDA::cuda_driver` CMake link token missed Kaggle's `libcuda.so*` path |
| v3 | **FAILED** (compile, `2214 s`) | `dump_q2k_taps.cpp:69`: `'struct llama_model_params' has no member named 'use_mmap'` (replaced by `LLAMA_LOAD_MODE_MMAP`). Also compiled 97 unneeded `fattn-*.cu` files (`-DGGML_CUDA_FA=OFF` fixed in v4). Log: [kaggle_df2_v3_compile_error.log](archived/reports/kaggle_df2_v3_compile_error.log) |
| v4 | **FAILED** (invalid weights) | Pipeline extracted `100,032` taps (`530.9 s`), **but**: (1) `torch.float16` overflowed `65,504` → `loss=nan` everywhere and zero-shot `E_b4=1.0`; (2) `dump_q2k_taps.cpp` omitted `llama_set_embeddings_layer_inp_attn(ctx, true)`, extracting `hc_stream_mean` instead of `attn_input`. All converted v4 GGUFs deleted; safetensors archived. Summary: [kaggle_df2_v4_nan_summary.txt](archived/reports/kaggle_df2_v4_nan_summary.txt) |
| **v5** | **COMPLETE & VALID** | `torch.bfloat16`, `TAP_MODE=attn_input ok=1`, `TAP_STATS max_abs=16.23 nan=0 inf=0 clamped=0`, **`120,138` exact `Q2_K` tokens** (`625.3 s`), fail-fast guards passed. Summary: [kaggle_df2_v5_summary.txt](archived/reports/kaggle_df2_v5_summary.txt) |

**Kaggle v5 held-out `Q2_K` validation (`192` OASST1 tree-disjoint windows, quantized eval):**

| Model | Layers / FFN | `E_b4_unary` (`p1/p2/p3`) | `E_b4_sel` (`p1/p2/p3/p4`) | `E_b8_sel` |
|---|---|---:|---:|---:|
| `RadixArk` zero-shot (`Q4_K`, causal) | `5L / Q4_K` | `1.755` (`0.479 / 0.318 / 0.208`) | `1.776` (`0.474 / 0.318 / 0.177 / 0.104`) | `1.849` |
| **`incoai` zero-shot (`Q4_K`, causal)** | `5L / Q4_K` | `1.734` (`0.464 / 0.318 / 0.203`) | **`1.833`** (`0.505 / 0.328 / 0.198 / 0.120`) | **`1.906`** |
| `5L_q2kalign_q4kqat` (`600` steps, `4.84→4.02`) | `5L / Q4_K` | `1.776` (`0.495 / 0.333 / 0.250`) | `1.787` (`0.495 / 0.339 / 0.193 / 0.146`) | `1.844` |
| `5L_q2kalign_q2kffn_qat` (`400` steps, `2.68→2.54`) | `5L / Q2_K` | `1.781` (`0.495 / 0.339 / 0.240`) | `1.797` (`0.495 / 0.339 / 0.182 / 0.135`) | `1.865` |
| `3L_distill_q4kqat` (`600` steps, `6.96→4.82`) | `3L / Q4_K` | `1.537` (`0.417 / 0.240 / 0.156`) | `1.641` (`0.464 / 0.281 / 0.094 / 0.078`) | `1.651` |

### C. Other Kaggle Sweeps
- **`kaggle_pruning/`** (Qwen3.5-0.8B `100×100` active pruning): **COMPLETE** (`10,000/10,000`, `282.9 s`, `4,505` eligible, `1,171` pass `4/4` holdout top-1; best `early=14, late=53` = `0.41%` blocks pruned). Local `test_sweep.py` passes (`1/1` with `conv-venv`).
- **`archived/kaggle_rsi20k/`** (Qwen3.5-0.8B `20K` pruning + intelligence): **FAILED** — `torch.OutOfMemoryError` (`894 MiB` on `14.56 GiB` T4, `0` rows). Also fails local `test_rsi20k.py` due to GGUF SHA-256 mismatch (`7022eb55...` vs current `49738991...`). Log: [kaggle_rsi20k_oom.log](archived/reports/kaggle_rsi20k_oom.log).

---

## 6. Live Iris Xe `ord1-b4` Shootout (`s7_gold_ord1_24.txt`, strict `gpu_guard.py`)

All final runs used `q2_slm_r16_m2_fm0`, `q3_slm_r16_m2`, `topk_moe_1r16`, `q2_ver_k256_r32`, `q2_ver_shx2_r8`, `Q4V_WIDE_K=1`, `Q2V_8K=0`, `Q2V_512=0`. Full 40-run ledger: [slingshot_lab_runs_20261222.tsv](archived/reports/slingshot_lab_runs_20261222.tsv) (`13 PASS`, `2 UNTESTED` serial baselines, `6 FAIL`, `19 ABORT`).

| Config | Draft Size | Status | `E` | `d_ms` (total) | `v_ms` (total) | `T_ms` | **`TPS` (`@r=8`)** | `pkg_c` |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| Old serial diagnostic (`guard_s7`) | — | `UNTESTED` | `1.000` | `0.0` | `91.24 / tok` | `91.24` | `10.96` | — |
| `ord1-b1` (`ord1-b1-1797878103308717446`) | — | `UNTESTED` | `1.000` | `0.0` | `1,953.4` | `85.20` | `11.74` | `94°C` |
| **New serial baseline** (`ord1-b1-1797924710694696945`) | — | `UNTESTED` | `1.000` | `0.0` | `1,832.0` | **`79.90`** | **`12.52`** (`+14.2%`) | `90°C` |
| `XEDRAFT1` (`ord1-b4-1797879318808827741`) | `2.3 MB` | `PASS` | `1.045` | `16.5` | `1,805.6` | `83.10` | `12.58` | `94°C` |
| `DFlash2 Q8_0 attn` (`ord1-b4-1797879631222479528`) | `464 MB` | `PASS` | `1.917` | `301.5` | `1,558.3` | `162.26` | `11.81` | `87°C` |
| `DFlash2 B=8` (`ord1-b8-1797879975954664974`) | — | `PASS` | `2.091` | `1,085.2` | `2,103.0` | `294.86` | `7.09` | `82°C` |
| `DFlash2 B=8` (`ord1-b8-1797880193159785718`) | — | `PASS` | `2.091` | `367.1` | `1,938.7` | `214.34` | `9.75` | `94°C` |
| Old best `RadixArk Q4_K attn` (`ord1-b4-1797880446882878036`) | `368 MB` | `PASS` | `2.300` | `206.1` | `1,302.5` | `156.21` | `14.72` (`16.35`) | `87°C` |
| `v5-5l-q2kffn-qat` (`pass-v5-5l-q2kffn-b4-...`) | **`299 MB`** | `PASS` | `2.300` | `178.2` | `1,260.7` | `147.98` | `15.54` | `93°C` |
| `incoai Q4K-all` (`pass-incoai-b4-...`) | `343 MB` | `PASS` | `2.300` | `181.2` | `1,249.3` | `146.95` | `15.65` (`17.44`) | `88°C` |
| `v5-5l-q4kqat` (`pass-v5-5l-q4kqat-b4-...`) | `343 MB` | `PASS` | `2.300` | `184.5` | `1,205.8` | **`142.41`** | `16.15` | `93°C` |
| **`RadixArk Q4K-all`** (`ord1-b4-1797924966089782838`, **`BEST_GPU_DRAFT.gguf`**) | **`341 MB`** | **`PASS`** | **`2.556`** | **`164.7`** | **`1,162.2`** | `150.93` | **`16.93` (`17.84`)** | `92°C` |
| `v5-3l-q4kqat` (`pass-v5-3l-q4kqat-b4-...`, *archived*) | **`284 MB`** | `ABORT` (`95°C` @ `r=6`) | `1/6` | `10.7–12.8/r` | `111–121/r` | — | — | `95°C` |

- Note: **`RadixArk Q4K-all` (`sha256=6b6413b821f8...`)** beat `v5-5l-q4kqat` and `incoai` on live `ord1-b4` (`E=2.556` vs `2.300`) despite `incoai` scoring higher on the 192-window Kaggle `Q2_K` tap validation (`1.833` vs `1.776`) — proving live Xe testing is mandatory.
- **Note on `code_nr-b4`:** Untested yet with the winning stack. Earlier V3 `rec_code_b4` reached `E=3.432` (`16.30 TPS`, FAIL @ 69, `T=210.63 ms`), so on the faster `142–151 ms` stack it is the next obvious test.
- **Note on `B=4` vs `B=8`:** `B=8` consistently lost to `B=4` (`7.09–9.75` vs `14.72–16.93 TPS`) because doubling width added massive verify latency for minimal extra commits.

---

## 7. Complete Failure & Incident Report

1. **OPEN CRITICAL — Vulkan GPU Numerical Corruption on Qwen4 `Q2_K` (Chat run 136):**
   - Symptom: `temp=0` `photosynthesis` prompt produces fluent textbook prose on CPU (`-ngl 0`), but broken grammar on **both** Dec 19 (`TFactory/build/xe`) and Dec 22 (`deepbuild/xe`) Vulkan backends.
   - Clue (`task-542`): Turning off all custom `DEEP_*` shaders and `dflash2` (keeping only `DEEP_FA_FP32=1`) matched CPU's clean opening, then drifted near token ~55.
   - Interrupted before finishing (`task-549`): SAFE Vulkan (`-fa off`, no F16, no fusion, no IDP, no GDN chunked) vs all-`DEEP_*` no-`dflash2` remains **to be rerun**.
2. **Resolved — `FA_SCALAR` `f16` / `block_cols` divergence (`pos=512` & `pos=526`):** Fixed with `DEEP_FA_FP32=1` (`DEEP_FA_F32ACC=1` + `DEEP_FA_BC32=1`).
3. **Resolved — `Q2V_8K=1` / `Q2V_512=1` near-tie flip (`index=11`):** `14204` (`21.885`) vs `6557` (`21.783`) removed from [run.py](slingshot_lab/run.py).
4. **Resolved — `slingshot_lab_build` aborts (`19` ABORT, `6` FAIL, `12` `.abort*` sentinels):**
   - `memory_stalls_psi_some_avg10` (early runs before `POSIX_FADV_DONTNEED` page-cache clearing / `12 GiB MemFree` gate)
   - `sustained_swap_3x` (`16.2–79.2 MiB/s` swap-out during startup under tight RAM, incl. `ord1-b4-fullq4k` and `fullq4k32k`)
   - `cgroup_memory_event_high_delta=179` (`MemoryHigh=14G` before bumping to `16G/17G`)
   - `pkg_temp_95C>=95C` / `sustained_thermal_throttle_6x` (strict `gpu_guard.py` doing its job at `95°C`; `0` hangs across Dec 22 runs)
   - Earlier `i915 rcs0` preemption-timeout hangs during `CHUNK=512` and `nr15k_fa8` runs (mitigated by `CHUNK=128`, `GGML_VK_MAX_NODES_PER_SUBMIT=100`, keeping `fa8` off).
5. **Resolved — Kaggle DFlash2 v2/v3/v4 failures:** `libcuda.so` path (v2), `use_mmap` removed (v3), `fp16` `NaN` overflow + missing `attn_input` tap (v4). All fixed in valid v5.
6. **Archived — Kaggle `rsi20k` failure:** CUDA OOM (`894 MiB` on `14.56 GiB` T4, `0` rows) + local GGUF SHA-256 mismatch (`archived/kaggle_rsi20k/`).
7. **Unresolved Qwen3.5 `token 248320` NaN regression (fixed):** `xe_use_lm_align >= 1024` misaligned `wq` vs `wk/wv` in QKV triples; fixed by raising threshold to `>= 8192` + Pass 2 guard.
8. **Live service memory throttling (`20-slingshot.conf`):** Unit ran at `15.9–16.1G` near `MemoryHigh=16G` (`127.8M` swap peak, `high 11854` events) with `--load-mode mmap --cache-ram 512`, adding ~`20 ms/round` vs `slingshot_lab` (`170.9 vs 150.9 ms/round`).
9. **Historical `p1/guard_s*` failures:** `27` historical `guard_s*` dirs archived (summary in [archived/reports/p1_guard_history.tsv](archived/reports/p1_guard_history.tsv)). `guard_s7` & `guard_s24_record` remain in `~/.cache/q4xe/p1/` because `slingshot_lab/test_gpu_guard.py` replays their CSVs; `guard_s25_longctx` remains as the passed serial `15K` needle baseline.
10. **Full raw-log audit across `2,409` files (`1,963` text files parsed, `0` skipped; [raw_logs_audit_20261222.md](archived/reports/raw_logs_audit_20261222.md)):**
    - **`vk::Queue::submit: ErrorDeviceLost` (`10` files, `archive/p1_logs_20261222/`):** `ab_p_no_smart_q264.log`, `ab_p_q6_base_A.log`, `ab_p_sm_r1s8.log`, `ab_p_sm_r2s4.log`, `nr10240_stk.log`, `nr15360_safe.log`, `nr15360_stk.log`, `nr15k_fa8.log`, `nr5k_fa8.log` (after `47.16 PPS` prefill), `v3sw_pack_u4.log` (`getQueryPoolResults`).
    - **`GGML_ASSERT` (`4` files, `archive/p1_logs_20261222/`):** `qsa_512_c8_{noqsa,qsa}.log` (`llama-batch.cpp:823: n_ubatch > n_keep_tail`), `sc0_experts.log` (`xe-vulkan.cpp:9891: z->op==GGML_OP_GLU`), `guard_s5/qsa_512_maskopt_64.output.log` (`ggml-vulkan-common.h:303: parameter_count == descriptor_buffer_infos.size()`).
    - **`EQUIV_SUMMARY` (`68` total: `13 PASS`, `55 FAIL`):** mismatch positions `518` (`24`), `512` (`11`), `527` (`8`), `521` (`7`), `513` (`5`); widths `3` (`16`), `7` (`11`), `4` (`8`), `1` (`6`), `5` (`5`), `6` (`5`), `2` (`4`).
    - **`DF2_DIVERGENCE` (`6` raw logs):** `index=11` (`14204 vs 6557`, `×2`, fixed by disabling `Q2V_8K/512`), `index=15` (`36337 vs 43447`, `×2`), `index=24` (`10480 vs 2972`, `×2`). Also `ord1-b4-1797879163212010688` exited `rc=1` (`ERROR: gold header, length or prompt mismatch`).
    - **`token 248320` abort (`2` files):** `storychat.err` & `storysafe.err` (`common.cpp:2309`).
    - **Peak raw-log records:** `PREFILL` (`370` records): **`88.26 PPS`** @ `n=512` (`smart_b8.log`, `next=2958`, `rs=7`), `87.02 PPS` (`gdnwy_base_unprof.log`), `83.91 PPS` (`fm0_p1.log`, `next=10300`), **`35.23 PPS`** @ `n=15,360` (`nr15360_fa8pre_c256.log`, serial `7.55 TPS`); `DECODE_SUMMARY` (`32`): `14.59 TPS` (`bc_cp_smart_w7.log`, `w=7, mis=0`); `Logit cosine` (`13` checks): `0.995268–0.999917` (all top-1 exact); `build_logs_20261222/`: `15/15` clean (`0` error lines); `llama-server` eval times (`252`): peak **`94.02 TPS`** (`final08Edit.log`).
11. **Open release gates (`PROJECT_INTER_DIMENSIONAL_SLINGSHOT.md` §9):** Sustained `40 TPS` through `20K` context, `100` fresh PPS, `15K` full needle retrieval (was partial), `20K` populated continuation (only `512` tokens ingested), and sampled-chat rejection sampling qualification are all **OPEN**.

---

## 8. Archiving Audit & Verified Test Status (`2026-12-22`)

### Archive Summary (`1,476` items moved; ledger in [archived/MANIFEST.tsv](archived/MANIFEST.tsv))
- **Moved inside git (`archived/`):** `kaggle_rsi20k/` → `archived/kaggle_rsi20k/`; added `archived/README.md`, `archived/MANIFEST.tsv`, and 7 compact reports in `archived/reports/`.
- **Moved outside git (`~/.cache/q4xe/archive/`):**
  - `slingshot_lab_failed_20261222/`: `25` FAIL/ABORT run dirs, `12` `*.abort*` sentinels, `kaggle_df2_v3/`, `kaggle_df2_v4/`.
  - `build_logs_20261222/`: `15` `~/.cache/q4xe/*.log` files.
  - `p1_logs_20261222/`: `27` `guard_s*` dirs + `814` loose `.log`/`.csv` dumps.
  - `tfactory_build_logs_20261222/`: `578` `build/*.{log,err,out}` files + `build/kaggle-rsi20k/` + `build/kaggle-rsi20k-out/`.
- **Added to `.gitignore`:** `__pycache__/` and `*.pyc`.

### Offline Test Status (Working Suites Kept In Place)
| Suite | Result (`2026-12-22`) |
|---|---|
| `slingshot_lab`: `test_{gpu_guard,launcher,readiness}.py` | **`69/69 OK`** (`0.867 s`) |
| `slingshot_lab`: `test_{argmax,policy,switches,tiny_draft}` C++ | **`4/4 PASS`** (`test_argmax`: `4.07×` AVX2 speedup) |
| `slingshot_lab/analysis/test_s2a_analyze.py` | **`8/8 OK`** |
| `slingshot_lab/projection/test_q3_short.py` | **`PASS`** (`1,216` outputs bit-exact) |
| `slingshot_lab/projection/test_q4_ver_v3_w6.py` | **`PASS`** (bit-exact sim, `30,868 B` SPIR-V) |
| `slingshot_lab/stream/test_stream` | **`PASS`** (`4/4` cases exact, `12 MiB` synthetic) |
| `slingshot_lab/expert_cache/test_expert_cache.cpp` | **`PASS`** (`hits=3 misses=3 pf=2 pf_hits=2 evict=2`) |
| `test_rsi.py` | **`6/6 OK`** |
| `kaggle_pruning/test_sweep.py` (`conv-venv`, `PYTHONPATH=kaggle_pruning`) | **`1/1 OK`** |
| `archived/kaggle_rsi20k/test_rsi20k.py` | **ARCHIVED — FAIL** (checksum mismatch + Kaggle CUDA OOM) |
| `build/` CTest GPU suite (`15` tests incl. `xe_candidates`) | Configured in `CMakeLists.txt`; not re-run during doc/archive pass (requires Qwen3/3.5 models + GPU idle) |

### Key Model Symlinks (`~/models/slingshot-drafts/`)
- `BEST_GPU_DRAFT.gguf` → `dflash2-qwen4-q4k-all-calib32k-i32.gguf` (`sha256=6b6413b821f8...`)
- `BEST_CPU_DRAFT.bin` → `xedraft3-32k-rope2l-i8.bin` (`sha256=4f2a1f719730...`)

---

## 9. Recommended Next Steps (Priority Order)

1. **Finish the interrupted `task-549` Vulkan numerical corruption bisect** (`temp=0` `photosynthesis` prompt): compare SAFE Vulkan (`-fa off`, no F16, no fusion, no IDP, no GDN chunked) vs all-`DEEP_*` no-`dflash2` vs CPU (`-ngl 0`). Do **not** serve `qwen4-gpu.service` until greedy prose past token ~55 stays coherent.
2. **Trim `20-slingshot.conf` memory footprint** (`--cache-ram 512` → smaller or `--load-mode direct` / bounded load) so `qwen4-gpu.service` stops thrashing `MemoryHigh=16G` (`127.8M` swap peak).
3. **Evaluate `BEST_GPU_DRAFT.gguf` vs `v5-5l-q4kqat` / `incoai` / `v5-5l-q2kffn-qat` on `code_nr-b4` and longer `ord1-b4` (`count=40+`)**, plus test `q3_short.spv` and `q4_ver_v3_w6.spv` on live GPU under `gpu_guard.py`.
4. **Honest `40 TPS` assessment:** At `40.9 GB/s` sustained DDR4-3200 (`51.2 GB/s` theoretical peak) and `~2.3–2.6 GB` per `B=4` verify pass (`58–66 ms` raw floor), hitting sustained `40 TPS` on `Q2_K` **requires both** slashing verify traffic/overhead well below `100 ms` (e.g. `lm_head` / `top-6` experts / smaller `IQ2_XXS` target — note these relax the frozen-target contract!) **and** raising acceptance `E` (`~3.5–4.0+`, typical of code, rare on ordinary chat).
5. **Long-context qualification:** Re-run `5K → 10K → 15K → 20K` with full needle retrieval, `DEEP_DUMP_LOGITS` restore checks, and async `PLE` row prefetching (`pread`/`MADV_WILLNEED` for the lazy `11 GiB` `ple` table on disk).
