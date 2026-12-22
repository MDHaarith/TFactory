# Raw Log Audit — `~/.cache/q4xe/{archive,p1,slingshot_lab_build}` (`2026-12-22`)

Full automated line-by-line scan of every raw log, abort sentinel, guard JSON, CSV, TSV, and text file across the three local cache roots (excluding `p1/src`, `p1/build`, `slingshot_lab_build/stream`, `conv-venv`, and `__pycache__`).

## Coverage Summary

- **Total files traversed:** `2,409` (`archive`: `2,064`, `p1`: `245`, `slingshot_lab_build`: `100`)
- **Text files parsed:** `1,963` (`archive`: `1,781`, `p1`: `97`, `slingshot_lab_build`: `85`)
- **Skipped for size (>20 MiB):** `0`
- **Scan runtime:** `24.12 s`
- **Structured records extracted:** `370` `PREFILL`, `32` `DECODE_SUMMARY`, `68` `EQUIV_SUMMARY`, `59` `DF2_SUMMARY`, `6` `DF2_DIVERGENCE`, `13` `Logit cosine`, `252` `llama-server`/`llama-cli` `eval time` lines, `15` `build_logs_20261222/*.log` build logs.
- **Note on T3 thread raw tool payloads:** Thread [Check the Session running QWEN 4 from opencode](t3-thread://v2/36aa9947-3fe9-4a10-b217-137f37c1d8df/2c06e94e-69b0-4751-b55a-a51135fe4cef) holds `5,088–5,092` raw items across `141` runs. All conversation messages (`pos 0–4934`) are audited in [chat_audit_2c06e94e.md](chat_audit_2c06e94e.md), plus 11 raw `activity` batches (`pos 3986–4034, 4117–4134, 4217–4234, 4316–4334, 4414–4434, 4522–4534, 4618–4634, 4718–4734, 4818–4834, 4920–4934`). Because `t3_thread_read` enforces a `~30 KB` response cap (returning ~`13–21` full `activity` items per call), paging every raw tool-call JSON payload via API would take ~`250–350` calls; parsing the `2,409` disk files captures the underlying raw outputs losslessly without truncation.

### Largest Subdirectories Scanned

| Subdir (`~/.cache/q4xe/...`) | Files |
|---|---:|
| `archive/p1_logs_20261222` | `1,126` |
| `archive/tfactory_build_logs_20261222` | `582` |
| `p1` (root) | `143` |
| `archive/slingshot_lab_failed_20261222` | `107` |
| `archive/grp_70tps_20261220` | `79` |
| `archive/ver3_20261220_2139` | `77` |
| `p1/vb_sweep` | `37` |
| `p1/guard_s7` | `27` |
| `archive/grp_84pps_20261220` | `22` |
| `p1/guard_s24_record` | `20` |
| `archive/smart31_87pps_20261221` | `19` |
| `archive/build_logs_20261222` | `15` |
| `archive/slingshot_15k_fa8pre_20261221` | `14` |
| `p1/vb_sweep2` | `14` |
| `archive/slingshot_fafp32_qsa_20261221` | `13` |
| `slingshot_lab_build` (root + runs + kaggle) | `100` |
| `archive/grp_75tps_20261220` | `10` |
| `p1/guard_s25_longctx` | `4` |

---

## Verified Fatal Errors, Crashes & Divergences

*(False positives excluded after manual verification: `DF2_META` prints `th_prochot=0`, and prose story outputs contain `"room"` matching substring `"oom"`.)*

| Error Category | Exact File Count | Files / Exact Lines |
|---|---:|---|
| **`vk::Queue::submit: ErrorDeviceLost`** | **`10`** | `archive/p1_logs_20261222/`: `ab_p_no_smart_q264.log`, `ab_p_q6_base_A.log`, `ab_p_sm_r1s8.log`, `ab_p_sm_r2s4.log`, `nr10240_stk.log`, `nr15360_safe.log`, `nr15360_stk.log`, `nr15k_fa8.log`, `nr5k_fa8.log` (after `PREFILL 5120 108566.568 tps=47.16`), `v3sw_pack_u4.log` (`getQueryPoolResults` failure) |
| **`GGML_ASSERT`** | **`4`** | `qsa_512_c8_noqsa.log` & `qsa_512_c8_qsa.log` (`llama-batch.cpp:823: n_ubatch > n_keep_tail`); `sc0_experts.log` (`xe-vulkan.cpp:9891: z->op==GGML_OP_GLU`); `guard_s5/qsa_512_maskopt_64.output.log` (`ggml-vulkan-common.h:303: pipeline->parameter_count == descriptor_buffer_infos.size()`) |
| **`token 248320` abort** | **`2`** | `archive/tfactory_build_logs_20261222/{storychat.err,storysafe.err}` (`common.cpp:2309: get_sub_batch: failed to add token 248320 at index 0 (error -2, n = 1)`) |
| **Kaggle `CUDA out of memory`** | **`1`** | `archive/tfactory_build_logs_20261222/kaggle-rsi20k-out/tfactory-q8-rsi-20000-intelligence.log` (`894.00 MiB` on `14.56 GiB` T4) |
| **Kaggle `loss=nan`** | **`1`** | `archive/slingshot_lab_failed_20261222/kaggle_df2_v4/slingshot-qwen4-dflash2-dual-t4.log` (`fp16` overflow) |
| **Kaggle `use_mmap` compile error** | **`1`** | `archive/slingshot_lab_failed_20261222/kaggle_df2_v3/slingshot-qwen4-dflash2-dual-t4.log` (`llama_model_params` has no member `use_mmap`) |
| **Gold header/prompt mismatch (`rc=1`)** | **`1`** | `archive/slingshot_lab_failed_20261222/ord1-b4-1797879163212010688/chat.output.log` (`ERROR: gold header, length or prompt mismatch`) |
| **`build_logs_20261222/*.log`** | `0` errors | All `15/15` logs (`build.log`, `tf.log`, `deep-build{,2..13}.log`) exited cleanly with `0` error lines |

### All `6` `DF2_DIVERGENCE` Events (in `archive/slingshot_lab_failed_20261222/`)

| Run | `index` | `round`/`row` | `pending` | `got` (`logit`) | `expected` (`logit`) | Note |
|---|---:|---:|---:|---|---|---|
| `ord1-b4-1797924439736588772` | `11` | `3/1` | `550` | `14204` (`21.8850`) | `6557` (`21.7831`) | Fixed by removing `Q2V_8K=1`/`Q2V_512=1` |
| `ord1-b4-1797924747011341092` | `11` | `3/1` | `550` | `14204` (`21.8850`) | `6557` (`21.7831`) | Same near-tie (`Δ=0.102`) |
| `ab-notie-1797924789104919510` | `15` | `4/1` | `271` | `36337` (`21.6007`) | `43447` (`21.4760`) | Past index 11 with `Q2V_8K=0, Q2V_512=0` |
| `ord1-b4-1797879063894951220` | `15` | `14/0` | `32` | `36337` (`21.8323`) | `43447` (`21.3636`) | Earlier draft (`Δ=0.469`) |
| `ord1-b4-1797879202957676065` | `24` | `22/0` | `424` | `10480` (`21.8428`) | `2972` (`21.6631`) | Earlier `count=40` gold check |
| `ord1-b4-1797879680675593838` | `24` | `11/1` | `1892` | `10480` (`21.7203`) | `2972` (`20.6346`) | Earlier `count=40` gold check |

### Guard Trip Breakdown (`*.guard.json` + `*.abort*`)

- `sustained_swap_3x` (`16.2–79.2 MiB/s` out): **`12`** files (`reviewed-swap72-ram.abort`, `reviewed-swap79-cold.abort`, etc.)
- `pkg_temp_95C` (`10`), `pkg_temp_96C` (`1`), `pkg_temp_97C` (`1`): **`12`** files
- `memory_stalls_psi_some_avg10` (`1.31–1.63`): **`6`** files; `memory_stalls_or_missing_psi`: **`2`** files
- `sustained_thermal_throttle_6x`: **`3`** files
- `cgroup_memory_event_high_delta=179`: **`2`** files (`ord1-b4-1797878954557295823`)
- `bad_output: GGML_ASSERT(pipeline->parameter_count == descriptor_buffer_infos.size())`: **`1`** file (`guard_s5/qsa_512_maskopt_64.guard.json`)
- Non-tripped non-zero exits: `rc=2` (`DF2_DIVERGENCE`) and `rc=1` (gold header mismatch)

### `EQUIV_SUMMARY` Aggregate (`68` records: `13 PASS`, `55 FAIL`)

- **Failures by `first_mismatch_pos`:** `518` (`24`), `512` (`11`), `527` (`8`), `521` (`7`), `513` (`5`)
- **Failures by `width`:** `3` (`16`), `7` (`11`), `4` (`8`), `1` (`6`), `5` (`5`), `6` (`5`), `2` (`4`)

---

## Peak Metrics Found Across All Raw Logs

### Top `PREFILL` (`370` records total)

| `n` | `PPS` | `ms` | `chunk` | `next` | File |
|---:|---:|---:|---:|---:|---|
| `512` | **`88.26`** | `5,801.1` | `512` | `2958` | `archive/p1_logs_20261222/smart_b8.log` (`rs=7`) |
| `512` | `87.02` | `5,883.5` | `512` | `2958` | `archive/p1_logs_20261222/gdnwy_base_unprof.log` (`rs=0`) |
| `512` | `84.19` | `6,081.7` | `512` | `2958` | `archive/p1_logs_20261222/p2_b8_base.log` |
| `512` | `83.91` | `6,101.5` | `512` | `10300` | `archive/p1_logs_20261222/fm0_p1.log` (`FACTOR_M=0` prompt) |
| `512` | `83.65` | `6,120.8` | `512` | `10300` | `archive/p1_logs_20261222/fm0_p0.log` |
| `512` | `81.48` | `6,283.9` | `256` | `2958` | `archive/p1_logs_20261222/val_vtime_b1.log` |
| `5,120` | `47.16` | `108,566.6` | `512` | `19` | `archive/p1_logs_20261222/nr5k_fa8.log` *(hit `ErrorDeviceLost` after prefill)* |
| `5,120` | `45.96` | `111,394.0` | `512` | `19` | `archive/p1_logs_20261222/nr5k_stk.log` (`8.73 TPS` serial) |
| `5,120` | `45.31` | `113,003.8` | `512` | `1204` | `archive/p1_logs_20261222/ctx_5k_8k.log` |
| `5,120` | `29.86` | `171,445.8` | `256` | `19` | `archive/p1_logs_20261222/qsa_5k_fp32_noqsa.log` |
| `5,120` | `24.17` | `211,796.7` | `256` | `19` | `archive/p1_logs_20261222/qsa_5k_fp32_qsa.log` |
| `10,240` | `33.96` | `301,542.1` | `512` | `18` | `archive/p1_logs_20261222/ctx_10k_12k.log` |
| `15,360` | **`35.23`** | `436,050.7` | `256` | `23` | `archive/p1_logs_20261222/nr15360_fa8pre_c256.log` (`7.55 TPS` serial) |
| `15,360` | `25.83` | `594,641.4` | `128` | `760` | `p1/guard_s25_longctx/needle_15k_qsa.output.log` (`7.77 TPS` serial, `mis=0, fb=0`) |
| `15,360` | `19.66` | `781,087.8` | `256` | `23` | `archive/p1_logs_20261222/qsa_15k_fp32_qsa.log` (`4.70 TPS` serial) |

### Top `DECODE_SUMMARY` (`32` records)

- `14.59 TPS`: `archive/p1_logs_20261222/bc_cp_smart_w7.log` (`mode=fast, w=7, committed=34, mis=0, fb=0`)
- `11.67 TPS`: `archive/p1_logs_20261222/ora_ser_prose_512.log` (`mode=serial, committed=48, mis=0, fb=0`)
- `11.26 TPS`: `archive/p1_logs_20261222/bc_cp_serial.log` (`mode=serial, committed=34, mis=0, fb=0`)
- `11.05 TPS`: `archive/p1_logs_20261222/ora_ser_code_512.log` (`mode=serial, committed=48, mis=0, fb=0`)
- `10.84 TPS`: `archive/p1_logs_20261222/bc_cp_smart_w7_fa8.log` (`mode=fast, w=7, committed=34, mis=0, fb=0`)

### Top `DF2_SUMMARY` (`59` records)

- **`16.93 TPS` `PASS`**: `slingshot_lab_build/ord1-b4-1797924966089782838/chat.output.log` (`E=2.556, T=150.93 ms, pps=34.52, mis=0, pkg=92°C`)
- `16.30 TPS` `FAIL`: `p1/guard_s24_record/rec_code_b4.output.log` (`E=3.432, T=210.63 ms, mis=57, pkg=95°C`)
- `16.15 TPS` `PASS`: `slingshot_lab_build/pass-v5-5l-q4kqat-b4-1797924886708166139/chat.output.log` (`E=2.300, T=142.41 ms`)
- `15.65 TPS` `PASS`: `slingshot_lab_build/pass-incoai-b4-1797924826469881222/chat.output.log` (`E=2.300, T=146.95 ms`)
- `15.54 TPS` `PASS`: `slingshot_lab_build/pass-v5-5l-q2kffn-b4-1797924867465528532/chat.output.log` (`E=2.300, T=147.98 ms`)
- `14.72 TPS` `PASS`: `slingshot_lab_build/ord1-b4-1797880446882878036/chat.output.log` (`E=2.300, T=156.21 ms`)
- `14.65 TPS` `PASS`: `slingshot_lab_build/ord1-b4-1797880487913109765/chat.output.log` (`E=2.300, T=157.00 ms`)

### `Logit cosine` (`13` checks, all matching CPU top-1)

- `probe.err` (`3` checks): `0.995268` (`15560`), `0.998849` (`6511`), `0.999654` (`760`)
- `column-test.log` (`10` checks, `100% tests passed`): `0.999271` – `0.999917` (tokens `846, 198, 3710, 20139, 279, 279, 1637, 6729, 248046, 248046`)

### Top `llama-server`/`llama-cli` Eval Times (`252` records, Qwen3.5-0.8B)

- `94.02 TPS` (`final08Edit.log`, `526` tok, `5,584.07 ms`)
- `91.62 TPS` (`editB32.log`, `525` tok, `5,719.18 ms`)
- `89.76 TPS` (`clean32.log`, `526` tok, `5,848.73 ms`)
- `88.10 TPS` (`sw_256.log`, `512` tok, `5,800.13 ms`)
- `87.07 TPS` (`optk_64_112.log`, `512` tok, `5,868.94 ms`)
- `86.79 TPS` (`gdn_128.log`, `512` tok, `5,887.58 ms`)

---

## Extra Verified Raw-Activity Details (from `t3_thread_read` batches)

- **`topk_moe_1r16.spv` (`pos 4634`):** `sg=16 | Ins=461 Cyc=29184 Spill=0 Fill=0 Scratch=0 Regs=93`; vs `topk_moe_fast16.spv` (`g=1 med=38.33 us min=32.40 us`, `40x=1.53 ms`), `1r16` hits `g=4 med=34.27 us min=31.09 us` (`40x=1.37 ms`, `cpu_wdiff=3.02e-08`, `id_bad=0`).
- **`XEDRAFT2` (`pos 4318`):** `0.99 ms/pred` AVX2, `fp32_val=4.22825` vs `int8_val=4.22840` (`+0.00015` nats), C++ parity `PASS` (`10/10`, `max_prob_diff=2.444e-06`), `p>=0.45`: `17.43% / 62.86%`, `p>=0.30`: `31.87% / 49.64%`, `pred_unk`: `43.62% → 17.88%`.
- **`XEDRAFT3` (`pos 4334`):** `4.09 ms/pred` (`~3.4 ms` steady incremental KV-cache).
- **`reviewed-swap79-cold.abort` (`pos 4234`):** `MemFree=13,332 MiB`, `MemAvailable=16,313 MiB`, `Swap used=6,245 MiB` (top RSS: `brave` × 6 procs, `agy` × 2, `t3code`, `t3`).
