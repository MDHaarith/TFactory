# Archived Failed Tests, Obsolete Runs & Historical Logs

Date: `2026-12-22`  
See [research.md](../research.md) for full analysis, root causes, and experimental conclusions.  
See [MANIFEST.tsv](MANIFEST.tsv) for the complete `1,476`-item move ledger (source → destination → status → reason).

## Kept In Git (`archived/`)

| Path | Why Archived |
|---|---|
| [kaggle_rsi20k/](kaggle_rsi20k/) | Failed on Kaggle T4 with `torch.OutOfMemoryError` (`894 MiB` requested on `14.56 GiB` GPU; `0` rows in `rsi20k_screen.csv`) and `test_rsi20k.py` fails locally with `AssertionError: Unexpected GGUF checksum`. |
| [reports/kaggle_rsi20k_oom.log](reports/kaggle_rsi20k_oom.log) | Exact Kaggle CUDA OOM traceback. |
| [reports/kaggle_df2_v3_compile_error.log](reports/kaggle_df2_v3_compile_error.log) | Exact Kaggle v3 compile failure (`llama_model_params` has no member `use_mmap`). |
| [reports/kaggle_df2_v4_nan_summary.txt](reports/kaggle_df2_v4_nan_summary.txt) | Exact Kaggle v4 invalidation summary (`fp16` overflow → `NaN`, `E_b4=1.0`, wrong `hc_stream_mean` tap). |
| [reports/kaggle_df2_v5_summary.txt](reports/kaggle_df2_v5_summary.txt) | Valid Kaggle v5 extraction (`120,138` exact `Q2_K` `attn_input` tokens), zero-shot, and 3 QAT variant metrics. |
| [reports/slingshot_lab_runs_20261222.tsv](reports/slingshot_lab_runs_20261222.tsv) | All `40` `slingshot_lab_build` runs (`13` `PASS`, `2` `UNTESTED` serial gold baselines, `6` `FAIL`, `19` `ABORT`). |
| [reports/slingshot_lab_aborts_20261222.tsv](reports/slingshot_lab_aborts_20261222.tsv) | All `12` reviewed/archived `*.abort*` sentinels. |
| [reports/p1_guard_history.tsv](reports/p1_guard_history.tsv) | Summary of all `30` `~/.cache/q4xe/p1/guard_s*` diagnostic directories. |
| [reports/chat_audit_2c06e94e.md](reports/chat_audit_2c06e94e.md) | Complete span-by-span audit (`pos 0–4934` messages + targeted run-136 raw `activity` items) of thread `2c06e94e-69b0-4751-b55a-a51135fe4cef`. |
| [reports/raw_logs_audit_20261222.md](reports/raw_logs_audit_20261222.md) | Automated raw-log audit across all `2,409` files (`1,963` text files parsed, `0` skipped) in `~/.cache/q4xe/{archive,p1,slingshot_lab_build}` — exact `ErrorDeviceLost`, `GGML_ASSERT`, `DF2_DIVERGENCE`, `EQUIV_SUMMARY`, guard trips, `PREFILL`, `DECODE_SUMMARY`, `Logit cosine`, and Qwen3.5 eval times. |

## Archived Outside Git (`~/.cache/q4xe/archive/`)

Heavy logs, aborted run directories, and invalidated safetensors are archived locally (not committed to git):

- `~/.cache/q4xe/archive/slingshot_lab_failed_20261222/` — `25` failed/aborted `slingshot_lab_build` run dirs, `12` `*.abort*` sentinels, `kaggle_df2_v3/`, and `kaggle_df2_v4/` (`2.1 GiB` invalid NaN safetensors).
- `~/.cache/q4xe/archive/build_logs_20261222/` — `15` historical `~/.cache/q4xe/*.log` build logs.
- `~/.cache/q4xe/archive/p1_logs_20261222/` — `27` historical `guard_s*` directories and `814` loose `.log`/`.csv` dumps from `~/.cache/q4xe/p1/`.
- `~/.cache/q4xe/archive/tfactory_build_logs_20261222/` — `578` historical `build/*.{log,err,out}` files plus failed `build/kaggle-rsi20k/` and `build/kaggle-rsi20k-out/`.

*(Pre-existing archives under `~/.cache/q4xe/archive/` from Dec 20–21 — `grp_70tps_20261220`, `grp_75tps_20261220`, `grp_84pps_20261220`, `slingshot_15k_fa8pre_20261221`, `slingshot_fafp32_qsa_20261221`, `smart31_87pps_20261221`, `ver3_20261220_2139` — were left untouched.)*

## Working Tests & Artifacts Kept In Place

- Repo unit tests: `test_rsi.py` (`6/6`), `xe_candidates_test.cpp`, `slingshot_lab/test_{gpu_guard,launcher,readiness}.py` (`69/69`), `slingshot_lab/test_{argmax,policy,switches,tiny_draft}.cpp` (`4/4`), `slingshot_lab/analysis/test_s2a_analyze.py` (`8/8`), `slingshot_lab/projection/test_{q3_short,q4_ver_v3_w6}.py` (`2/2`), `slingshot_lab/stream/test_stream.cpp` (`4/4`), `slingshot_lab/expert_cache/test_expert_cache.cpp` (`PASS`), `kaggle_pruning/test_sweep.py` (`1/1` with `conv-venv` + `PYTHONPATH=kaggle_pruning`).
- CMake-referenced sources: `validation/qwen4-parity.cpp` (kept with `validation/*.py`).
- `~/.cache/q4xe/slingshot_lab_build/`: `13` `PASS` runs, `2` `UNTESTED` serial gold baseline runs, `s7_gold*`, `s8_gold*`, `xe_chat`, `tiny*`, `test_*`, `stream/`, `calib_d2t/`, `incoai_dflash2/`, `kaggle_cpu_v1/`, `kaggle_t4_v1/`, `kaggle_v2/`, `kaggle_v3/`, `kaggle_df2_v5/`.
- `~/.cache/q4xe/p1/`: prompt/gold files (`df2_chat_*.txt`, `needle_*.txt`, etc.), `src/`, `build/`, `guard_s7/` & `guard_s24_record/` (required by `slingshot_lab/test_gpu_guard.py`), and `guard_s25_longctx/` (passed serial 15K needle).
