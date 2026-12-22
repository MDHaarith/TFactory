# Experimental Q4_K V3 Width-5/6 Projection Shader

Isolated prototype addressing the four-position boundary in [PROJECT_INTER_DIMENSIONAL_SLINGSHOT.md](../../PROJECT_INTER_DIMENSIONAL_SLINGSHOT.md) §2B.

> **Status:** Compiled/offline-checked only. **No GPU execution, performance, or hardware equivalence claims have been made.**

## Artifacts

- [q4_ver_v3_w6.comp](./q4_ver_v3_w6.comp) — Experimental GLSL compute shader (`TPR=4`, `ROWS=16`, `MAX_NT=6`, `GROUP_NT=3`, `local_size_x=64`, SG8-compatible).
- [q4_ver_v3_w6.spv](./q4_ver_v3_w6.spv) — Compiled SPIR-V binary (produced by `check_q4_ver_v3_w6.sh` when `glslc` is available).
- [check_q4_ver_v3_w6.sh](./check_q4_ver_v3_w6.sh) — Compiles the shader (if `glslc` is present) and runs offline checks.
- [test_q4_ver_v3_w6.py](./test_q4_ver_v3_w6.py) — Structural interface parity check, SPIR-V header check, and CPU/offline bit-exact reference simulation for `ncols` ∈ `{256, 512, 2048}` and `n_tok` ∈ `1..8`.

## Design Summary

- Keeps the **exact** interface of `/home/mdhaarith/.cache/q4xe/deep/q4_ver_v3.comp`: bindings 0–4, `Params` push constants, Q4_K/activation/output strides, and `subgroupClusteredAdd(sums[t], TPR)` reduction.
- **SG8 compatible:** `TPR=4` places two full rows inside each 8-lane subgroup; `ROWS=16` gives `local_size_x=64`.
- **Single weight pass for B=5 and B=6:** `MAX_NT=6` eliminates the second `weights_v4` pass that V3 (`MAX_NT=4`) performs for widths 5 and 6.
- **Narrow live state:** Each `uvec4 packed` weight fragment is reused across two `GROUP_NT=3` activation groups, with low-nibble and high-nibble extraction split into sequential passes so only one unpacked `uvec4` weight nibble fragment, one `ivec4` activation fragment, and one `vec2` scale/min pair are live at a time.
- **Shared memory:** `MAX_NT * 72 * 4 = 1,728` bytes (vs 1,152 bytes for `MAX_NT=4`).
- **Accumulation order:** Identical per-column (`t`) FMA update order to `q4_ver_v3.comp`.

## Build & Offline Check

```bash
bash slingshot_lab/projection/check_q4_ver_v3_w6.sh
```

Override compile-time dimensions if desired (e.g. testing `MAX_NT=5` with `glslc`):

```bash
/home/mdhaarith/.cache/q4xe/usr/bin/glslc --target-env=vulkan1.3 -O \
    -DTPR=4 -DROWS=16 -DMAX_NT=5 -DGROUP_NT=3 \
    slingshot_lab/projection/q4_ver_v3_w6.comp \
    -o slingshot_lab/projection/q4_ver_v3_w5.spv
```

## Explicit Opt-In Flags for Future Guarded Comparison

In `/home/mdhaarith/.cache/q4xe/deep/xe_qwen4.cmake` (lines 98–101 and 426–438), `DEEP_Q4V` loads a single Q4 verifier SPIR-V pipeline with row count from `DEEP_Q4V_ROWS` (default `8`) and subgroup size from `DEEP_Q4V_SG` (default `ver_sg`).

To opt in during a future **guarded** lab run (do **not** modify production or lab originals):

```bash
DEEP_Q4V=/home/mdhaarith/Documents/Projects/TFactory/slingshot_lab/projection/q4_ver_v3_w6.spv \
DEEP_Q4V_ROWS=16 \
DEEP_Q4V_SG=8
```

- Always set `DEEP_Q4V_ROWS=16` because this shader is compiled with `ROWS=16` (the CMake default is `8`).
- `DEEP_Q4V_SG=8` selects SG8; compare against SG16 (`DEEP_Q4V_SG=16`) or zero-spill controls only under the §3 supervisor limits and A/B/B/A protocol.
- Note: `xe_qwen4.cmake` uses `DEEP_Q4V` for all `ne11` in `2..8` (unless `DEEP_Q4V8` overrides `ne11 == 8`). Isolate width-5/6 runs explicitly (e.g. matched `B=5` and `B=6` verifier tests) and compare against the frozen V3 control at identical prefixes, clocks, and `DEEP_Q4V_ROWS=16`.

## What Remains Unmeasured

- Actual SPIR-V register allocation, SIMD8/16 spill count, and shader occupancy on Intel Xe.
- GPU kernel time and end-to-end wall time at B=3, 4, 5, 6, 8 vs V3 (`MAX_NT=4`).
- Hardware floating-point equivalence (including FTZ/denorm/FMA lowering on the Xe driver) against the serial and V3 controls.
