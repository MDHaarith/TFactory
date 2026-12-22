# Qwen4 on Iris Xe: what would it take to reach 51 decode and 100 prompt tokens/s?

Offline analysis, 2026-12-20. Scope: Qwen4-35B-A3B Q2_K, full vocabulary, top eight experts, isolated Vulkan lab. No new inference runs. Times below are milliseconds unless stated. Targets are experimental.

## Decision

Test **8 versus 9 prompt tokens per microbatch** first. The generated backend switches expert implementations at that boundary. Then keep dense work batched and compare the existing grouped expert kernel to a small-group alternative. For decoding, measure the fraction of **whole draft blocks** accepted before widening. A rejected block costs a full verification and serial replay of its committed prefix.

## 1. Count the whole prompt

The [profile](/home/mdhaarith/.cache/q4xe/p1/ver2_w4_prof.log:2689) splits 88 tokens into 64 + 24. Sum `MUL_MAT_ID` rows before `PREFILL`, separately from the single-position final layer, which stays in the residual. Timing excludes model load and context creation.

| Block | Q2 gate/up | Q3 down | Other GPU | Total GPU |
|---|---:|---:|---:|---:|
| 64 | 1663.860 | 744.080 | 829.080 | 3237.020 |
| 24 | 604.483 | 393.322 | 589.425 | 1587.230 |

Wall time 5071.867, GPU 4824.250, gap 247.617. The gap includes any unmeasured synchronization, host and profiling costs. The two batched expert operations account for 67.15% of wall time. The same calculation gives 65.52% in [the initial profile](/home/mdhaarith/.cache/q4xe/p1/dd_w4_prof.log) and 67.76% in [the intermediate profile](/home/mdhaarith/.cache/q4xe/p1/ver_w4_prof.log). Avoid comparing raw speeds to the later heavily slowed run.

For this prompt, projected TPS = `88000 / (3405.745 / expert_speedup + 1666.122 / residual_speedup)`. This is a sensitivity calculation holding all other conditions fixed. It does not extrapolate to long prompts.

| Target | Total budget | Example split: expert / residual | Required speedups |
|---|---:|---:|---:|
| 30 | 2933 | 1267 / 1666 | 2.69× / 1× |
| 50 | 1760 | 850 / 910 | 4.01× / 1.83× |
| 100 | 880 | 425 / 455 | 8.01× / 3.66× |

The expert-only asymptote is 52.82 TPS; 4× alone yields 34.95 TPS. The largest residual targets across both chunks are the two 260-row HC projections (331.76 combined), RMSNorm `(2048,4,N,1)` (180.67) and Q4 GDN projection (158.77). Removing all three would still leave ~995 ms outside the batched experts. Measure the wall gap without profiling, sweep chunk sizes and address the remaining dense work. Report prefix-cache hits separately from fresh prefill.

## 2. The backend already groups experts

The [generated lab backend](/home/mdhaarith/.cache/q4xe/deepbuild/xe-vulkan.cpp:10142) selects a vector path for up to eight token positions. The [custom Q8_1 guard](/home/mdhaarith/.cache/q4xe/deepbuild/xe-vulkan.cpp:9902) has additional constraints, including flags, layout and fusion. The [vector loop](/home/mdhaarith/.cache/q4xe/deepbuild/xe-vulkan.cpp:10112) iterates over token positions. Above eight, [tile selection](/home/mdhaarith/.cache/q4xe/deepbuild/xe-vulkan.cpp:9581) and [expert counting](/home/mdhaarith/.cache/q4xe/deepbuild/xe-vulkan.cpp:9735) build a row map consumed by the [matrix shader](/home/mdhaarith/.local/src/llama.cpp/ggml/src/ggml-vulkan/vulkan-shaders/mul_mm.comp:239). Reuse that work. Log the actual pipeline and tile width `BN`; the profiler's operation name alone cannot identify them.

In the same profile, the 64-token routed pair costs 37.62 ms/input versus 11.55 ms/input in the first five-position verification (57.752 ms). Different inputs, layer counts, precision and graph shapes prevent a causal speedup claim. This is a reason to benchmark crossing the threshold. The [prefill loop](/home/mdhaarith/.cache/q4xe/deep/verify.hpp:173) explicitly submits every 64 positions; changing only `n_ubatch` won't test larger chunks. The [decoder](/home/mdhaarith/.cache/q4xe/deep/decode.cpp:43) also caps context at 4096, logical batch at 128 and microbatch at 64.

### Measured expert overlap

Reconstructed from [Vulkan router logits](/home/mdhaarith/.cache/q4xe/p1/vulkan.diag.trace) using the [trace format](/home/mdhaarith/.cache/q4xe/p1/trace.py:3). Select `ffn_moe_logits-*` with 5376 floats (39 layers × 21 positions; last layer has just one output, excluded). Rank each 256-float row; no ties at ranks 8/9. For every contiguous window of length N, count assignments by expert within each layer. Windows overlap. This is one diagnostic prompt, separate from the copy task; use it to select experiments, not to predict production hit rates.

| N | Assignments/layer | Mean distinct experts | Assignments in groups of 1–2 | Useful slots if BN=4 / 16 |
|---|---:|---:|---:|---:|
| 5 | 40 | 24.69 | 65.0% | 39.5% / 10.1% |
| 8 | 64 | 33.09 | 51.1% | 45.0% / 12.1% |
| 16 | 128 | 50.19 | 35.6% | 53.4% / 15.9% |
| 21 | 168 | 60.62 | 31.8% | 55.8% / 17.3% |

Useful slots = `sum(count) / sum(BN × ceil(count / BN))`, a padding model, not measured GPU utilization. At N=21 there were 1,068 singleton and 509 two-token groups out of 2,364 nonempty groups (6,552 assignments). The [CPU trace](/home/mdhaarith/.cache/q4xe/p1/cpu.diag.trace) gave 60.82 distinct experts per layer and 31.5% of assignments in groups of 1–2. Actual routing can differ even with similar group sizes.

**Candidate:** benchmark a compact vector path for counts 1–2, narrow tiles for 3–8 and the existing grouped path above that. Compare with simply shrinking BN first. Include classification, scatter and synchronization time. Retain original expert slot order and scales. Test gate/up and down independently; do not assume identical crossover points.

## 3. What 51 TPS requires

The [eight-position copy rounds](/home/mdhaarith/.cache/q4xe/p1/ver2_w7.log:2693) took 356.659 and 325.447 (mean 341.053). At perfect acceptance the budget is 156.863, a 54% latency reduction. Only two such rounds were observed. Across all eight rounds, 34 tokens / 1.769420 s = 19.215 decode TPS. Including 5.024285 s of prefill gives **5.00 output tokens/s** for that request, excluding model load. The [serial request](/home/mdhaarith/.cache/q4xe/p1/ver2_serial.log) took about 7.77 s versus 6.79 s speculative: about 12.5% less total time on this sample.

### Rejection is the key constraint

Let B include the pending token, F be the probability all B−1 proposals pass, E be mean committed tokens, T be proposal + checkpoint + verification time, S serial ms/token and R restore ms. The [fast path](/home/mdhaarith/.cache/q4xe/deep/verify.hpp:195) replays every committed token on a rejection. Assuming constant serial cost and no additional mismatch:

`mean round ms = T + R(1−F) + S(E−BF)`

`beat serial iff F > (T+R)/(BS+R)`

This cancellation means that two draft sources with equal token acceptance can have different profitability. Record actual F, E, replay and wall cost by width and workload. Prefer measured net savings `S × committed − round_ms` over a fixed threshold when costs vary.

Using S=88, R=5.4 and the median five-position [copy round](/home/mdhaarith/.cache/q4xe/p1/ver2_w4.log) T=217.676, break-even F is 50.1%. For B=8 at T=341.053 it is 48.8%. These are short-run scenarios. If each next proposal conditionally succeeds with constant probability p, then `F=p^(B−1)` and `E=sum(p^j, j=0..B−1)`. Real proposals are correlated; use empirical distributions in deployment.

| p | B=5 modeled TPS | B=8 modeled TPS | B=8 max T for 51 TPS |
|---|---:|---:|---:|
| 90% | 14.1 | 11.2 | Impossible with assumed replay cost |
| 95% | 17.5 | 15.2 | 29.6 ms |
| 98% | 20.4 | 19.3 | 100.1 ms |
| 100% | 23.0 | 23.5 | 156.9 ms |

Before adding a draft model, time its proposal cost inside T. Before extending width, investigate preserving accepted-prefix state if replay dominates. That must include recurrent and convolution state, KV positions and next logits. A single pre-round snapshot cannot recover intermediate recurrent states by KV truncation alone. Keep the full replay oracle. Full acceptance bypasses serial comparison; test continued generation after full acceptance as well as forced rejections.

### Weight traffic sensitivity

From one single-position profile, sum `m × n × k × calls × bytes/weight` for matrix-vector rows, with Q2_K/Q3_K/Q4_K/Q6_K block sizes 84/110/144/210 bytes per 256, BF16=2 and F32=4. This yields 1,674.38 decimal MB of logical weights: 364.38 routed and 1,310.00 other. This excludes activation, state, cache and other traffic. It is not a DRAM counter.

At B=8, assuming the other weights are read once per batch, routed weights once per assignment imply `(1310 + 8 × 364.38)/8 = 528 MB` per fully committed token. Ideal sharing at 33.09 distinct experts/layer would yield `(1310 + 364.38 × 33.09/8)/8 = 352 MB`. At 51 TPS these scenarios require 26.9 or 18.0 GB/s for weights alone. Neither is an achieved rate. If dense weights are reread or drafts fail, costs rise. At 30 GB/s the 156.9 ms budget fits 4.71 GB total; the no-expert-sharing scenario already consumes 4.23 GB. Measure read + write bytes per emitted token, background traffic and clocks together. Do not infer DRAM saturation from a GPU streaming benchmark.

## 4. Handoff to Helium, in order

1. Preserve versioned SPIR-V and backend hashes. Reproduce serial, ver2 and ver3 under comparable conditions; never label rebuilt artifacts as original without matching hashes.
2. Use the same resident model and identical prefix tokens. Test 72 tokens with chunks 8 and 9 (both divide 72); then 576 tokens at 8, 9, 16, 32 and 64. Request only final logits. Log actual dispatch, BN, group histogram, per-operation time, wall prefill and next-logit differences. Vary only expert dispatch at a fixed shape to isolate cause. Check precision changes separately. If small chunks win only for experts, keep larger dense batches.
3. Benchmark narrow tiles before building a hybrid. In parallel in the research plan, budget the 260-row projections, normalization and wall gap. Measure warm fresh prompts, cold first use and exact prefix reuse separately. Include 512/2048-token fresh prompts and report time to first token.
4. For decode, use matched serial runs on prose, code, edits and copy. Include no-draft rounds, committed counts, full acceptance, rejection offsets, replay, drafting and wall time. If B=8 cannot approach 157 ms with known-correct proposals, identify the limiting operations before investing in a larger drafter. Benchmark wider verification only with a working kernel and a measured budget for its expected commitments.
5. Keep hardware protections and memory guards intact. Alternate finalists with three pairs, comparable starts within 2°C, separate warm-up and sustained windows. Verify rejection at every position, whole-block continuation and mixed sequences against serial. Expand forced-prefix quality tests and report paired uncertainty against independent references. No production changes.
