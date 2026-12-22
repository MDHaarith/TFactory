# Project Intergalactic Slingshot — Qwen4 on Iris Xe

**Owner:** Helium for implementation and live tests. **Scope:** isolated lab, one local conversation, Intel Iris Xe 80 EU, 24 GB asymmetric DDR4. **Revision:** 2026-12-21. Slingshot defines the sustained chat and long-context goals. MobiInfer supplies techniques to evaluate. The [earlier analysis](QWEN4_MOONSHOT_ANALYSIS.md) contains traffic estimates, not hardware counters.

## Current milestone — prove useful output and long-context retention

This section supersedes the original execution order at the end. Preserve the [archived candidate](/home/mdhaarith/.cache/q4xe/archive/smart31_87pps_20261221/SHA256SUMS.txt) for diagnosis. Keep the pre-change archive. Strict prompt input, native suffix removal, grouped verification, shape-dependent dispatch and an expert trace now exist. Their correctness and sustained performance are still open.

**What the December 21 logs establish**

- The [eight-position run](/home/mdhaarith/.cache/q4xe/p1/smart_b8.log:4084) committed 48 tokens in 48 rounds over 12.380804 seconds, or 3.88 TPS in a failed reference-token test. All 41 rounds with seven proposals accepted zero. The mean of those 41 rounds including first use was 267.60 ms; `8 / 0.2585 ≈ 30.95` is a hypothetical rate at a selected latency. At a 260 ms verifier cost, 30 TPS needs 7.8 committed tokens per round before drafting, leaving only 6.67 ms for all other work at perfect acceptance. No ordinary-chat claim follows. The [short serial control](/home/mdhaarith/.cache/q4xe/p1/ora_ser_prose_512.log:3850) measured 11.67 TPS across 48 tokens.
- [Six positions](/home/mdhaarith/.cache/q4xe/p1/smart_b6.log:3754) and [eight positions](/home/mdhaarith/.cache/q4xe/p1/smart_b8.log:3754) both predict 4265 instead of 680 on the **first** verified row at position 512, before any rollback. The [earlier grouped run](/home/mdhaarith/.cache/q4xe/p1/ora_grp_prose_n512_w7.log:3754) accepted the first seven proposals and later diverged. The [oracle loop](/home/mdhaarith/.cache/q4xe/deep/decode.cpp:235) advances through a fixed continuation after changing the live prefix. Subsequent mismatches cannot measure a learned draft's acceptance.
- [512 fresh tokens](/home/mdhaarith/.cache/q4xe/p1/gdnwy_base_unprof.log:2655) reached 87.02 PPS and [2,048](/home/mdhaarith/.cache/q4xe/p1/prefill_2048_nr.log:2655) reached 62.34 PPS in separate trials. Qualification is pending. Leave the experimental WY GDN off. Isolate the normalization path that changed the first greedy prediction before using it as a teacher.

**Next runs, in order**

1. **Reproduce the first wrong row.** Regenerate serial references on the exact candidate with identical prompt IDs, flags, chunk and state. Keep the frozen independent reference too. At one restored prefix, test B=1 through 8 with `DEEP_SMART_VER` off/on, then vary grouped dispatch, small Q2, and prefill normalization individually. Compare row zero, top-two margins and the first diverging layer. Hold the first input fixed and change only later candidates; check that causal output stays invariant within the declared numerical tolerance. Check activation precision, per-column strides and mask placement. Do not attribute the mismatch to a particular shader until isolated.
2. **Separate timing, equivalence and acceptance.** For timing, replay fixed blocks at identical prefixes with resets outside the measured region and label the rate verified positions/s. For equivalence, fail at the first differing token or reset both states to an identical reference prefix. For real throughput, generate proposals from live committed history and measure emitted tokens, including no-draft rounds, rejection, deferred replay and streaming. Count a successful run only after checking summaries, not just process exit codes.
3. **Repair the validation tools.** The [native probe](/home/mdhaarith/.cache/q4xe/deep/verify.hpp:295) generates `width + cont + 4` future tokens. The [alternating test](/home/mdhaarith/.cache/q4xe/deep/verify.hpp:409) consumes `g = 2*width + floor(width/2) + 3` before checking `cont` more. For width 7 and 32 continuation checks, it can read through `gold[51]` with only `gold[0..43]` available. Reserve sufficient context, generate the full reference and bounds-check every access. This is a latent defect distinct from the [observed rejection-six mismatch](/home/mdhaarith/.cache/q4xe/p1/nprobe_w7_ver.log:3789). Compare logits at the same post-replay position; the current continuation calls pass a null reference. Re-run section 3.2.
4. **Separate prompt and decode expert traces.** [Trace numbering](/home/mdhaarith/.cache/q4xe/deep/decode.cpp:132) advances by the final layer's output count. During 512-token prefill that layer produces one row. [Decode restarts at step 1](/home/mdhaarith/.cache/q4xe/p1/route_prose_512.tsv:19971), and the [reader](/home/mdhaarith/.cache/q4xe/p1/les_sim.py:37) overwrites 1,872 step/layer entries. Key by phase, actual position, batch and layer; reject duplicate keys. Exclude missing layers from averages. Separating the saved rows gives 2.30 assignments per distinct expert over eight-token windows for 39 complete prompt layers, and 2.41 for 48 serial decode tokens across 40 layers. These are reuse opportunities. Recapture actual verification routes before selecting an LES policy.
5. **Restore the long-context milestone now.** Run a trusted serial build on unique 5,120, 10,240 and 15,360-token inputs before waiting for DFlash2. Compare the current mask fallback, upstream row generation and 8:1 GQA separately (section 7). Include 256 generated tokens, then append a second turn, checking an early fact and a late correction against a fresh replay. Reuse only the exact common prefix with consistent KV, recurrent, PLE and indexer state. Log actual reuse, fresh PPS, time to first visible token and memory. Qualify the winners under section 10. Keep 20,480 as extra headroom and 32K as a stretch after 15K passes.
6. **Test a compatible, untrained-by-us DFlash2 draft locally.** Compare it against a matched serial build after the verifier is reliable. Prototype full-vocabulary device reduction and target weight reuse where measured. For a realistic six committed tokens, 30 TPS requires at most 200 ms total. At 51 TPS even eight commits allow only 156.86 ms. If verification alone exceeds a budget, training cannot close that gap at the same width.

## 1. Success criteria and limits

| Workload | Target | Wall-time budget |
|---|---:|---:|
| Fresh prompt, 512 / 2,048 tokens | ≥100 prompt tokens/s (PPS) | ≤5.12 / 20.48 s |
| Fresh prompt, 5,120 / 10,240 / 15,360 | Report 100 PPS goal separately at each depth | ≤51.2 / 102.4 / 153.6 s |
| Ordinary chat through 5,120 populated tokens | ≥30 generated tokens/s (TPS) | ≤33.33 ms/token |
| Ordinary chat above 5,120 through 10,240 | ≥25 TPS | ≤40 ms/token |
| Ordinary chat above 10,240 through at least 15,360 | ≥20 TPS | ≤50 ms/token |
| Favorable speculative workload, identified in advance | ≥51 TPS | ≤19.61 ms/token |

Treat these as research goals. Report the first populated depth and any boundary crossed during generation. For a strict tier test, end the scored intervals at the tier boundary. Also run sessions starting exactly at each requested depth. Report code, structured output, editing and verbatim copying separately. A high copy score cannot qualify ordinary chat.

- Freeze the Qwen4-35B-A3B Q2_K shards, PLE file, tokenizer, template, shared experts, all eight router-selected experts, routing weights, reduction order, native attention selection and full 248,320-token target vocabulary. No target retraining, requantization, expert dropping, activation skipping, context truncation or target shortlist. Quantization experiments apply to the separate drafter.
- Preserve existing PL1, thermal, memory, swap and service protections. Stop on a guard event or live service demand. No second resident target, forced cache flush, service restart, power change or private chat export. Kaggle is authorized if needed for draft work under section 8. Deployment, paid resources and other external compute require separate approval.
- Use independent Xe implementations or compatible upstream changes. Review MobiInfer's [license and additional terms](https://github.com/IPADS-SAI/Mobiinfer-Android/tree/b7e24b0b133b980d4171bf038e48f77f5f906756) before copying code. Snapdragon results describe a different platform. The [launcher](https://github.com/IPADS-SAI/Mobiinfer-Android/blob/b7e24b0b133b980d4171bf038e48f77f5f906756/tools/server/run-android-qwen4-server.sh#L109-L191) provides experiment settings; it does not identify every option used for published results.

## 2. Freeze the baseline and fix measurement

Historical controls from December 20, retained for reproduction:

- [512-token prefill](/home/mdhaarith/.cache/q4xe/p1/fm0_p1.log:2656): 6,101.522 ms, 83.91 PPS. Save **981.522 ms** (16.1% of wall time) to reach 100 PPS. Preserve grouped Q2/Q3, batched normalization and the explicit `FACTOR_M=0` shader as candidates. The factored variant lost both recent comparisons.
- [5K](/home/mdhaarith/.cache/q4xe/p1/ctx_5k_8k.log:2656) and [10K](/home/mdhaarith/.cache/q4xe/p1/ctx_10k_12k.log:2656): repeated input, 45.31 and 33.96 PPS, only 16 decode rounds each. Preserve the 2,186.589 ms first 5K round in user-visible latency. Instrument pipeline compilation, graph allocation, faults and first synchronization before attributing it. The [16K allocation](/home/mdhaarith/.cache/q4xe/p1/ctx_16k_alloc.log:2656) and [20K allocation](/home/mdhaarith/.cache/q4xe/p1/ctx_20k_alloc.log:2656) each processed 512 tokens.
- [Width-seven copy run](/home/mdhaarith/.cache/q4xe/p1/rs_seq_7_w7.log:3754): 34 committed tokens / 1.838947 s = 18.49 TPS by round accounting. Its only two eight-position rounds took 334.030 and 304.775 ms. No draft was rejected. These numbers provide no ordinary-chat or rejection-cost estimate.
- [Prior quality results](QWEN4_LAB_RESULTS.md) show CPU/Vulkan differences. Keep three references: stock Vulkan for implementation changes, the preserved lab serial build for optimization comparisons, and independent CPU diagnostics on selected identical prefixes. Label their differences explicitly. A candidate must clear quality checks independently of its speed.

### Make every run reproducible

1. Capture the dirty TFactory working tree separately from `/home/mdhaarith/.cache/q4xe/deep`, generated `deepbuild` backend, and `/home/mdhaarith/.local/src/llama.cpp`. The local upstream source lacks Git metadata. Hash sources, loaded libraries, SPIR-V, model shards and PLE. Record compiler, driver, GPU capabilities, command, environment, seed, prompt token hashes, cache types, chunk, batch, output count and rollback depth. Preserve working binaries before rebuilding.
2. In [decode.cpp](/home/mdhaarith/.cache/q4xe/deep/decode.cpp:19), add a strict corpus mode: require sufficient real token IDs, fail on a tokenization error before expansion, and handle the existing 65,536-byte input limit with validated token files or bounded streaming. Keep repetition only in labeled stress tests. Check the actual context limit, output slots, `n_batch` and `n_ubatch`; verification must fit a single microbatch. Reserve generation and outstanding proposals. For 15,360 input plus 256 generated and up to seven proposals, 16,384 fits.
3. Record monotonic timestamps for model load, request arrival, prompt start/finish, first visible token, every emission and completion. The [lab loop](/home/mdhaarith/.cache/q4xe/deep/decode.cpp:126) times rounds around a pending token; its per-round totals exclude printing and can compute a final unused prediction. Keep these diagnostics separate from user-visible throughput. Record actual draft inputs after end-token filtering.
4. Save a manifest, round records, per-operation profile, system trace, quality report and summary for each run ID. Log actual dispatched kernels and fallback reasons. Align GPU timestamps with host time; never sum overlapping work twice. Recheck speed without instrumentation. Log clocks, PL1 duty, temperature, power where available, page faults, swap, memory pressure, cgroup usage, queue gaps and submissions.

**Exit:** reproduce serial, grouped prefill and copy controls on fixed inputs, with every output accounted for. Investigate unexplained changes before comparing variants.

## 3. Establish the verification ceiling and remove replay

### 3.1 First runnable matrix

Use a fixed greedy continuation from serial execution. At identical positions supply the known-correct future tokens directly to verification, bypassing the heuristic proposer. Check each batched prediction against serial before calling it a perfect round. Record any discrepancy. Include real drafting later.

| Case | Positions including pending token | What changes |
|---|---|---|
| Serial | 1 | Reference latency, same prefix and clocks |
| Existing verifier | 3, 5, 6, 8 | 2, 4, 5, 7 proposals; start with six positions |
| Grouped verifier | Same | Toggle `DEEP_GRP_VER` with matched grouped shader binaries |
| Recovery | Same | Full acceptance, rejection at each offset, mixed patterns |
| End-to-end | Same | Real n-gram or learned proposals, policy, sampling and recovery |

Start at 512 with prose and code. Repeat the fastest correct widths at 5K, 10K and 15K. Use five proposals because the Android launcher defaults to that horizon. Keep seven because it exercises the current maximum. Record the actual width histogram.

`E = total committed / total rounds`, including rounds without proposals. `T = total elapsed ms / total rounds`. A configuration needs `T ≤ 1000 × E / target_TPS`. It beats a serial reference costing `S` ms/token when `S × E − T > 0`. Include draft, checkpoint, verifier, synchronization, recovery and deferred work. For each width calculate remaining draft budget after measuring target work.

| Mean committed per round | 20 TPS | 25 TPS | 30 TPS | 51 TPS |
|---:|---:|---:|---:|---:|
| 3 | 150 ms | 120 ms | 100 ms | 58.82 ms |
| 4 | 200 ms | 160 ms | 133.33 ms | 78.43 ms |
| 6 | 300 ms | 240 ms | 200 ms | 117.65 ms |
| 8 | 400 ms | 320 ms | 266.67 ms | 156.86 ms |

At the observed 319.4 ms for two eight-position copy rounds, reaching 51 TPS at that width would require about 51% less time even at perfect acceptance. If a width cannot meet its budget with free, correct proposals, work on the target path first. A width can still qualify for a lower goal.

### 3.2 Native rollback with an independent reference

The existing [verifier and probe](/home/mdhaarith/.cache/q4xe/deep/verify.hpp:183) restore a snapshot and replay the retained prefix. `rs_replay=true` alone cannot validate the new path.

1. Keep the serial replay reference. Configure `DEEP_RS_SEQ` to cover the maximum rejected suffix. Verify effective depth and one-batch execution. Test full, reusable, partial and device checkpoint costs independently. Retain a recoverable checkpoint while qualifying native rollback.
2. For `inputs = [pending, drafts...]` at position `pos`, let `a` be the matching draft prefix length. Commit exactly `1+a` inputs. Save `predictions[a]` as the next pending token **before** modifying state. If all match, retain the verified batch. Otherwise attempt `llama_memory_seq_rm(mem, 0, pos + 1 + a, -1)`. Check success and the final sequence position. The [hybrid cache](/home/mdhaarith/.local/src/llama.cpp/src/llama-memory-hybrid-idx.cpp:183) tries recurrent removal first; [recurrent replay](/home/mdhaarith/.local/src/llama.cpp/src/llama-memory-recurrent.cpp:248) may defer work to the next batch.
3. On refusal, stale state or a mismatching prediction, restore the pre-round state and use serial replay. If safe recovery is unavailable, abort the candidate run. Synchronize draft history, masks, sampler, penalties, stop conditions, grammar state and token counters with the committed prefix only.
4. Force each rejection offset at widths 2/4/5/7, plus alternating failures, full acceptance, terminal tokens, last partial batches, pool boundaries and chunk crossings. Compare live KV entries, recurrent/conv/PLE state, pooled keys, next logits and at least 32 subsequent tokens after deferred work settles. Compare logical state when representation differs. The current snapshot guard is 512 MiB; preflight serialized size. Use independent sequential reruns and bounded layer readbacks at long context. Keep the guard in place. Mark incomplete validation explicitly.

**Exit:** no silent fallback, skipped position, stale cache or greedy mismatch. Compare cumulative latency including the following batch. Remove routine checkpoint work only if the recovery mechanism has been proven for all enabled shapes.

## 4. Optimize verifier and serial kernels

Rank work by measured milliseconds per committed token. Re-profile after each accepted change. The proposed order below can change with evidence.

1. **Output head and sampling.** [Current host prediction](/home/mdhaarith/.cache/q4xe/deep/verify.hpp:54) scans every float. Eight full output rows represent 7.58 MiB. Measure readback, stalls and scan separately. Test `DEEP_REUSE` for shared Q6 head reads. Add batched device argmax over the entire vocabulary with reference tie handling, finite-value checks and one small readback. The current GPU mode rejects nonzero width; add an explicit audited verifier path. Keep complete logits accessible for audits and distribution-preserving sampling.
2. **Expert reuse.** [Grouped verification dispatch](/home/mdhaarith/.cache/q4xe/deep/xe_qwen4.cmake:637) already exists. Compare vector, grouped and hybrid execution. Set `DEEP_Q2GRP`, `DEEP_Q3GRP` and their matching `DEEP_Q2_ROWS`/`DEEP_Q3_ROWS` explicitly. Unset presence-based flags to disable them. Record actual dispatch with `DEEP_TRACE_ID`; clear tile overrides. Count distinct experts and row occupancy. Try vector work for 1–2 rows, narrow tiles for 3–8, larger tiles above that. Count classification, scatter and synchronization overhead. Select Q2 gate/up and Q3 down independently.
3. **Dense and recurrent reuse.** Test shared input loads, tiled multi-column Q4 recurrent projections, grouped RMSNorm, fused hyper-connection mixing and convolution/recurrent updates. Preserve dependency order. Confirm Q2/Q3 scales and accumulation behavior. Validate sampled activations and router boundaries before whole-model tests.
4. **GPU scheduling.** Reuse command recording for stable shapes, with invalidation for changed bindings, routes, positions and rollback. Coalesce submissions only where host fences or queue gaps are measured. Test CPU submission policy under PL1 separately. Keep a serial fast path at every depth.

**Exit:** the winning variant reduces unprofiled wall time at its intended widths. Reject kernel-only gains that disappear in full inference. Track serial speed separately to prevent a weak reference from inflating speculative gains.

## 5. Apply MobiInfer expert scheduling and storage techniques

Start with the [LES scheduling design](https://github.com/IPADS-SAI/Mobiinfer-Android/blob/b7e24b0b133b980d4171bf038e48f77f5f906756/docs/les/lookahead-expert-scheduling.md). On integrated Xe, CPU and GPU compete for DDR4. Keep direct access to resident weights as the control.

1. **Offline trace first.** Record per-layer ordered top eight and weights, batch position, page residency where visible and timestamps. Compare last-token same-layer reuse against predictions available one and two layers ahead. Use past information only. Deduplicate requests, refine at the adjacent layer, start with a queue of four. Score useful bytes ready before demand, late bytes, wasted bytes, misses and the upper bound from perfect foresight.
2. **One expert list per layer per batch.** Map each distinct selected expert to its token/slot pairs. Reuse tiles, execute ready experts while demand misses complete and reduce into the original slot order. Every missed selection must execute. Never issue a CPU round trip per layer solely to observe routing. Cancel stale prefetch generations safely after rejection.
3. **Reversible layout.** Test native contiguous access against a tiled sidecar built one layer at a time. Preserve every code and scale and prove byte-exact reconstruction. Measure packaging time, disk cost, peak RSS, effective bandwidth and amortization. Compare direct access, layout alone, prediction alone and both.
4. **Elastic storage.** If faults or duplicate staging dominate, share bounded slots between prefill and decode. Admit the actual union of selected experts, protect in-flight tiles, reserve demand capacity, evict unused prefetched pages first and fall back to direct execution when capacity is insufficient. Tune per-layer retention from held-out traces. Disable speculative reads when memory pressure or wasted traffic rises. Test storage streaming only for demonstrated storage stalls.

**Exit:** retain lookahead only where total waiting and wall time improve without violating memory limits. Keep grouped execution even if explicit prefetch loses. Report bytes per committed token, cache hits, fault counts and measured stalls together.

## 6. Reach 100 fresh PPS

1. Run uncached inputs of 512 and 2,048 tokens at chunk sizes 128, 256 and 512. Request only final prompt logits. Distinguish model cold start, resident weights with empty sequence state, and exact prefix reuse. Record time to first visible token separately.
2. Build a per-chunk ledger: routed Q2/Q3, dense and shared experts, 260-row hyper-connection projections, normalization, GDN, attention/indexer, PLE gather, output head and host gaps. Use the new profile to allocate the 981.522 ms saving. Historical 88-token profiles cannot establish the current split.
3. Tune expert layouts and row counts first where dominant. Compare separate and fused normalization/mix, then selective split-K for wide, underfilled dense projections. Check arithmetic against the reference after each change. Keep `FACTOR_M=0` unless new paired evidence reverses the result.
4. Deduplicate required PLE pages by token, merge adjacent spans, and request only required rows ahead of use. Check what the current graph already gathers before layer zero. Compare no prefetch, bounded asynchronous hints and an earlier gather. Count actual faults and CPU stalls. Keep the PLE convolution state synchronized with rollback.
5. Repeat on 5,120, 10,240 and 15,360 real prompt tokens. Plot incremental chunk time against populated depth. If later chunks slow disproportionately, isolate attention and indexer costs using section 7 before repeating short-prompt tuning.

**Exit:** report each prompt length separately with latency, PPS and first-token quality. If a grouped path changes the first greedy prediction, hold it out of the parity-qualified build until the divergence is resolved.

## 7. Sustain speed as context grows

1. In a separate source snapshot, apply or update through [Vulkan row construction #34421](https://github.com/ggml-org/llama.cpp/pull/34421), including shader generation, backend registration and tests. Reapply Xe integration with anchor checks. Confirm subgroup basic, ballot, full subgroups and 256-thread workgroups. Log the exact operation, shape, alignment and backend on each failed probe.
2. Compare current masked attention, sparse mask gathering and native row-list attention at matched depths. The [Qwen4 graph](/home/mdhaarith/.local/src/llama.cpp/src/models/qwen4exp.cpp:969) needs both I32 row IDs and a per-query mask. Test single-query lists for decode/verification and grouped lists for prefill. Cover padding, invalid picks, duplicates, causal boundaries, incomplete pools and rollback across four-token pools. Keep native selection of up to 512 four-token pools plus tail. Verify selected cells against the mask reference.
3. Profile incremental key pooling, index scoring, selection, compaction and attention separately. Preserve existing persistent pooled keys; validate invalidation on rejected prefixes. At saturated selection the graph pads a single 2,051-entry bound to 2,304 and an eight-query group to 18,432 entries. Measure padding work and actual reads before preferring grouped lists at moderate depth.
4. Compare generic Vulkan with a genuine 16-query-head / two-KV-head, 256-dimensional specialization. The [existing Xe dispatch](/home/mdhaarith/.cache/q4xe/deep/xe_decode.cpp:1805) assumes 4:1. Implement 8:1 indexing, shared K/V loads, per-query masking and reductions. Test one eight-head tile versus two four-head tiles sharing a KV head. Validate single-token, verification and prompt shapes separately. Retain the generic path for unsupported shapes.
5. Check 2K, 4K and nearby dispatch boundaries, then 5K, 8K, 10K, 12K and 15K. At 16,384 allocated positions the logged KV buffers total 400 MiB before recurrent state and scratch. Measure actual residency, PLE working set, draft buffers, cgroup usage and peak checkpoint cost. Trial 256-token KV pages only when allocation, locality or pressure justifies them. Preserve all visible context and original cache precision.

**Exit:** a populated 15,360-token prefix with generation headroom, multi-turn follow-up, long-range retrieval and successful rollback. Report where the masked path wins and keep a measured crossover policy. A successful allocation alone earns no throughput claim.

## 8. Add Qwen4 DFlash2, then align the draft if needed

### Compatibility and inference

- Isolate [feature selection #33695](https://github.com/ggml-org/llama.cpp/pull/33695) and verify the [vocabulary dependency #34791](https://github.com/ggml-org/llama.cpp/pull/34791). Compare a stock updated runtime, updated plus Xe, and the preserved local build. Verify generated backend and installed library agree. The lab currently proposes history matches; generic DFlash support in llama.cpp does not connect a learned model to this verifier.
- Obtain a licensed, hashed Qwen4-specific draft for the lab. Check vocabulary mapping, mask/control IDs, tokenizer, block size, selector and `dflash.target_feature_tap`. [RadixArk's source config](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2/blob/main/config.json) lists 19/23/27/31/35; [MobiInfer's recipe](https://github.com/IPADS-SAI/Mobiinfer-Android/blob/b7e24b0b133b980d4171bf038e48f77f5f906756/docs/draft-quant-drift-alignment-guide.md#L225-L236) lists 20/24/28/32/36. Resolve layer numbering and actual tensors through conversion. Use mixed attention input for drafts trained on it. Fail closed on unknown or incompatible features.
- Validate host-copied features first, then device-buffer injection where supported. Check capture overhead with drafting disabled. Keep target and draft positions aligned through n-gram rounds, partial acceptance and serial fallback. Test whole-graph draft batching, CPU versus GPU selector and minimal synchronization. Include draft-prefill overhead, first token and memory.
- Start with Q8_0 draft, then Q4_0 and Q4_0 with a higher-precision selector. Compare identical prompts at proposal counts 2, 4, 5 and 7. Record proposed, actually verified, first rejection, full-block success, mean committed, draft time, correction time and total wall TPS. Score ordinary prose independently.

### Draft-only training decision

If a correctly connected draft lacks acceptance, measure the potential gain with ideal proposals at the same draft cost. If that still misses the workload budget, return to verification or draft execution. Otherwise:

1. Freeze the parity-qualified target. Split public prompts by source into training, tuning and sealed evaluation sets. Include original prose, conversation, reasoning, multilingual material, code, structured output and long-context turns. Deduplicate across splits.
2. Generate on-policy target continuations. Capture the exact five training features, target IDs, top logits and control tokens. Validate any alternate capture backend against Xe on the same prefixes before using it. Estimate storage and compute first.
3. Start with supervised next-token and distribution matching on the draft selector and projections. Add position weighting for accepted-prefix length, then quantization-aware training for the intended draft format. Compare each against an unchanged draft. Use [MobiInfer's draft alignment work](https://github.com/IPADS-SAI/Mobiinfer-Android/tree/b7e24b0b133b980d4171bf038e48f77f5f906756/tools/draft_align) as a reference. Preserve a frozen copy and reproducible training manifest.
4. Select on held-out end-to-end tokens/s, acceptance by offset and cost, then test once on the sealed set. Reject gains confined to training prompts or copying. Recheck target equivalence after conversion.

### Kaggle execution if alignment is justified

The user authorized Kaggle if needed. The local CLI reports version 2.2.5. Check authentication, accelerator availability, quota and storage at launch. Use a private notebook and private, versioned data. Use only public or synthetic prompts and assets permitted for this use. Keep private conversations, credentials, local paths and unrelated project files out of uploads and logs.

1. Measure ordinary-chat acceptance with a compatible baseline draft. For each width, estimate the best possible throughput with perfect acceptance at measured verifier plus draft cost. Spend GPU time only when improved acceptance can yield a meaningful end-to-end win. Do not train on mismatched verifier output.
2. Prefer local capture from the frozen validated target. Transfer only necessary, permitted training shards and metadata. Five 2,048-element FP16 features cost 20 KiB per token before labels. Start with a small smoke test, validate layer order and quantized export on Xe, then scale within quota. Keep evaluation prompts sealed locally.
3. Train the **draft only**. Begin with the selector and projections, then evaluate quantization-aware training. Save resumable checkpoints, split IDs, hashes and training metrics. Export a compatible draft and keep the original for paired tests.
4. Return the artifact to Iris Xe. Compare no draft, original draft and aligned draft on the same fresh held-out workloads, including capture cost, memory and sustained wall TPS. Keep the simpler path if alignment fails to improve useful output. Kaggle throughput cannot qualify local targets.

## 9. Adaptive decoding and optional trees

Use [MobiInfer's controllers](https://github.com/IPADS-SAI/Mobiinfer-Android/blob/b7e24b0b133b980d4171bf038e48f77f5f906756/common/speculative.cpp#L1629-L1724) as independent experiments. Some are disabled by default there.

1. Compare serial, existing lookup, unique non-overlapping prompt matches, DFlash2 alone and combined policy. Index long histories incrementally. Reuse a reliable cheap match when its measured return wins. Avoid running the learned draft on the same round unless needed to maintain history; charge all refresh costs.
2. For each depth and proposal source, estimate the probability of accepting at least `j` proposals. Expected committed tokens for width `w` are `1 + Σ(j=1..w) P(accepted ≥ j)`. Choose the best measured ratio of total committed tokens to total time among serial and supported widths. Include no-draft rounds, draft cost, rejections and synchronization. Never use future route information.
3. Start with static width winners, then add recent acceptance, entropy truncation and I/O pressure one at a time. As initial tunable safeguards, require a predicted 5% win to switch, return to serial after two losing 16-round windows, and re-evaluate after 32 serial rounds. Skip exploration near end-of-generation or under pressure. Freeze thresholds before held-out evaluation.
4. Qualify greedy first. For sampled chat, use a proven distribution-preserving acceptance/correction implementation with the actual proposal distribution and full transformed target distribution. Validate deterministic proposals, zero-probability cases, temperature, repetition penalties, grammar and stop tokens. Compare empirical distributions on controlled tests and matched task quality. Fall back to serial for unsupported samplers. Same-seed text identity alone cannot certify sampled equivalence.
5. Only if first-rejection data show frequent near misses and verification has spare capacity, trial a small conditional speculation tree under the same total row budget. Require branch-specific causal masks, positions, KV, recurrent, PLE, indexer and sampler state. Compare with the best linear policy. Stop if branch management costs exceed extra committed tokens.

## 10. Qualification, reporting and handoff

**Screen cheaply, then qualify finalists.** Proposed sampling counts and decision thresholds below are experimental controls, subject to tightening before the first run.

- **Functional:** test quantized block reconstruction, shape edges, reduction order, router IDs/weights, attention selections, finite logits, end tokens and state recovery. Test short and long contexts. Report first divergent layer and token, top-two margin, full-logit cosine and maximum error. Preserve the existing 0.999 cosine screen for CPU-equivalence claims; report unresolved reference differences separately.
- **Model:** begin with at least 32 held-out prompts and 4,096 scored teacher-forced positions, then expand finalists to at least 20,000 positions across domains. Pair by prompt. Compare perplexity, greedy agreement and task results with the frozen reference. Require exact greedy continuation for claimed lossless greedy verification. Investigate every changed output. Include retrieval near start/middle/end, multi-turn corrections, runnable code tests, math answers and valid JSON. A cosine score or aggregate perplexity alone cannot establish unchanged quality.
- **Performance:** use short 32-token burst screens. For finalists, two minutes of warm-up followed by ten measured minutes of decode per configuration and depth, across independent requests with up to 256 generated tokens each. Accumulate actual decode time, report total session time including prefill separately, and preserve natural stops. Run at least three alternating matched pairs with starts within 2°C and comparable background load. Do not run competing GPU trials concurrently. Report each minute, pooled throughput, last five minutes, p50/p95 inter-token and inter-burst delays, first-token latency, peak memory, PL1 and guard events.
- **Decision:** advance an optimization only when repeatable wall-time improvement survives paired testing and all relevant quality and memory checks. Use paired request/run uncertainty, add pairs when results are noisy, and keep inconclusive results labeled. For a sustained target, require both pooled and final-five-minute TPS at the named depth and disclose between-run spread. Report favorable 51 TPS as burst or sustained according to the actual test. Never pool it with ordinary chat.
- **Ablation:** serial → verifier and rollback → grouped reuse → expert scheduling → attention → learned draft → controller. Measure every addition against its immediate predecessor and remove each major feature from the combined winner once. Run prefill comparisons independently. Keep winning paths selectable by shape. Preserve one-command access to the pinned baseline in the lab.
- **Handoff:** deliver source patches, exact run commands, manifests, raw records, quality failures, scorecard by workload/depth, recommended defaults and fallback switches. First reproduce the winning lab result in an isolated TFactory build. Verify production-compatible memory limits and request cancellation there. Leave the current service, model files and context settings unchanged pending explicit approval.

### Original work breakdown (see current milestone for ordering)

| Order | Deliverable | Decision it unlocks |
|---|---|---|
| 1 | Frozen controls, strict inputs, clocks, prompt and router traces | Trustworthy baseline, first bottleneck |
| 2 | Six-position known-proposal experiment, width sweep, forced rejections | Affordable widths and native rollback safety |
| 3 | Grouped verification, full-vocabulary device reduction, serial kernel profile | Whether verification can afford a learned draft |
| 4 | LES trace simulation, layout and prefill trials | Whether prefetch helps; progress toward 100 PPS |
| 5 | Vulkan QSA, real 8:1 GQA and populated-depth tests | Context-dependent dispatch and memory policy |
| 6 | Compatible DFlash2 with measured feature and selection costs | Whether draft-only alignment can pay off |
| 7 | Adaptive policy, conditional alignment and optional trees | Best verified strategy by depth and workload |
| 8 | Combined ablations, sampled chat and sustained qualification | Evidence for a separate deployment decision |

Offline trace work, source compatibility checks and corpus preparation can start immediately. The first report should include serial cost, six-position verification cost, forced-rejection recovery cost, measured prompt breakdown and predicted versus useful expert fetches. Name the largest remaining measured cost and the next experiment even if no goal has been reached.
