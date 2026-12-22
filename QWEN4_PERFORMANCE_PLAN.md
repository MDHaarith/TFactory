# Qwen4 35B A3B Q2_K: performance and quality experiments

Scope: one local chat, Iris Xe 80 EU, original checkpoint and embedding file, existing package power settings. No smaller model. Isolated test builds only. No automatic deployment.

## Targets and evidence

| Sustained / burst TPS | Sustained / burst budget | Status |
|---|---:|---|
| 4 / 6 | 250 / 167 ms | First milestone |
| 6 / 8 | 167 / 125 ms | Second milestone |
| 8 / 10 | 125 / 100 ms | Stretch target; requires measured gains beyond expert work |
| 10–12 / 15 | 83–100 / 67 ms | Exploratory; establish burst feasibility first |
| 20 sustained | 50 ms | Outside the delivery plan under current constraints |

The historical 2.26 TPS median used 96-token requests at 8K context under heavy power limiting. Reproduce it before comparing. The 4.92 TPS sample was a 12-token profile. The user-service journal for task 64 shows 41/41 offload, 4096 context capacity, 24 prompt tokens, 11 freshly evaluated, 34 generated, and 4870.06 ms decode. That is 33 timed intervals, 6.78 TPS. No synchronized PL1 trace was established. Exclude it from sustained comparisons.

The recent isolated full-model runs matched 128 greedy tokens across four requests (two prompts repeated). Aggregate decode was 0.66 versus 1.08 TPS. Keep those builds as candidates. Do not transfer that ratio to another baseline or infer CPU parity.

### Local measurements and external evidence

The i5-1155G7 has 80 enabled EUs. Historical burst: 4.92 TPS (~203 ms/token); the 12-token run lacks synchronized clock and PL1 telemetry. Historical longer-run median: 2.26 TPS (~442 ms/token), with run-average GPU clocks around 260–445 MHz and PL1 flagged in 915/994 samples at 13.5 W. Treat power throttling as a leading explanation. These runs do not isolate its contribution or establish a ten-minute baseline.

[llama.cpp issue #34069](https://github.com/ggml-org/llama.cpp/issues/34069) used an i7-1255U, LPDDR5-5200 and a pruned UD-IQ2_XXS checkpoint. Its 98% busy at 1249 MHz and ~130 ms profile belong to that system. Its Vulkan logger serializes work. The listed categories total 113.3 ms; the ~16.7 ms difference has no established attribution. Use the categories as a checklist only. Do not infer local expert share, CPU synchronization cost, burst clock, or throughput from that report.

## P0. Establish a comparable local reference

1. Run the original service backend, integrated kernels without drafting, and integrated kernels with drafting. Pin the runtime revision, shader hashes, model hashes, prompt token IDs, sampler, context, batch sizes, cache policy and seed. Include the old 8K protocol separately from the 4K service protocol.
2. Separate load, prompt processing, first token and generation. Report decode as total timed token intervals divided by total decode seconds. Use 32 generated tokens for burst. For sustained runs, warm up for two minutes, measure ten continuous minutes with fresh 256-token requests, and report each minute, pooled TPS and final five-minute TPS. Include nonrepeating prose, code, reasoning and a separate copy workload. Never combine copy throughput with general chat.
3. Alternate A/B and B/A, minimum three pairs. Log temperature, effective GPU clock, PL1 flags, engine time, memory pressure, swap activity and background load. Require comparable starts within 2 C and similar background load. Keep unmatched results visible and separate. Start a new series after any cooling change. Stop on memory pressure or a live chat request.
4. Reproduce the CPU/Vulkan same-prefix logit failure (previous minimum cosine 0.886834 against 0.999). Trace first divergence through embeddings, recurrent state, normalization, router margins and expert IDs. Require matching greedy tokens and the existing logit gate for a CPU-equivalence claim. Independently compare exact optimizations with stock Vulkan. Continue isolated performance tests while the CPU issue is open.

### Local critical path and clock response

Profile dense projections, routed experts, shared experts, recurrent state, hyper-connections, output head, elementwise work, indexer, sampling and embedding reads locally, both during burst and after PL1 settles. Align host time with GPU timestamps, identify queue gaps, fence waits and overlap, and count submissions per token and per verification round. Verify the reported 10.1 submissions/round locally. Compare profiled and uninstrumented runs. Compute a local residual only from non-overlapping critical-path intervals.

For every configuration report time-weighted GPU clocks during active decode, PL1 duty fraction, time to sustained limiting, package power and joules per token where available, and TPS by minute. Sample independently of token boundaries. Compare performance within overlapping frequency bands as a diagnostic, then report unrestricted steady-state performance at the unchanged power limit. Never scale total latency inversely with clock. After the HY-P17 replacement, rerun stock and candidates under the same conditions; separate changes in burst duration from steady-state gains.

Engine occupancy alone cannot distinguish instruction throughput, cache or memory stalls, and dispatch overhead. Use available hardware counters, plus diagnostic-only replays changing one factor at a time: resident versus streamed weights, unpack versus packed dot products, normal versus grouped submissions. Measure actual bytes and stalls when counters allow; report estimates separately. Check 128-byte alignment of base addresses and row strides before repacking.

## P1. Track B: adaptive K and intra-expert activation sparsity

Keep the original top-8 path as the reference. Both interventions can change outputs even with frozen weights. Use the same backend and a four-way comparison with drafting off:

| Variant | Routing | Within selected experts |
|---|---|---|
| A | Top-8 | Dense |
| B | Adaptive 4–8 | Dense |
| C | Top-8 | Structured activation skipping |
| D | Adaptive 4–8 | Structured activation skipping |

Rotate the four run orders across repetitions. Use identical teacher-forced prefixes to isolate computation, followed by free generation to measure actual service performance. Evaluate D even if B or C is neutral in isolation. Compare D with the faster single intervention. Report the latency interaction `T_D - T_B - T_C + T_A` separately for burst and steady state; positive values mean less saving than additive latency reductions predict.

### P1a. Routing

Test fixed K=7,6,5,4 to measure sensitivity. Skip work before dispatch; masking eight already computed outputs saves nothing. Preserve shared experts. Document how retained router weights are scaled. Compare entropy, retained mass and boundary margins. Calibrate per layer on separate data. Fall back to eight for uncertain decisions. Report K histograms, expert rows executed, routing overhead and actual clock response.

### P1b. Intra-expert sparsity

Start with the 512-channel SwiGLU activation feeding each Q3_K down projection. Measure the distribution of block norms, skip rates and sensitivity by layer. First measure a dense fallback, mask-only overhead and a best-case sparse kernel with precomputed masks. Then count the real cost of thresholding, compaction, indirect reads, divergent execution and reductions. Test block sizes compatible with quantized storage and SIMD access. Skip whole blocks only where the kernel avoids corresponding loads and arithmetic. Preserve the dense path when predicted savings are small.

Post-SwiGLU masking can save down-projection work only. To save gate/up work requires an earlier predictor; charge its cost and test its false skips separately. Treat published speedups on other hardware as hypotheses. Bound savings using the locally measured share of the affected operations. For illustration only, if 30% of burst time were routed experts and all their work halved, 4.92 TPS would become 5.79 TPS at fixed clocks and zero overhead. No sustained prediction follows.

### P1c. Quality gate

Proposed screen: relative perplexity increase at most 0.5% on held-out text, plus paired code, reasoning, multilingual and long-context tests with predeclared tolerances and uncertainty intervals. Compare each variant against top-8 on the same backend. Keep calibration and evaluation separate. Report quality versus speed, power and latency for each configuration. No deployment without review.

## P2. Track A: exact kernel and memory layout work

Start with the largest measured dense and expert projections. Build reversible, tiled GPU layouts retaining the exact quantized codes and scales. Stage one layer at a time; avoid a second resident model. Compare stock, layout only, kernel only and both. Include repack time, footprint and break-even request count. Check exact reconstruction before timing.

For dense recurrent blocks, test sharing activation loads and staging across projections, then direct consumption by the recurrent update where dependencies allow. For experts, test fused gate/up/SwiGLU and float down projection with router weighting. Preserve accumulation order. Measure graph replay separately and verify cache invalidation for changed shapes, state buffers and routes. Promote only changes with repeatable full-model gains, not isolated wins.

## P3. Track A: execution engine

Use the local queue-gap and fence measurements to prioritize command-buffer replay, submission grouping, GPU sampling and synchronization changes. Retest the strongest P1 configuration against the new exact baseline to measure overlap. Preserve an independently usable top-8 build.

## P4. Track C: timeboxed speculation and later experiments

One initial sweep: off, adaptive lookup, and verification widths 2, 4, 6. Measure full round time including drafting, verification, sampling, checkpoints, rejection and rollback. Compute total emitted tokens divided by total round time. Compare with ordinary decode for the same output and workload. Test forced rejection at every draft position, then compare recurrent state, KV state and next logits with sequential execution.

Only test self-drafting if measured verification cost leaves room for drafting. A round emitting E tokens must take less than E times baseline token latency to win and less than 50E ms to exceed 20 TPS. Stop speculation work for workloads without a repeatable net gain. Build a scheduler only if different strategies win on distinct workloads.

Defer conditional layer execution and approximate vocabulary selection until P1–P3 are evaluated. Apply the quality gate to any path that changes outputs.

## P5. Decision gate

Relative to the historical 2.26 TPS, 8 sustained requires 3.54x throughput and 20 requires 8.85x. Recalculate from the new ten-minute reference. Require both pooled and final-five-minute throughput to support a sustained claim. Reopen 20 TPS only if measured changes support a credible 50 ms/token path.

For each candidate, report latency removed on the critical path, not a sum of overlapping percentages. If measured residual costs exceed the target, document the best quality-preserving and quality-trade-off results separately. Do not claim 20 TPS from projected, batched, copy-only or short-burst figures.
