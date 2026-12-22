# Qwen4 Q2_K local experiment log — 20 December 2026

All measurements use the existing four GGUF files and the Iris Xe. Test artifacts and raw logs are under `~/.cache/q4xe/p1/`. The live server, normal backend, thermal controls and power settings remain unchanged. Cooling maintenance status is unknown. Package energy readings were inaccessible to the user account.

## Reference

`steady_stock`: 4096 context, one sequence, batch 128, microbatch 64, greedy output, 41/41 layers offloaded. Fresh 256-token requests alternate prose, code and reasoning. Decode timing includes synchronization and argmax, excludes prefill and HTTP, and forces a fixed length even after EOS. Samples are taken about every 200 ms. This is a local inference benchmark.

* First 32 generated tokens: 31 decode intervals, 6.07 TPS, 962 MHz, 0% PL1.
* After two minutes of warmup: ten minutes, 1,275 complete decode intervals, 2.230 TPS (448.37 ms), 343 MHz, 99.9% PL1. Final five minutes: 2.856 TPS.
* Minute TPS: 2.00, 1.62, 1.43, 1.42, 1.68, 2.00, 3.31, 3.11, 3.80, 2.03. The first sustained milestone requires removing about 198 ms per interval from the pooled result.
* Separate serialized GPU profile (`profile.py`, six single-token graphs): mean 155.03 ms, routed down 26.07 ms, routed gate/up 13.01 ms, hyper-connection projections 21.83 ms, GDN projection 20.65 ms, head 18.52 ms. Profile shares cannot be applied directly to the sustained run.
* Stock CPU vs Vulkan at 8192 context: 12/16 same-prefix greedy matches, minimum logit cosine 0.822779. The 0.999 gate failed.

### Diagnostic trace on the coastal-cities prompt

The first Vulkan trace hit the memory-pressure guard. A separate retry completed with the guard intact. The two backends scheduled independent tensors in different orders; `trace.py` matches all 128 captures by name, size and occurrence. Embeddings and initial hyper-connection state matched exactly. The first normalization had relative L2 error 2.85e−8; the first `hc_gate-0` had 1.36% and `hc_mixed-0` had 2.00%. Block 0 router logits had cosine 0.999992, yet reconstructed top-8 sets differed at zero-based prompt positions 4, 6, 10 and 17 of 21. Each set changed by one expert. Final diagnostic logit cosine was 0.85533. Callbacks can change fusion, and this trace identifies early differences without proving their cause.

## Top-8 optimized kernels, drafting disabled

`steady_exact` used the same workload as `steady_stock`. All 1,537 overlapping greedy token IDs matched stock Vulkan across six complete requests and one additional position. This comparison does not resolve CPU equivalence.

| Metric | Stock | Optimized |
|---|---:|---:|
| Starting temperature | 70°C | 72°C |
| Burst TPS | 6.070 | 5.944 |
| Ten-minute decode TPS | 2.230 | 3.062 |
| Ten-minute mean GPU MHz | 343 | 430 |
| PL1 samples | 99.9% | 99.9% |
| Final five-minute TPS | 2.856 | 2.787 |
| Final five-minute mean GPU MHz | 403 | 399 |

Optimized minute TPS: 4.147, 3.513, 2.928, 2.878, 3.199, 3.086, 2.053, 3.077, 2.971, 2.797. The pooled difference was +37.3%, but the last five minutes were −2.4%. At sampled mean frequencies of 400–499 MHz, latency averaged 337.1 vs 325.9 ms; at 500–599 MHz, 259.4 vs 271.0 ms. These bins are observational. One pair with differing clock distributions cannot establish a repeatable kernel gain. The 4 TPS sustained gate remains open.

## P1: short teacher-forced screen

Four fresh passages, 16 positions each, rotated order, identical forced prefix per passage. Perplexity differences include all 64 scored positions. TPS excludes the four prefill outputs. Numbers describe only this small sample. Temperatures and frequencies differed; latency differences cannot establish a speedup.

| Variant | TPS | Mean MHz | Mean K | Groups omitted | Matches vs A | Relative PPL |
|---|---:|---:|---:|---:|---:|---:|
| A: dense top-8 | 4.139 | 577 | 8 | 0% | 64 | reference |
| B: 90% retained mass | 3.073 | 514 | 7.192 | 0% | 54 | +16.616% |
| C: 1% activation energy budget | 2.449 | 421 | 8 | 0.598% | 55 | +4.097% |
| D: both | 3.858 | 610 | 7.199 | 0.606% | 55 | +35.716% |

All three exceeded the proposed +0.5% screen. The pooled interaction was −232.92 ms with substantial clock imbalance. The routing shader exits excess workgroups before expert weight reads and rescales retained outputs by total top-8 mass divided by retained mass. Dispatch dimensions stay fixed. The sparse shader skips arithmetic on groups of 32 channels; packed weight reads remain. Counters measure selection, not hardware traffic.

`null`: the instrumented top-8 control matched all greedy IDs and logged losses. A stricter 97% mass threshold dropped one expert across 2,400 decode layer decisions. A 0.1% energy budget omitted 0.003% of groups. Neither conservative setting demonstrated useful savings. These reused passages are calibration data for subsequent experiments.

### Free generation

Four 32-token greedy continuations per variant, reversed rotation. Dense top-8 measured 3.163 TPS at 436 MHz; adaptive K 1.730 at 306 MHz; sparse top-8 2.342 at 421 MHz; both 2.638 at 434 MHz. Each approximate variant changed all four continuations. First different generated positions (one-based) were 5/25/5/11, 5/25/21/5 and 8/7/5/10 respectively. Outputs can be valid despite differing, so use the teacher-forced losses above for the quality screen. The combined path was faster than either individual approximation in this sample but slower than dense top-8. The pooled interaction was −309.87 ms with differing clocks and prefixes. These short runs do not measure sustained effects.

## Submission grouping

`engine.py`: 64 graphs (four prefill and 60 decode). Grouping reduced logged submissions from 1,444 to 64. Total fence wait rose from 18.18 to 22.97 seconds. All 64 greedy predictions matched. Grouping won two of four passages, averaging 3.772 TPS versus 4.403 with normal submission. GPU clocks averaged 580 vs 700 MHz and PL1 duty was 61.7% vs 40.6%. Keep the original scheduling policy pending stronger evidence.

## Adaptive prompt lookup

`spec_results.py`: one 24-token HTTP completion per cell on the optimized top-8 backend. Each cell gives server decode TPS / full request TPS including prefill.

| Workload | Off | Width 2 | Width 4 | Width 6 |
|---|---:|---:|---:|---:|
| Prose | 5.98 / 4.18 | 6.30 / 4.35 | 6.30 / 4.37 | 6.27 / 4.21 |
| Repeated line | 1.93 / 1.46 | 4.34 / 2.49 | 9.79 / 3.71 | 2.17 / 1.56 |
| Changing sequence | 2.87 / 1.49 | 2.27 / 1.21 | 2.35 / 1.26 | 1.61 / 1.00 |

Prose produced no drafts. Copy outputs matched and accepted 15, 18 and 19 proposals respectively. The width-4 copy request averaged 733 MHz with 0% PL1 versus 416 MHz and 67% PL1 with drafting off. Each changing sequence accepted two proposals but diverged at generated token 10 (ID 1375 vs 1455) and then followed the same different continuation. Acceptance alone does not establish equivalence. No rejection occurred, so rollback was untested. Exclude drafting from the exact track.

## Layout

`tile-results.txt`: the reversible four-row Q3_K layout won five of eight paired kernel trials against the existing optimized kernel. Median paired latency reduction was 8.78%; median packing cost was 4.08 ms per tested weight slice. Round-trip bytes and isolated outputs were checked. No full-model layout switch was made.

## 12 TPS target: native projection sweep

The target requires 83.33 ms per emitted token, including verification and rejection where applicable. The first fixed-trip-count Q6_K variants changed some float outputs. A runtime block count matching the reference loop recovered bitwise equality for eight variants. The native 32-row candidate won 8/8 held-out pairs with a 10.0% median kernel latency reduction. The packed finalist won 1/8. The HC finalist won 2/8. The best new Q3_K down variant won only 5/8, and the comparison against an equivalent reference shader also showed wide timing variation.

Short single-chat decode, three fresh 32-token requests (prose, code, reasoning), 93 timed intervals each, all with 0% PL1 in sampled decode. No drafting.

| Configuration | TPS | ms/interval | MHz | Greedy agreement |
|---|---:|---:|---:|---:|
| Lab control | 7.078 | 141.28 | 1085 | reference |
| Native head plus earlier expert and projection kernels | 7.069 | 141.46 | 1089 | 96/96 |
| Native head alone | 7.248 | 137.97 | 1065 | 96/96 |

The head-only run needs a further 54.64 ms reduction per interval to reach 12 TPS even under these short-run conditions. The observed 2.4% throughput difference is a single sample. No speed guarantee or deployment decision follows.
