# Xe2 (Intel Arc Pro B60 / Battlemage) port

The native ggml engine builds with its SYCL backend and runs `native-int4` on Xe2. Build with
`packaging/xpu/configure_xe2.sh` (it applies `packaging/xpu/patches/*.patch` to ggml first).

## Environment
2x Arc Pro B60 (24 GB, 456 GB/s), Level Zero 1.18.40196, oneAPI 2026.2 (icpx), host Core i7-8700.
Model `meta-models/Muse-Glimmer-1.5-30B-ExecuTorch` `native-int4` (15.7 GB `model.ptn`, `dflash2.ptn` draft),
greedy, one GPU (`sycl:1`), ggml SYCL with `GGML_SYCL_F16=ON`, oneDNN off.
Method: `packaging/xpu/bench_stats.sh` (engine-reported prefill/decode time).
Profiles: unitrace (`-d`, `--chrome-device-logging`). VTune could not be used: it does not recognise the host CPU,
so no hardware counters (XMX activity, stalls) were collected.

## Findings
1. The model is **dense** (52 layers, no experts). Plain decode reads all 15.7 GB per token; at 456 GB/s that is
   34.4 ms/token. Measured device time is ~34 ms/token (MLP gate+up ESIMD kernel ~17 ms, XMX GEMV ~17 ms), i.e.
   **the single-sequence kernels already sit on the bandwidth roofline.** Wall time is ~40 ms/token (~25 tok/s).
   Kernel-level work cannot improve plain decode much; only reading fewer weight bytes per token can.
2. DFlash (speculative decoding) is the lever: 5 tokens accepted per verify on code, so ~5x fewer weight reads.
   But the draft model's weights only ever see 16 activation columns. `should_reorder_tensor` allowed the reordered
   layout only for <= 8 columns, so these weights were never reordered and every draft matmul ran
   dequantize-to-fp16 + generic oneMKL GEMM (`dequantize_row_q4_K_sycl` + `gemm_f16f16f32_nocopy`, ~1.4 s of device
   time per 200 tokens).
3. Fix (`patches/0001`): allow reorder for XMX-capable types up to `GGML_SYCL_XMX_MAX_COLS` (80) columns and
   bootstrap it before dispatch.

## Results
Measured with the engine's own accounting (`packaging/xpu/bench_stats.sh`, `[stats]` line: `completion_tokens / decode_ms`),
200 new tokens, greedy, one B60, code prompt, DFlash `n_draft=7`; 3 reps each, spread under 1%.

| configuration | decode tok/s |
|---|---|
| plain decode (no DFlash) | 24.8 |
| DFlash, before patch (`GGML_SYCL_XMX_MAX_COLS=8` reproduces it) | 50.5 |
| DFlash, after patch 0001 | **82.3** |

After/before 1.63x; after/plain 3.3x. The draft length matters and is prompt dependent (1 rep each, decode tok/s):

| n_draft | 3 | 5 | 7 | 11 | 15 |
|---|---|---|---|---|---|
| code prompt | 63.6 | 81.0 | 82.6 | 94.7 | 97.4 |
| prose prompt (TCP vs UDP) | 50.2 | 54.5 | 51.2 | 49.6 | 46.8 |

The default (7) is left unchanged; a fixed better value does not exist across these two prompts.
(An earlier estimate that differenced the wall time of 1-token and N-token runs was too noisy and is superseded.)
Prefill is ~3.0-3.6 s for 11-16 prompt tokens: that is first-call cost (weight reorder, JIT), not throughput, and TTFT
for a warm engine is not measured. VRAM and two-GPU use are not measured.

## Correctness
Speculative verification batches rows differently from 1-row decoding, so greedy output can diverge from plain
greedy at near-ties; this is true of both paths. `packaging/xpu/check_greedy.py` (4 prompts x 200 tokens) measured the
common prefix with plain greedy: before 1447/3476 characters, after 2149/3476. The patch did not make agreement
worse, but DFlash output is not bit-identical to plain decoding on either path. No logit/KL or quality benchmark was run.

## Prefill (measured, not optimised)
2729-token prompt: 7.5 s; the slope between a 689- and a 2729-token prompt is ~609 tok/s (~35 TFLOPS of fp16, roughly
4/10 of the XMX peak), plus ~2.9 s of fixed first-call cost. Device time in the 2729-token run: oneMKL
`gemm_f16f16f32` 2.07 s, `dequantize_row_q4_K` 0.95 s, fp32->fp16 convert 0.22 s, attention ~0.33 s.
The fused dequant-GEMM kernel in ggml covers N <= 64 columns only (`GGML_SYCL_FG_MAX_N`), so long prefill chunks still
write fp16 weights and read them back; a fused large-N kernel could save most of the 0.95 s, an estimated 10-15% of
prefill. Not implemented.

## Failed hypotheses
- **AOT (`-DGGML_SYCL_DEVICE_ARCH=bmg-g21`)** to remove the JIT warm-up and enable the XMX dequant-GEMM tiles: the
  build succeeds (8.5 min) but the worker aborts at the first kernel with `No device image found for external symbol
  frexpf`; a minimal AOT program with `frexpf` works, so the cause is in this module's link. Not resolved, so the JIT
  build is what all numbers above use. It would not change prefill anyway (see above).
- **Kernel-level work on plain decode**: not attempted, because the device time (~34 ms) is already at the 34.4 ms
  bandwidth floor of the 15.7 GB of weights.
- **VTune**: unusable here (host CPU not recognised), so XMX utilisation and stall counters are unmeasured.

## Not done / next
- Host-side idle between verifies: re-measured in round 2 (below); the old ~26 ms figure was a tracing artefact.
- Adaptive `dflash_n_draft` (best value is 15 for code, 5 for prose), batching several sequences, INT8 KV: untested.
- The ~2.9 s first-call cost (JIT + weight reorder) is not analysed; it dominates short-prompt TTFT.
- Integration into the Python wrapper (`installed_backend`, wheel packaging, catalog entry for an xpu variant, tests) is
  not done; only the native engine is built and run directly, with the runner binary.

# Round 2: accuracy, host idle, one bottleneck

Baseline kept as git tag `baseline-82tps` (82.3 tok/s, `n_draft=7`, code prompt). Out of scope this round: model
changes, large refactors, AOT retry, two-GPU. Diagnostics added (ExecuTorch patch `executorch/0002`, inert unless the
env var is set): `SPEC_TIMING=1` (host phase timers) and `LOGIT_DUMP=<file>` (full logit rows of every plain decode and
every verify). Tools: `bench_cycle.sh` (per-cycle metrics), `compare_logits.py`, `accuracy_suite.py`.

## 1. Accuracy of verify (4 prompts x 200 tokens, greedy)
Method: dump the logits of plain 1-row greedy decoding (reference), and of every DFlash verify. A verify row is compared
only if its whole context (prompt, committed tokens, proposed tokens) equals the plain run's, so these rows measure the
numerical error of verify alone. After the first token that differs from plain greedy the contexts differ, those rows
are excluded (autoregressive divergence is reported separately). The reference is the plain GEMV path, not an fp32 oracle.

| configuration | rows | top-1 agree | top-5 set equal | max abs logit err | mean row-max abs err | KL mean | KL max |
|---|---|---|---|---|---|---|---|
| n_draft=7, default (K split 32) | 482 | 99.38% | 92.3% | 1.38 | 0.271 | 3.99e-4 | 1.10e-2 |
| n_draft=7, `GGML_SYCL_XMX_KS=8` | 522 | 99.43% | 93.3% | 1.35 | 0.278 | 3.95e-4 | 6.9e-3 |
| n_draft=15 (16-row verify, XMX) | 438 | 99.09% | 92.9% | 0.60 | 0.244 | 2.25e-4 | 7.0e-3 |
| n_draft=15, legacy dequant-fp16+MKL (`GGML_SYCL_XMX_MAX_COLS=8`) | 477 | 99.37% | 94.3% | 4.20 | 0.232 | 1.37e-4 | 3.3e-3 |

(The reference top-1 is always inside the DFlash top-5.) Reading: the fused/XMX verify and the old fp16-expansion verify
have the same error level (the fp16 path has worse outliers, 4.2 vs 0.6 logits, and a lower mean KL); neither is
bit-exact with plain decoding. The rows are not the same set across configurations (each stops where its own greedy
output leaves the plain trajectory), so differences of a few tenths of a percent are not significant.

First divergence from plain greedy (generated token index; plain top-1 minus top-2 logit gap at the deciding row):

| prompt | n_draft=7 default | n_draft=7 KS=8 |
|---|---|---|
| code (prime) | 18 (gap 0.027) | 18 (gap 0.027) |
| TCP/UDP | none in 200 | none in 200 |
| Romeo & Juliet | 195 (gap 0.046) | 195 (gap 0.046) |
| Mars | 57 (gap 0.137) | 99 (gap 0.129) |

(An earlier experiment that applied the K-split change to every width up to 8 columns, not just the 8-column tile,
matched plain greedy for all 200 tokens on two of the four prompts; it is a different configuration and is not the one
tabulated.) Every divergence is at a near-tie of 0.03-0.14 logits, which the 0.2-0.5 logit verify noise flips. So the
visible output differences are autoregressive consequences of small verify-level noise, not of a gross error.
Not done: a direct row-by-row comparison of the fused kernel and the fp16 path on the *same* verify input (their
trajectories differ, so only the comparison against the plain reference above is available); no task-quality benchmark.

## 2. Host-side idle per verify
Untraced, per cycle (n_draft=7, code prompt, engine timers, mean of 3; diagnostics on): cycle ~61 ms (59.2 ms with the
diagnostics off) = verify 48.3 + draft 12.4 + host (accept/commit, scheduling) 0.4. Inside the engine, `graph_compute` is essentially the whole verify (uploads 0.11 ms,
output staging 0.01 ms, logits D2H 1.0 ms), there are no CPU-side ggml ops (`GGML_SCHED_DEBUG`: one split, all SYCL1),
and nothing allocates per cycle.
unitrace device timeline (kernel durations are tracing independent): per cycle the GPU is busy 54.3 ms (verify 45.5,
draft 8.7), so **GPU idle is cycle - busy = ~4.9 ms (8%) at n_draft=7 (59.2 - 54.3) and ~6.9 ms (10%) at n_draft=15
(66.4 - 59.5)**; this assumes tracing leaves kernel durations unchanged, which is not checked. Where, in a
representative cycle: 3.4 ms before the draft starts (accept+commit 0.45 ms, draft input prep ~2.7 ms of pure CPU),
1.9 ms between the draft and the verify (the 448-byte draft-token D2H and host argmax), and ~4.4 ms of 2-3 us gaps
between ~2000 kernel launches (launch API time ~7.5 ms per cycle, overlapped with execution, not additive). Waiting in
`zeEventHostSynchronize`/`zeCommandListHostSynchronize` (~37 ms per cycle) is the host waiting for the GPU, not idle GPU.
**The earlier ~26 ms per verify is not reproduced.** It came from traced timelines: under unitrace a cycle takes 70-72
ms instead of 59-61 ms, and the extra ~12-14 ms is a pure-CPU stretch between the last verify kernel and the logits D2H
that does not exist untraced (the engine's untraced forward timer, 47.6 ms, equals the GPU span of the verify, 47.2 ms).

## 3. The one bottleneck chosen, and the minimal patch
No single host item dominates the ~6-9 ms of idle (two sync points, ~2000 launches), and SYCL command graphs
(`GGML_SYCL_ENABLE_GRAPH=1`) made it worse (78-79 vs 82 tok/s). The largest single item is device time of the verify
GEMM: 38.9 of 45.5 ms of verify busy time is `xmx_mul_mat_launch_ks` (365 launches), i.e. 404 GB/s effective for 15.7 GB
versus ~462 GB/s for the plain GEMV path, ~5 ms above the weight-stream floor.
Patch `0002`: the K-split thread count of the 8-column XMX tile (verify of 7 drafted tokens) becomes tunable,
`GGML_SYCL_XMX_KS={4,8,16,32}` (default 32 = unchanged). Sweep at n_draft=7, verify ms per cycle: 32 -> 48.2, 16 -> worse
(77.5 vs 81 tok/s), **8 -> 45.5-46.0 (-5%)**, 4 -> 79.7 tok/s. Other widths (n_draft 3, 5, 15) moved by less than the noise.
Mechanism not isolated (no hardware counters).

**Not adopted as default.** The verify is faster, but the changed rounding order moves greedy trajectories and the
draft acceptance moves with them (code prompt 57.1% -> 51.3%), so end-to-end:

| n_draft=7 | default | KS=8 |
|---|---|---|
| code prompt, tok/s (3 runs, no diagnostics) | 82.4 / 82.3 / 82.4 | 79.5 / 79.9 / 79.7 |
| TCP/UDP, Romeo, Mars (1 run each, same acceptance on the first two) | 50.9 / 35.5 / 48.8 | 52.9 / 37.2 / 44.1 |
| 4 prompts, total tokens / total decode time | 49.5 | 49.3 |

At equal acceptance the gain is +4-5% (TCP/UDP, Romeo); where acceptance dropped it is negative (Mars -9.6%). With 4
prompts the net is flat, so no end-to-end gain is demonstrated and the default stays 32. A larger prompt set is needed
to decide. The KS=8 outputs were no less accurate (section 1).

## 4. Measurements (before = default, after = `GGML_SYCL_XMX_KS=8`; code prompt, 200 tokens, 3 runs each)
Absolute speed from `bench_stats.sh` (no diagnostics); per-phase times from `bench_cycle.sh` (diagnostics on, which
cost ~2-4% of speed, so phase times are a little larger than in untraced production).

| | n_draft=7 before | n_draft=7 after | n_draft=15 before | n_draft=15 after (control: knob does not apply) |
|---|---|---|---|---|
| decode tok/s | **82.4** (±0.1) | 79.7 (±0.2) | **97.1** (±0.2) | 97.0 (±0.6) |
| committed tokens per verify | 4.88 | 4.55 | 6.45 | 6.45 |
| acceptance rate (accepted/proposed) | 57.1% | 51.3% | 37.8% | 37.8% |
| verify latency, ms | 48.3 | 46.0 | 54.5 | 54.5 |
| draft latency, ms | 12.4 | 11.9 | 13.9 | 13.8 |
| host overhead (accept, commit, schedule), ms | 0.4 | 0.4 | 0.6 | 0.6 |
| GPU busy / idle per cycle, ms (idle = untraced cycle - traced busy) | 54.3 / 4.9 | 52.0 / 5.0 | 59.5 / 6.9 | 59.5 / 6.9 |
| E2E, prefill + 200-token decode, ms (mean of 3) | 5480 | 5580 | 5340 (one 3.6 s prefill) | 5150 |

Prefill is dominated by the ~3.0 s first-call cost, identical in all columns. **Goal "code > 100 tok/s": not reached**
(97.1 at n_draft=15; 82.4 at the default n_draft=7).
Reproduce: `bench_stats.sh <build> M T sycl:1 3 200 -- -dflash -dflash_draft D -dflash_n_draft 7` and the same with
`GGML_SYCL_XMX_KS=8`; `bench_cycle.sh <build> M D T sycl:1 3 200 7 GGML_SYCL_XMX_KS=8`;
`accuracy_suite.py <build> M D T sycl:1 <workdir> 200`; traces with `unitrace --chrome-call-logging
--chrome-device-logging --output-format json`.

## Round 2 failed hypotheses
- Host-side idle of ~26 ms per verify: tracing artefact (above); real idle is 6-9 ms and spread out.
- `GGML_SYCL_ENABLE_GRAPH=1` (SYCL command graphs) to cut launch overhead: 78-79 tok/s vs 82, slower.
- Smaller K split for the 8-column tile: 16 and 4 threads are worse than 32; 8 is faster per verify but not end to end.
- n_draft 3/5/15 with a smaller K split: within noise (<= 1 ms per verify).
- A nuisance found: touching the cmake cache (`GGML_SYCL_DEVICE_ARCH` left over from the AOT test) made ninja rebuild
  ggml-sycl as AOT; unset it before building, and a killed ninja deletes its output library.

# Round 3: where the DFlash cycle goes, draft length, adaptive draft length

Baseline kept: tag `baseline-82tps` (n_draft=7, 82.3 tok/s on the code prompt). All numbers: Arc Pro B60 (`sycl:1`), JIT build,
Muse-Glimmer-1.5-30B Q4_K + dflash2 draft, greedy unless stated, 3 runs per cell (greedy runs are deterministic, so the spread is
tiny; it is not a confidence interval over prompts). Reproduce: `packaging/xpu/dflash_sweep.py`, graphs/tables with
`packaging/xpu/dflash_report.py`. Raw data: `docs/data/xe2_round3/*.jsonl` (one JSON object per run).

## 1. Cost structure of a DFlash cycle

**Supported n_draft.** The draft block is 16 tokens, so the engine accepts at most 15 proposals per cycle
(`blocks of 16 make at most 15`; 31, 23, 19 are refused at start-up with error 18). The sweep therefore covers 1, 3, 5, 7, 9, 11, 15
(and 2, 4, 6, 8, 10, 12, 13, 14 on the code prompt only, to fill in the verify-cost curve). Raising the limit would need a draft with a
larger block, i.e. a model change, which is out of scope.

**Method.** Two passes per cell: tok/s and E2E (prefill + decode) from a clean run (no diagnostics), and verify / draft / other ms,
committed tokens per cycle, acceptance from a `SPEC_TIMING=1` run (diagnostics cost ~2-4%). "draft" is the host time of the ahead
`propose` call, "other" is cycle time minus verify minus draft. Peak VRAM is the sum of `drm-total-vram` over the process' DRM fdinfo, polled at 20 Hz.
200 generated tokens. Plain greedy decode: 24.8 tok/s on all four prompts (3 runs each, 24.7-24.95), peak VRAM 16.1 GB; DFlash adds 2.5 GB (draft weights + buffers), independent of n_draft.

| prompt | n | tok/s (clean) | verify ms | draft ms | other ms | committed/cycle | accept % | E2E ms | VRAM MiB |
|---|---|---|---|---|---|---|---|---|---|
| code | 1 | 40.4 ±0.1 | 38.5 | 8.8 | 0.1 | 1.92 | 92.3 | 8237 | 18594 |
| code | 3 | 63.2 ±0.1 | 41.1 | 9.5 | 0.2 | 3.23 | 74.2 | 6511 | 18594 |
| code | 5 | 80.8 ±0.4 | 43.0 | 9.8 | 0.3 | 4.35 | 67.4 | 5981 | 18594 |
| code | 7 | 81.1 ±0.9 | 48.2 | 10.7 | 0.4 | 4.88 | 57.1 | 5593 | 18594 |
| code | 9 | 91.5 ±0.7 | 50.4 | 11.1 | 0.5 | 5.71 | 54.3 | 5499 | 18594 |
| code | 11 | 94.8 ±0.6 | 51.6 | 11.3 | 0.5 | 6.06 | 46.3 | 5308 | 18594 |
| code | 15 | 96.4 ±0.5 | 54.4 | 11.5 | 0.6 | 6.45 | 37.8 | 5356 | 18594 |
| nl | 1 | 35.1 ±0.1 | 38.4 | 9.2 | 0.1 | 1.68 | 67.2 | 8878 | 18594 |
| nl | 3 | 43.0 ±0.2 | 41.1 | 9.7 | 0.2 | 2.20 | 39.6 | 7808 | 18594 |
| nl | 5 | 42.9 ±0.5 | 43.0 | 9.9 | 0.2 | 2.30 | 25.7 | 7806 | 18594 |
| nl | 7 | 40.2 ±0.3 | 48.2 | 10.4 | 0.2 | 2.38 | 19.6 | 8080 | 18594 |
| nl | 9 | 43.7 ±0.2 | 50.6 | 10.8 | 0.2 | 2.70 | 18.8 | 7720 | 18594 |
| nl | 11 | 42.8 ±0.2 | 51.8 | 10.9 | 0.2 | 2.70 | 15.4 | 7803 | 18594 |
| nl | 15 | 41.0 ±0.1 | 54.5 | 11.1 | 0.2 | 2.70 | 11.3 | 7957 | 18593 |
| math | 1 | 40.5 ±0.0 | 38.5 | 8.9 | 0.1 | 1.92 | 91.3 | 7958 | 18578 |
| math | 3 | 66.5 ±0.0 | 41.2 | 9.6 | 0.3 | 3.39 | 80.2 | 6021 | 18578 |
| math | 5 | 94.1 ±0.0 | 43.1 | 9.7 | 0.4 | 5.00 | 79.5 | 5152 | 18578 |
| math | 7 | 90.8 ±0.0 | 48.3 | 10.7 | 0.5 | 5.41 | 63.3 | 5225 | 18578 |
| math | 9 | 103.7 ±0.1 | 50.5 | 11.1 | 0.6 | 6.45 | 61.6 | 4940 | 18578 |
| math | 11 | 108.0 ±0.1 | 51.9 | 11.4 | 0.6 | 6.90 | 55.2 | 4903 | 18578 |
| math | 15 | 99.6 ±0.0 | 54.8 | 11.6 | 0.6 | 6.67 | 39.3 | 5037 | 18578 |
| json | 1 | 41.0 ±0.0 | 38.5 | 8.8 | 0.1 | 1.94 | 93.2 | 7892 | 18578 |
| json | 3 | 70.2 ±0.1 | 41.1 | 9.4 | 0.3 | 3.57 | 86.3 | 5853 | 18578 |
| json | 5 | 93.9 ±0.2 | 43.1 | 9.8 | 0.4 | 5.00 | 79.5 | 5138 | 18578 |
| json | 7 | 98.9 ±0.2 | 48.3 | 10.8 | 0.5 | 5.88 | 69.3 | 5042 | 18578 |
| json | 9 | 106.8 ±0.1 | 50.5 | 11.3 | 0.5 | 6.67 | 62.6 | 4882 | 18578 |
| json | 11 | 107.9 ±0.1 | 51.8 | 11.5 | 0.6 | 6.90 | 53.3 | 4900 | 18578 |
| json | 15 | 115.1 ±0.0 | 54.5 | 11.7 | 0.6 | 7.69 | 44.4 | 4746 | 18578 |

Graphs (PNG + SVG in `docs/img/xe2/`): `draft_length_vs_throughput`, `draft_length_vs_acceptance`, `cycle_latency_breakdown`,
`acceptance_by_position`, `fixed_vs_adaptive`.

What the cost structure says:
- **Verify cost grows ~0.9 ms per extra row, with a step at 6-8 rows**: n=1..15 -> 38.5, 40.6, 41.1, 42.5, 43.0, 46.1, 48.2, 49.8, 50.4, 51.0, 51.6,
  52.4, 53.1, 53.8, 54.4 ms (identical on every prompt). Draft cost is 8.8 -> 11.7 ms; "other" is below 1 ms. A cycle is 47-67 ms.
- **n_draft=7 (the round-1 choice) sits on the worst point of that curve**: it pays the 8-row step (+5 ms over n=5) and loses to n=9 by 8-14% on every
  prompt. The engine's own default (`--dflash_n_draft 0` = 15) was already 18% faster than the documented n=7 on code (96.9 vs 82.3 tok/s).
  Best fixed n per prompt (200 tokens, measured grid): code 15, natural language 9, math 11, JSON 15.
- **Acceptance per position falls fast on prose, slowly on structured output.** P(first j proposals all accepted) at n=15 (one greedy trajectory per prompt, ~31-74 cycles, so noisy):
  code 0.81, 0.68, 0.65, 0.52 ... 0.10 at j=15; natural language 0.69, 0.39, 0.27, 0.14 ... ~0 beyond j=8. More proposals cannot help natural language: it commits 2.7 tokens/cycle at best.
- **Run-to-run structure.** Because the draft is conditioned on where the previous cycle ended, committed tokens per cycle is not monotonic in n
  (math: 6.90 at n=11, 6.67 at n=15): +-8% between neighbouring n is trajectory noise, not a property of the kernel.
- The code prompt is limited to ~97 tok/s: verify 54 ms + draft 12 ms for 6.45 committed tokens. 100 tok/s is reached only on math (108, n=11) and JSON (115-119, n=15).
  **The goal ">100 tok/s on code" is not met** (best 97.1).

## 2. Adaptive draft length (opt-in, `DFLASH_ADAPTIVE=1`)

Patch `executorch/0003`. After every verify, per-position decayed counts (decay 0.95 per cycle, prior weight 3) give q_j = P(position j accepted | j-1 accepted);
the controller picks the n in 1..n_draft maximising E(n)/T(n), E(n) = 1 + sum_{j<=n} prod_{i<=j} q_i and
T(n) = verify_ms(n) + draft_ms. verify_ms(n) starts from the measured table above and is updated online (EMA 0.15) from the engine's own host timers;
a change needs a 3% better rate. It optimises tokens per second, not acceptance rate. Start with `-dflash_n_draft 15`.

**Cost of changing n.** No recompilation or reallocation is visible (all kernels are in the JIT module at start-up; first visit of a new n costs roughly 1-3 ms, confounded by cold start).
But alternating n between 7 and 15 every cycle (`DFLASH_ALT=7,15`, forced) makes every verify 3.5-6.4 ms slower (n=7: 48.2 -> 52.5-54.6, n=15: 54.4 -> 57.9-60.2; 2 runs),
i.e. **a change of shape costs ~4-6 ms**, which is why the controller uses hysteresis. (Likely the ggml graph / buffer re-plan on a shape change; not profiled.)
A stable controller changes n a handful of times per run.

**Fixed vs adaptive** (greedy, tok/s, 3 runs; "best fixed" is the best of the 200-token grid above, so it is an oracle chosen after the fact):

| prompt | tokens | fixed 7 | fixed 15 (default) | best fixed | adaptive |
|---|---|---|---|---|---|
| code | 200 | 82.3 | 96.9 | 97.0 (15) | 95.8 |
| code | 1024 | 78.8 | 95.3 | 95.3 (15) | 94.1 |
| natural language | 200 | 40.5 | 41.1 | 43.9 (9) | 44.8 |
| natural language | 1024 | 41.9 | 33.8 | 37.1 (9) | 42.4 |
| math | 200 | 91.0 | 99.6 | 108.0 (11) | 98.3 |
| math | 1024 | 90.1 | 96.6 | 97.2 (11) | 97.1 |
| JSON | 200 | 98.9 | 115.1 | 115.1 (15) | 105.6 |
| JSON | 1024 | 91.1 | 118.9 | 118.8 (15) | 112.5 |

Reading: adaptive removes the bad cases of a fixed length (natural language at 1024 tokens: +25% over fixed 15, which loses 20% to fixed 7 there)
and is never far below the better fixed choice, but on high-acceptance prompts it settles on n=10-14 and loses 1-8% against n=15 (code -1%, JSON -5 to -8%, math -1% / 0%).
It does not beat a well-chosen fixed n=15 on average, and **under sampling (temperature 0.7, top-p 0.9) it was worse**: code 68.2 vs 83.3 tok/s (fixed 15; plain 24.5, fixed 7 81.3), natural language 39.4 vs 44.7 (fixed 15,
+-17 run-to-run). Sampling spreads are large (+-7 tok/s), DFlash itself stays 3.3-3.4x (code) / 1.5-1.8x (natural language) over plain.

Decision: **kept as an opt-in env knob, default off.** The recommended default is `n_draft` unset (= 15) rather than 7.
Accuracy of the adaptive path (below) is not worse.

## 3. The draft model

unitrace of one draft call (n_draft=7 trace from round 2, device time 8.75 ms of a 59 ms cycle; host time 10.7-11.7 ms):

| part | device ms | notes |
|---|---|---|
| XMX GEMMs (42 launches) | 5.9 | 2.3 GB of draft weights at 456 GB/s is 5.0 ms; achieved ~390 GB/s overall |
| of which vocabulary projection | 1.9 | one launch, ~300 GB/s, the largest op of the draft |
| `sgemm_nocopy_tn` (oneMKL fp32, not XMX; attention scores/values, 2 per layer) | 0.96 | 10 launches, ~95 us each |
| `bin_bcast` (156 launches, ~4 us), `pad`, `top_k`, copies, quantize | ~1.9 | launch-bound small kernels |

The draft is 15% of a cycle and its GEMMs are within ~25% of the bandwidth floor, so even a perfect GEMM would save ~1 ms (<2%) per cycle;
the visible part of the host time is the 448-byte D2H readback of the proposals (~1.9 ms gap), which cannot overlap because verify needs the tokens.

**Hypothesis tested (the one): K-split of the 16-column XMX tile** (used by the draft and by every verify with n >= 8). A `GGML_SYCL_XMX_KS16` knob selecting 8 or 32 threads (default 16), code prompt, 3 runs each, diagnostics on:

| KS16 | n=9 verify / draft ms, tok/s | n=15 verify / draft ms, tok/s |
|---|---|---|
| 16 (default) | 50.3 / 11.2, 92.2 | 54.3 / 11.6, 97.0 |
| 8 | 49.8 / 11.0, 93.2 | 54.1 / 11.9, 90.9 (acceptance changed: 34.7% vs 37.8%) |
| 32 | 53.7 / 12.9, 85.0 | 57.8 / 12.9, 85.1 |

Result: **the default of 16 is already the best; failed hypothesis, not committed** (source change reverted). 8 is within noise on device time, 32 is 7% slower.
Candidates that remain (none tried): replacing the draft's fp32 sgemm attention by an XMX/ESIMD kernel (<=1 ms), fusing the ~150 tiny elementwise kernels (~1-2 ms of launch gaps), shape-stable graphs for the 4-6 ms shape-change cost.

## 4. Accuracy gate (reference for acceptance: top-1 99.4%, mean KL ~4e-4 of round 2)

Teacher-forced rows against plain greedy, 4 prompts x 200 tokens (same prompts/method as round 2):

| config | rows | top-1 | top-5 set | max abs err | KL mean | KL max |
|---|---|---|---|---|---|---|
| n=7 default (round 2) | 482 | 99.38% | 92.3% | 1.38 | 3.99e-4 | 1.10e-2 |
| n=15 / n=11 (identical numerics) | 438 | 99.09% | 92.9% | 0.60 | 2.25e-4 | 7.0e-3 |
| n=15 adaptive | 695 | 99.57% | 92.9% | 3.05 | 3.32e-4 | 9.8e-3 |

1024 tokens (rows up to the first divergence, so only ~450 rows per config): n=15 99.09% / KL 2.25e-4; adaptive 99.12% / KL 2.68e-4, max abs err 0.89.
No config is worse than the round-2 reference in top-1 or KL. The 3.05 max-abs-error is one outlier row of the adaptive run (rows run through different kernels as n changes); KL max stays below the reference.
First divergences remain at near-ties (top1-top2 gap 0.003-0.23 logit). Not measured: task-quality benchmarks; a fp32 oracle.

## Round 3 failed / negative hypotheses
- Fixed n=7 as the "default" - it is the worst point of the verify-cost curve (see section 1).
- 16-column K-split (KS16 = 8 or 32) - no gain.
- Adaptive length beating the best fixed n - no; it protects against a bad fixed n (prose) and is neutral-to-slightly-negative elsewhere; negative under sampling.

## Remaining bottleneck
Verify (45-50 ms of device time per cycle, weight-bandwidth bound at 8-16 columns) is 80% of a cycle; draft 15%, everything else <2%.
Next experiments in order of expected size: shape-stable verify graphs (4-6 ms per shape change, only matters for adaptive), larger draft block (needs a new draft: out of scope here), draft-side fusion (<=2 ms).

Final-binary check after reverting the KS16 experiment: code, 3 runs, n=7 81.5 tok/s, n=15 96.0 tok/s (consistent with the sweep).
