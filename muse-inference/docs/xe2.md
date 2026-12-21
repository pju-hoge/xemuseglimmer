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
