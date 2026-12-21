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
- Host-side idle between verifies: ~26 ms per verify in an earlier timeline (device busy ~72% of the decode window).
- Adaptive `dflash_n_draft` (best value is 15 for code, 5 for prose), batching several sequences, INT8 KV: untested.
- The ~2.9 s first-call cost (JIT + weight reorder) is not analysed; it dominates short-prompt TTFT.
- Integration into the Python wrapper (`installed_backend`, wheel packaging, catalog entry for an xpu variant, tests) is
  not done; only the native engine is built and run directly, with the runner binary.
