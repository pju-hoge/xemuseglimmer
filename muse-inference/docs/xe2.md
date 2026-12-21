# Xe2 (Intel Arc Pro B60 / Battlemage) port

The native ggml engine builds with its SYCL backend and runs `native-int4` on Xe2. Build with
`packaging/xpu/configure_xe2.sh` (it applies `packaging/xpu/patches/*.patch` to ggml first).

## Environment
2x Arc Pro B60 (24 GB, 456 GB/s), Level Zero 1.18.40196, oneAPI 2026.2 (icpx), host Core i7-8700.
Model `meta-models/Muse-Glimmer-1.5-30B-ExecuTorch` `native-int4` (15.7 GB `model.ptn`, `dflash2.ptn` draft),
greedy, one GPU (`sycl:1`), ggml SYCL with `GGML_SYCL_F16=ON`, oneDNN off.
Method: `packaging/xpu/bench_decode.sh` (difference of a short and a long run, so load/JIT cancel), 3 reps.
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

## Results (DFlash, 400 new tokens, median of 3)
| prompt | plain decode | DFlash before | DFlash after | after / before |
|---|---|---|---|---|
| code (prime function) | ~25 tok/s | ~71 tok/s | ~97 tok/s | 1.4x |
| prose (TCP vs UDP) | ~25 tok/s | ~31 tok/s | ~59 tok/s | 1.9x |

The "before" path is reproduced on the same binary with `GGML_SYCL_XMX_MAX_COLS=8`. Prefill, TTFT, VRAM and
two-GPU use are not measured. The benchmark is a difference of two wall-clock runs, so each figure carries roughly
+-10% noise (reps ranged 69-80 and 94-102 on the code prompt).

## Correctness
Speculative verification batches rows differently from 1-row decoding, so greedy output can diverge from plain
greedy at near-ties; this is true of both paths. `packaging/xpu/check_greedy.py` (4 prompts x 200 tokens) measured the
common prefix with plain greedy: before 1447/3476 characters, after 2149/3476. The patch did not make agreement
worse, but DFlash output is not bit-identical to plain decoding on either path. No logit/KL or quality benchmark was run.

## Not done / next
- Host-side idle between verifies: ~26 ms per verify in the timeline (device busy ~72% of the decode window).
- Verify step still runs XMX GEMM at ~350 us per layer for MLP; fusing the draft + verify launches is untested.
- Larger `dflash_n_draft`, batching several sequences (more rows per weight read), INT8 KV: untested.
- Integration into the Python wrapper (`installed_backend`, wheel packaging, catalog entry for an xpu variant) is not done;
  only the native engine is built and run directly.
