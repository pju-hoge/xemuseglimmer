# xemuseglimmer

Xe2 (Intel Arc Pro B60 / Battlemage) port of [meta-models/muse-inference](https://github.com/meta-models/muse-inference).
The native ggml engine (ExecuTorch `backends/native`) is built with its SYCL backend, and two small patches remove
bottlenecks found while profiling Muse-Glimmer-1.5-30B (`native-int4`) on the GPU.

`muse-inference/` is the upstream tree imported as a baseline commit; all Xe2 work lives in
`muse-inference/packaging/xpu/` and `muse-inference/docs/xe2.md`.

## Benchmark results

Setup: Arc Pro B60 (Xe2, 24 GB, 456 GB/s), one GPU (`sycl:1`), oneAPI 2026.2 (icpx), Level Zero, host Core i7-8700.
Model: Muse-Glimmer-1.5-30B `native-int4` (15.7 GB, Q4_K, dense, 52 layers) plus the `dflash2` draft.
Greedy decoding, 200 new tokens, code prompt, 3 runs each (spread < 1%). Numbers are the engine's own
`completion_tokens / decode_ms`, not wall-clock differences. Everything below uses the JIT SYCL build.

| Configuration | Decode tok/s | Speedup |
|---|---|---|
| Plain decode (no DFlash) | 24.8 | 1.0x |
| DFlash (`n_draft=7`), upstream ggml | 50.5 | 2.0x |
| DFlash (`n_draft=7`), with patch 0001 | **82.3** | **3.3x** |

Patch 0001 alone gives 1.63x over unpatched DFlash.

`n_draft` sweep (decode tok/s, 1 run each). The best value depends on the prompt, so the default stays at 7:

| n_draft | 3 | 5 | 7 | 11 | 15 |
|---|---|---|---|---|---|
| Code prompt | 63.6 | 81.0 | 82.6 | 94.7 | 97.4 |
| Prose prompt | 50.2 | 54.5 | 51.2 | 49.6 | 46.8 |

Prefill (not optimised, measured only): about 609 tok/s slope (about 35 TFLOPS fp16) plus about 2.9 s fixed
first-call cost (weight reorder and JIT). A 2729-token prompt takes 7.5 s.

Not measured: warm TTFT, VRAM, two-GPU use, logit/KL or task-quality benchmarks, XMX counters (VTune does not
recognise the host CPU; only unitrace kernel times were collected).

## What was found

- Plain decode is already at the memory roofline: 15.7 GB per token at 456 GB/s is 34.4 ms, and the measured device
  time is about 34 ms (about 40 ms wall). Kernel work cannot speed it up; only reading fewer bytes per token can.
- Speculative decoding (DFlash) is therefore the lever, but the draft model's weights only see 16 activation columns.
  `should_reorder_tensor` reordered Q4_K weights only for 8 or fewer columns, so every draft matmul fell back to
  dequantize-to-fp16 plus a generic oneMKL GEMM.
- Patch 0001 allows the reordered layout, and so the XMX/ESIMD kernels, for up to 80 columns.

## Correctness

DFlash output is not bit-identical to plain greedy decoding, before or after the patch (batch-dependent rounding at
near-ties). Common prefix with plain greedy over 4 prompts x 200 tokens: 1447/3476 characters before, 2149/3476 after.
No quality benchmark was run.

## Build

```bash
source /opt/intel/oneapi/setvars.sh
export LIBZIP_DIR=<libzip prefix> MKL_CMAKE_DIR=<MKL cmake dir>
muse-inference/packaging/xpu/configure_xe2.sh   # applies the patches, then configures with ggml SYCL
```

See `muse-inference/packaging/xpu/configure_xe2.sh` for the required ExecuTorch checkout (pinned commit
`3c0b0e2a0cee5d5915c3f3c3ab3261b74d01d574`) and cmake flags.

## Reproduce

```bash
# <build> = build directory, M = model.ptn, T = tokenizer.json
muse-inference/packaging/xpu/bench_stats.sh <build> M T sycl:1 3 200 --                                   # plain
muse-inference/packaging/xpu/bench_stats.sh <build> M T sycl:1 3 200 -- -dflash -dflash_draft dflash2.ptn -dflash_n_draft 7
GGML_SYCL_XMX_MAX_COLS=8 ...   # same DFlash run, reproduces the unpatched 50.5 tok/s
python muse-inference/packaging/xpu/check_greedy.py        # DFlash vs plain greedy agreement
```

## Layout

- `muse-inference/packaging/xpu/configure_xe2.sh`: build script
- `muse-inference/packaging/xpu/patches/`: ggml patch (reorder wide-batch weights) and ExecuTorch runner patch (`[stats]` line)
- `muse-inference/packaging/xpu/bench_stats.sh`, `check_greedy.py`: benchmark and correctness tools
- `muse-inference/docs/xe2.md`: full findings, profiles, failed hypotheses (including AOT `frexpf` failure), remaining work

## Status

Native engine and runner binary only. Python wrapper, wheel and catalog integration for an `xpu` variant are not done.
