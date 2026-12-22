# B60 (Xe2) Phase 4–6 optimization notes

This fork adds an opt-in optimization patch set for Intel Arc Pro B60 (Xe2 / SYCL) on top of the
Xe2 work in `shi3z/xemuseglimmer`.

## Baseline

- ExecuTorch: `3c0b0e2a0cee5d5915c3f3c3ab3261b74d01d574`
- `llama.cpp` submodule: `171527522610996f5f0acf12334e185156ca8f44`
- Upstream Xe2 patches: `shi3z/xemuseglimmer` main (`c960d70`)
- Model: Muse Glimmer 1.5 30B `native-int4` + `dflash2` draft, single Arc Pro B60 24GB
- Server configuration for long-context tests: `max_context=98304`, `max_sessions=4`,
  `kv_storage=q4_1`, `dflash=1`, `dflash_n_draft=7`, `prefix_cache_entries=2`

The new patches are:

- `muse-inference/packaging/xpu/patches/0003-b60-phase4-6-sycl-optimizations.patch`
  (`llama.cpp`: SYCL kernels, oneDNN W8A8 prefill GEMM, fused Gate+Up/SwiGLU, Q4_1 KV dequant,
  attention masks, and related kernels)
- `muse-inference/packaging/xpu/patches/executorch/0003-b60-phase4-6-optimizations.patch`
  (ExecuTorch: sliding-window ring active-span handling, cache/prefix-cache fixes, DFlash2
  decode/prefill integration, serving options, and tests)

`configure_xe2.sh` applies the existing upstream patches first, then these new patches. The build
now enables oneDNN (`GGML_SYCL_DNN=ON`), which is required for the W8A8 and fused paths.

Additional requirement: install `intel-oneapi-dnnl-devel` in addition to the existing oneAPI and
oneMKL packages.

## Measured results

### A4 long-context needle (91,525 tokens)

- 6-question average prefill: **1,002.9 tok/s**, **91.27 s**
- Range: 998.0–1,016.5 tok/s; 6/6 needle answers correct
- Decode: **38.5 tok/s** average (37.3–39.5), DFlash2 enabled
- VRAM: 21,429.4 MiB, flat across the 6 questions
- Previous Phase 5A baseline: 735.6 tok/s / 124.43 s

### tokseccheck standard 12-cell matrix (3 runs, reasoning_effort=low)

| Cell | Throughput |
|---|---:|
| pp1024 tg128 c1 | 1,123.7 tok/s |
| pp1024 tg128 c4 | 1,179.9 tok/s |
| tg128 c1 | 126.9–130.4 tok/s |
| tg128 c4 | 250.4–279.3 tok/s |
| Overall average | 186.67 tok/s |
| Best cell (pp1024/tg128/c4) | 279.27 tok/s |

C1 average: 120.71 tok/s; C2 average: 186.33 tok/s; C4 average: 252.98 tok/s.

### Quality and equivalence

- Official quality evaluation (A1/A2/A3/B1/B2, 3 runs): 189/195 equivalent
    - A1 60/60, A2 42/45, A3 45/45, B1 15/15, B2 27/30
    - A2's known tool-choice case 6 fails 3/3; B2's known proofreading miss is 3/3
- W8A8=0 vs W8A8=1 greedy equivalence: byte-identical on 27-, 1,012-, and 2,982-token prompts
- C++ tests: batching 243/243, serving 301/301, cache 71/71, native engine 216/216
  (includes the new off-graph ring active-span GPU test)

### Profile A context limits

- 0.8M (800,000) with DFlash2, step=2052, prefix-cache=2: starts and answers
- 1M (1,048,576):
    - `step=511`, `prefix-cache=0`, DFlash2: starts and answers
    - on-demand `offgraph_initial_capacity=-1`, step=2052, prefix-cache=2: starts and answers
    - pre-allocation with step=2052, prefix-cache=2: fails VRAM allocation
- Pre-allocation ceiling for step=2052 / prefix-cache=2: 860k succeeds, 880k fails

## Notes

- The optimization is intended for the B60 24GB single-GPU setup; it is not a general-purpose
  speedup claim for other GPUs.
- The ad-hoc B1 summary prompt can spend its full token budget in reasoning; the official B1 set
  passes 15/15. This is a prompt-specific behavior, not part of the official quality guard.
- The existing upstream benchmark numbers in the top-level README are unchanged; this document
  records the additional long-context and prefill optimization results.
