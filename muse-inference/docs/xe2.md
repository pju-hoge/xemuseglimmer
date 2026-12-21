# Xe2 (Intel Arc Pro B60 / Battlemage) port

Status: the native ggml engine builds with the SYCL backend and runs `native-int4` on Xe2.

## Environment of the measurements
- 2x Arc Pro B60 (24 GB, 160 EU-equivalent compute units each), Level Zero 1.18.40196, oneAPI 2026.2 (icpx), Core i7-8700 host
- Model: `meta-models/Muse-Glimmer-1.5-30B-ExecuTorch` `native-int4/model.ptn`, no DFlash, greedy
- Build: `packaging/xpu/configure_xe2.sh`; ggml SYCL with `GGML_SYCL_F16=ON`, oneDNN off
- Method: `packaging/xpu/bench_decode.sh` (difference of a 1-token and a 257-token run)

## Baseline (unmodified ggml SYCL)
| run | decode tok/s |
|---|---|
| 1 | 24.2 |
| 2 | 25.7 |

Prefill, TTFT and VRAM are not measured yet.
