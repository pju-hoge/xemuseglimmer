#!/usr/bin/env bash
# Prefill/decode speed from the engine's own accounting (runner prints a [stats] line on stderr).
# Usage: bench_stats.sh <build-dir> <model.ptn> <tokenizer.json> <device> <reps> <max_new> -- [runner flags]
# Env: PROMPT, plus any GGML_SYCL_* variables to A/B.
set -euo pipefail
B=$1; M=$2; T=$3; DEV=$4; REPS=$5; N=$6; shift 7
R=$B/examples/models/muse-glimmer-batching/muse_glimmer_batching_runner
BD=$B/executorch/backends/native/runtime/engine/ggml/ggml/backends
PROMPT=${PROMPT:-"Write a Python function that checks whether a number is prime, with comments."}
for i in $(seq "$REPS"); do
  "$R" -backend native -backend_dir "$BD" -pte "$M" -tokenizer "$T" -native_device "$DEV" \
       -max_session_tokens 8192 -max_new_tokens "$N" -temperature 0 "$@" -prompt "$PROMPT" 2>&1 >/dev/null \
    | grep -E "^\[stats\]|speculative stats" | tr '\n' ' '; echo
done
