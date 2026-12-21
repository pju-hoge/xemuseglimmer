#!/usr/bin/env bash
# Decode tok/s of the native engine by differencing two runs (model load cancels out).
# EXTRA="-dflash -dflash_draft X.ptn -dflash_n_draft 7" adds runner flags.
# Usage: bench_decode.sh <build-dir> <model.ptn> <tokenizer.json> <device e.g. sycl:1> [reps]
set -euo pipefail
B=$1; M=$2; T=$3; DEV=$4; REPS=${5:-3}
R=$B/examples/models/muse-glimmer-batching/muse_glimmer_batching_runner
BD=$B/executorch/backends/native/runtime/engine/ggml/ggml/backends
PROMPT=${PROMPT:-"Write a long essay about the history of computing."}
run() { # n_new -> seconds
  local s=$(date +%s.%N)
  "$R" -backend native -backend_dir "$BD" -pte "$M" -tokenizer "$T" -native_device "$DEV" \
       -max_session_tokens 8192 ${EXTRA:-} -max_new_tokens "$1" -prompt "$PROMPT" -temperature 0 >/dev/null 2>&1
  echo "$(date +%s.%N) - $s" | bc -l
}
N1=${N1:-1}; N2=${N2:-257}
for i in $(seq "$REPS"); do
  a=$(run $N1); b=$(run $N2)
  echo "rep $i: t($N1)=$a s  t($N2)=$b s  decode=$(echo "($N2-$N1)/($b-$a)" | bc -l | cut -c1-6) tok/s"
done
