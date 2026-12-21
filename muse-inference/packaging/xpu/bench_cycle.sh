#!/usr/bin/env bash
# Per-cycle DFlash metrics from the engine's own accounting (needs the SPEC_TIMING diagnostic patches).
# Usage: bench_cycle.sh <build-dir> <model.ptn> <dflash.ptn> <tokenizer.json> <device> <reps> <max_new> <n_draft> [VAR=val ...]
# Prints one line per rep: decode tok/s, committed tokens/verify, acceptance rate, verify/draft/host ms per cycle, E2E ms.
# Env: PROMPT.
set -euo pipefail
B=$1; M=$2; D=$3; T=$4; DEV=$5; REPS=$6; N=$7; ND=$8; shift 8
R=$B/examples/models/muse-glimmer-batching/muse_glimmer_batching_runner
BD=$B/executorch/backends/native/runtime/engine/ggml/ggml/backends
PROMPT=${PROMPT:-"Write a Python function that checks whether a number is prime, with comments."}
for i in $(seq "$REPS"); do
  s=$(date +%s.%N)
  out=$(env SPEC_TIMING=1 "$@" "$R" -backend native -backend_dir "$BD" -pte "$M" -tokenizer "$T" -native_device "$DEV" \
     -max_session_tokens 8192 -max_new_tokens "$N" -temperature 0 -dflash -dflash_draft "$D" -dflash_n_draft "$ND" \
     -dflash_stats -prompt "$PROMPT" 2>&1 >/dev/null)
  e=$(date +%s.%N)
  python3 -I - "$out" "$(echo "$e - $s" | bc)" "$*" <<'PY'
import re,sys
o,wall,env=sys.argv[1],float(sys.argv[2]),sys.argv[3]
g=lambda p:re.search(p,o)
st=g(r"prefill_ms=([\d.]+) completion_tokens=(\d+) decode_ms=([\d.]+) decode_tok_s=([\d.]+)")
sp=g(r"proposed (\d+) accepted (\d+) verifies (\d+)")
ph=g(r"verify ([\d.]+) accept\+commit ([\d.]+) on_accept [\d.]+ propose ([\d.]+)")
pre,ct,dec,tps=float(st[1]),int(st[2]),float(st[3]),float(st[4])
pr,ac,vf=int(sp[1]),int(sp[2]),int(sp[3])
v,a,p=float(ph[1]),float(ph[2]),float(ph[3])
cyc=dec/vf
print(f"{env or 'default':32s} tok/s {tps:6.2f} | committed/verify {ct/vf:4.2f} accept {ac/pr*100:4.1f}% | cycle {cyc:5.1f} ms = verify {v:5.1f} + draft {p:5.1f} + host {cyc-v-p:4.1f} | prefill {pre:6.0f} decode {dec:6.0f} wall {wall:5.1f}s")
PY
done
