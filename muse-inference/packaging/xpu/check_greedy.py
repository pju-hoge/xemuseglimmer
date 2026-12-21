#!/usr/bin/env python3
"""Compare greedy DFlash output with plain greedy decoding on several prompts.

Usage: check_greedy.py <build-dir> <model.ptn> <draft.ptn> <tokenizer.json> <device> [max_new_tokens]
Env: EXTRA_ENV="K=V ..." applied to the DFlash runs only (e.g. an A/B switch).
Speculative verification batches rows differently from 1-row decoding, so a divergence at a near-tie is
possible; the report gives the common-prefix length so old/new paths can be compared on equal terms.
"""
import os, subprocess, sys

b, model, draft, tok, dev = sys.argv[1:6]
n = sys.argv[6] if len(sys.argv) > 6 else "200"
runner = f"{b}/examples/models/muse-glimmer-batching/muse_glimmer_batching_runner"
bd = f"{b}/executorch/backends/native/runtime/engine/ggml/ggml/backends"
prompts = [
    "Write a Python function that checks whether a number is prime, with comments.",
    "Explain the difference between TCP and UDP in detail.",
    "Summarize the plot of Romeo and Juliet in a few paragraphs.",
    "List ten facts about the planet Mars and explain each briefly.",
]
base = [runner, "-backend", "native", "-backend_dir", bd, "-pte", model, "-tokenizer", tok,
        "-native_device", dev, "-max_session_tokens", "8192", "-max_new_tokens", n, "-temperature", "0"]
dfl = ["-dflash", "-dflash_draft", draft, "-dflash_n_draft", "7"]

def run(cmd, env_extra=None):
    env = dict(os.environ)
    env.update(env_extra or {})
    return subprocess.run(cmd, capture_output=True, text=True, env=env).stdout

def prefix(a, c):
    k = 0
    for x, y in zip(a, c):
        if x != y:
            break
        k += 1
    return k

extra = dict(kv.split("=", 1) for kv in os.environ.get("EXTRA_ENV", "").split() if "=" in kv)
tot = [0, 0]
for p in prompts:
    ref = run(base + ["-prompt", p])
    out = run(base + dfl + ["-prompt", p], extra)
    k = prefix(ref, out)
    tot[0] += k; tot[1] += len(ref)
    print(f"common prefix {k:5d} / {len(ref):5d}  {p[:50]}", flush=True)
print(f"TOTAL {tot[0]}/{tot[1]}")
