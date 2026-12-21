#!/usr/bin/env python3
"""Logit-level accuracy of DFlash verify vs plain greedy decode, over several prompts and configurations.

Usage: accuracy_suite.py <build-dir> <model.ptn> <draft.ptn> <tokenizer.json> <device> <workdir> [max_new_tokens]
Needs the LOGIT_DUMP diagnostic in native_executor.cpp. Dumps are deleted after each prompt (about 300 MB each).
Rows are compared only where the context equals the plain run's (teacher-forced), so the figures are the
numerical error of verify alone; the first-divergence rows show where greedy output flips at near-ties.
Configurations: name -> (n_draft, env). Edit CONFIGS to A/B anything that changes numerics.
"""
import json, os, subprocess, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import compare_logits as C

b, model, draft, tok, dev, work = sys.argv[1:7]
n = sys.argv[7] if len(sys.argv) > 7 else "200"
CONFIGS = json.loads(os.environ.get("CONFIGS", json.dumps({
    "nd7": [7, {}],
    "nd7_ks8": [7, {"GGML_SYCL_XMX_KS": "8"}],
    "nd15": [15, {}],
    "nd15_legacy_fp16": [15, {"GGML_SYCL_XMX_MAX_COLS": "8"}],
})))
PROMPTS = [
    "Write a Python function that checks whether a number is prime, with comments.",
    "Explain the difference between TCP and UDP in detail.",
    "Summarize the plot of Romeo and Juliet in a few paragraphs.",
    "List ten facts about the planet Mars and explain each briefly.",
]
runner = f"{b}/examples/models/muse-glimmer-batching/muse_glimmer_batching_runner"
bd = f"{b}/executorch/backends/native/runtime/engine/ggml/ggml/backends"
base = [runner, "-backend", "native", "-backend_dir", bd, "-pte", model, "-tokenizer", tok, "-native_device", dev,
        "-max_session_tokens", "8192", "-max_new_tokens", n, "-temperature", "0"]
os.makedirs(work, exist_ok=True)

def run(tag, prompt, extra, env):
    f = os.path.join(work, tag + ".bin")
    e = dict(os.environ, LOGIT_DUMP=f, **env)
    subprocess.run(base + extra + ["-prompt", prompt], env=e, capture_output=True)
    return f

agg = {k: {"rows": [], "div": [], "gaps": [], "ngen": 0} for k in CONFIGS}
for pi, prompt in enumerate(PROMPTS):
    pf = run(f"p{pi}_plain", prompt, [], {})
    P = C.plain_table(C.load(pf))
    for name, (nd, env) in CONFIGS.items():
        f = run(f"p{pi}_{name}", prompt, ["-dflash", "-dflash_draft", draft, "-dflash_n_draft", str(nd)], env)
        valid, info, _ = C.valid_rows(C.load(f), P)
        s = C.stats(P, valid)
        D = info["diverge_pos"]
        a = agg[name]
        a["ngen"] += len(P)
        for p in sorted(set(P) & set(valid)):
            a["rows"].append((P[p], valid[p]))
        if D is not None and (D - 1) in P and (D - 1) in valid:
            t = np.sort(P[D - 1])[::-1]; u = np.sort(valid[D - 1])[::-1]
            a["div"].append((pi, D - (min(P) + 1), float(t[0] - t[1]), float(u[0] - u[1])))
        else:
            a["div"].append((pi, None, None, None))
        os.remove(f)
        print(f"prompt {pi} {name}: rows {s.get('n')} divergence {None if D is None else D - (min(P) + 1)}", flush=True)
    os.remove(pf)

print("\n=== aggregate over prompts (rows with identical context) ===")
for name, a in agg.items():
    A = {i: r[0] for i, r in enumerate(a["rows"])}
    B = {i: r[1] for i, r in enumerate(a["rows"])}
    s = C.stats(A, B)
    print(f"[{name}] {s}")
    for pi, idx, gp, gd in a["div"]:
        if idx is None:
            print(f"   prompt {pi}: no divergence in {n} tokens")
        else:
            print(f"   prompt {pi}: first divergence at generated token {idx}; top1-top2 gap plain {gp:.4f} dflash {gd:.4f}")
