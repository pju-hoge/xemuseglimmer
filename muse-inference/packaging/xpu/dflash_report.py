#!/usr/bin/env python3
"""Summarise dflash_sweep.py output and draw the report graphs (PNG + SVG).

Usage: dflash_report.py <clean.jsonl> <diag.jsonl> <outdir> [cmp_200.jsonl,cmp_1024.jsonl]
Needs numpy + matplotlib (not in the engine's runtime).
"""
import json, sys, os, collections
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

clean, diag, out = sys.argv[1], sys.argv[2], sys.argv[3]
adapt = sys.argv[4] if len(sys.argv) > 4 else None
os.makedirs(out, exist_ok=True)
load = lambda p: [r for r in map(json.loads, open(p)) if "error" not in r and not r.get("warm")]
C, D = load(clean), load(diag)
PROMPTS = ["code", "nl", "math", "json"]
LABEL = {"code": "Code", "nl": "Natural language", "math": "Math", "json": "JSON"}
COL = {"code": "#1f77b4", "nl": "#d95f02", "math": "#1b9e77", "json": "#7570b3"}

def group(rows, key):
    g = collections.defaultdict(list)
    for r in rows: g[key(r)].append(r)
    return g
def ms(v): return float(np.mean(v)), float(np.std(v))

gc = group(C, lambda r: (r["prompt"], r["nd"]))
gd = group(D, lambda r: (r["prompt"], r["nd"]))
NDS = sorted({r["nd"] for r in D})

def save(fig, name):
    for ext in ("png", "svg"):
        fig.savefig(f"{out}/{name}.{ext}", dpi=150, bbox_inches="tight")
    plt.close(fig)

# 1. throughput
fig, ax = plt.subplots(figsize=(7, 4.2))
for p in PROMPTS:
    xs = [n for n in sorted({r["nd"] for r in C}) if (p, n) in gc and n > 0]
    m = [ms([r["tok_s"] for r in gc[(p, n)]]) for n in xs]
    ax.errorbar(xs, [a for a, _ in m], [b for _, b in m], marker="o", label=LABEL[p], color=COL[p], capsize=2)
    if (p, 0) in gc: ax.axhline(ms([r["tok_s"] for r in gc[(p, 0)]])[0], color=COL[p], ls=":", lw=0.8)
ax.set(xlabel="Draft length n_draft (proposals per cycle)", ylabel="Decode throughput (tok/s)",
       title="Draft Length vs. Throughput (dotted: plain decode)")
ax.grid(alpha=.3); ax.legend(); save(fig, "draft_length_vs_throughput")

# 2. acceptance rate
fig, ax = plt.subplots(figsize=(7, 4.2))
for p in PROMPTS:
    xs = [n for n in NDS if (p, n) in gd]
    m = [ms([100 * r["accepted"] / r["proposed"] for r in gd[(p, n)]]) for n in xs]
    ax.errorbar(xs, [a for a, _ in m], [b for _, b in m], marker="o", label=LABEL[p], color=COL[p], capsize=2)
ax.set(xlabel="Draft length n_draft", ylabel="Acceptance rate (% of proposed tokens)",
       title="Draft Length vs. Acceptance Rate")
ax.grid(alpha=.3); ax.legend(); save(fig, "draft_length_vs_acceptance")

# 3. cycle breakdown (stacked) per prompt, plus committed tokens per cycle on twin axis
fig, axs = plt.subplots(1, 4, figsize=(16, 4), sharey=True)
for ax, p in zip(axs, PROMPTS):
    xs = [n for n in NDS if (p, n) in gd]
    v = np.array([np.mean([r["verify_ms"] for r in gd[(p, n)]]) for n in xs])
    d = np.array([np.mean([r["draft_ms"] for r in gd[(p, n)]]) for n in xs])
    cyc = np.array([np.mean([r["decode_ms"] / r["verifies"] for r in gd[(p, n)]]) for n in xs])
    o = np.maximum(cyc - v - d, 0)
    idx = np.arange(len(xs))
    ax.bar(idx, v, label="verify", color="#4c78a8")
    ax.bar(idx, d, bottom=v, label="draft", color="#f58518")
    ax.bar(idx, o, bottom=v + d, label="other (host/accept)", color="#bab0ac")
    ax.set_xticks(idx, xs); ax.set_title(LABEL[p]); ax.set_xlabel("n_draft")
    ax2 = ax.twinx()
    ct = [np.mean([r["tokens"] / r["verifies"] for r in gd[(p, n)]]) for n in xs]
    ax2.plot(idx, ct, "k-o", ms=4, label="committed tokens / cycle"); ax2.set_ylim(0, 12)
    if ax is axs[-1]: ax2.set_ylabel("Committed tokens per cycle")
axs[0].set_ylabel("Cycle time (ms)")
h1, l1 = axs[0].get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels()
fig.legend(h1 + h2, l1 + l2, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.06))
fig.suptitle("DFlash Cycle Latency Breakdown"); save(fig, "cycle_latency_breakdown")

# 4. acceptance probability by position, from the n:k histograms
def survival(rows, nmax):
    """P(position j accepted) = P(k >= j), pooled over runs with n == nmax proposals."""
    cnt = np.zeros(nmax + 1)
    for r in rows:
        for key, c in r["hist"].items():
            n, k = map(int, key.split(":"))
            if n == nmax: cnt[k] += c
    tot = cnt.sum()
    return None if tot == 0 else np.array([cnt[j:].sum() / tot for j in range(1, nmax + 1)])
fig, ax = plt.subplots(figsize=(7, 4.2))
for p in PROMPTS:
    rows = gd.get((p, 15), [])
    s = survival(rows, 15) if rows else None
    if s is not None: ax.plot(range(1, 16), 100 * s, marker="o", label=LABEL[p], color=COL[p])
ax.axvline(7.5, color="gray", ls="--", lw=.8); ax.text(7.6, 2, "XMX 8-col -> 16-col", fontsize=8, color="gray")
ax.set(xlabel="Draft position j", ylabel="P(positions 1..j all accepted) (%)",
       title="Acceptance Probability by Draft Position (n_draft=15)")
ax.grid(alpha=.3); ax.legend(); save(fig, "acceptance_by_position")
tab = {p: (survival(gd[(p, 15)], 15) if (p, 15) in gd else None) for p in PROMPTS}
json.dump({p: (None if v is None else [round(float(x), 4) for x in v]) for p, v in tab.items()},
          open(f"{out}/survival.json", "w"), indent=1)

# 5. fixed vs adaptive (one panel per generation length)
if adapt:
    files = adapt.split(",")
    fig, axs = plt.subplots(1, len(files), figsize=(7.5 * len(files), 4.4), squeeze=False)
    modes = ["fixed7", "fixed15", "bestfixed", "adaptive"]
    w = .2
    cmp_rows = {}
    for ax, f in zip(axs[0], files):
        A = load(f); ga = group(A, lambda r: (r["prompt"], r["mode"]))
        cmp_rows[f] = {f"{p}/{m}": ms([r["tok_s"] for r in ga[(p, m)]]) for p in PROMPTS for m in modes if ga.get((p, m))}
        for i, m in enumerate(modes):
            ys = [ms([r["tok_s"] for r in ga.get((p, m), [])]) if ga.get((p, m)) else (0, 0) for p in PROMPTS]
            ax.bar(np.arange(4) + (i - 1.5) * w, [a for a, _ in ys], w, yerr=[b for _, b in ys], label=m, capsize=2)
        ax.set_xticks(range(4), [LABEL[p] for p in PROMPTS]); ax.set_ylabel("Decode throughput (tok/s)")
        ax.set_title(f"{A[0]['max_new']} generated tokens"); ax.grid(alpha=.3, axis="y")
    h, l = axs[0][0].get_legend_handles_labels(); fig.legend(h, l, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.06)); fig.suptitle("Fixed vs. Adaptive Draft Length")
    save(fig, "fixed_vs_adaptive")
    json.dump(cmp_rows, open(f"{out}/fixed_vs_adaptive.json", "w"), indent=1)

# text tables
with open(f"{out}/summary.md", "w") as f:
    f.write("| prompt | n | tok/s (clean) | verify ms | draft ms | other ms | committed/cycle | accept % | E2E ms | VRAM MiB |\n|---|---|---|---|---|---|---|---|---|---|\n")
    for p in PROMPTS:
        for n in NDS:
            if (p, n) not in gd or (p, n) not in gc: continue
            c, d = gc[(p, n)], gd[(p, n)]
            v = np.mean([r["verify_ms"] for r in d]); dr = np.mean([r["draft_ms"] for r in d])
            cyc = np.mean([r["decode_ms"] / r["verifies"] for r in d])
            t = ms([r["tok_s"] for r in c])
            f.write(f"| {p} | {n} | {t[0]:.1f} ±{t[1]:.1f} | {v:.1f} | {dr:.1f} | {max(cyc-v-dr,0):.1f} | "
                    f"{np.mean([r['tokens']/r['verifies'] for r in d]):.2f} | "
                    f"{np.mean([100*r['accepted']/r['proposed'] for r in d]):.1f} | "
                    f"{np.mean([r['prefill_ms']+r['decode_ms'] for r in c]):.0f} | {np.mean([r['vram_peak_mib'] for r in c]):.0f} |\n")
print(open(f"{out}/summary.md").read())
