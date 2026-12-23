#!/usr/bin/env python3
"""DFlash cost-structure sweep: n_draft x prompt x reps, JSON lines out.

Usage: dflash_sweep.py <build> <model.ptn> <draft.ptn> <tokenizer> <device> <out.jsonl> \
          --nd 1,3,5,7 --prompts code,nl --reps 3 --max-new 200 [--diag] [--temp 0] [--env K=V ...]
--diag turns on SPEC_TIMING (per-phase ms + accept histogram; costs ~2-4% speed). Without it
the tok/s is the clean number. Peak VRAM is the max of drm-total-vram* summed over the
runner's DRM fdinfo, polled at 20 Hz.
"""
import argparse, json, os, re, subprocess, sys, time, glob

PROMPTS = {
 "code": "Write a Python function that checks whether a number is prime, with comments.",
 "nl": "Write a detailed essay about the history of the Roman Empire and why it declined.",
 "math": "Solve step by step: A train travels 180 km in 2.5 hours, then 240 km in 3 hours. What is its average speed for the whole trip? Then prove that the sum of the first n odd numbers is n squared.",
 "json": "Generate a JSON array of 12 objects describing fictional users, each with the fields id, name, email, age, address (street, city, country) and a list of three hobbies. Output only JSON.",
}

def vram(pid):
    tot = 0
    seen = set()
    for f in glob.glob(f"/proc/{pid}/fdinfo/*"):
        try:
            t = open(f).read()
        except OSError:
            continue
        m = re.search(r"drm-client-id:\s*(\d+)", t)
        if not m or m[1] in seen:
            continue
        seen.add(m[1])
        for mm in re.finditer(r"drm-total-vram\d*:\s*(\d+)\s*(\w+)", t):
            n = int(mm[1]); u = mm[2]
            tot += n * {"KiB": 1024, "MiB": 1 << 20, "GiB": 1 << 30, "B": 1}.get(u, 1)
    return tot

def run(a, nd, prompt, diag, env_extra):
    B = a.build
    R = f"{B}/examples/models/muse-glimmer-batching/muse_glimmer_batching_runner"
    BD = f"{B}/executorch/backends/native/runtime/engine/ggml/ggml/backends"
    cmd = [R, "-backend", "native", "-backend_dir", BD, "-pte", a.model, "-tokenizer", a.tok,
           "-native_device", a.dev, "-max_session_tokens", "8192", "-max_new_tokens", str(a.max_new),
           "-temperature", str(a.temp), "-prompt", prompt]
    if a.top_p < 1: cmd += ["-top_p", str(a.top_p)]
    if a.top_k: cmd += ["-top_k", str(a.top_k)]
    if nd > 0: cmd += ["-dflash", "-dflash_stats", "-dflash_draft", a.draft, "-dflash_n_draft", str(nd)]
    env = dict(os.environ); env.update(env_extra)
    if diag: env["SPEC_TIMING"] = "1"
    t0 = time.time()
    p = subprocess.Popen(cmd, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
    peak = 0
    import threading
    err = []
    th = threading.Thread(target=lambda: err.append(p.stderr.read())); th.start()
    while p.poll() is None:
        peak = max(peak, vram(p.pid)); time.sleep(0.05)
    th.join(); wall = time.time() - t0
    o = err[0]
    g = lambda r: re.search(r, o)
    st = g(r"prefill_ms=([\d.]+) completion_tokens=(\d+) decode_ms=([\d.]+) decode_tok_s=([\d.]+)")
    if not st: return {"error": o[-400:]}
    r = dict(nd=nd, diag=diag, prefill_ms=float(st[1]), tokens=int(st[2]), decode_ms=float(st[3]),
             tok_s=float(st[4]), wall_s=wall, vram_peak_mib=peak / (1 << 20))
    sp = g(r"totals proposed (\d+) accepted (\d+) verifies (\d+)") or g(r"proposed (\d+) accepted (\d+) verifies (\d+)")
    if sp:
        r.update(proposed=int(sp[1]), accepted=int(sp[2]), verifies=int(sp[3]))
    ph = g(r"verify ([\d.]+) accept\+commit ([\d.]+) on_accept [\d.]+ propose ([\d.]+)")
    if ph: r.update(verify_ms=float(ph[1]), accept_ms=float(ph[2]), draft_ms=float(ph[3]))
    h = g(r"spec accept hist \(n:k=count\):(.*)")
    if h: r["hist"] = {k: int(v) for k, v in (x.split("=") for x in h[1].split())}
    return r

ap = argparse.ArgumentParser()
for x in ("build", "model", "draft", "tok", "dev", "out"): ap.add_argument(x)
ap.add_argument("--nd", default="7"); ap.add_argument("--prompts", default="code")
ap.add_argument("--reps", type=int, default=3); ap.add_argument("--max-new", type=int, default=200)
ap.add_argument("--diag", action="store_true"); ap.add_argument("--temp", type=float, default=0)
ap.add_argument("--top-p", type=float, default=1); ap.add_argument("--top-k", type=int, default=0)
ap.add_argument("--env", nargs="*", default=[]); ap.add_argument("--label", default=""); ap.add_argument("--warm", type=int, default=1)
a = ap.parse_args()
env_extra = dict(e.split("=", 1) for e in a.env)
out = open(a.out, "a")
for pn in a.prompts.split(","):
    for rep in range(a.reps + a.warm):
        for nd in [int(x) for x in a.nd.split(",")]:
            r = run(a, nd, PROMPTS[pn], a.diag, env_extra)
            r.update(mode=a.label, prompt=pn, rep=rep, warm=rep < a.warm, max_new=a.max_new, temp=a.temp, env=env_extra)
            out.write(json.dumps(r) + "\n"); out.flush()
            print(pn, nd, rep, r.get("tok_s"), r.get("vram_peak_mib"), r.get("error", ""), flush=True)
