#!/usr/bin/env python3
"""Compare DFlash verify logits with plain greedy decode logits (dumps from LOGIT_DUMP=<file>).

Only rows whose whole context equals the plain run's (teacher-forced identical prefix) are compared, so the
numbers are the numerical error of verify itself. After the first token that differs from plain greedy the
two runs have different contexts: those rows are excluded from the error statistics and only counted.

usage: compare_logits.py plain.bin dflash.bin [other.bin]
  with a third file, also compares dflash vs other on rows that are valid-prefix in both (same context).
"""
import struct, sys
import numpy as np


def load(path):
    recs = []
    with open(path, "rb") as f:
        while True:
            h = f.read(12)
            if len(h) < 12:
                break
            kind, rows, vocab = struct.unpack("<iii", h)
            meta = [struct.unpack("<qi", f.read(12)) for _ in range(rows)]
            lg = np.frombuffer(f.read(4 * rows * vocab), dtype=np.float32).reshape(rows, vocab)
            recs.append((kind, [m[0] for m in meta], [m[1] for m in meta], lg))
    return recs


def plain_table(recs):
    P = {}
    for kind, pos, _, lg in recs:
        if kind == 0:
            for p, row in zip(pos, lg):
                P[p] = row  # position of the input token; the row predicts p + 1
    return P


def logsm(x):
    x = x.astype(np.float64)
    m = x.max()
    return x - m - np.log(np.exp(x - m).sum())


def valid_rows(dfl, P):
    """yield (pos, row) of DFlash verify rows with an identical context to plain; also report divergence."""
    plain_tok = {p + 1: int(np.argmax(r)) for p, r in P.items()}
    D = None  # first position whose committed token differs from plain
    valid = {}
    info = {"diverge_pos": None}
    n_rows = n_valid = 0
    for kind, pos, tok, lg in dfl:
        if kind == 0:
            for p, row in zip(pos, lg):
                if p in P:
                    valid.setdefault(p, row)
            continue
        p0 = pos[0]
        ok_prefix = D is None or D > p0
        t = tok
        k_ok = -1
        for k in range(len(t)):
            n_rows += 1
            if not ok_prefix:
                continue
            if k >= 1 and plain_tok.get(p0 + k) != t[k]:
                ok_prefix = False
                continue
            if (p0 + k) in P:
                valid.setdefault(p0 + k, lg[k])
                n_valid += 1
        # commit: accept proposals while they equal argmax of the previous row
        acc = 0
        while acc + 1 < len(t) and t[acc + 1] == int(np.argmax(lg[acc])):
            acc += 1
        committed = {p0 + i: t[i] for i in range(1, acc + 1)}
        committed[p0 + acc + 1] = int(np.argmax(lg[acc]))
        if D is None:
            for q in sorted(committed):
                if q in plain_tok and committed[q] != plain_tok[q]:
                    D = q
                    break
    info.update(diverge_pos=D, rows=n_rows, valid_rows=n_valid, total_committed_positions=len(plain_tok))
    return valid, info, plain_tok


def stats(A, B):
    """A = reference rows {pos:row}, B = test rows; same positions only."""
    t1 = t5set = p1in5 = 0
    maxabs = []
    kl = []
    n = 0
    for p in sorted(set(A) & set(B)):
        a, b = A[p], B[p]
        n += 1
        t1 += int(np.argmax(a) == np.argmax(b))
        ta, tb = np.argsort(-a)[:5], np.argsort(-b)[:5]
        t5set += int(set(ta) == set(tb))
        p1in5 += int(ta[0] in tb)
        maxabs.append(float(np.max(np.abs(a.astype(np.float64) - b))))
        la, lb = logsm(a), logsm(b)
        kl.append(float(np.sum(np.exp(la) * (la - lb))))
    if n == 0:
        return {"n": 0}
    return {"n": n, "top1": t1 / n, "top5_set": t5set / n, "ref_top1_in_top5": p1in5 / n,
            "max_abs_err": max(maxabs), "mean_row_max_abs_err": float(np.mean(maxabs)),
            "kl_mean": float(np.mean(kl)), "kl_max": float(np.max(kl))}


def main():
    P = plain_table(load(sys.argv[1]))
    dfl = load(sys.argv[2])
    valid, info, ptok = valid_rows(dfl, P)
    print(f"plain positions {len(P)}; dflash rows {info['rows']}, valid-prefix rows used {len(valid)}")
    s = stats(P, valid)
    print("verify vs plain (identical context):", s)
    D = info["diverge_pos"]
    if D is None:
        print("no divergence from plain greedy in the generated range")
    else:
        # the row that decided position D is the plain row at D-1 (and the dflash row at D-1)
        a = P.get(D - 1)
        b = valid.get(D - 1)
        def gap(r):
            t = np.sort(r)[::-1]
            return float(t[0] - t[1])
        gen_idx = D - (min(P) + 1) if P else D  # 0 = first generated token
        print(f"first divergence at position {D} (generated token index {gen_idx})")
        if a is not None:
            print(f"  plain  top1-top2 logit gap at the deciding row: {gap(a):.4f}")
        if b is not None:
            print(f"  dflash top1-top2 logit gap at the deciding row: {gap(b):.4f}; "
                  f"max|dlogit| on that row {float(np.max(np.abs(a.astype(np.float64) - b))):.4f}")
    if len(sys.argv) > 3:
        v2, info2, _ = valid_rows(load(sys.argv[3]), P)
        print("dflash vs other (same context):", stats(valid, v2))
        print("other vs plain:", stats(P, v2))


if __name__ == "__main__":
    main()
