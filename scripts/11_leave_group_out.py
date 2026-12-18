"""Unseen-task check: grouped cross-validation over the 24 task groups.

The 24 task groups are split into 4 folds of 6 groups (sorted order, every 4th group).
For each fold, the kernel multiplier c and the penalty lambda are selected on the validation
episodes of the other 18 groups only, separately for DWT-KTS and R3M-KTS, and the test episodes of
the 6 held-out groups are segmented with these settings. Every test episode is therefore scored
with settings that never saw its task order. Uniform segmentation uses the DWT-KTS counts.
Output: results/leave_group_out.csv.
"""
import csv
import collections

import numpy as np

import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))  # noqa: E702
from common import KITCHEN, RESULTS, load_desc, manifest
from wkirl.metrics import boundary_f1, group_mean, paired_bootstrap
from wkirl.segmentation import kts_all, max_segments, median_gamma, select_m, uniform_cuts, zscore

LAMS = np.round(np.logspace(-1, 1.3, 30), 4)
CS = [0.25, 0.5, 1, 2, 4]
FOLDS = 4


def r3m(eid):
    return np.load(KITCHEN / "r3m" / f"{eid}.npy").astype(np.float64)


def all_fronts(eps, loader):
    out = {}
    for m in eps:
        Z = zscore(loader(m["id"]))
        g = median_gamma(Z)
        for c in CS:
            out[(m["id"], c)] = kts_all(Z, max_segments(len(Z)), c * g)
    return out


def select(fr, eps):
    groups = [m["group"] for m in eps]
    best = (-1, None, None)
    for c in CS:
        for lam in LAMS:
            f = group_mean([boundary_f1(fr[(m["id"], c)][select_m(fr[(m["id"], c)], m["N"], lam)][0], m["refs"])
                            for m in eps], groups)
            if f > best[0]:
                best = (f, c, float(lam))
    return best


def main():
    val, test = manifest("validation"), manifest("test")
    G = sorted({m["group"] for m in test})
    fold_of = {g: i % FOLDS for i, g in enumerate(G)}
    fr = {"DWT": all_fronts(val + test, load_desc), "R3M": all_fronts(val + test, r3m)}
    print("fronts done", flush=True)
    score = {k: {} for k in ("DWT-KTS", "R3M-KTS", "Uniform", "R3M-KTS at DWT counts")}
    counts = {}
    rows = []
    for f in range(FOLDS):
        tr = [m for m in val if fold_of[m["group"]] != f]
        te = [m for m in test if fold_of[m["group"]] == f]
        bd, br = select(fr["DWT"], tr), select(fr["R3M"], tr)
        rows.append(["fold", f, "DWT c", bd[1], "DWT lambda", bd[2], "DWT val F1", round(bd[0], 4),
                     "R3M c", br[1], "R3M lambda", br[2], "R3M val F1", round(br[0], 4)])
        print(f"fold {f}: DWT c={bd[1]} lam={bd[2]} val {bd[0]:.4f} | R3M c={br[1]} lam={br[2]} val {br[0]:.4f}",
              flush=True)
        for m in te:
            k = m["id"]
            rd, rr = fr["DWT"][(k, bd[1])], fr["R3M"][(k, br[1])]
            md, mr = select_m(rd, m["N"], bd[2]), select_m(rr, m["N"], br[2])
            counts[k] = (md, mr)
            score["DWT-KTS"][k] = boundary_f1(rd[md][0], m["refs"])
            score["R3M-KTS"][k] = boundary_f1(rr[mr][0], m["refs"])
            score["R3M-KTS at DWT counts"][k] = boundary_f1(rr[min(md, max(rr))][0], m["refs"])
            score["Uniform"][k] = boundary_f1(uniform_cuts(m["N"], md), m["refs"])
    tg = [m["group"] for m in test]
    vec = {n: [s[m["id"]] for m in test] for n, s in score.items()}
    dwt = vec["DWT-KTS"]
    print(f"DWT-KTS (unseen groups) F1 {group_mean(dwt, tg):.4f}, mean m {np.mean([c[0] for c in counts.values()]):.2f}")
    rows.append(["test", "DWT-KTS", "F1", round(group_mean(dwt, tg), 4), "mean m",
                 round(np.mean([c[0] for c in counts.values()]), 2), "", ""])
    for n in ("R3M-KTS", "R3M-KTS at DWT counts", "Uniform"):
        e, lo, hi = paired_bootstrap(dwt, vec[n], tg)
        mm = np.mean([c[1] for c in counts.values()]) if n == "R3M-KTS" else np.mean([c[0] for c in counts.values()])
        wins = collections.Counter(np.sign(np.round(
            [group_mean([a for a, g2 in zip(dwt, tg) if g2 == g], [g] * tg.count(g)) -
             group_mean([b for b, g2 in zip(vec[n], tg) if g2 == g], [g] * tg.count(g)) for g in G], 6)))
        print(f"{n:24s} F1 {group_mean(vec[n], tg):.4f} (m {mm:.2f})  DWT minus {e:+.4f} [{lo:+.4f}, {hi:+.4f}]  "
              f"higher/equal/lower {wins[1]}/{wins[0]}/{wins[-1]}")
        rows.append(["test", n, "F1", round(group_mean(vec[n], tg), 4), "mean m", round(mm, 2),
                     "DWT-KTS minus", f"{e:+.4f} [{lo:+.4f}, {hi:+.4f}]", "groups higher/equal/lower",
                     f"{wins[1]}/{wins[0]}/{wins[-1]}"])
    with open(RESULTS / "leave_group_out.csv", "w", newline="") as fh:
        csv.writer(fh).writerows(rows)


if __name__ == "__main__":
    main()
