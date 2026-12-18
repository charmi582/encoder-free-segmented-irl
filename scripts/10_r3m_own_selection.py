"""Fairness check: R3M-KTS with its own kernel bandwidth and penalty selected on the validation split.

The same grid as 05_select_on_validation.py (bandwidth multiplier c, 30 penalties; no smoothing) is
searched on the R3M embeddings of the 100 validation episodes. On the test split we then compare
  (a) each method at its own penalty-selected counts, and
  (b) R3M-KTS with its own c at the counts selected for DWT-KTS (cut positions only).
Output: results/r3m_own_selection.csv.
"""
import csv
import json

import numpy as np

import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))  # noqa: E702
from common import KITCHEN, RESULTS, load_desc, load_selected, manifest
from wkirl.metrics import boundary_f1, group_mean, paired_bootstrap
from wkirl.segmentation import kts_all, max_segments, median_gamma, select_m, zscore

LAMS = np.round(np.logspace(-1, 1.3, 30), 4)
CS = [0.25, 0.5, 1, 2, 4]


def front(F, c):
    Z = zscore(F)
    return kts_all(Z, max_segments(len(Z)), c * median_gamma(Z))


def r3m(eid):
    return np.load(KITCHEN / "r3m" / f"{eid}.npy").astype(np.float64)


def main():
    val, test = manifest("validation"), manifest("test")
    vg, tg = [m["group"] for m in val], [m["group"] for m in test]
    best = (-1, None, None)
    for c in CS:
        res = {m["id"]: front(r3m(m["id"]), c) for m in val}
        for lam in LAMS:
            sel = [select_m(res[m["id"]], m["N"], lam) for m in val]
            f = group_mean([boundary_f1(res[m["id"]][k][0], m["refs"]) for m, k in zip(val, sel)], vg)
            if f > best[0]:
                best = (f, c, float(lam))
    print(f"R3M-KTS validation: F1 {best[0]:.4f} with c = {best[1]}, lambda = {best[2]}")
    cfg = load_selected()
    _, cr, lr = best
    KD = {m["id"]: front(load_desc(m["id"]), cfg["bandwidth"]) for m in test}
    KR = {m["id"]: front(r3m(m["id"]), cr) for m in test}
    sd = {m["id"]: select_m(KD[m["id"]], m["N"], cfg["lam"]) for m in test}
    sr = {m["id"]: select_m(KR[m["id"]], m["N"], lr) for m in test}
    dwt = [boundary_f1(KD[m["id"]][sd[m["id"]]][0], m["refs"]) for m in test]
    own = [boundary_f1(KR[m["id"]][sr[m["id"]]][0], m["refs"]) for m in test]
    same = [boundary_f1(KR[m["id"]][sd[m["id"]]][0], m["refs"]) for m in test]
    rows = [["validation", "R3M-KTS", "c", cr, "lambda", lr, "val F1", round(best[0], 4)]]
    for name, v, cnt in (("R3M-KTS, own c and lambda", own, sr), ("R3M-KTS, own c, DWT-KTS counts", same, sd)):
        e, lo, hi = paired_bootstrap(dwt, v, tg)
        print(f"{name:32s} F1 {group_mean(v, tg):.4f} (mean m {np.mean(list(cnt.values())):.2f})  "
              f"DWT-KTS minus {e:+.4f} [{lo:+.4f}, {hi:+.4f}]")
        rows.append(["test", name, "F1", round(group_mean(v, tg), 4), "mean m", round(np.mean(list(cnt.values())), 2),
                     "DWT-KTS minus", f"{e:+.4f} [{lo:+.4f}, {hi:+.4f}]"])
    rows.append(["test", "DWT-KTS", "F1", round(group_mean(dwt, tg), 4), "mean m", round(np.mean(list(sd.values())), 2), "", ""])
    with open(RESULTS / "r3m_own_selection.csv", "w", newline="") as f:
        csv.writer(f).writerows(rows)


if __name__ == "__main__":
    main()
