"""Sensitivity of boundary F1 to the matching tolerance (test split, penalty-selected counts).

Uses the cuts saved by 06_eval_segmentation.py; random cuts are redrawn (1,000 per episode).
Output: results/tolerance_test.csv.
"""
import csv
import json

import numpy as np

import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))  # noqa: E702
from common import RESULTS, manifest
from wkirl.metrics import boundary_f1, group_mean, paired_bootstrap
from wkirl.segmentation import random_cuts

TOLS = [2, 3, 5, 7, 10, 15]


def main():
    test = manifest("test")
    G = [m["group"] for m in test]
    cuts = json.load(open(RESULTS / "cuts_test.json"))
    rows = []
    for tol in TOLS:
        f = {name: [boundary_f1(cuts[name][m["id"]], m["refs"], tol) for m in test]
             for name in ("DWT-KTS", "R3M-KTS", "Uniform")}
        rng = np.random.default_rng(582)
        f["Random"] = [np.mean([boundary_f1(random_cuts(m["N"], len(cuts["DWT-KTS"][m["id"]]) + 1, rng),
                                            m["refs"], tol) for _ in range(1000)]) for m in test]
        line = [tol] + [round(group_mean(f[k], G), 4) for k in ("DWT-KTS", "R3M-KTS", "Uniform", "Random")]
        for k in ("R3M-KTS", "Uniform"):
            e, lo, hi = paired_bootstrap(f["DWT-KTS"], f[k], G)
            line += [round(e, 4), round(lo, 4), round(hi, 4)]
        rows.append(line)
        print(line, flush=True)
    with open(RESULTS / "tolerance_test.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["tolerance_frames", "DWT-KTS", "R3M-KTS", "Uniform", "Random",
                    "DWT-R3M", "DWT-R3M_lo", "DWT-R3M_hi", "DWT-Uniform", "DWT-Uniform_lo", "DWT-Uniform_hi"])
        w.writerows(rows)


if __name__ == "__main__":
    main()
