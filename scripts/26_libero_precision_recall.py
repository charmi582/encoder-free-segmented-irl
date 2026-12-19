"""Boundary precision and recall (+-5 frames, one-to-one matching) on the LIBERO-10 test demonstrations,
for the cuts saved by 23_libero_eval.py. Within each task, precision = matched cuts / predicted cuts and
recall = matched cuts / reference cuts (pooled over its demonstrations); the table gives the equal mean
over the 10 tasks. Random cuts: 1,000 draws per demonstration at the DWT-KTS counts (seed 582).
Output: results/libero_precision_recall.csv
"""
import collections
import csv
import json

import numpy as np

import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))  # noqa: E702
from common import DATA, RESULTS
from wkirl.metrics import match_counts
from wkirl.segmentation import random_cuts


def task_pr(rows):
    by = collections.defaultdict(lambda: np.zeros(3))
    for g, (tp, fp, fn) in rows:
        by[g] += (tp, fp, fn)
    P = [v[0] / (v[0] + v[1]) if v[0] + v[1] > 0 else np.nan for v in by.values()]
    R = [v[0] / (v[0] + v[2]) for v in by.values()]
    return float(np.nanmean(P)), float(np.mean(R))


def main():
    man = {m["id"]: m for m in json.load(open(DATA / "libero" / "manifest.json"))}
    d = json.load(open(RESULTS / "libero_cuts_test.json"))
    cuts = d["cuts"]
    out = []
    for k, c in cuts.items():
        rows = [(man[i]["group"], match_counts(c[i], man[i]["refs"], 5)) for i in c]
        p, r = task_pr(rows)
        out.append([k, round(p, 3), round(r, 3), round(float(np.mean([len(c[i]) for i in c])), 2)])
    rng = np.random.default_rng(582)
    rows = []
    for i, c in cuts["DWT-KTS"].items():
        m = man[i]
        acc = np.zeros(3)
        for _ in range(1000):
            acc += match_counts(random_cuts(m["N"], len(c) + 1, rng), m["refs"], 5)
        rows.append((m["group"], tuple(acc / 1000)))
    p, r = task_pr(rows)
    out.append(["Random, DWT-KTS counts", round(p, 3), round(r, 3), round(float(np.mean([len(c) for c in cuts["DWT-KTS"].values()])), 2)])
    print("mean reference cuts per demo", round(float(np.mean([len(man[i]["refs"]) for i in cuts["DWT-KTS"]])), 2))
    for x in out:
        print(f"{x[0]:28s} P {x[1]:.3f}  R {x[2]:.3f}  cuts {x[3]}")
    with open(RESULTS / "libero_precision_recall.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["method", "precision", "recall", "mean_predicted_cuts"])
        w.writerows(out)


if __name__ == "__main__":
    main()
