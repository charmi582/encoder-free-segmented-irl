"""Boundary precision and recall (+-5 frames, one-to-one matching) on the 113 Kitchen test demonstrations for
the criteria of Table 3, and paired bootstrap intervals of the boundary error (KTS minus criterion).
Cuts come from results/cuts_action_seg.json (18_action_segmentation_baselines.py); PELT is re-run with its
validation-selected penalty, as in 20_own_settings_per_episode.py. Within each task group, precision and
recall pool the matches of its demonstrations; the table gives the equal mean over groups.
Output: results/kitchen_precision_recall.csv
"""
import collections
import csv
import json
import re

import numpy as np
import ruptures as rpt

import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))  # noqa: E702
from common import RESULTS, load_desc, manifest
from wkirl.metrics import match_counts, paired_bootstrap
from wkirl.segmentation import zscore

PENS = np.logspace(-1.5, 1.5, 20)


def boundary_error(cuts, refs):
    c, r = np.array(cuts), np.array(refs)
    if len(c) == 0:
        return np.nan
    return (np.abs(r[:, None] - c[None, :]).min(1).mean() + np.abs(c[:, None] - r[None, :]).min(1).mean()) / 2


def pr(cuts, test):
    by = collections.defaultdict(lambda: np.zeros(3))
    for m in test:
        by[m["group"]] += match_counts(cuts[m["id"]], m["refs"], 5)
    P = [v[0] / (v[0] + v[1]) for v in by.values() if v[0] + v[1] > 0]
    R = [v[0] / (v[0] + v[2]) for v in by.values()]
    return float(np.mean(P)), float(np.mean(R))


def main():
    test = manifest("test")
    tg = [m["group"] for m in test]
    cuts = json.load(open(RESULTS / "cuts_action_seg.json"))
    ref = {r["representation / criterion"] + "|" + r["setting"]: r for r in csv.DictReader(open(RESULTS / "more_baselines.csv"))}
    key = next(k for k in ref if k.startswith("PELT on DWT|"))
    pen = PENS[np.argmin(np.abs(PENS - float(re.search(r"penalty ([\d.]+)", key).group(1))))]
    cuts["PELT on DWT"] = {m["id"]: [b for b in rpt.Pelt(model="rbf", min_size=2, jump=1).fit(zscore(load_desc(m["id"])))
                                     .predict(pen=float(pen)) if b < m["N"]] for m in test}
    rows = []
    for k in ["DWT-KTS (proposed)", "PELT on DWT", "TW-FINCH on DWT", "ABD on DWT", "Uniform",
              "DWT-KTS, K=4", "TW-FINCH on DWT, K=4", "ABD on DWT, K=4", "Uniform, K=4"]:
        p, r = pr(cuts[k], test)
        base = "DWT-KTS, K=4" if "K=4" in k else "DWT-KTS (proposed)"
        a = [boundary_error(cuts[base][m["id"]], m["refs"]) for m in test]
        b = [boundary_error(cuts[k][m["id"]], m["refs"]) for m in test]
        ok = [not (np.isnan(x) or np.isnan(y)) for x, y in zip(a, b)]
        d = (0.0, 0.0, 0.0) if k == base else paired_bootstrap([x for x, f in zip(a, ok) if f], [y for y, f in zip(b, ok) if f],
                                                              [g for g, f in zip(tg, ok) if f])
        rows.append([k, round(p, 3), round(r, 3), round(d[0], 2), round(d[1], 2), round(d[2], 2)])
        print(f"{k:24s} P {p:.3f} R {r:.3f}  boundary error KTS minus {d[0]:+.2f} [{d[1]:+.2f}, {d[2]:+.2f}]")
    with open(RESULTS / "kitchen_precision_recall.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["criterion", "precision", "recall", "boundary_error_KTS_minus", "ci_lo", "ci_hi"])
        w.writerows(rows)


if __name__ == "__main__":
    main()
