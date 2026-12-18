"""Select the front-end settings on the validation split only (the test split is never used here).

Grid: descriptor (full 501-D / wavelet-only 438-D) x temporal smoothing window {1,3,5,9,15}
x kernel bandwidth multiplier {0.25,0.5,1,2,4} x lambda (30 values, 0.1..20, log-spaced).
Criterion: group-equal boundary F1 (+-5 frames) at the penalty-selected segment count.
Writes configs/selected.json and results/validation_search.csv.
"""
import csv
import itertools
import json

import numpy as np

import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))  # noqa: E702
from common import RESULTS, SELECTED, load_desc, manifest
from wkirl.metrics import boundary_f1, group_mean
from wkirl.segmentation import kts_all, max_segments, median_gamma, select_m, zscore

LAMS = np.round(np.logspace(-1, 1.3, 30), 4)


def smooth(F, w):
    if w <= 1:
        return F
    k = np.ones(w) / w
    P = np.pad(F, ((w // 2, w - 1 - w // 2), (0, 0)), mode="edge")
    return np.stack([np.convolve(P[:, j], k, "valid") for j in range(F.shape[1])], 1)


def main():
    val = manifest("validation")
    groups = [m["group"] for m in val]
    desc = {m["id"]: load_desc(m["id"]) for m in val}
    rows = []
    for feat, w in itertools.product(["full", "wavelet"], [1, 3, 5, 9, 15]):
        Z = {}
        for m in val:
            X = desc[m["id"]][:, :438] if feat == "wavelet" else desc[m["id"]]
            Z[m["id"]] = zscore(smooth(zscore(X), w))
        g0 = {k: median_gamma(v) for k, v in Z.items()}
        for c in [0.25, 0.5, 1, 2, 4]:
            res = {m["id"]: kts_all(Z[m["id"]], max_segments(m["N"]), c * g0[m["id"]]) for m in val}
            best = (-1, None, None)
            for lam in LAMS:
                sel = [select_m(res[m["id"]], m["N"], lam) for m in val]
                f = group_mean([boundary_f1(res[m["id"]][k][0], m["refs"]) for m, k in zip(val, sel)], groups)
                if f > best[0]:
                    best = (f, float(lam), float(np.mean(sel)))
            rows.append(dict(descriptor=feat, smoothing=w, bandwidth=c, best_lambda=best[1],
                             mean_segments=round(best[2], 2), val_F1=round(best[0], 4)))
        print(feat, w, "done", flush=True)
    rows.sort(key=lambda r: -r["val_F1"])
    with open(RESULTS / "validation_search.csv", "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
    b = rows[0]
    json.dump(dict(descriptor=b["descriptor"], smoothing=b["smoothing"], bandwidth=b["bandwidth"],
                   lam=b["best_lambda"], val_F1=b["val_F1"]), open(SELECTED, "w"), indent=2)
    print("selected:", b)


if __name__ == "__main__":
    main()
