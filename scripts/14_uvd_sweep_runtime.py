"""UVD sanity check over its own settings, and CPU run time of the front end.

1. UVD (re-implemented, official R3M weights) is run over a grid of its two settings,
   min_interval in {1,2,3,5,8,12,18,25,35} and smoothing bandwidth in {0.02,0.04,0.08,0.16,0.32}.
   We report (a) the setting selected on the validation split and its test F1, and (b) the best test
   F1 over the whole grid (an optimistic upper bound for UVD, tuned on the test split).
2. CPU time (2 cores) per frame of the 501-D descriptor and of R3M ResNet-50 at 224x224, and per
   demonstration of the KTS dynamic program, on 5 test demonstrations.
Outputs: results/uvd_sweep.csv, results/runtime.csv
"""
import csv
import time

import numpy as np

import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))  # noqa: E702
from common import DATA, KITCHEN, RESULTS, load_desc, load_selected, manifest
from wkirl.baselines import load_r3m, r3m_embed, uvd_boundaries
from wkirl.descriptor import sequence_descriptor
from wkirl.metrics import boundary_f1, group_mean
from wkirl.segmentation import kts_all, max_segments, median_gamma, zscore

IVS = [1, 2, 3, 5, 8, 12, 18, 25, 35]
GAMMAS = [0.02, 0.04, 0.08, 0.16, 0.32]


def r3m(eid):
    return np.load(KITCHEN / "r3m" / f"{eid}.npy").astype(np.float64)


def main():
    val, test = manifest("validation"), manifest("test")
    vg, tg = [m["group"] for m in val], [m["group"] for m in test]
    E = {m["id"]: r3m(m["id"]) for m in val + test}
    rows = []
    for iv in IVS:
        for gm in GAMMAS:
            fv = group_mean([boundary_f1(uvd_boundaries(E[m["id"]], iv, gm), m["refs"]) for m in val], vg)
            bt = [uvd_boundaries(E[m["id"]], iv, gm) for m in test]
            ft = group_mean([boundary_f1(b, m["refs"]) for b, m in zip(bt, test)], tg)
            rows.append([iv, gm, round(fv, 4), round(ft, 4), round(np.mean([len(b) + 1 for b in bt]), 2)])
    rows.sort(key=lambda r: -r[2])
    sel = rows[0]
    best = max(rows, key=lambda r: r[3])
    print(f"UVD validation-selected: interval {sel[0]}, bandwidth {sel[1]} -> val {sel[2]}, test {sel[3]} (m {sel[4]})")
    print(f"UVD best test over grid: interval {best[0]}, bandwidth {best[1]} -> test {best[3]} (m {best[4]})")
    with open(RESULTS / "uvd_sweep.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["min_interval", "bandwidth", "val_F1", "test_F1", "mean_segments"])
        w.writerows(rows)

    import torch
    torch.set_num_threads(2)
    cfg = load_selected()
    model = load_r3m(DATA / "r3m50" / "pytorch_model.bin")
    t_desc, t_r3m, t_kts, nfr = 0.0, 0.0, 0.0, 0
    for m in test[:5]:
        fr = np.load(KITCHEN / "eps" / f"{m['id']}.npz")["frames"]
        t0 = time.perf_counter()
        F = sequence_descriptor(fr)
        t1 = time.perf_counter()
        r3m_embed(model, fr)
        t2 = time.perf_counter()
        Z = zscore(F)
        kts_all(Z, max_segments(len(Z)), cfg["bandwidth"] * median_gamma(Z))
        t3 = time.perf_counter()
        t_desc += t1 - t0
        t_r3m += t2 - t1
        t_kts += t3 - t2
        nfr += len(fr)
    out = [["descriptor ms per frame", round(1000 * t_desc / nfr, 2)],
           ["R3M ResNet-50 ms per frame (CPU, 2 threads)", round(1000 * t_r3m / nfr, 2)],
           ["KTS (kernel + DP, all m) ms per demonstration", round(1000 * t_kts / 5, 2)],
           ["frames per demonstration (mean of 5)", round(nfr / 5, 1)]]
    for r in out:
        print(*r, sep=": ")
    with open(RESULTS / "runtime.csv", "w", newline="") as f:
        csv.writer(f).writerows(out)


if __name__ == "__main__":
    main()
