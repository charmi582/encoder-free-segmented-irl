"""Test-split evaluation of the segmentation front end (settings frozen in configs/selected.json).

Outputs (results/):
  segmentation_test.csv   DWT-KTS vs R3M-KTS / Uniform / Random at the penalty-selected counts
  uvd_matched_test.csv    all methods at UVD-matched counts (UVD min_interval 18 and 3)
  ablation_test.csv       descriptor and embedding ablation at the selected counts
  r1_reproduction.csv     the submitted (R1) setting: KPCA + lambda = 0.25
  cuts_test.json          per-episode cuts of every method (used by 08_make_figures.py)
Boundary F1: +-5 frames, one-to-one matching, equal weight per task group; paired bootstrap over groups.
"""
import argparse
import csv
import json

import numpy as np

import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))  # noqa: E702
from common import KITCHEN, RESULTS, load_desc, load_selected, manifest
from wkirl.baselines import uvd_boundaries
from wkirl.legacy import kpca_coords, r1_segment
from wkirl.metrics import boundary_f1, group_mean, paired_bootstrap
from wkirl.segmentation import (kts_all, max_segments, median_gamma, random_cuts, select_m,
                                uniform_cuts, zscore)


def front(F, c):
    Z = zscore(F)
    return kts_all(Z, max_segments(len(Z)), c * median_gamma(Z))


def temporal(F):
    f = zscore(F)
    out = [f]
    for h in (1, 3):
        d = np.zeros_like(f)
        d[h:] = f[h:] - f[:-h]
        out.append(d)
    return np.concatenate(out, 1)


def write(name, rows):
    with open(RESULTS / name, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["setting", "method", "F1", "diff_vs_DWT-KTS", "ci_lo", "ci_hi"])
        w.writerows(rows)


PER = []


def block(setting, ours, others, groups, rows, ids=None):
    if ids is not None:
        for name, v in [("DWT-KTS (ours)", ours)] + list(others.items()):
            PER.extend((setting, name, e, g, round(x, 4)) for e, g, x in zip(ids, groups, v))
    rows.append([setting, "DWT-KTS (ours)", round(group_mean(ours, groups), 4), "", "", ""])
    print(f"{setting}: DWT-KTS {group_mean(ours, groups):.4f}")
    for name, v in others.items():
        e, lo, hi = paired_bootstrap(v, ours, groups)
        rows.append([setting, name, round(group_mean(v, groups), 4), round(e, 4), round(lo, 4), round(hi, 4)])
        print(f"   {name:28s} {group_mean(v, groups):.4f}   minus ours {e:+.4f} [{lo:+.4f}, {hi:+.4f}]")


def main(skip_r1=False):
    cfg = load_selected()
    c, lam = cfg["bandwidth"], cfg["lam"]
    test = manifest("test")
    G = [m["group"] for m in test]
    global IDS
    IDS = [m["id"] for m in test]
    desc = {m["id"]: load_desc(m["id"]) for m in test}
    r3m = {m["id"]: np.load(KITCHEN / "r3m" / f"{m['id']}.npy").astype(np.float64) for m in test}
    KD = {k: front(v[:, :438] if cfg["descriptor"] == "wavelet" else v, c) for k, v in desc.items()}
    KR = {k: front(v, c) for k, v in r3m.items()}
    sel = {m["id"]: select_m(KD[m["id"]], m["N"], lam) for m in test}
    rng = np.random.default_rng(582)
    F = lambda cuts, m: boundary_f1(cuts, m["refs"])
    cuts = {"DWT-KTS": {m["id"]: KD[m["id"]][sel[m["id"]]][0] for m in test},
            "R3M-KTS": {m["id"]: KR[m["id"]][sel[m["id"]]][0] for m in test},
            "Uniform": {m["id"]: uniform_cuts(m["N"], sel[m["id"]]) for m in test},
            "Reference": {m["id"]: m["refs"] for m in test}}
    ours = [F(cuts["DWT-KTS"][m["id"]], m) for m in test]
    rows = []
    rnd = [np.mean([F(random_cuts(m["N"], sel[m["id"]], rng), m) for _ in range(1000)]) for m in test]
    block(f"penalty-selected counts (mean m = {np.mean(list(sel.values())):.2f})", ours,
          {"R3M-KTS": [F(cuts["R3M-KTS"][m["id"]], m) for m in test],
           "Uniform": [F(cuts["Uniform"][m["id"]], m) for m in test], "Random (1000 draws)": rnd}, G, rows, IDS)
    write("segmentation_test.csv", rows)

    rows = []
    for iv in (18, 3):
        uvd = {m["id"]: uvd_boundaries(r3m[m["id"]], iv) for m in test}
        cnt = {m["id"]: max(1, min(len(uvd[m["id"]]) + 1, max_segments(m["N"]))) for m in test}
        cuts[f"UVD-{iv}"] = uvd
        o = [F(KD[m["id"]][cnt[m["id"]]][0], m) for m in test]
        block(f"UVD interval {iv} (mean m = {np.mean(list(cnt.values())):.2f})", o,
              {"UVD (R3M)": [F(uvd[m["id"]], m) for m in test],
               "R3M-KTS": [F(KR[m["id"]][cnt[m["id"]]][0], m) for m in test],
               "Uniform": [F(uniform_cuts(m["N"], cnt[m["id"]]), m) for m in test],
               "Random (1000 draws)": [np.mean([F(random_cuts(m["N"], cnt[m["id"]], rng), m) for _ in range(1000)])
                                       for m in test]}, G, rows, IDS)
    write("uvd_matched_test.csv", rows)

    rows = []
    variants = {"wavelet sub-bands only (438-D)": lambda m: desc[m["id"]][:, :438],
                "non-wavelet part only (63-D)": lambda m: desc[m["id"]][:, 438:],
                "HOG": lambda m: np.load(KITCHEN / "desc" / f"{m['id']}.npz")["hog"].astype(np.float64),
                "raw pixels 16x16": lambda m: np.load(KITCHEN / "desc" / f"{m['id']}.npz")["raw"].astype(np.float64),
                "+ temporal differences (1503-D)": lambda m: temporal(desc[m["id"]])}
    abl = {}
    for name, fn in variants.items():
        abl[name] = [F(front(fn(m), c)[sel[m["id"]]][0], m) for m in test]
    kp = []
    for m in test:
        Zk = kpca_coords(desc[m["id"]])
        kp.append(F(kts_all(Zk, max_segments(m["N"]), median_gamma(Zk))[sel[m["id"]]][0], m))
    abl["with KPCA (R1 front end)"] = kp
    block("ablation at the selected counts", ours, abl, G, rows, IDS)
    write("ablation_test.csv", rows)

    if not skip_r1:
        r1 = {m["id"]: r1_segment(desc[m["id"]], 0.25) for m in test}
        cuts["R1 (KPCA, lambda=0.25)"] = r1
        f1 = [F(r1[m["id"]], m) for m in test]
        un = [F(uniform_cuts(m["N"], len(r1[m["id"]]) + 1), m) for m in test]
        rows = []
        block(f"R1 setting (mean m = {np.mean([len(v) + 1 for v in r1.values()]):.2f})", f1,
              {"Uniform (same m)": un, "final DWT-KTS": ours}, G, rows, IDS)
        rows[0][1] = "R1 DWT-KTS"
        write("r1_reproduction.csv", rows)
    with open(RESULTS / "per_episode_f1.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["setting", "method", "episode", "task_group", "F1"])
        w.writerows(PER)
    json.dump({k: {e: list(map(int, v)) for e, v in d.items()} for k, d in cuts.items()},
              open(RESULTS / "cuts_test.json", "w"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-r1", action="store_true", help="skip the slow R1 (ruptures) reproduction")
    main(ap.parse_args().skip_r1)
