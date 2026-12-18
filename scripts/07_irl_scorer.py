"""Offline evaluation of the phase-indexed max-margin IRL reward under different segmentations.

Per task group g (24 groups, each a different order of four subtasks):
  expert           validation demonstrations of g
  policy bank      validation demonstrations of each other group (23 policies) + time-reversed experts
  reward           max-margin weights over the bank (Frank-Wolfe on the dual)
  test             held-out test demonstrations; the reward should score experts above
                   (a) other task orders, (b) order-swapped experts (two adjacent subtasks swapped),
                   (c) with experts played at a changed pace (one subtask at 0.5x or 2x).
Perturbations use the reference cuts and are applied to test trajectories only; 5 seeds.
Reward features: 32-D PCA of the wavelet descriptor fitted on validation frames.
Outputs: results/irl_scorer.csv (AUC per configuration), results/irl_paired.csv (paired comparisons).
"""
import collections
import csv

import numpy as np
from sklearn.decomposition import PCA
from sklearn.metrics import roc_auc_score

import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))  # noqa: E702
from common import RESULTS, load_desc, load_selected, manifest
from wkirl.irl import feature_expectation, max_margin_weights, order_swap, pace_change
from wkirl.segmentation import kts_all, max_segments, median_gamma, select_m, uniform_cuts, zscore

METRICS = ["expert vs other task orders", "expert vs order-swapped", "paced expert vs order-swapped", "all"]


def main():
    cfg = load_selected()
    c, lam = cfg["bandwidth"], cfg["lam"]
    val, test = manifest("validation"), manifest("test")
    desc = {m["id"]: load_desc(m["id"]) for m in val + test}
    meta = {m["id"]: m for m in val + test}
    front = lambda F: kts_all(zscore(F), max_segments(len(F)), c * median_gamma(zscore(F)))
    KF = {k: front(v) for k, v in desc.items()}
    sel = {k: select_m(KF[k], len(desc[k]), lam) for k in KF}
    Xv = np.concatenate([desc[m["id"]] for m in val])
    mu, sd = Xv.mean(0), Xv.std(0)
    sd[sd < 1e-12] = 1
    pca = PCA(32, random_state=0).fit((Xv - mu) / sd)
    scale = np.sqrt(pca.explained_variance_.sum())
    Z = {k: pca.transform((v - mu) / sd) / scale for k, v in desc.items()}
    gv, gt = collections.defaultdict(list), collections.defaultdict(list)
    for m in val:
        gv[m["group"]].append(m["id"])
    for m in test:
        gt[m["group"]].append(m["id"])
    phases = {g: collections.Counter(sel[k] for k in gv[g]).most_common(1)[0][0] for g in gv}

    def cuts_of(k, method, n):
        N = len(Z[k])
        return {"noseg": [], "oracle": meta[k]["refs"], "uniform": uniform_cuts(N, n),
                "kts": KF[k][min(n, max(KF[k]))][0]}[method]

    cfgs = {"NoSeg": ("noseg", lambda g: 1), "Uniform4": ("uniform", lambda g: 4),
            "Uniform20": ("uniform", lambda g: 20), "KTS4": ("kts", lambda g: 4),
            "KTS-lambda": ("kts", lambda g: phases[g]), "KTS20": ("kts", lambda g: 20),
            "Oracle4": ("oracle", lambda g: 4)}
    res = collections.defaultdict(lambda: collections.defaultdict(list))
    for seed in range(582, 587):
        rng = np.random.default_rng(seed)
        for m in test:
            for kind, fn in (("pace", pace_change), ("swap", order_swap)):
                idx, refs = fn(m["refs"], m["N"], rng)
                k = f"{m['id']}_{kind}"
                desc[k], Z[k] = desc[m["id"]][idx], Z[m["id"]][idx]
                KF[k] = front(desc[k])
                meta[k] = dict(m, id=k, N=len(idx), refs=refs)
        for agg in ("mean", "disc"):
            for name, (method, nf) in cfgs.items():
                for g in sorted(gv):
                    n = nf(g)
                    fe = lambda k, rev=False: feature_expectation(Z[k][::-1] if rev else Z[k],
                                                                  cuts_of(k, method, n), n, agg)
                    muE = np.mean([fe(k) for k in gv[g]], 0)
                    bank = [np.mean([fe(k) for k in gv[h]], 0) for h in gv if h != g]
                    bank.append(np.mean([fe(k, True) for k in gv[g]], 0))
                    W, _ = max_margin_weights(muE, bank)
                    s = lambda k: W @ fe(k)
                    pos = [s(k) for k in gt[g]]
                    paced = [s(k + "_pace") for k in gt[g]]
                    swapped = [s(k + "_swap") for k in gt[g]]
                    other = [s(k) for h in gt if h != g for k in gt[h]]
                    auc = lambda p, q: roc_auc_score(np.r_[np.ones(len(p)), np.zeros(len(q))], np.r_[p, q])
                    res[(agg, name)][g].append((auc(pos, other), auc(pos, swapped), auc(paced, swapped),
                                                auc(pos + paced, other + swapped)))
        print("seed", seed, "done", flush=True)
    G = sorted(gv)
    vec = lambda key, i: np.array([np.mean([t[i] for t in res[key][g]]) for g in G])
    with open(RESULTS / "irl_scorer.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["feature expectation", "segmentation"] + METRICS)
        for agg in ("mean", "disc"):
            for name in cfgs:
                w.writerow([{"mean": "phase-mean", "disc": "discounted"}[agg], name] +
                           [round(vec((agg, name), i).mean(), 4) for i in range(4)])
    with open(RESULTS / "irl_scorer_per_group.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["feature expectation", "segmentation", "task group"] + METRICS)
        for (agg, name) in res:
            for j, g in enumerate(G):
                w.writerow([agg, name, g] + [round(vec((agg, name), i)[j], 4) for i in range(4)])
    pairs = [(("mean", "KTS-lambda"), ("mean", "NoSeg")), (("mean", "KTS4"), ("mean", "NoSeg")),
             (("mean", "KTS20"), ("mean", "NoSeg")), (("mean", "KTS20"), ("mean", "Uniform20")),
             (("mean", "KTS4"), ("mean", "Uniform4")), (("mean", "KTS-lambda"), ("mean", "Uniform4")),
             (("mean", "KTS-lambda"), ("disc", "KTS-lambda")), (("mean", "Oracle4"), ("mean", "KTS4"))]
    r = np.random.default_rng(582)
    with open(RESULTS / "irl_paired.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["comparison", "metric", "difference", "ci_lo", "ci_hi"])
        for a, b in pairs:
            for i in (1, 2, 3):
                d = vec(a, i) - vec(b, i)
                boot = [d[r.integers(0, len(d), len(d))].mean() for _ in range(5000)]
                lo, hi = np.percentile(boot, [2.5, 97.5])
                w.writerow([f"{a[0]}/{a[1]} - {b[0]}/{b[1]}", METRICS[i], round(d.mean(), 4), round(lo, 4), round(hi, 4)])
                print(f"{a[1]:10s} - {b[1]:10s} [{METRICS[i]}] {d.mean():+.4f} [{lo:+.4f}, {hi:+.4f}]")


if __name__ == "__main__":
    main()
