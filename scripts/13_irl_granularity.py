"""Phase-indexed reward: number of phases, reference-free perturbations and a bank without reversed experts.

Extends 07_irl_scorer.py (same expert, bank, PCA features, Frank-Wolfe max-margin, per-phase mean
features, 5 seeds) in three ways:
  1. granularity: KTS and uniform segmentation at n = 2, 3, 4, 6, 8, 12, 16, 20 phases;
  2. reference-free perturbations that do not use the recorded subtask cuts:
       rswap  two adjacent windows of length round(N/4) at a random position are exchanged
       rpace  one window of length round(N/4) at a random position is played at 0.5x or 2x
     (metrics: expert vs rswap; rpace vs rswap), next to the reference-based ones of 07;
  3. the policy bank without the time-reversed experts (other task orders only), for the main configs;
  4. dual phase indexing: the time-indexed (uniform) and the content-indexed (KTS) phase features of the
     same n are concatenated, so the reward can use either; its margin is never below either alone.
Outputs: results/irl_granularity.csv, results/irl_granularity_per_group.csv, results/irl_granularity_paired.csv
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

NS = [2, 3, 4, 6, 8, 12, 16, 20]
METRICS = ["other orders", "ref swap", "ref pace vs swap", "rand swap", "rand pace vs rand swap"]


def window(N, rng):
    L = max(2, int(round(N / 4)))
    a = int(rng.integers(0, N - 2 * L + 1))
    return a, L


def rand_swap(N, rng):
    a, L = window(N, rng)
    idx = np.arange(N)
    return np.r_[idx[:a], idx[a + L:a + 2 * L], idx[a:a + L], idx[a + 2 * L:]]


def rand_pace(N, rng):
    a, L = window(N, rng)
    f = rng.choice([0.5, 2.0])
    n = max(2, int(round(L * f)))
    return np.r_[np.arange(a), np.round(np.linspace(a, a + L - 1, n)).astype(int), np.arange(a + L, N)]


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
        if method == "noseg":
            return []
        if method == "oracle":
            return meta[k]["refs"]
        if method == "uniform":
            return uniform_cuts(N, n)
        return KF[k][min(n, max(KF[k]))][0]

    cfgs = {"NoSeg": ("noseg", lambda g: 1), "Oracle4": ("oracle", lambda g: 4),
            "KTS-lambda": ("kts", lambda g: phases[g])}
    for n in NS:
        cfgs[f"KTS{n}"] = ("kts", lambda g, n=n: n)
        cfgs[f"Uniform{n}"] = ("uniform", lambda g, n=n: n)
        cfgs[f"Dual{n}"] = ("dual", lambda g, n=n: n)
    nobank = ["NoSeg", "KTS-lambda", "KTS4", "KTS8", "KTS20", "Uniform4", "Uniform8", "Uniform20", "Oracle4",
              "Dual4", "Dual8", "Dual20"]
    res = collections.defaultdict(lambda: collections.defaultdict(list))
    auc = lambda p, q: roc_auc_score(np.r_[np.ones(len(p)), np.zeros(len(q))], np.r_[p, q])
    for seed in range(582, 587):
        rng = np.random.default_rng(seed)
        for m in test:
            N = m["N"]
            for kind, fn in (("pace", pace_change), ("swap", order_swap)):
                idx, refs = fn(m["refs"], N, rng)
                k = f"{m['id']}_{kind}"
                desc[k], Z[k] = desc[m["id"]][idx], Z[m["id"]][idx]
                KF[k] = front(desc[k])
                meta[k] = dict(m, id=k, N=len(idx), refs=refs)
            for kind, fn in (("rpace", rand_pace), ("rswap", rand_swap)):
                idx = fn(N, rng)
                k = f"{m['id']}_{kind}"
                desc[k], Z[k] = desc[m["id"]][idx], Z[m["id"]][idx]
                KF[k] = front(desc[k])
                meta[k] = dict(m, id=k, N=len(idx), refs=[])
        for bankname in ("full", "no-reversed"):
            for name, (method, nf) in cfgs.items():
                if bankname == "no-reversed" and name not in nobank:
                    continue
                for g in sorted(gv):
                    n = nf(g)
                    def fe(k, rev=False):
                        z = Z[k][::-1] if rev else Z[k]
                        if method == "dual":
                            return np.r_[feature_expectation(z, cuts_of(k, "uniform", n), n, "mean"),
                                         feature_expectation(z, cuts_of(k, "kts", n), n, "mean")]
                        return feature_expectation(z, cuts_of(k, method, n), n, "mean")
                    muE = np.mean([fe(k) for k in gv[g]], 0)
                    bank = [np.mean([fe(k) for k in gv[h]], 0) for h in gv if h != g]
                    if bankname == "full":
                        bank.append(np.mean([fe(k, True) for k in gv[g]], 0))
                    W, _ = max_margin_weights(muE, bank)
                    s = lambda k: W @ fe(k)
                    pos = [s(k) for k in gt[g]]
                    sc = {kind: [s(f"{k}_{kind}") for k in gt[g]] for kind in ("pace", "swap", "rpace", "rswap")}
                    other = [s(k) for h in gt if h != g for k in gt[h]]
                    res[(bankname, name)][g].append((auc(pos, other), auc(pos, sc["swap"]), auc(sc["pace"], sc["swap"]),
                                                     auc(pos, sc["rswap"]), auc(sc["rpace"], sc["rswap"])))
        print("seed", seed, "done", flush=True)
    G = sorted(gv)
    vec = lambda key, i: np.array([np.mean([t[i] for t in res[key][g]]) for g in G])
    with open(RESULTS / "irl_granularity.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["bank", "segmentation"] + METRICS)
        for key in res:
            row = [key[0], key[1]] + [round(vec(key, i).mean(), 4) for i in range(len(METRICS))]
            w.writerow(row)
            print(*row, sep="\t")
    with open(RESULTS / "irl_granularity_per_group.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["bank", "segmentation", "task group"] + METRICS)
        for key in res:
            for j, g in enumerate(G):
                w.writerow([key[0], key[1], g] + [round(vec(key, i)[j], 4) for i in range(len(METRICS))])
    r = np.random.default_rng(582)
    with open(RESULTS / "irl_granularity_paired.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["bank", "comparison", "metric", "difference", "ci_lo", "ci_hi", "groups_higher", "groups_lower"])
        for bankname in ("full", "no-reversed"):
            pairs = [(f"KTS{n}", f"Uniform{n}") for n in NS] + [(f"Dual{n}", f"Uniform{n}") for n in NS] + [("KTS-lambda", "NoSeg"), ("KTS20", "NoSeg"),
                                                                ("Oracle4", "KTS4")]
            for a, b in pairs:
                if (bankname, a) not in res or (bankname, b) not in res:
                    continue
                for i in range(1, len(METRICS)):
                    d = vec((bankname, a), i) - vec((bankname, b), i)
                    boot = [d[r.integers(0, len(d), len(d))].mean() for _ in range(5000)]
                    lo, hi = np.percentile(boot, [2.5, 97.5])
                    w.writerow([bankname, f"{a} - {b}", METRICS[i], round(d.mean(), 4), round(lo, 4), round(hi, 4),
                                int((d > 1e-9).sum()), int((d < -1e-9).sum())])


if __name__ == "__main__":
    main()
