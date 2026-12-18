"""Training-free unsupervised action-segmentation baselines and a tolerance-free boundary error.

Baselines (re-implemented from the papers, no training):
  TW-FINCH (Sarfraz et al., CVPR 2021): cosine distance x normalised temporal distance, first-neighbour
     graph, connected components, recursion on cluster means / mean timestamps; the partition with the
     fewest clusters >= K is merged one closest pair at a time until K clusters remain.
  ABD (Du et al., CVPR 2022): average filter of width alpha*N/K, cosine similarity of adjacent smoothed
     frames, non-maximum suppression in windows of alpha*N/K keeping local minima as candidate
     boundaries, then the most similar segments (cosine of mean features) are merged until K remain.
     alpha is selected on the validation split from {0.2, 0.3, 0.4, 0.6, 0.8}.
  Both give frame labels; a cut is placed wherever the label changes (clusters need not be contiguous).
They run on the same per-sequence z-scored features as KTS: the wavelet descriptor, R3M and DINOv2.
Two count settings: K = the DWT-KTS count of each test episode, and K = 4 (number of subtasks known).
Boundary error: mean distance (frames) from each reference cut to the nearest predicted cut, and from
each predicted cut to the nearest reference cut; their average is reported (lower is better).
Output: results/action_seg_baselines.csv, results/boundary_error.csv
"""
import csv
import json

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))  # noqa: E702
from common import KITCHEN, RESULTS, load_desc, load_selected, manifest
from wkirl.metrics import boundary_f1, group_mean, paired_bootstrap
from wkirl.segmentation import kts_all, max_segments, median_gamma, select_m, uniform_cuts, zscore


# ---------------------------------------------------------------- TW-FINCH
def _unit(X):
    return X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-12)


def _tw_dist(M, T, N):
    U = _unit(M)
    W = (1 - U @ U.T) * (np.abs(T[:, None] - T[None, :]) / N)
    np.fill_diagonal(W, np.inf)
    return W


def _means(X, t, lab):
    k = lab.max() + 1
    cnt = np.bincount(lab, minlength=k)[:, None]
    M = np.zeros((k, X.shape[1]))
    np.add.at(M, lab, X)
    T = np.bincount(lab, weights=t, minlength=k)
    return M / cnt, T / cnt[:, 0]


def tw_finch(X, K):
    N = len(X)
    t = np.arange(N, dtype=float)
    lab = np.arange(N)
    parts = []
    while True:
        M, T = _means(X, t, lab)
        if len(M) <= 1:
            break
        nn = _tw_dist(M, T, N).argmin(1)
        n = len(M)
        A = csr_matrix((np.ones(n), (np.arange(n), nn)), shape=(n, n))
        c, sub = connected_components(A, directed=False)
        if c == n:
            break
        lab = sub[lab]
        parts.append(lab.copy())
        if c <= K:
            break
    cand = [p for p in parts if p.max() + 1 >= K]
    lab = cand[-1].copy() if cand else np.arange(N)
    while lab.max() + 1 > K:
        M, T = _means(X, t, lab)
        W = _tw_dist(M, T, N)
        i, j = np.unravel_index(np.argmin(W), W.shape)
        lab[lab == max(i, j)] = min(i, j)
        lab = np.unique(lab, return_inverse=True)[1]
    return lab


# ---------------------------------------------------------------- ABD
def abd(X, K, alpha):
    N = len(X)
    w = max(1, int(round(alpha * N / K)))
    k = w // 2
    P = np.pad(X, ((k, k), (0, 0)), mode="edge")
    c = np.cumsum(np.vstack([np.zeros((1, X.shape[1])), P]), 0)
    G = (c[2 * k + 1:] - c[:-2 * k - 1]) / (2 * k + 1)
    U = _unit(G)
    S = (U[:-1] * U[1:]).sum(1)                   # similarity between t and t+1
    cand = []
    for s in range(0, len(S), w):                 # NMS: smallest similarity in each window
        e = min(len(S), s + w)
        cand.append(s + int(np.argmin(S[s:e])) + 1)
    cand = sorted(set(b for b in cand if 0 < b < N))
    bounds = [0] + cand + [N]
    lab = np.zeros(N, int)
    for i, (a, b) in enumerate(zip(bounds[:-1], bounds[1:])):
        lab[a:b] = i
    feats = [X[a:b].mean(0) for a, b in zip(bounds[:-1], bounds[1:])]
    groups = [[i] for i in range(len(feats))]
    while len(groups) > K:
        F = _unit(np.array(feats))
        Sm = F @ F.T
        np.fill_diagonal(Sm, -np.inf)
        i, j = np.unravel_index(np.argmax(Sm), Sm.shape)
        i, j = min(i, j), max(i, j)
        feats[i] = (feats[i] + feats[j]) / 2
        groups[i] += groups[j]
        del feats[j], groups[j]
    out = np.zeros(N, int)
    for g, mem in enumerate(groups):
        for s in mem:
            out[lab == s] = g
    return out


def label_cuts(lab):
    return [t for t in range(1, len(lab)) if lab[t] != lab[t - 1]]


def boundary_error(cuts, refs):
    if not cuts:
        return np.nan
    c, r = np.array(cuts), np.array(refs)
    a = np.abs(r[:, None] - c[None, :]).min(1).mean()
    b = np.abs(c[:, None] - r[None, :]).min(1).mean()
    return (a + b) / 2


LOAD = {"DWT": load_desc,
        "R3M": lambda e: np.load(KITCHEN / "r3m" / f"{e}.npy").astype(np.float64),
        "DINOv2": lambda e: np.load(KITCHEN / "dinov2" / f"{e}.npy").astype(np.float64)}
ALPHAS = [0.2, 0.3, 0.4, 0.6, 0.8]


def main():
    cfg = load_selected()
    val, test = manifest("validation"), manifest("test")
    vg, tg = [m["group"] for m in val], [m["group"] for m in test]
    feats = [f for f in LOAD if f != "DINOv2" or (KITCHEN / "dinov2").exists() and
             len(list((KITCHEN / "dinov2").glob("*.npy"))) >= len(val) + len(test)]
    KD, sel = {}, {}
    for m in test:
        Z = zscore(load_desc(m["id"]))
        KD[m["id"]] = kts_all(Z, max_segments(m["N"]), cfg["bandwidth"] * median_gamma(Z))
        sel[m["id"]] = select_m(KD[m["id"]], m["N"], cfg["lam"])
    cuts = {"DWT-KTS (proposed)": {m["id"]: KD[m["id"]][sel[m["id"]]][0] for m in test},
            "DWT-KTS, K=4": {m["id"]: KD[m["id"]][4][0] for m in test},
            "Uniform": {m["id"]: uniform_cuts(m["N"], sel[m["id"]]) for m in test},
            "Uniform, K=4": {m["id"]: uniform_cuts(m["N"], 4) for m in test}}
    for f in feats:
        Zt = {m["id"]: zscore(LOAD[f](m["id"])) for m in test}
        Zv = {m["id"]: zscore(LOAD[f](m["id"])) for m in val}
        best = max(ALPHAS, key=lambda a: group_mean(
            [boundary_f1(label_cuts(abd(Zv[m["id"]], 4, a)), m["refs"]) for m in val], vg))
        print(f, "ABD alpha selected on validation:", best, flush=True)
        for K, tag in ((None, ""), (4, ", K=4")):
            kk = lambda m: sel[m["id"]] if K is None else K
            cuts[f"TW-FINCH on {f}{tag}"] = {m["id"]: label_cuts(tw_finch(Zt[m["id"]], kk(m))) for m in test}
            cuts[f"ABD on {f}{tag}"] = {m["id"]: label_cuts(abd(Zt[m["id"]], kk(m), best)) for m in test}
        if f == "R3M":
            KR = {m["id"]: kts_all(Zt[m["id"]], max_segments(m["N"]), cfg["bandwidth"] * median_gamma(Zt[m["id"]]))
                  for m in test}
            cuts["R3M-KTS"] = {m["id"]: KR[m["id"]][sel[m["id"]]][0] for m in test}
            cuts["R3M-KTS, K=4"] = {m["id"]: KR[m["id"]][4][0] for m in test}
        if f == "DINOv2":
            KR = {m["id"]: kts_all(Zt[m["id"]], max_segments(m["N"]), cfg["bandwidth"] * median_gamma(Zt[m["id"]]))
                  for m in test}
            cuts["DINOv2-KTS"] = {m["id"]: KR[m["id"]][sel[m["id"]]][0] for m in test}
            cuts["DINOv2-KTS, K=4"] = {m["id"]: KR[m["id"]][4][0] for m in test}
    ref_sel = [boundary_f1(cuts["DWT-KTS (proposed)"][m["id"]], m["refs"]) for m in test]
    ref_k4 = [boundary_f1(cuts["DWT-KTS, K=4"][m["id"]], m["refs"]) for m in test]
    rows = []
    G = sorted(set(tg))
    for name, cc in cuts.items():
        f1 = [boundary_f1(cc[m["id"]], m["refs"]) for m in test]
        be = [boundary_error(cc[m["id"]], m["refs"]) for m in test]
        ref = ref_k4 if "K=4" in name else ref_sel
        e, lo, hi = paired_bootstrap(ref, f1, tg) if name not in ("DWT-KTS (proposed)", "DWT-KTS, K=4") else (0, 0, 0)
        ncut = np.mean([len(cc[m["id"]]) for m in test])
        gm = lambda v: np.array([np.nanmean([x for x, h in zip(v, tg) if h == g]) for g in G])
        rows.append([name, round(group_mean(f1, tg), 4), round(float(np.nanmean(gm(be))), 2), round(ncut, 2),
                     round(e, 4), round(lo, 4), round(hi, 4)])
        print(f"{name:28s} F1 {group_mean(f1, tg):.4f}  boundary error {np.nanmean(gm(be)):6.2f} fr  cuts {ncut:5.2f}"
              f"  DWT-KTS minus {e:+.4f} [{lo:+.4f}, {hi:+.4f}]", flush=True)
    with open(RESULTS / "action_seg_baselines.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["method", "F1", "boundary_error_frames", "mean_cuts", "DWT-KTS_minus", "ci_lo", "ci_hi"])
        w.writerows(rows)
    json.dump({k: {e: list(map(int, v)) for e, v in d.items()} for k, d in cuts.items()},
              open(RESULTS / "cuts_action_seg.json", "w"))


if __name__ == "__main__":
    main()
