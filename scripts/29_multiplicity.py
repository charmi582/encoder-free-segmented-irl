"""Holm-adjusted p-values for the comparison families of Tables 2, 3 and 6 (FrankaKitchen test split).

Each comparison is the proposed DWT-KTS minus an alternative, as in the tables. Per-episode F1 is
averaged within each of the 24 task groups; the 24 group differences are resampled (5000 draws,
seed 582, the same bootstrap as the tables). The two-sided p-value is
    p = min(1, 2 * min(P*(mean <= 0), P*(mean >= 0))),  P* with the +1 correction (B + 1 denominator).
Holm's step-down adjustment is then applied within each table's family.
Sources: results/per_episode_f1.csv (Tables 2 and 6, parts), results/cuts_action_seg.json (Table 3),
PELT recomputed as in 20_own_settings_per_episode.py, multi-scale variants recomputed from the cached
descriptors as in 12_multiscale_ablation.py. Every alternative's group-equal F1 is checked against the
value printed in the paper's tables before any p-value is written.
Output: results/multiplicity_holm.csv
"""
import collections
import csv
import json
import re

import numpy as np
import ruptures as rpt

import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))  # noqa: E702
from common import KITCHEN, RESULTS, load_desc, load_selected, manifest
from wkirl.metrics import boundary_f1, group_mean
from wkirl.segmentation import kts_all, max_segments, median_gamma, select_m, zscore

PENS = np.logspace(-1.5, 1.5, 20)
B = 5000


def group_diffs(a, b, groups):
    d = collections.defaultdict(list)
    for x, y, g in zip(a, b, groups):
        d[g].append(x - y)
    return np.array([np.mean(d[g]) for g in sorted(d)])


def boot_p(gd, seed=582):
    rng = np.random.default_rng(seed)
    boot = np.array([gd[rng.integers(0, len(gd), len(gd))].mean() for _ in range(B)])
    lo, hi = np.percentile(boot, [2.5, 97.5])
    p_le = ((boot <= 0).sum() + 1) / (B + 1)
    p_ge = ((boot >= 0).sum() + 1) / (B + 1)
    return float(gd.mean()), float(lo), float(hi), float(min(1.0, 2 * min(p_le, p_ge)))


def holm(ps):
    order = np.argsort(ps)
    m, adj, running = len(ps), np.empty(len(ps)), 0.0
    for k, i in enumerate(order):
        running = max(running, min(1.0, (m - k) * ps[i]))
        adj[i] = running
    return adj


def main():
    test = manifest("test")
    ids, tg = [m["id"] for m in test], [m["group"] for m in test]
    pe = collections.defaultdict(dict)
    for r in csv.DictReader(open(RESULTS / "per_episode_f1.csv")):
        pe[(r["setting"], r["method"])][r["episode"]] = float(r["F1"])
    vec = lambda s, meth: [pe[(s, meth)][i] for i in ids]
    F = lambda cuts, m: boundary_f1(cuts, m["refs"])

    fam = collections.OrderedDict()
    own, sel = "own validation-selected settings", "penalty-selected counts (mean m = 3.30)"
    ours = vec(sel, "DWT-KTS (ours)")
    fam["Table 2 (representations)"] = [
        ("CLIP ViT-B/32, own settings", vec(own, "DWT-KTS (ours)"), vec(own, "CLIP ViT-B/32-KTS"), 0.377),
        ("DINOv2 ViT-S/14, own settings", vec(own, "DWT-KTS (ours)"), vec(own, "DINOv2 ViT-S/14-KTS"), 0.308),
        ("R3M ResNet-50, own settings", vec(own, "DWT-KTS (ours)"), vec(own, "R3M ResNet-50-KTS"), 0.276),
        ("Frame differences, own settings", vec(own, "DWT-KTS (ours)"), vec(own, "Frame differences-KTS"), 0.185),
        ("Optical flow, own settings", vec(own, "DWT-KTS (ours)"), vec(own, "Optical flow-KTS"), 0.141),
        ("Uniform cuts", ours, vec(sel, "Uniform"), 0.215),
        ("Random cuts", ours, vec(sel, "Random (1000 draws)"), 0.120),
    ]

    cuts = json.load(open(RESULTS / "cuts_action_seg.json"))
    cf = lambda k: [F(cuts[k][m["id"]], m) for m in test]
    ref = {r["representation / criterion"] + "|" + r["setting"]: r for r in csv.DictReader(open(RESULTS / "more_baselines.csv"))}
    key = next(k for k in ref if k.startswith("PELT on DWT|"))
    pen = PENS[np.argmin(np.abs(PENS - float(re.search(r"penalty ([\d.]+)", key).group(1))))]
    pelt = []
    for m in test:
        Z = zscore(load_desc(m["id"]))
        pelt.append(F([b for b in rpt.Pelt(model="rbf", min_size=2, jump=1).fit(Z).predict(pen=float(pen)) if b < len(Z)], m))
    kts, kts4 = cf("DWT-KTS (proposed)"), cf("DWT-KTS, K=4")
    fam["Table 3 (criteria)"] = [
        ("PELT, own penalty", kts, pelt, 0.379),
        ("TW-FINCH", kts, cf("TW-FINCH on DWT"), 0.343),
        ("ABD", kts, cf("ABD on DWT"), 0.338),
        ("Uniform cuts", kts, cf("Uniform"), 0.215),
        ("TW-FINCH, K=4", kts4, cf("TW-FINCH on DWT, K=4"), 0.363),
        ("ABD, K=4", kts4, cf("ABD on DWT, K=4"), 0.361),
        ("Uniform cuts, K=4", kts4, cf("Uniform, K=4"), 0.353),
    ]

    abl = "ablation at the selected counts"
    a0 = vec(abl, "DWT-KTS (ours)")
    rows6 = [("Wavelet subband statistics only", vec(abl, "wavelet sub-bands only (438-D)"), 0.397),
             ("Histograms, gradient and color moments only", vec(abl, "non-wavelet part only (63-D)"), 0.390),
             ("Proposed + KPCA", vec(abl, "with KPCA (R1 front end)"), 0.399),
             ("Proposed + temporal differences", vec(abl, "+ temporal differences (1503-D)"), 0.350),
             ("Raw pixels 16x16", vec(abl, "raw pixels 16x16"), 0.181),
             ("HOG", vec(abl, "HOG"), 0.087)]
    cfg = load_selected()
    c = cfg["bandwidth"]

    def front(Fm):
        Z = zscore(Fm)
        return kts_all(Z, max_segments(len(Z)), c * median_gamma(Z))
    KD = {m["id"]: front(load_desc(m["id"])) for m in test}
    nseg = {m["id"]: select_m(KD[m["id"]], m["N"], cfg["lam"]) for m in test}
    for v, name, want in [("wav:haar", "Haar wavelet", 0.427), ("wav:db2", "db2 wavelet", 0.377),
                          ("wav:sym4", "sym4 wavelet", 0.447), ("wav:coif1", "coif1 wavelet", 0.435),
                          ("wav:bior2.2", "bior2.2 wavelet", 0.443), ("laplacian", "Laplacian pyramid", 0.441),
                          ("gder", "Gaussian derivatives", 0.447), ("raw32", "Raw pixels 32x32", 0.183)]:
        sc = []
        for m in test:
            r = front(np.load(KITCHEN / "desc_variants" / v.replace(":", "_") / f"{m['id']}.npy").astype(np.float64))
            sc.append(F(r[min(nseg[m["id"]], max(r))][0], m))
        rows6.append((name, sc, want))
    fam["Table 6 (descriptors)"] = [(n, a0, s, w) for n, s, w in rows6]

    out = [["family", "comparison", "alternative_F1", "proposed_minus_alternative", "ci_lo", "ci_hi",
            "p_unadjusted", "p_holm", "significant_after_holm"]]
    for fname, comps in fam.items():
        res = []
        for name, a, b, want in comps:
            got = group_mean(b, tg)
            assert abs(round(got, 3) - want) < 1.5e-3, f"{fname} / {name}: {got:.4f} vs table {want}"
            res.append((name, got) + boot_p(group_diffs(a, b, tg)))
        adj = holm(np.array([r[5] for r in res]))
        print(f"\n{fname}")
        for (name, got, d, lo, hi, p), pa in zip(res, adj):
            print(f"  {name:45s} F1 {got:.3f}  diff {d:+.3f} [{lo:+.3f}, {hi:+.3f}]  p {p:.4f}  Holm {pa:.4f}")
            out.append([fname, name, round(got, 4), round(d, 4), round(lo, 4), round(hi, 4), round(p, 4),
                        round(float(pa), 4), bool(pa < 0.05)])
    with open(RESULTS / "multiplicity_holm.csv", "w", newline="") as f:
        csv.writer(f).writerows(out)


if __name__ == "__main__":
    main()
