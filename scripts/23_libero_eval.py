"""Boundary evaluation on LIBERO-10 with the Kitchen protocol.

Each representation with features on disk (DWT, CLIP, R3M; DINOv2 if computed) selects its kernel multiplier c and penalty lambda on the
LIBERO validation split (group-equal boundary F1, +-5 frames); the test split is scored once. The Kitchen
settings of DWT-KTS (c = 2, lambda = 1.8577) are also applied unchanged. Criteria on the wavelet features at
the DWT-KTS counts: uniform and random cuts, TW-FINCH and ABD (alpha selected on validation). UVD on R3M
(minimum interval 18 and 3) with DWT-KTS and R3M-KTS at the UVD counts. With the number of phases given
(K = references + 1): DWT-KTS, uniform, TW-FINCH and ABD.
Statistics: group-equal means over the 10 tasks; paired bootstrap over tasks (5,000 draws, seed 582).
Output: results/libero_eval.csv, results/libero_cuts_test.json
"""
import csv
import importlib.util
import json
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from common import DATA, RESULTS  # noqa: E402
from wkirl.baselines import uvd_boundaries  # noqa: E402
from wkirl.metrics import boundary_f1, group_mean, paired_bootstrap  # noqa: E402
from wkirl.segmentation import kts_all, max_segments, median_gamma, random_cuts, select_m, uniform_cuts, zscore  # noqa: E402

spec = importlib.util.spec_from_file_location("asb", pathlib.Path(__file__).parent / "18_action_segmentation_baselines.py")
asb = importlib.util.module_from_spec(spec)
spec.loader.exec_module(asb)

L = DATA / "libero"
LAMS = np.round(np.logspace(-1, 1.3, 30), 4)
CS = [0.25, 0.5, 1, 2, 4]
ALPHAS = [0.2, 0.3, 0.4, 0.6, 0.8]
ALL = {"DWT": "dwt", "CLIP": "clip", "DINOv2": "dinov2", "R3M": "r3m"}


def main():
    man = json.load(open(L / "manifest.json"))
    val = [m for m in man if m["role"] == "validation"]
    test = [m for m in man if m["role"] == "test"]
    global REPS
    REPS = {r: k for r, k in ALL.items()
            if all((L / k / f"{m['id']}.npy").exists() for m in val + test)}  # representations with features
    print("representations:", list(REPS), flush=True)
    vg, tg = [m["group"] for m in val], [m["group"] for m in test]
    Z = {(m["id"], r): zscore(np.load(L / k / f"{m['id']}.npy").astype(np.float64))
         for m in val + test for r, k in REPS.items()}
    F = {}
    for m in val + test:
        for r in REPS:
            z = Z[(m["id"], r)]
            g = median_gamma(z)
            F[(m["id"], r)] = {c: kts_all(z, max_segments(m["N"]), c * g) for c in CS}
    print("fronts done", flush=True)
    sel, cuts = {}, {}
    for r in REPS:
        best = (-1, None, None)
        for c in CS:
            for lam in LAMS:
                f = group_mean([boundary_f1(F[(m["id"], r)][c][select_m(F[(m["id"], r)][c], m["N"], lam)][0], m["refs"])
                                for m in val], vg)
                if f > best[0]:
                    best = (f, c, float(lam))
        sel[r] = dict(c=best[1], lam=best[2], val_F1=round(best[0], 4))
        cuts[f"{r}-KTS"] = {}
        for m in test:
            res = F[(m["id"], r)][best[1]]
            cuts[f"{r}-KTS"][m["id"]] = res[select_m(res, m["N"], best[2])][0]
    print("selected", sel, flush=True)
    kd = {m["id"]: len(cuts["DWT-KTS"][m["id"]]) + 1 for m in test}
    cuts["DWT-KTS, Kitchen settings"] = {m["id"]: F[(m["id"], "DWT")][2][select_m(F[(m["id"], "DWT")][2], m["N"], 1.8577)][0]
                                         for m in test}
    cuts["Uniform, DWT-KTS counts"] = {m["id"]: uniform_cuts(m["N"], kd[m["id"]]) for m in test}
    c0, l0 = sel["DWT"]["c"], sel["DWT"]["lam"]
    kv = {m["id"]: select_m(F[(m["id"], "DWT")][c0], m["N"], l0) for m in val}
    a_best = max(ALPHAS, key=lambda a: group_mean(
        [boundary_f1(asb.label_cuts(asb.abd(Z[(m["id"], "DWT")], kv[m["id"]], a)), m["refs"]) for m in val], vg))
    sel["ABD alpha"] = a_best
    cuts["TW-FINCH, DWT-KTS counts"] = {m["id"]: asb.label_cuts(asb.tw_finch(Z[(m["id"], "DWT")], kd[m["id"]])) for m in test}
    cuts["ABD, DWT-KTS counts"] = {m["id"]: asb.label_cuts(asb.abd(Z[(m["id"], "DWT")], kd[m["id"]], a_best)) for m in test}
    kk = {m["id"]: len(m["refs"]) + 1 for m in test}
    cuts["DWT-KTS, K given"] = {m["id"]: F[(m["id"], "DWT")][c0][kk[m["id"]]][0] for m in test}
    cuts["Uniform, K given"] = {m["id"]: uniform_cuts(m["N"], kk[m["id"]]) for m in test}
    cuts["TW-FINCH, K given"] = {m["id"]: asb.label_cuts(asb.tw_finch(Z[(m["id"], "DWT")], kk[m["id"]])) for m in test}
    cuts["ABD, K given"] = {m["id"]: asb.label_cuts(asb.abd(Z[(m["id"], "DWT")], kk[m["id"]], a_best)) for m in test}
    r3m_raw = {m["id"]: np.load(L / "r3m" / f"{m['id']}.npy").astype(np.float64) for m in test}
    cr = sel["R3M"]["c"]
    for iv in (18, 3):
        u = {m["id"]: uvd_boundaries(r3m_raw[m["id"]], iv) for m in test}
        cuts[f"UVD, interval {iv}"] = u
        cuts[f"DWT-KTS, UVD-{iv} counts"] = {m["id"]: F[(m["id"], "DWT")][c0][min(len(u[m["id"]]) + 1, max(F[(m["id"], "DWT")][c0]))][0] for m in test}
        cuts[f"R3M-KTS, UVD-{iv} counts"] = {m["id"]: F[(m["id"], "R3M")][cr][min(len(u[m["id"]]) + 1, max(F[(m["id"], "R3M")][cr]))][0] for m in test}
    rng = np.random.default_rng(582)
    f1 = {k: [boundary_f1(v[m["id"]], m["refs"]) for m in test] for k, v in cuts.items()}
    f1["Random, DWT-KTS counts"] = [np.mean([boundary_f1(random_cuts(m["N"], kd[m["id"]], rng), m["refs"]) for _ in range(1000)])
                                    for m in test]
    ref_of = lambda k: ("DWT-KTS, K given" if "K given" in k else  # noqa: E731
                        f"DWT-KTS, UVD-{k.split('UVD-')[1].split()[0]} counts" if "UVD-" in k else
                        f"DWT-KTS, UVD-{k.split('interval ')[1]} counts" if k.startswith("UVD") else "DWT-KTS")
    G = sorted(set(tg))
    rows = []
    for k, v in f1.items():
        base = ref_of(k)
        e, lo, hi = (0.0, 0.0, 0.0) if base == k else paired_bootstrap(f1[base], v, tg)
        be = [asb.boundary_error(cuts[k][m["id"]], m["refs"]) for m in test] if k in cuts else [np.nan] * len(test)
        gbe = [np.nanmean([x for x, h in zip(be, tg) if h == g]) for g in G]
        segs = np.mean([len(cuts[k][m["id"]]) + 1 for m in test]) if k in cuts else np.mean(list(kd.values()))
        rows.append([k, round(group_mean(v, tg), 4), round(float(np.nanmean(gbe)), 2), round(float(segs), 2), base,
                     round(e, 4), round(lo, 4), round(hi, 4)])
        print(f"{k:28s} F1 {rows[-1][1]:.4f} err {rows[-1][2]:6.2f} segs {rows[-1][3]:5.2f}  {base} minus {e:+.4f} [{lo:+.4f}, {hi:+.4f}]", flush=True)
    with open(RESULTS / "libero_eval.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["method", "F1", "boundary_error_frames", "mean_segments", "compared_with", "difference", "ci_lo", "ci_hi"])
        w.writerows(rows)
    json.dump(dict(selected=sel, n_test=len(test), n_val=len(val),
                   refs_per_demo=float(np.mean([len(m["refs"]) for m in test])),
                   frames_per_demo=float(np.mean([m["N"] for m in test])),
                   cuts={k: {i: list(map(int, c)) for i, c in v.items()} for k, v in cuts.items()}),
              open(RESULTS / "libero_cuts_test.json", "w"))


if __name__ == "__main__":
    main()
