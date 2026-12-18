"""Further baselines for the boundary evaluation.

Frame representations, each segmented by the same kernel and KTS:
  DWT (proposed), R3M, DINOv2 ViT-S/14, CLIP ViT-B/32 (16_foundation_embed.py),
  optical flow (Farneback on gray frames; 4 x 4 grid of mean magnitude + 8-bin magnitude-weighted
  orientation histogram, 144-D) and frame differences (|gray_t - gray_{t-1}| at 16 x 16, 256-D).
  (a) at the DWT-KTS counts (cut positions only), (b) with c and lambda selected on validation for
  each representation (own counts).
Segmentation criterion: PELT (ruptures, RBF cost with its median-heuristic bandwidth, min_size 2)
  on the DWT descriptor and on R3M, its penalty selected on validation from 20 log-spaced values.
Boundary F1 +-5 frames, group-equal mean, paired bootstrap over task groups (5,000 draws, seed 582).
Outputs: results/more_baselines.csv; motion features cached in data/kitchen/{flow,framediff}/
"""
import csv
import multiprocessing as mp

import cv2
import numpy as np
import ruptures as rpt

import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))  # noqa: E702
from common import KITCHEN, RESULTS, load_desc, load_selected, manifest
from wkirl.metrics import boundary_f1, group_mean, paired_bootstrap
from wkirl.segmentation import kts_all, max_segments, median_gamma, select_m, zscore

LAMS = np.round(np.logspace(-1, 1.3, 30), 4)
CS = [0.25, 0.5, 1, 2, 4]
PENS = np.logspace(-1.5, 1.5, 20)


def motion(eid):
    fo, fd = KITCHEN / "flow" / f"{eid}.npy", KITCHEN / "framediff" / f"{eid}.npy"
    if fo.exists() and fd.exists():
        return
    fr = np.load(KITCHEN / "eps" / f"{eid}.npz")["frames"]
    g = [cv2.cvtColor(f, cv2.COLOR_RGB2GRAY) for f in fr]
    flow, diff = [], []
    for t in range(len(g)):
        a = g[max(t - 1, 0)]
        F = cv2.calcOpticalFlowFarneback(a, g[t], None, 0.5, 3, 15, 3, 5, 1.2, 0)
        mag, ang = cv2.cartToPolar(F[..., 0], F[..., 1])
        feats = []
        for i in range(4):
            for j in range(4):
                sl = (slice(32 * i, 32 * i + 32), slice(32 * j, 32 * j + 32))
                mg, an = mag[sl].ravel(), ang[sl].ravel()
                h = np.histogram(an, bins=8, range=(0, 2 * np.pi), weights=mg)[0] / mg.size
                feats += [mg.mean()] + list(h)
        flow.append(feats)
        d = np.abs(g[t].astype(np.float32) - a.astype(np.float32)) / 255.0
        diff.append(cv2.resize(d, (16, 16), interpolation=cv2.INTER_AREA).ravel())
    fo.parent.mkdir(exist_ok=True)
    fd.parent.mkdir(exist_ok=True)
    np.save(fo, np.array(flow, np.float32))
    np.save(fd, np.array(diff, np.float32))


LOAD = {"DWT (proposed)": load_desc,
        "R3M ResNet-50": lambda e: np.load(KITCHEN / "r3m" / f"{e}.npy").astype(np.float64),
        "DINOv2 ViT-S/14": lambda e: np.load(KITCHEN / "dinov2" / f"{e}.npy").astype(np.float64),
        "CLIP ViT-B/32": lambda e: np.load(KITCHEN / "clip" / f"{e}.npy").astype(np.float64),
        "Optical flow": lambda e: np.load(KITCHEN / "flow" / f"{e}.npy").astype(np.float64),
        "Frame differences": lambda e: np.load(KITCHEN / "framediff" / f"{e}.npy").astype(np.float64)}


def fronts(eps, fn):
    out = {}
    for m in eps:
        Z = zscore(fn(m["id"]))
        g = median_gamma(Z)
        for c in CS:
            out[(m["id"], c)] = kts_all(Z, max_segments(len(Z)), c * g)
    return out


def pelt_cuts(args):
    eid, name = args
    Z = zscore(LOAD[name](eid))
    algo = rpt.Pelt(model="rbf", min_size=2, jump=1).fit(Z)
    return {float(p): [b for b in algo.predict(pen=float(p)) if b < len(Z)] for p in PENS}


def main():
    val, test = manifest("validation"), manifest("test")
    vg, tg = [m["group"] for m in val], [m["group"] for m in test]
    with mp.Pool(2) as pool:
        pool.map(motion, [m["id"] for m in val + test])
    print("motion features done", flush=True)
    cfg = load_selected()
    KD = {m["id"]: kts_all(zscore(load_desc(m["id"])), max_segments(m["N"]),
                           cfg["bandwidth"] * median_gamma(zscore(load_desc(m["id"])))) for m in test}
    sel = {m["id"]: select_m(KD[m["id"]], m["N"], cfg["lam"]) for m in test}
    ours = [boundary_f1(KD[m["id"]][sel[m["id"]]][0], m["refs"]) for m in test]
    rows = [["DWT-KTS (proposed)", "selected counts", round(group_mean(ours, tg), 4),
             round(np.mean(list(sel.values())), 2), "", "", "", ""]]
    G = sorted(set(tg))

    def report(name, setting, v, mm):
        e, lo, hi = paired_bootstrap(ours, v, tg)
        gm = lambda vals: np.array([np.mean([x for x, h in zip(vals, tg) if h == g]) for g in G])
        d = np.round(gm(ours) - gm(v), 6)
        rows.append([name, setting, round(group_mean(v, tg), 4), round(mm, 2), round(e, 4), round(lo, 4),
                     round(hi, 4), f"{(d > 0).sum()}/{(d == 0).sum()}/{(d < 0).sum()}"])
        print(f"{name:18s} {setting:26s} F1 {group_mean(v, tg):.4f} (m {mm:.2f})  DWT-KTS minus {e:+.4f} "
              f"[{lo:+.4f}, {hi:+.4f}]  higher/equal/lower {(d > 0).sum()}/{(d == 0).sum()}/{(d < 0).sum()}",
              flush=True)

    for name, fn in LOAD.items():
        if name == "DWT (proposed)":
            continue
        fv, ft = fronts(val, fn), fronts(test, fn)
        same = [boundary_f1(ft[(m["id"], cfg["bandwidth"])][min(sel[m["id"]], max(ft[(m["id"], cfg["bandwidth"])]))][0],
                            m["refs"]) for m in test]
        report(name, "KTS, DWT-KTS counts", same, np.mean(list(sel.values())))
        best = (-1, None, None)
        for c in CS:
            for lam in LAMS:
                f = group_mean([boundary_f1(fv[(m["id"], c)][select_m(fv[(m["id"], c)], m["N"], lam)][0], m["refs"])
                                for m in val], vg)
                if f > best[0]:
                    best = (f, c, float(lam))
        _, c, lam = best
        cnt = [select_m(ft[(m["id"], c)], m["N"], lam) for m in test]
        own = [boundary_f1(ft[(m["id"], c)][k][0], m["refs"]) for m, k in zip(test, cnt)]
        report(name, f"KTS, own c={c} lam={lam:.3g} (val {best[0]:.3f})", own, np.mean(cnt))
    for name in ("DWT (proposed)", "R3M ResNet-50"):
        with mp.Pool(2) as pool:
            pv = pool.map(pelt_cuts, [(m["id"], name) for m in val])
            pt = pool.map(pelt_cuts, [(m["id"], name) for m in test])
        f, p = max((group_mean([boundary_f1(c[float(p)], m["refs"]) for c, m in zip(pv, val)], vg), float(p))
                   for p in PENS)
        v = [boundary_f1(c[p], m["refs"]) for c, m in zip(pt, test)]
        report(f"PELT on {name.split()[0]}", f"own penalty {p:.3g} (val {f:.3f})", v,
               np.mean([len(c[p]) + 1 for c in pt]))
    with open(RESULTS / "more_baselines.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["representation / criterion", "setting", "F1", "mean segments", "DWT-KTS minus", "ci_lo",
                    "ci_hi", "groups DWT higher/equal/lower"])
        w.writerows(rows)


if __name__ == "__main__":
    main()
