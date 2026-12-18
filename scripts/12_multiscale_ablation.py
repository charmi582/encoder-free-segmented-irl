"""Is it the wavelet, or any multi-scale statistic? Descriptor variants under the same KTS pipeline.

All variants keep the six sub-band statistics, the channel layout (R, G, B, gray, three channel
differences) and the 63-D non-wavelet part; only the multi-scale decomposition changes:
  * wavelet families   haar, db2, db4 (proposed), sym4, coif1, bior2.2 (pywt.wavedec2)
  * Laplacian pyramid  4 isotropic band-pass levels + low-pass (no orientation)
  * Gaussian derivatives  first/second derivatives (x, y, xy) on a 4-level Gaussian pyramid:
                        13 oriented bands per channel, the same count as the 4-level 2D-DWT,
                        but redundant (not an orthogonal decomposition)
  * raw pixels 32x32 RGB (a higher-resolution raw baseline than 16x16)
Evaluation: test split, kernel c and the segment count of each episode fixed to those of the
proposed descriptor (cut positions only), boundary F1 +-5 frames, paired bootstrap over groups.
Output: results/multiscale_ablation.csv (descriptors cached in data/kitchen/desc_variants/)
"""
import csv
import multiprocessing as mp

import numpy as np
import pywt
from scipy import ndimage

import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))  # noqa: E702
from common import KITCHEN, RESULTS, load_desc, load_selected, manifest
from wkirl.descriptor import stats6
from wkirl.metrics import boundary_f1, group_mean, paired_bootstrap
from wkirl.segmentation import kts_all, max_segments, median_gamma, select_m, zscore

CACHE = KITCHEN / "desc_variants"


def gauss_pyr(x, levels):
    out = [x]
    for _ in range(levels):
        x = ndimage.gaussian_filter(x, 1.0)[::2, ::2]
        out.append(x)
    return out


def lap_stats(ch, levels):
    G = gauss_pyr(ch, levels)
    bands = []
    for a, b in zip(G[:-1], G[1:]):
        up = ndimage.zoom(b, (a.shape[0] / b.shape[0], a.shape[1] / b.shape[1]), order=1)
        bands.append(a - up)
    bands.append(G[-1])
    return np.concatenate([stats6(s) for s in bands])


def gder_stats(ch, levels):
    G = gauss_pyr(ch, levels)
    out = [stats6(G[-1])]
    for x in G[:-1][::-1]:
        dy, dx = np.gradient(ndimage.gaussian_filter(x, 1.0))
        dxy = np.gradient(dx, axis=0)
        out += [stats6(dx), stats6(dy), stats6(dxy)]
    return np.concatenate(out)


def extras(x):
    R, G, B = x[..., 0], x[..., 1], x[..., 2]
    gray = x.mean(-1)
    f = [np.histogram(c, bins=16, range=(0, 1))[0] / c.size for c in (R, G, B)]
    gy, gx = np.gradient(gray)
    f.append(stats6(np.sqrt(gx ** 2 + gy ** 2)))
    for c in (R, G, B):
        v = c.ravel()
        mu, sd = v.mean(), v.std()
        f.append(np.array([mu, sd, (((v - mu) ** 4).mean() / sd ** 4 - 3) if sd > 1e-10 else 0.0]))
    return f


def multiscale(img, kind):
    x = img.astype(np.float64) / 255.0
    R, G, B = x[..., 0], x[..., 1], x[..., 2]
    gray = x.mean(-1)
    if kind.startswith("wav:"):
        w = kind[4:]
        def fn(c, L):
            co = pywt.wavedec2(c, w, level=L)
            return np.concatenate([stats6(co[0])] + [stats6(b) for d in co[1:] for b in d])
    elif kind == "laplacian":
        fn = lap_stats
    else:
        fn = gder_stats
    f = [fn(c, 4) for c in (R, G, B, gray)]
    f += [fn(a - b, 2) for a, b in ((R, G), (G, B), (R, B))]
    return np.concatenate(f + extras(x)).astype(np.float32)


def raw32(img):
    x = img.astype(np.float64) / 255.0
    return ndimage.zoom(x, (32 / x.shape[0], 32 / x.shape[1], 1), order=1).ravel().astype(np.float32)


VARIANTS = ["wav:haar", "wav:db2", "wav:db4", "wav:sym4", "wav:coif1", "wav:bior2.2", "laplacian", "gder", "raw32"]


def job(args):
    variant, eid = args
    p = CACHE / variant.replace(":", "_") / f"{eid}.npy"
    if p.exists():
        return
    frames = np.load(KITCHEN / "eps" / f"{eid}.npz")["frames"]
    F = np.stack([raw32(f) if variant == "raw32" else multiscale(f, variant) for f in frames])
    p.parent.mkdir(parents=True, exist_ok=True)
    np.save(p, F)


def main():
    cfg = load_selected()
    c, lam = cfg["bandwidth"], cfg["lam"]
    test = manifest("test")
    groups = [m["group"] for m in test]
    with mp.Pool(2) as pool:
        pool.map(job, [(v, m["id"]) for v in VARIANTS for m in test], chunksize=4)
    print("descriptors done", flush=True)

    def front(F):
        Z = zscore(F)
        return kts_all(Z, max_segments(len(Z)), c * median_gamma(Z))

    KD = {m["id"]: front(load_desc(m["id"])) for m in test}
    sel = {m["id"]: select_m(KD[m["id"]], m["N"], lam) for m in test}
    ours = [boundary_f1(KD[m["id"]][sel[m["id"]]][0], m["refs"]) for m in test]
    rows = [["proposed (cached 501-D, db4)", "", round(group_mean(ours, groups), 4), "", "", "", ""]]
    print(f"proposed {group_mean(ours, groups):.4f}")
    for v in VARIANTS:
        sc = []
        for m in test:
            F = np.load(CACHE / v.replace(":", "_") / f"{m['id']}.npy").astype(np.float64)
            r = front(F)
            sc.append(boundary_f1(r[min(sel[m["id"]], max(r))][0], m["refs"]))
        e, lo, hi = paired_bootstrap(ours, sc, groups)
        gm = lambda vals, g: np.mean([x for x, h in zip(vals, groups) if h == g])
        d = np.array([gm(ours, g) - gm(sc, g) for g in sorted(set(groups))])
        dim = np.load(CACHE / v.replace(":", "_") / f"{test[0]['id']}.npy").shape[1]
        rows.append([v, dim, round(group_mean(sc, groups), 4), round(e, 4), round(lo, 4), round(hi, 4),
                     round(float(d.std()), 3)])
        print(f"{v:12s} d={dim:4d} F1 {group_mean(sc, groups):.4f}  proposed minus {e:+.4f} [{lo:+.4f}, {hi:+.4f}]"
              f"  SD of per-group diff {d.std():.3f}", flush=True)
    with open(RESULTS / "multiscale_ablation.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["descriptor", "dim", "F1", "proposed_minus", "ci_lo", "ci_hi", "sd_group_diff"])
        w.writerows(rows)


if __name__ == "__main__":
    main()
