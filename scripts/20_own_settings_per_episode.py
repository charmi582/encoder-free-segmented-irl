"""Per-episode F1 with each representation's own validation-selected settings (for Fig. 4a), and the
boundary error of PELT on the wavelet descriptor (for Table 3).

Settings are read from results/more_baselines.csv (17_more_baselines.py); the printed lambda / penalty
is mapped back to the nearest value of the same grid. The script checks that the group-equal mean F1
equals the one in more_baselines.csv before writing anything.
Outputs: rows appended to results/per_episode_f1.csv under the setting "own validation-selected settings",
results/pelt_boundary_error.csv
"""
import csv
import re

import numpy as np
import ruptures as rpt

import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))  # noqa: E702
from common import KITCHEN, RESULTS, load_desc, load_selected, manifest
from wkirl.metrics import boundary_f1, group_mean
from wkirl.segmentation import kts_all, max_segments, median_gamma, select_m, zscore

LAMS = np.round(np.logspace(-1, 1.3, 30), 4)
PENS = np.logspace(-1.5, 1.5, 20)
LOAD = {"CLIP ViT-B/32": "clip", "DINOv2 ViT-S/14": "dinov2", "R3M ResNet-50": "r3m",
        "Frame differences": "framediff", "Optical flow": "flow"}
SETTING = "own validation-selected settings"


def boundary_error(cuts, refs):
    c, r = np.array(cuts), np.array(refs)
    if len(c) == 0:
        return np.nan
    return (np.abs(r[:, None] - c[None, :]).min(1).mean() + np.abs(c[:, None] - r[None, :]).min(1).mean()) / 2


def main():
    test = manifest("test")
    tg = [m["group"] for m in test]
    ref = {r["representation / criterion"] + "|" + r["setting"]: r for r in csv.DictReader(open(RESULTS / "more_baselines.csv"))}
    out = []
    cfg = load_selected()
    ours = []
    for m in test:
        Z = zscore(load_desc(m["id"]))
        K = kts_all(Z, max_segments(m["N"]), cfg["bandwidth"] * median_gamma(Z))
        ours.append(boundary_f1(K[select_m(K, m["N"], cfg["lam"])][0], m["refs"]))
    out += [(SETTING, "DWT-KTS (ours)", m["id"], m["group"], round(f, 4)) for m, f in zip(test, ours)]
    for name, folder in LOAD.items():
        key = next(k for k in ref if k.startswith(name + "|KTS, own"))
        c = float(re.search(r"c=([\d.]+)", key).group(1))
        lam = LAMS[np.argmin(np.abs(LAMS - float(re.search(r"lam=([\d.]+)", key).group(1))))]
        f1 = []
        for m in test:
            Z = zscore(np.load(KITCHEN / folder / f"{m['id']}.npy").astype(np.float64))
            K = kts_all(Z, max_segments(m["N"]), c * median_gamma(Z))
            f1.append(boundary_f1(K[select_m(K, m["N"], lam)][0], m["refs"]))
        got, want = group_mean(f1, tg), float(ref[key]["F1"])
        print(f"{name:18s} c={c} lam={lam}  F1 {got:.4f} (more_baselines.csv: {want:.4f})")
        assert abs(got - want) < 5e-4, "does not reproduce more_baselines.csv"
        out += [(SETTING, f"{name}-KTS", m["id"], m["group"], round(f, 4)) for m, f in zip(test, f1)]
    key = next(k for k in ref if k.startswith("PELT on DWT|"))
    pen = PENS[np.argmin(np.abs(PENS - float(re.search(r"penalty ([\d.]+)", key).group(1))))]
    f1, be = [], []
    for m in test:
        Z = zscore(load_desc(m["id"]))
        cuts = [b for b in rpt.Pelt(model="rbf", min_size=2, jump=1).fit(Z).predict(pen=float(pen)) if b < len(Z)]
        f1.append(boundary_f1(cuts, m["refs"]))
        be.append(boundary_error(cuts, m["refs"]))
    G = sorted(set(tg))
    gbe = np.nanmean([np.nanmean([x for x, h in zip(be, tg) if h == g]) for g in G])
    print(f"PELT on DWT penalty {pen:.3f}: F1 {group_mean(f1, tg):.4f} (csv {ref[key]['F1']}), boundary error {gbe:.2f} frames")
    assert abs(group_mean(f1, tg) - float(ref[key]["F1"])) < 5e-4
    with open(RESULTS / "pelt_boundary_error.csv", "w", newline="") as fh:
        csv.writer(fh).writerows([["criterion", "F1", "boundary_error_frames"], ["PELT on DWT", round(group_mean(f1, tg), 4), round(gbe, 2)]])
    rows = [r for r in csv.reader(open(RESULTS / "per_episode_f1.csv"))]
    rows = [r for r in rows if r[0] != SETTING]
    with open(RESULTS / "per_episode_f1.csv", "w", newline="") as fh:
        csv.writer(fh).writerows(rows + [list(r) for r in out])


if __name__ == "__main__":
    main()
