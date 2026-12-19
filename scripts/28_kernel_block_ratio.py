"""Block structure of the frame kernel (Section 3, Fig. 2): for each of the 113 Kitchen test demonstrations,
the mean kernel value between frames of the same subtask divided by the mean between frames of different
subtasks (diagonal excluded), for raw 128x128x3 pixels and for the 501-D wavelet descriptor. Both use the
kernel of Eq. (2) on z-scored features with c = 2. Subtasks are delimited by the reference cuts.
Reports the mean over demonstrations, the group-equal mean, the paired bootstrap interval over task groups
(5,000 draws, seed 582), the number of demonstrations in which the wavelet ratio is higher, and the mean
number of frames per demonstration.
Output: results/kernel_block_ratio.csv
"""
import csv

import numpy as np

import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))  # noqa: E702
from common import KITCHEN, RESULTS, load_desc, manifest
from wkirl.metrics import group_mean, paired_bootstrap
from wkirl.segmentation import median_gamma, sq_dists, zscore


def block_ratio(F, refs, c=2.0):
    Z = zscore(F)
    D = sq_dists(Z)
    K = np.exp(-c * median_gamma(Z) * D)
    N = len(F)
    lab = np.searchsorted(np.asarray(refs), np.arange(N), side="right")
    same = lab[:, None] == lab[None, :]
    off = ~np.eye(N, dtype=bool)
    return K[same & off].mean() / K[~same].mean()


def main():
    test = manifest("test")
    rows, raw, wav, groups, frames_n = [], [], [], [], []
    for m in test:
        x = np.load(KITCHEN / "eps" / f"{m['id']}.npz")["frames"].astype(np.float64) / 255.0
        r = block_ratio(x.reshape(len(x), -1), m["refs"])
        w = block_ratio(load_desc(m["id"]), m["refs"])
        raw.append(r); wav.append(w); groups.append(m["group"]); frames_n.append(len(x))
        rows.append([m["id"], m["group"], len(x), round(r, 4), round(w, 4)])
    d = paired_bootstrap(wav, raw, groups)
    print(f"mean over demonstrations: wavelet {np.mean(wav):.3f}  raw {np.mean(raw):.3f}")
    print(f"group-equal mean:        wavelet {group_mean(wav, groups):.3f}  raw {group_mean(raw, groups):.3f}")
    print(f"paired difference (wavelet - raw): {d[0]:+.3f} [{d[1]:.3f}, {d[2]:.3f}]")
    print(f"wavelet higher in {int(np.sum(np.array(wav) > np.array(raw)))} of {len(wav)} demonstrations")
    print(f"frames per test demonstration: mean {np.mean(frames_n):.1f}")
    with open(RESULTS / "kernel_block_ratio.csv", "w", newline="") as f:
        csv.writer(f).writerows([["episode", "group", "frames", "ratio_raw", "ratio_wavelet"]] + rows)


if __name__ == "__main__":
    main()
