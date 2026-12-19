"""Phase-indexed reward: penalty-selected DWT-KTS phases (3.3 per demonstration on average) against
uniform phases with 3 and 4 phases, paired over the 24 task groups.

Reads results/irl_granularity_per_group.csv (13_irl_granularity.py, full policy bank) and uses the
same bootstrap as that script (5000 draws over task groups, seed 582).
Output: results/irl_selected_vs_uniform.csv
"""
import csv

import numpy as np

import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))  # noqa: E702
from common import RESULTS

METRICS = ["ref swap", "ref pace vs swap", "rand swap", "rand pace vs rand swap"]


def main():
    rows = [r for r in csv.DictReader(open(RESULTS / "irl_granularity_per_group.csv")) if r["bank"] == "full"]
    groups = sorted({r["task group"] for r in rows})
    val = {(r["segmentation"], r["task group"]): r for r in rows}
    vec = lambda seg, m: np.array([float(val[(seg, g)][m]) for g in groups])
    r = np.random.default_rng(582)
    out = [["comparison", "metric", "difference", "ci_lo", "ci_hi", "groups_higher", "groups_lower"]]
    for b in ("Uniform3", "Uniform4"):
        for m in METRICS:
            d = vec("KTS-lambda", m) - vec(b, m)
            boot = [d[r.integers(0, len(d), len(d))].mean() for _ in range(5000)]
            lo, hi = np.percentile(boot, [2.5, 97.5])
            out.append([f"KTS-lambda - {b}", m, round(d.mean(), 4), round(lo, 4), round(hi, 4),
                        int((d > 1e-9).sum()), int((d < -1e-9).sum())])
            print(*out[-1], sep="\t")
    with open(RESULTS / "irl_selected_vs_uniform.csv", "w", newline="") as f:
        csv.writer(f).writerows(out)


if __name__ == "__main__":
    main()
