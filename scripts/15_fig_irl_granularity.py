"""Figure: AUC of the phase-indexed reward against the number of phases (KTS vs uniform phases).

Reads results/irl_granularity_per_group.csv (full policy bank). Each line is the mean over the 24
task groups (each group already averaged over 5 seeds); the band is the 95% bootstrap interval over
task groups (5,000 draws, seed 582). Dashed line: no segmentation; star: reference cuts, 4 phases (reference-based panels only).
Output: assets/fig_irl_granularity.png
"""
import collections
import csv

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))  # noqa: E702
from common import RESULTS, ROOT

OURS, UNI, REF, NOSEG = "#2E5C9A", "#7A7A7A", "#1F1F1F", "#9A9A9A"
NS = [2, 3, 4, 6, 8, 12, 16, 20]
PANELS = [("ref swap", "Expert vs\nswapped subtasks"),
          ("ref pace vs swap", "Paced expert vs\nswapped subtasks"),
          ("rand swap", "Expert vs\nswapped random windows"),
          ("rand pace vs rand swap", "Paced window vs\nswapped random windows")]


def load():
    d = collections.defaultdict(dict)
    for r in csv.DictReader(open(RESULTS / "irl_granularity_per_group.csv")):
        if r["bank"] == "full":
            d[r["segmentation"]][r["task group"]] = {p: float(r[p]) for p, _ in PANELS}
    return d


def ci(v, n=5000, seed=582):
    v = np.asarray(v)
    rng = np.random.default_rng(seed)
    b = [v[rng.integers(0, len(v), len(v))].mean() for _ in range(n)]
    return v.mean(), *np.percentile(b, [2.5, 97.5])


def draw(path):
    plt.rcParams.update({"font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9, "legend.fontsize": 8,
                         "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.titlelocation": "left", "legend.frameon": False,
                         "savefig.dpi": 300, "savefig.bbox": "tight"})
    d = load()
    G = sorted(d["NoSeg"])
    x = np.log2(NS)
    fig, axes = plt.subplots(1, 4, figsize=(7.0, 2.4), sharey=True)
    for j, (ax, (key, title)) in enumerate(zip(axes, PANELS)):
        for name, col, mk, lab in (("KTS", OURS, "o", "DWT-KTS phases"), ("Uniform", UNI, "s", "Uniform phases")):
            st = np.array([ci([d[f"{name}{n}"][g][key] for g in G]) for n in NS])
            ax.fill_between(x, st[:, 1], st[:, 2], color=col, alpha=0.15, lw=0)
            ax.plot(x, st[:, 0], color=col, marker=mk, ms=3.5, lw=1.4, label=lab)
        ns = np.mean([d["NoSeg"][g][key] for g in G])
        ax.axhline(ns, color=NOSEG, ls="--", lw=1, label="No segmentation")
        if key.startswith("ref"):  # reference cuts are not defined for the random-window perturbations
            orc = np.mean([d["Oracle4"][g][key] for g in G])
            ax.plot([2], [orc], marker="*", ms=9, color=REF, ls="none", label="Reference cuts, 4")
        ax.set_xticks(x, [str(n) for n in NS])
        ax.set_xlabel("Number of phases")
        ax.set_title(title, fontsize=8)
        ax.text(-0.08 if j else -0.30, 1.22, "abcd"[j], transform=ax.transAxes, fontweight="bold", fontsize=10)
        ax.set_ylim(0.4, 1.05)
        ax.margins(x=0.04)
    axes[0].set_ylabel("AUC")
    h, l = axes[0].get_legend_handles_labels()
    fig.tight_layout(w_pad=0.4, rect=(0, 0.09, 1, 1))
    fig.legend(h, l, loc="lower center", ncol=4, fontsize=7.5, handlelength=1.8, bbox_to_anchor=(0.5, -0.01))
    return fig


if __name__ == "__main__":
    f = draw(ROOT / "assets" / "fig_irl_granularity.png")
    f.savefig(ROOT / "assets" / "fig_irl_granularity.png")
