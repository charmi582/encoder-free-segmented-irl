"""Vector (PDF) versions of the data figures for the paper, drawn at the JISE text width (12.5 cm)
so that no text is smaller than 7 pt in print. Same data and statistics as 08_make_figures.py,
and 15_fig_irl_granularity.py.
Outputs: paper_figures/fig_segmentation.pdf, fig_example.pdf, fig_irl_granularity.pdf
"""
import importlib.util
import json
import pathlib
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from common import RESULTS, ROOT  # noqa: E402
from wkirl.metrics import boundary_f1  # noqa: E402

OUT = ROOT / "paper_figures"
OUT.mkdir(exist_ok=True)
W = 12.5 / 2.54  # JISE text width in inches


def mod(name):
    spec = importlib.util.spec_from_file_location(name.replace(".py", ""), pathlib.Path(__file__).parent / name)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def style():
    plt.rcParams.update({"font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8, "legend.fontsize": 7.5,
                         "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.titlelocation": "left", "legend.frameon": False,
                         "savefig.bbox": "tight", "pdf.fonttype": 42, "font.family": "DejaVu Sans"})


def value_labels(ax, size=7):
    for t in ax.texts:
        t.set_fontsize(size)


def fig_segmentation(F8, P):
    sets = sorted({s for s, _ in P})
    sel = next(s for s in sets if s.startswith("penalty"))
    u18 = next(s for s in sets if s.startswith("UVD interval 18"))
    u3 = next(s for s in sets if s.startswith("UVD interval 3"))
    abl = next(s for s in sets if s.startswith("ablation"))
    own = "own validation-selected settings"
    O, E, R, U, RN, UV = F8.OURS, F8.ENC, F8.R3M, F8.UNI, F8.RND, F8.UVD
    fig = plt.figure(figsize=(W, 7.0))
    gs = fig.add_gridspec(3, 1, height_ratios=[8, 6, 7], hspace=0.62)
    a = fig.add_subplot(gs[0])
    items = [("DWT-KTS (ours)", *P[(own, "DWT-KTS (ours)")], O, "o"),
             ("CLIP-KTS", *P[(own, "CLIP ViT-B/32-KTS")], E, "s"),
             ("DINOv2-KTS", *P[(own, "DINOv2 ViT-S/14-KTS")], E, "p"),
             ("R3M-KTS", *P[(own, "R3M ResNet-50-KTS")], R, "s"),
             ("Frame diff.-KTS", *P[(own, "Frame differences-KTS")], U, "<"),
             ("Optical flow-KTS", *P[(own, "Optical flow-KTS")], U, ">"),
             ("Uniform", *P[(sel, "Uniform")], U, "D"),
             ("Random", *P[(sel, "Random (1000 draws)")], RN, "v")]
    F8.dotplot(a, items, "Each representation with its own settings", "Boundary F1 (±5 frames)", xlim=(-0.03, 1.03))
    b = fig.add_subplot(gs[1])
    items = []
    for s, tag in ((u18, "18"), (u3, "3")):
        items += [(f"DWT-KTS (ours), UVD-{tag}", *P[(s, "DWT-KTS (ours)")], O, "o"),
                  (f"R3M-KTS, UVD-{tag}", *P[(s, "R3M-KTS")], R, "s"),
                  (f"UVD, interval {tag}", *P[(s, "UVD (R3M)")], UV, "^")]
    F8.dotplot(b, items, "Segment counts matched to UVD", "Boundary F1 (±5 frames)", xlim=(-0.03, 1.03))
    c = fig.add_subplot(gs[2])
    names = [("wavelet sub-bands only (438-D)", "Wavelet part only, 438-D"),
             ("with KPCA (R1 front end)", "With KPCA"),
             ("non-wavelet part only (63-D)", "Non-wavelet part, 63-D"),
             ("+ temporal differences (1503-D)", "With temporal diff., 1503-D"),
             ("raw pixels 16x16", "Raw pixels, 16×16"), ("HOG", "HOG")]
    items = [("Proposed, 501-D", *P[(abl, "DWT-KTS (ours)")], O, "o")]
    items += [(lab, *P[(abl, n)], U, "D") for n, lab in names]
    F8.dotplot(c, items, "Descriptor ablation at the same counts", "Boundary F1 (±5 frames)", xlim=(-0.03, 1.03))
    for ax, l in zip((a, b, c), "abc"):
        value_labels(ax)
        ax.text(-0.02, 1.07, f"({l})", transform=ax.transAxes, fontsize=8.5, fontweight="bold", ha="right")
    return fig


def fig_example(F8, m, cuts):
    plt.rcParams["figure.figsize"] = (W, 2.6)
    fig = F8.fig_example(m, cuts)
    fig.set_size_inches(W, 2.2)
    for ax in fig.axes[:4]:
        t = ax.get_title()
        num, name = t.split(". ", 1)
        w = name.split(" ")
        lab = f"{num}. " + (" ".join(w[:-1]) + "\n" + w[-1] if len(w) > 1 else name + "\n")
        ax.set_title(lab, fontsize=7, loc="center")
    fig.axes[-1].set_title("Frame kernel; DWT-KTS segments\n(white), reference cuts (orange)", fontsize=7)
    fig.subplots_adjust(hspace=0.55)
    return fig


def fig_irl(F15):
    d = F15.load()
    G = sorted(d["NoSeg"])
    x = np.log2(F15.NS)
    fig, axes = plt.subplots(2, 2, figsize=(W, 4.3), sharey=True, sharex=True)
    titles = ["Expert vs swapped subtasks", "Paced expert vs swapped subtasks",
              "Expert vs swapped windows", "Paced window vs swapped windows"]
    for j, (ax, (key, _)) in enumerate(zip(axes.ravel(), F15.PANELS)):
        for name, col, mk, lab in (("KTS", F15.OURS, "o", "DWT-KTS phases"), ("Uniform", F15.UNI, "s", "Uniform phases")):
            st = np.array([F15.ci([d[f"{name}{n}"][g][key] for g in G]) for n in F15.NS])
            ax.fill_between(x, st[:, 1], st[:, 2], color=col, alpha=0.15, lw=0)
            ax.plot(x, st[:, 0], color=col, marker=mk, ms=3.5, lw=1.4, label=lab)
        ax.axhline(np.mean([d["NoSeg"][g][key] for g in G]), color=F15.NOSEG, ls="--", lw=1, label="No segmentation")
        if key.startswith("ref"):  # reference cuts are not defined for the random-window perturbations
            ax.plot([2], [np.mean([d["Oracle4"][g][key] for g in G])], marker="*", ms=9, color=F15.REF, ls="none",
                    label="Reference cuts, 4")
        ax.set_xticks(x, [str(n) for n in F15.NS])
        ax.set_title(f"({'abcd'[j]}) {titles[j]}")
        ax.set_ylim(0.4, 1.05)
        ax.margins(x=0.04)
        if j >= 2:
            ax.set_xlabel("Number of phases")
        if j % 2 == 0:
            ax.set_ylabel("AUC")
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.tight_layout(h_pad=1.0, w_pad=0.6, rect=(0, 0.07, 1, 1))
    fig.legend(h, l, loc="lower center", ncol=4, handlelength=1.6, columnspacing=1.0, bbox_to_anchor=(0.5, -0.005))
    return fig


def main(which):
    style()
    F8, F15 = mod("08_make_figures.py"), mod("15_fig_irl_granularity.py")
    style()
    figs = {}
    if "seg" in which:
        P = F8.per_episode()
        figs["fig_segmentation.pdf"] = fig_segmentation(F8, P)
        cuts = json.load(open(RESULTS / "cuts_test.json"))
        eps, _ = F8.pick_episodes(P, cuts)
        figs["fig_example.pdf"] = fig_example(F8, eps[0], cuts)
        figs["fig_irl_granularity.pdf"] = fig_irl(F15)
    for name, f in figs.items():
        f.savefig(OUT / name)
        f.savefig(pathlib.Path("/tmp") / name.replace(".pdf", ".png"), dpi=200)
        plt.close(f)
        print("saved", name, flush=True)


if __name__ == "__main__":
    main(sys.argv[1:] or ["seg"])
