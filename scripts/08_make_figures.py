"""Figures and animated samples for the README, drawn from the CSV/JSON files in results/.

assets/fig_segmentation.png  boundary F1 by method, UVD-matched comparison and descriptor ablation
assets/fig_irl.png           AUC of the phase-indexed IRL reward under each segmentation
assets/fig_example.png       one test demonstration: subtask frames, cut tracks and the frame kernel
assets/demo/*.gif            test demonstrations played with the cut tracks and a moving playhead
"""
from decimal import Decimal, ROUND_HALF_UP
import collections
import csv
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
from PIL import Image, ImageDraw, ImageFont

import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))  # noqa: E702
from common import KITCHEN, RESULTS, ROOT, load_desc, load_selected, manifest
from wkirl.segmentation import median_gamma, sq_dists, zscore

ASSETS = ROOT / "assets"
OURS, R3M, UNI, RND, UVD, REF = "#2E5C9A", "#8E6BB5", "#8A8A8A", "#BDBDBD", "#B5824A", "#1F1F1F"
ENC = "#6B8E6B"
TRACK = [("Reference", REF), ("DWT-KTS (ours)", OURS), ("R3M-KTS", R3M), ("Uniform", UNI)]


def style():
    plt.rcParams.update({"font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9, "legend.fontsize": 8,
                         "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.titlelocation": "left", "legend.frameon": False,
                         "savefig.dpi": 300, "savefig.bbox": "tight", "figure.dpi": 100})


def group_ci(values, groups, n=5000, seed=582):
    d = collections.defaultdict(list)
    for v, g in zip(values, groups):
        d[g].append(v)
    gm = np.array([np.mean(v) for v in d.values()])
    rng = np.random.default_rng(seed)
    boot = [gm[rng.integers(0, len(gm), len(gm))].mean() for _ in range(n)]
    return gm.mean(), np.percentile(boot, 2.5), np.percentile(boot, 97.5), gm


def per_episode():
    out = collections.defaultdict(lambda: ([], []))
    for r in csv.DictReader(open(RESULTS / "per_episode_f1.csv")):
        v, g = out[(r["setting"], r["method"])]
        v.append(float(r["F1"]))
        g.append(r["task_group"])
    return out


def dotplot(ax, items, title, xlabel, chance=None, xlim=None):
    """items: list of (label, values, groups, colour, marker); one row each, top to bottom."""
    rng = np.random.default_rng(0)
    for i, (lab, v, g, col, mk) in enumerate(items):
        y = len(items) - 1 - i
        mean, lo, hi, gm = group_ci(v, g)
        ax.scatter(gm, y + rng.uniform(-0.18, 0.18, len(gm)), s=6, color=col, alpha=0.35, lw=0, zorder=2)
        ax.plot([lo, hi], [y, y], color=col, lw=2.2, solid_capstyle="butt", zorder=3)
        ax.scatter([mean], [y], s=34, color=col, marker=mk, edgecolor="white", lw=0.6, zorder=4)
        ax.text(1.01, y, str(Decimal(repr(round(float(mean), 4))).quantize(Decimal("0.001"), rounding=ROUND_HALF_UP)), va="center", fontsize=7, color="#3A3A3A", transform=ax.get_yaxis_transform())
    ax.set_yticks(range(len(items)))
    ax.set_yticklabels([it[0] for it in items][::-1])
    if chance is not None:
        ax.axvline(chance, color="#9A9A9A", lw=0.8, ls=(0, (3, 2)), zorder=1)
    ax.set_xlabel(xlabel)
    ax.set_title(title)
    if xlim:
        ax.set_xlim(*xlim)
    ax.set_ylim(-0.6, len(items) - 0.4)


def fig_segmentation(P):
    sets = sorted({s for s, _ in P})
    sel = next(s for s in sets if s.startswith("penalty"))
    u18 = next(s for s in sets if s.startswith("UVD interval 18"))
    u3 = next(s for s in sets if s.startswith("UVD interval 3"))
    abl = next(s for s in sets if s.startswith("ablation"))
    own = "own validation-selected settings"
    fig = plt.figure(figsize=(6.4, 8.4))
    gs = fig.add_gridspec(3, 1, height_ratios=[8, 6, 7], hspace=0.55)
    a = fig.add_subplot(gs[0])
    items = [("DWT-KTS (ours)", *P[(own, "DWT-KTS (ours)")], OURS, "o"),
             ("CLIP-KTS", *P[(own, "CLIP ViT-B/32-KTS")], ENC, "s"),
             ("DINOv2-KTS", *P[(own, "DINOv2 ViT-S/14-KTS")], ENC, "p"),
             ("R3M-KTS", *P[(own, "R3M ResNet-50-KTS")], R3M, "s"),
             ("Frame differences-KTS", *P[(own, "Frame differences-KTS")], UNI, "<"),
             ("Optical flow-KTS", *P[(own, "Optical flow-KTS")], UNI, ">"),
             ("Uniform, DWT-KTS counts", *P[(sel, "Uniform")], UNI, "D"),
             ("Random, DWT-KTS counts", *P[(sel, "Random (1000 draws)")], RND, "v")]
    dotplot(a, items, "Each representation with its own validation-selected settings",
            "Boundary F1 (±5 frames)", xlim=(-0.03, 1.03))
    b = fig.add_subplot(gs[1])
    items = []
    for s, tag in ((u18, "18"), (u3, "3")):
        items += [(f"DWT-KTS (ours), UVD-{tag}", *P[(s, "DWT-KTS (ours)")], OURS, "o"),
                  (f"R3M-KTS, UVD-{tag}", *P[(s, "R3M-KTS")], R3M, "s"),
                  (f"UVD, interval {tag}", *P[(s, "UVD (R3M)")], UVD, "^")]
    dotplot(b, items, "Segment counts matched to UVD", "Boundary F1 (±5 frames)", xlim=(-0.03, 1.03))
    c = fig.add_subplot(gs[2])
    names = ["wavelet sub-bands only (438-D)", "with KPCA (R1 front end)", "non-wavelet part only (63-D)",
             "+ temporal differences (1503-D)", "raw pixels 16x16", "HOG"]
    items = [("Wavelet descriptor, 501-D (ours)", *P[(abl, "DWT-KTS (ours)")], OURS, "o")]
    items += [(n, *P[(abl, n)], UNI, "D") for n in names]
    dotplot(c, items, "Descriptor ablation at the same counts", "Boundary F1 (±5 frames)", xlim=(-0.03, 1.03))
    for ax, l in zip((a, b, c), "abc"):
        ax.text(-0.02, 1.08, l, transform=ax.transAxes, fontsize=10, fontweight="bold", ha="right")
    return fig


def fig_irl():
    rows = collections.defaultdict(list)
    for r in csv.DictReader(open(RESULTS / "irl_scorer_per_group.csv")):
        if r["feature expectation"] == "mean":
            rows[r["segmentation"]].append(r)
    order = [("NoSeg", "No segmentation", RND, "v"), ("Uniform4", "Uniform, 4", UNI, "D"),
             ("Uniform20", "Uniform, 20", UNI, "d"), ("KTS-lambda", "DWT-KTS, penalty m", OURS, "o"),
             ("KTS4", "DWT-KTS, 4", OURS, "s"), ("KTS20", "DWT-KTS, 20", OURS, "p"),
             ("Oracle4", "Reference cuts, 4", REF, "*")]
    metrics = [("expert vs other task orders", "Expert vs other task orders"),
               ("expert vs order-swapped", "Expert vs order-swapped"),
               ("paced expert vs order-swapped", "Pace-changed expert\nvs order-swapped")]
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.9), sharey=True, gridspec_kw={"wspace": 0.22})
    for ax, (key, title) in zip(axs, metrics):
        items = [(lab, [float(r[key]) for r in rows[k]], [r["task group"] for r in rows[k]], col, mk)
                 for k, lab, col, mk in order]
        dotplot(ax, items, title, "AUC", chance=0.5, xlim=(-0.03, 1.03))
    for ax in axs[1:]:
        ax.tick_params(labelleft=False)
    for ax, l in zip(axs, "abc"):
        ax.text(-0.02, 1.13, l, transform=ax.transAxes, fontsize=10, fontweight="bold", ha="right")
    return fig


def pick_episodes(P, cuts, k=2):
    sel = next(s for s, _ in P if s.startswith("penalty"))
    test = {m["id"]: m for m in manifest("test")}
    f1 = dict(zip([m["id"] for m in manifest("test")], P[(sel, "DWT-KTS (ours)")][0]))
    cand = sorted((v, e) for e, v in f1.items() if len(cuts["DWT-KTS"][e]) == 3)
    picks = [cand[len(cand) // 2][1], cand[-1][1]] if cand else list(f1)[:k]
    return [test[e] for e in picks[:k]], f1


def fig_example(m, cuts):
    fr = np.load(KITCHEN / "eps" / f"{m['id']}.npz")["frames"]
    N = len(fr)
    b = [0] + m["refs"] + [N]
    cfg = load_selected()
    Z = zscore(load_desc(m["id"]))
    K = np.exp(-cfg["bandwidth"] * median_gamma(Z) * sq_dists(Z))
    fig = plt.figure(figsize=(7.2, 2.75))
    gs = fig.add_gridspec(2, 6, height_ratios=[1.0, 0.95], width_ratios=[1, 1, 1, 1, 0.12, 2.0],
                          hspace=0.42, wspace=0.08)
    for i in range(4):
        ax = fig.add_subplot(gs[0, i])
        t = (b[i] + b[i + 1]) // 2
        ax.imshow(fr[t])
        ax.set_xticks([]), ax.set_yticks([])
        for s in ax.spines.values():
            s.set_visible(True), s.set_color("#9A9A9A"), s.set_linewidth(0.6)
        ax.set_title(f"{i + 1}. {m['tasks'][i]}", fontsize=7, loc="center")
    tr = fig.add_subplot(gs[1, :4])
    for j, (name, col) in enumerate(TRACK):
        y = len(TRACK) - 1 - j
        key = {"Reference": "Reference", "DWT-KTS (ours)": "DWT-KTS"}.get(name, name)
        cs = cuts[key][m["id"]]
        edges = [0] + cs + [N]
        for k in range(len(edges) - 1):
            tr.barh(y, edges[k + 1] - edges[k], left=edges[k], height=0.62, color=col,
                    alpha=0.18 if k % 2 else 0.38, lw=0)
        for c in cs:
            tr.plot([c, c], [y - 0.36, y + 0.36], color=col, lw=1.6)
    for c in m["refs"]:
        tr.axvline(c, color=REF, lw=0.5, ls=(0, (2, 2)), zorder=0)
    tr.set_yticks(range(len(TRACK)))
    tr.set_yticklabels([n for n, _ in TRACK][::-1])
    tr.set_xlim(0, N)
    tr.set_xlabel("Frame")
    tr.spines["left"].set_visible(False)
    tr.tick_params(axis="y", length=0)
    ka = fig.add_subplot(gs[:, 5])
    ka.imshow(K, cmap="viridis", origin="upper", interpolation="nearest")
    e = [0] + cuts["DWT-KTS"][m["id"]] + [N]
    for k in range(len(e) - 1):
        ka.add_patch(plt.Rectangle((e[k] - 0.5, e[k] - 0.5), e[k + 1] - e[k], e[k + 1] - e[k],
                                   fill=False, ec="white", lw=1.4))
    for c in m["refs"]:
        ka.plot([c, c], [-0.5, N * 0.04], color="#FF6B4A", lw=1.6, clip_on=False)
        ka.plot([-0.5, N * 0.04], [c, c], color="#FF6B4A", lw=1.6, clip_on=False)
    ka.set_xticks([]), ka.set_yticks([])
    ka.set_title("Frame kernel, DWT-KTS segments (white)\nreference cuts on the edges (orange)", fontsize=7)
    return fig


def font(size):
    path = font_manager.findfont(font_manager.FontProperties(family="DejaVu Sans"))
    return ImageFont.truetype(path, size)


def demo_gif(m, cuts, path, step=3, scale=2):
    fr = np.load(KITCHEN / "eps" / f"{m['id']}.npz")["frames"]
    N = len(fr)
    S = 128 * scale
    W, H = 760, S + 40
    x0, x1, lab_w = S + 20, W - 14, 118
    tx0 = x0 + lab_w
    rows_y = [44 + i * 46 for i in range(len(TRACK))]
    f_lab, f_small = font(13), font(11)
    rgb = lambda h: tuple(int(h[i:i + 2], 16) for i in (1, 3, 5))
    base = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(base)
    d.text((x0, 10), "Task order: " + " \u2192 ".join(m["tasks"]), fill=(60, 60, 60), font=f_small)
    X = lambda t: tx0 + (x1 - tx0) * t / N
    for (name, col), y in zip(TRACK, rows_y):
        key = {"Reference": "Reference", "DWT-KTS (ours)": "DWT-KTS"}.get(name, name)
        cs = cuts[key][m["id"]]
        e = [0] + cs + [N]
        c = rgb(col)
        for k in range(len(e) - 1):
            a = 0.30 if k % 2 else 0.55
            fill = tuple(int(255 - a * (255 - v)) for v in c)
            d.rectangle([X(e[k]), y, X(e[k + 1]) - 1, y + 22], fill=fill)
        for cc in cs:
            d.rectangle([X(cc) - 1, y - 3, X(cc) + 1, y + 25], fill=c)
        d.text((x0, y + 4), name, fill=c if name != "Uniform" else (90, 90, 90), font=f_lab)
    for cc in m["refs"]:
        for yy in range(rows_y[0], rows_y[-1] + 26, 6):
            d.line([X(cc), yy, X(cc), yy + 2], fill=(60, 60, 60))
    frames = []
    for t in range(0, N, step):
        im = base.copy()
        im.paste(Image.fromarray(fr[t]).resize((S, S), Image.Resampling.BILINEAR), (10, 12))
        dd = ImageDraw.Draw(im)
        seg = int(np.searchsorted(m["refs"], t, side="right"))
        dd.text((12, S + 18), f"t = {t:3d}   subtask {seg + 1}: {m['tasks'][seg]}", fill=(40, 40, 40), font=f_small)
        xp = X(t)
        dd.line([xp, rows_y[0] - 8, xp, rows_y[-1] + 30], fill=(214, 64, 48), width=2)
        frames.append(im.convert("P", palette=Image.Palette.ADAPTIVE, colors=128))
    frames[0].save(path, save_all=True, append_images=frames[1:], duration=100, loop=0, optimize=False)


def main():
    style()
    (ASSETS / "demo").mkdir(parents=True, exist_ok=True)
    P = per_episode()
    cuts = json.load(open(RESULTS / "cuts_test.json"))
    figs = {"fig_segmentation.png": fig_segmentation(P), "fig_irl.png": fig_irl()}
    eps, _ = pick_episodes(P, cuts)
    figs["fig_example.png"] = fig_example(eps[0], cuts)
    for name, f in figs.items():
        f.savefig(ASSETS / name)
        plt.close(f)
    for i, m in enumerate(eps):
        demo_gif(m, cuts, ASSETS / "demo" / f"kitchen_test_{i + 1}.gif")
    return figs, eps


if __name__ == "__main__":
    main()
