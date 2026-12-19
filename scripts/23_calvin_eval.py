"""Second benchmark: boundary detection on the CALVIN debug recordings, against two kinds of reference.

Clips: each recording is cut into non-overlapping 200-frame clips (13 + 8 = 21 clips; Kitchen
demonstrations have 226 frames on average). References (wkirl/calvin_events.py), per clip:
  object-state events (completion of a state change of the door, drawer, button, switch, lights or blocks)
  gripper events (each change of the commanded gripper action).
Protocol: two folds across the recordings. The settings of each method (kernel multiplier c and penalty
lambda of KTS; alpha of ABD) are selected on the clips of one recording, separately for each reference
type, and applied to the clips of the other; the 21 held-out clips are pooled. The Kitchen settings of
DWT-KTS (c = 2, lambda = 1.8577) are also applied unchanged.
Metrics: boundary F1 (+-5 frames) and the boundary error of 18_action_segmentation_baselines.py; paired
bootstrap over clips (5,000 draws, seed 582).
Output: results/calvin_eval.csv, results/calvin_clips.json
"""
import csv
import importlib.util
import json
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from common import DATA, RESULTS  # noqa: E402
from wkirl.calvin_events import clips, events_in, gripper_events, object_events  # noqa: E402
from wkirl.metrics import boundary_f1, paired_bootstrap  # noqa: E402
from wkirl.segmentation import kts_all, max_segments, median_gamma, random_cuts, select_m, uniform_cuts, zscore  # noqa: E402

spec = importlib.util.spec_from_file_location("asb", pathlib.Path(__file__).parent / "18_action_segmentation_baselines.py")
asb = importlib.util.module_from_spec(spec)
spec.loader.exec_module(asb)

C = DATA / "calvin"
L = 200
LAMS = np.round(np.logspace(-1, 1.3, 30), 4)
CS = [0.25, 0.5, 1, 2, 4]
ALPHAS = [0.2, 0.3, 0.4, 0.6, 0.8]
REPS = {"DWT": "dwt", "CLIP": "clip", "DINOv2": "dinov2", "R3M": "r3m"}
SPLITS = ("training", "validation")


def load():
    out = []
    for split in SPLITS:
        d = np.load(C / f"{split}.npz")
        ev = {"object": object_events(d["scene_obs"]), "gripper": gripper_events(d["gripper_action"])}
        feats = {r: np.load(C / f"feat_{k}_{split}.npy").astype(np.float64) for r, k in REPS.items()}
        for i, (s, e) in enumerate(clips(len(d["frames"]), L)):
            out.append(dict(id=f"{split}-{i:02d}", split=split, s=s, e=e,
                            refs={k: events_in(v, s, e) for k, v in ev.items()},
                            Z={r: zscore(f[s:e]) for r, f in feats.items()}))
    return out


def fronts(cl, rep):
    Z = cl["Z"][rep]
    g = median_gamma(Z)
    return {c: kts_all(Z, max_segments(len(Z)), c * g) for c in CS}


def select(dev, F, rep, ref):
    best = (-1, None, None)
    for c in CS:
        for lam in LAMS:
            f = np.mean([boundary_f1(F[(x["id"], rep)][c][select_m(F[(x["id"], rep)][c], L, lam)][0], x["refs"][ref])
                         for x in dev])
            if f > best[0]:
                best = (f, c, float(lam))
    return best


def main():
    cl = load()
    F = {(x["id"], r): fronts(x, r) for x in cl for r in REPS}
    print("fronts done", flush=True)
    rows, store = [], {}
    rng = np.random.default_rng(582)
    for ref in ("object", "gripper"):
        cuts = {}
        sel_log = {}
        for dev_split, test_split in (SPLITS, SPLITS[::-1]):
            dev = [x for x in cl if x["split"] == dev_split]
            test = [x for x in cl if x["split"] == test_split]
            for r in REPS:
                f, c, lam = select(dev, F, r, ref)
                sel_log[f"{r} (select on {dev_split})"] = dict(c=c, lam=lam, dev_F1=round(f, 4))
                for x in test:
                    res = F[(x["id"], r)][c]
                    cuts.setdefault(f"{r}-KTS", {})[x["id"]] = res[select_m(res, L, lam)][0]
            cd, ld = sel_log[f"DWT (select on {dev_split})"]["c"], sel_log[f"DWT (select on {dev_split})"]["lam"]
            kdev = {x["id"]: select_m(F[(x["id"], "DWT")][cd], L, ld) for x in dev}
            a_best = max(ALPHAS, key=lambda a: np.mean(
                [boundary_f1(asb.label_cuts(asb.abd(x["Z"]["DWT"], kdev[x["id"]], a)), x["refs"][ref]) for x in dev]))
            sel_log[f"ABD alpha (select on {dev_split})"] = a_best
            for x in test:
                k = len(cuts["DWT-KTS"][x["id"]]) + 1
                cuts.setdefault("TW-FINCH on DWT", {})[x["id"]] = asb.label_cuts(asb.tw_finch(x["Z"]["DWT"], k))
                cuts.setdefault("ABD on DWT", {})[x["id"]] = asb.label_cuts(asb.abd(x["Z"]["DWT"], k, a_best))
                cuts.setdefault("Uniform, DWT-KTS counts", {})[x["id"]] = uniform_cuts(L, k)
        for x in cl:
            res = F[(x["id"], "DWT")][2]
            cuts.setdefault("DWT-KTS, Kitchen settings", {})[x["id"]] = res[select_m(res, L, 1.8577)][0]
        ids = [x["id"] for x in cl]
        R = {x["id"]: x["refs"][ref] for x in cl}
        ours = [boundary_f1(cuts["DWT-KTS"][i], R[i]) for i in ids]
        rand = [np.mean([boundary_f1(random_cuts(L, len(cuts["DWT-KTS"][i]) + 1, rng), R[i]) for _ in range(1000)])
                for i in ids]
        table = dict(cuts)
        for name, cc in table.items():
            f1 = [boundary_f1(cc[i], R[i]) for i in ids]
            be = [asb.boundary_error(cc[i], R[i]) for i in ids]
            e, lo, hi = paired_bootstrap(ours, f1, ids) if name != "DWT-KTS" else (0.0, 0.0, 0.0)
            rows.append([ref, name, round(float(np.mean(f1)), 4), round(float(np.nanmean(be)), 2),
                         round(float(np.mean([len(cc[i]) + 1 for i in ids])), 2), round(e, 4), round(lo, 4), round(hi, 4),
                         int(sum(a > b for a, b in zip(ours, f1))), int(sum(a < b for a, b in zip(ours, f1)))])
        e, lo, hi = paired_bootstrap(ours, rand, ids)
        rows.append([ref, "Random, DWT-KTS counts (1000 draws)", round(float(np.mean(rand)), 4), "",
                     round(float(np.mean([len(cuts["DWT-KTS"][i]) + 1 for i in ids])), 2), round(e, 4), round(lo, 4), round(hi, 4), "", ""])
        store[ref] = dict(selected=sel_log, n_refs=float(np.mean([len(R[i]) for i in ids])), refs=R,
                          cuts={k: {i: list(map(int, v[i])) for i in ids} for k, v in cuts.items()})
        print(ref, "mean references per clip", store[ref]["n_refs"], flush=True)
        for r in rows:
            if r[0] == ref:
                print(f"  {r[1]:36s} F1 {r[2]:.4f}  err {r[3]}  segs {r[4]}  DWT-KTS minus {r[5]:+.4f} [{r[6]:+.4f}, {r[7]:+.4f}]  win/loss {r[8]}/{r[9]}",
                      flush=True)
    with open(RESULTS / "calvin_eval.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["reference", "method", "F1", "boundary_error_frames", "mean_segments", "DWT-KTS_minus",
                    "ci_lo", "ci_hi", "clips_DWT_higher", "clips_DWT_lower"])
        w.writerows(rows)
    json.dump(store, open(RESULTS / "calvin_clips.json", "w"))


if __name__ == "__main__":
    main()
