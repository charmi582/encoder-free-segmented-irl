"""Second benchmark: LIBERO-10 (LIBERO-Long; Liu et al., NeurIPS 2023 Datasets and Benchmarks).

Source: per-frame logical-state annotations released at https://huggingface.co/datasets/Hoshipu/libero-logic
(datasets/libero_10, 10 tasks, 497 demonstrations). Each file is downloaded, read and deleted again.

Split (fixed before any result was seen, as for Kitchen): within each task, demonstrations are ranked by
SHA256("582:" + file name + "/" + demo key) and split 60 / 20 / 20 (development / validation / test).
Reference cuts: the frames at which the annotated logical state changes (an object-state or grasp predicate
turns true or false), i.e. the transitions between the annotated action phases. The final change, which
completes the last phase, is excluded, as on Kitchen. Changes closer than 5 frames are merged.
Frames: third-person camera (agentview_rgb, 128 x 128).
Output: data/libero/eps/<id>.npz (frames, validation and test only) and data/libero/manifest.json
"""
import hashlib
import json
import subprocess

import h5py
import numpy as np

import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))  # noqa: E702
from common import DATA

L = DATA / "libero"
URL = "https://huggingface.co/datasets/Hoshipu/libero-logic/resolve/main/datasets/libero_10/"
TASKS = [
    "KITCHEN_SCENE3_turn_on_the_stove_and_put_the_moka_pot_on_it",
    "KITCHEN_SCENE4_put_the_black_bowl_in_the_bottom_drawer_of_the_cabinet_and_close_it",
    "KITCHEN_SCENE6_put_the_yellow_and_white_mug_in_the_microwave_and_close_it",
    "KITCHEN_SCENE8_put_both_moka_pots_on_the_stove",
    "LIVING_ROOM_SCENE1_put_both_the_alphabet_soup_and_the_cream_cheese_box_in_the_basket",
    "LIVING_ROOM_SCENE2_put_both_the_alphabet_soup_and_the_tomato_sauce_in_the_basket",
    "LIVING_ROOM_SCENE2_put_both_the_cream_cheese_box_and_the_butter_in_the_basket",
    "LIVING_ROOM_SCENE5_put_the_white_mug_on_the_left_plate_and_put_the_yellow_and_white_mug_on_the_right_plate",
    "LIVING_ROOM_SCENE6_put_the_white_mug_on_the_plate_and_put_the_chocolate_pudding_to_the_right_of_the_plate",
    "STUDY_SCENE1_pick_up_the_book_and_place_it_in_the_back_compartment_of_the_caddy",
]


def _str(x):
    return x.decode() if isinstance(x, bytes) else str(x)


def reference_cuts(states):
    S = [frozenset(map(tuple, json.loads(_str(s)))) for s in states]
    ch = [i for i in range(1, len(S)) if S[i] != S[i - 1]]
    ch = ch[:-1]  # the last change completes the final phase
    out = []
    for c in ch:
        if out and c - out[-1] < 5:
            out[-1] = c
        else:
            out.append(c)
    return out


def main():
    (L / "eps").mkdir(parents=True, exist_ok=True)
    (L / "raw").mkdir(exist_ok=True)
    man = []
    for g, task in enumerate(TASKS):
        fn = f"{task}_demo.hdf5"
        p = L / "raw" / fn
        if not p.exists():
            subprocess.run(["curl", "-sSL", "--fail", "-o", str(p), URL + fn], check=True)
        with h5py.File(p, "r") as f:
            d = f["data"]
            keys = sorted(d.keys(), key=lambda k: hashlib.sha256(f"582:{fn}/{k}".encode()).hexdigest())
            n = len(keys)
            n_dev, n_val = int(0.6 * n), int(0.2 * n)
            for r, k in enumerate(keys):
                role = "development" if r < n_dev else "validation" if r < n_dev + n_val else "test"
                e = d[k]
                refs = reference_cuts(e["logical_states"][:])
                eid = f"libero{g:02d}_{k}"
                N = int(e["actions"].shape[0])
                man.append(dict(id=eid, group=task, role=role, N=N, refs=refs))
                if role != "development":
                    np.savez_compressed(L / "eps" / f"{eid}.npz", frames=e["obs/agentview_rgb"][:])
        p.unlink()
        print(task, n, "demos", flush=True)
    json.dump(man, open(L / "manifest.json", "w"))


if __name__ == "__main__":
    main()
