"""Decode validation and test episodes, resize frames to 128x128 and extract reference cuts.

Split: within each task group, members ranked by SHA256('582:' + member path);
floor(60%) development / floor(80%) validation / remainder test -> 300 / 100 / 113 demos.
Reference cut: t + 1 for each action t at which completed_tasks increases (t + 1 < N).
Pickles are loaded with an allow-list unpickler (numpy arrays and basic containers only).
"""
import collections
import hashlib
import io
import json
import pickle
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image

import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))  # noqa: E702
from common import KITCHEN


class RestrictedReader(pickle.Unpickler):
    ALLOWED = {
        ("numpy.core.multiarray", "_reconstruct"): np._core.multiarray._reconstruct,
        ("numpy.core.multiarray", "scalar"): np._core.multiarray.scalar,
        ("numpy", "ndarray"): np.ndarray,
        ("numpy", "dtype"): np.dtype,
        ("collections", "defaultdict"): collections.defaultdict,
        ("builtins", "list"): list,
    }

    def find_class(self, module, name):
        if (module, name) not in self.ALLOWED:
            raise ValueError(f"unexpected pickle class {module}.{name}")
        return self.ALLOWED[module, name]


def main():
    out = KITCHEN / "eps"
    out.mkdir(parents=True, exist_ok=True)
    man = []
    with zipfile.ZipFile(KITCHEN / "franka_kitchen_demos.zip") as A:
        names = sorted(n for n in A.namelist() if n.endswith(".pkl") and "/raw_data/" not in n)
        groups = collections.defaultdict(list)
        for n in names:
            groups[str(Path(n).parent)].append(n)
        roles = {}
        for members in groups.values():
            order = sorted(members, key=lambda n: hashlib.sha256(("582:" + n).encode()).hexdigest())
            a, b = int(0.6 * len(order)), int(0.8 * len(order))
            for i, n in enumerate(order):
                roles[n] = "development" if i < a else ("validation" if i < b else "test")
        for n in names:
            if roles[n] == "development":
                continue
            d = RestrictedReader(io.BytesIO(A.read(n))).load()
            N = len(d["actions"])
            rgb = np.asarray(d["obs_full"]["rgb"])
            comp = np.asarray(d["completed_tasks"], dtype=np.int64)
            tasks = d["reset_kwargs"]["task_elements"]
            steps = np.flatnonzero(np.diff(np.r_[0, comp]) > 0)
            refs = [int(t + 1) for t in steps if t + 1 < N and comp[t] < len(tasks)]
            frames = np.stack([np.asarray(Image.fromarray(f).resize((128, 128), Image.Resampling.BILINEAR))
                               for f in rgb[:-1]])
            eid = "k" + hashlib.sha256(n.encode()).hexdigest()[:10]
            np.savez(out / f"{eid}.npz", frames=frames)
            man.append(dict(id=eid, member=n, group=str(Path(n).parent), role=roles[n], N=N,
                            refs=refs, tasks=list(tasks), final_completed=int(comp[-1])))
    json.dump(man, open(out / "manifest.json", "w"))
    for r in ("validation", "test"):
        s = [m for m in man if m["role"] == r]
        print(r, len(s), "episodes;", collections.Counter(len(m["refs"]) for m in s), "reference cuts per episode")


if __name__ == "__main__":
    main()
