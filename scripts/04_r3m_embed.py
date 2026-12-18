"""R3M (ResNet-50, frozen) embeddings for the test episodes; used by the R3M-KTS and UVD baselines."""
import numpy as np
import torch

import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))  # noqa: E702
from common import DATA, KITCHEN, manifest
from wkirl.baselines import load_r3m, r3m_embed


def main():
    torch.set_num_threads(max(1, torch.get_num_threads()))
    out = KITCHEN / "r3m"
    out.mkdir(exist_ok=True)
    model = load_r3m(DATA / "r3m50" / "pytorch_model.bin")
    for i, m in enumerate(manifest("test")):
        p = out / f"{m['id']}.npy"
        if p.exists():
            continue
        fr = np.load(KITCHEN / "eps" / f"{m['id']}.npz")["frames"]
        np.save(p, r3m_embed(model, fr).astype(np.float32))
        if i % 10 == 0:
            print(i, flush=True)


if __name__ == "__main__":
    main()
