"""Per-frame features of the LIBERO-10 validation and test demonstrations: the 501-D wavelet descriptor and
the frozen R3M, DINOv2 and CLIP embeddings (same models and preprocessing as on Kitchen). CPU only.
Output: data/libero/<name>/<id>.npy
"""
import importlib.util
import json
import sys

import numpy as np
import torch

import pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))  # noqa: E702
from common import DATA
from wkirl.baselines import load_r3m, r3m_embed
from wkirl.descriptor import sequence_descriptor

L = DATA / "libero"


def hf(name):
    spec = importlib.util.spec_from_file_location("fe", pathlib.Path(__file__).parent / "16_foundation_embed.py")
    fe = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fe)
    proc, fwd = fe.loader(name)

    def run(fr):
        out = []
        with torch.no_grad():
            for j in range(0, len(fr), 32):
                px = proc(images=list(fr[j:j + 32]), return_tensors="pt")["pixel_values"]
                out.append(fwd(px).float().numpy())
        return np.concatenate(out)
    return run


def main(names):
    torch.set_num_threads(2)
    eps = [m for m in json.load(open(L / "manifest.json")) if m["role"] != "development"]
    for name in names:
        (L / name).mkdir(exist_ok=True)
        if name == "dwt":
            fn = sequence_descriptor
        elif name == "r3m":
            model = load_r3m(DATA / "r3m50" / "pytorch_model.bin")
            fn = lambda fr: r3m_embed(model, fr)  # noqa: E731
        else:
            fn = hf(name)
        for i, m in enumerate(eps):
            p = L / name / f"{m['id']}.npy"
            if p.exists():
                continue
            fr = np.load(L / "eps" / f"{m['id']}.npz")["frames"]
            np.save(p, np.asarray(fn(fr), np.float32))
            if i % 25 == 0:
                print(name, i, flush=True)
        print(name, "done", flush=True)


if __name__ == "__main__":
    main(sys.argv[1:] or ["dwt", "r3m", "dinov2", "clip"])
