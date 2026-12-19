"""Per-frame features of the two CALVIN recordings: the 501-D wavelet descriptor and the frozen R3M,
DINOv2 and CLIP embeddings (same models and preprocessing as on Kitchen). CPU only.
Output: data/calvin/feat_<name>_<split>.npy
"""
import numpy as np
import torch

import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))  # noqa: E702
from common import DATA
from wkirl.baselines import load_r3m, r3m_embed
from wkirl.descriptor import sequence_descriptor

C = DATA / "calvin"
SPLITS = ("training", "validation")


def embed_hf(name, frames):
    import importlib.util
    spec = importlib.util.spec_from_file_location("fe", pathlib.Path(__file__).parent / "16_foundation_embed.py")
    fe = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fe)
    proc, fwd = fe.loader(name)
    out = []
    with torch.no_grad():
        for j in range(0, len(frames), 32):
            px = proc(images=list(frames[j:j + 32]), return_tensors="pt")["pixel_values"]
            out.append(fwd(px).float().numpy())
    return np.concatenate(out)


def main():
    torch.set_num_threads(2)
    r3m = None
    for split in SPLITS:
        fr = np.load(C / f"{split}.npz")["frames"]
        jobs = {"dwt": lambda: sequence_descriptor(fr),
                "r3m": lambda: r3m_embed(r3m, fr),
                "dinov2": lambda: embed_hf("dinov2", fr),
                "clip": lambda: embed_hf("clip", fr)}
        for name, fn in jobs.items():
            p = C / f"feat_{name}_{split}.npy"
            if p.exists():
                continue
            if name == "r3m" and r3m is None:
                r3m = load_r3m(DATA / "r3m50" / "pytorch_model.bin")
            np.save(p, np.asarray(fn(), np.float32))
            print(split, name, flush=True)


if __name__ == "__main__":
    main()
