"""Frozen embeddings of two further pre-trained encoders for the validation and test frames (baselines only).

  dinov2  DINOv2 ViT-S/14 (facebook/dinov2-small, about 22 M parameters, self-supervised on LVD-142M);
          the CLS token of the last layer (384-D)
  clip    CLIP ViT-B/32 image encoder (openai/clip-vit-base-patch32, about 88 M parameters,
          image-text contrastive); the projected image embedding (512-D)
Frames (128 x 128) are resized to 224 x 224 with each model's own preprocessing. CPU only.
Output: data/kitchen/<model>/<episode id>.npy
"""
import argparse

import numpy as np
import torch

import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))  # noqa: E702
from common import KITCHEN, manifest

MODELS = {"dinov2": "facebook/dinov2-small", "clip": "openai/clip-vit-base-patch32"}


def loader(name):
    from transformers import AutoImageProcessor, AutoModel, CLIPModel, CLIPImageProcessor
    if name == "clip":
        model = CLIPModel.from_pretrained(MODELS[name]).eval()
        proc = CLIPImageProcessor.from_pretrained(MODELS[name])
        fwd = lambda px: model.visual_projection(model.vision_model(pixel_values=px).pooler_output)
    else:
        model = AutoModel.from_pretrained(MODELS[name]).eval()
        proc = AutoImageProcessor.from_pretrained(MODELS[name])
        fwd = lambda px: model(pixel_values=px).last_hidden_state[:, 0]
    return proc, fwd


def main(names):
    torch.set_num_threads(2)
    eps = manifest("test") + manifest("validation")
    for name in names:
        proc, fwd = loader(name)
        out = KITCHEN / name
        out.mkdir(exist_ok=True)
        for i, m in enumerate(eps):
            p = out / f"{m['id']}.npy"
            if p.exists():
                continue
            fr = np.load(KITCHEN / "eps" / f"{m['id']}.npz")["frames"]
            embs = []
            with torch.no_grad():
                for j in range(0, len(fr), 32):
                    px = proc(images=list(fr[j:j + 32]), return_tensors="pt")["pixel_values"]
                    embs.append(fwd(px).float().numpy())
            np.save(p, np.concatenate(embs).astype(np.float32))
            if i % 20 == 0:
                print(name, i, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("models", nargs="*", default=list(MODELS))
    main(ap.parse_args().models)
