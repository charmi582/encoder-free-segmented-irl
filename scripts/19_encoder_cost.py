"""CPU cost of each frame representation: parameters and time per frame (2 threads, 5 test demonstrations).

Times: the 501-D wavelet descriptor, R3M ResNet-50, DINOv2 ViT-S/14 and CLIP ViT-B/32 (image encoder),
each with its own preprocessing, batch 32, after one warm-up batch. Output: results/encoder_cost.csv
"""
import csv
import time

import numpy as np
import torch

import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))  # noqa: E702
from common import DATA, KITCHEN, RESULTS, manifest
from wkirl.baselines import load_r3m, r3m_embed
from wkirl.descriptor import sequence_descriptor


def main():
    torch.set_num_threads(2)
    from transformers import AutoImageProcessor, AutoModel, CLIPImageProcessor, CLIPModel
    eps = [np.load(KITCHEN / "eps" / f"{m['id']}.npz")["frames"] for m in manifest("test")[:5]]
    nfr = sum(len(f) for f in eps)
    r3m = load_r3m(DATA / "r3m50" / "pytorch_model.bin")
    dino = AutoModel.from_pretrained("facebook/dinov2-small").eval()
    dproc = AutoImageProcessor.from_pretrained("facebook/dinov2-small")
    clip = CLIPModel.from_pretrained("openai/clip-vit-base-patch32").eval()
    cproc = CLIPImageProcessor.from_pretrained("openai/clip-vit-base-patch32")

    def hf(model_fn, proc, frames):
        with torch.no_grad():
            for j in range(0, len(frames), 32):
                model_fn(proc(images=list(frames[j:j + 32]), return_tensors="pt")["pixel_values"])

    runs = {
        "2D-DWT descriptor (ours)": (0, lambda f: sequence_descriptor(f)),
        "R3M ResNet-50": (sum(p.numel() for p in r3m.parameters()), lambda f: r3m_embed(r3m, f)),
        "DINOv2 ViT-S/14": (sum(p.numel() for p in dino.parameters()),
                            lambda f: hf(lambda px: dino(pixel_values=px), dproc, f)),
        "CLIP ViT-B/32 image encoder": (sum(p.numel() for p in clip.vision_model.parameters()) +
                                        sum(p.numel() for p in clip.visual_projection.parameters()),
                                        lambda f: hf(lambda px: clip.visual_projection(
                                            clip.vision_model(pixel_values=px).pooler_output), cproc, f)),
    }
    rows = []
    for name, (npar, fn) in runs.items():
        fn(eps[0][:32])
        t0 = time.perf_counter()
        for f in eps:
            fn(f)
        ms = 1000 * (time.perf_counter() - t0) / nfr
        rows.append([name, round(npar / 1e6, 1), round(ms, 2)])
        print(f"{name:30s} params {npar / 1e6:6.1f} M   {ms:7.2f} ms per frame", flush=True)
    with open(RESULTS / "encoder_cost.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["representation", "parameters_M", "ms_per_frame_cpu_2threads"])
        w.writerows(rows)


if __name__ == "__main__":
    main()
