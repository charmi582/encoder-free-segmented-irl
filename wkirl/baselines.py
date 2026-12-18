"""Baselines: R3M embeddings (official ResNet-50 weights) and UVD subgoal decomposition.

UVD is re-implemented from the pseudocode in Appendix A.1 of the UVD paper (Zhang et al., 2024):
backward recursion from the last frame, L2 distance to the current goal, Nadaraya-Watson RBF
smoothing, and the latest local maximum at least `min_interval` frames before the goal.
"""
import numpy as np
from scipy.signal import argrelextrema


def load_r3m(path):
    import torch
    import torchvision
    model = torchvision.models.resnet50(weights=None)
    model.fc = torch.nn.Identity()
    sd = torch.load(path, map_location="cpu", weights_only=True)
    sd = {k[len("convnet."):]: v for k, v in sd.items() if k.startswith("convnet.")}
    missing, unexpected = model.load_state_dict(sd, strict=False)
    assert not unexpected and all(k.startswith("fc.") for k in missing), (missing, unexpected)
    return model.eval()


def r3m_embed(model, frames, batch=32):
    import torch
    import torch.nn.functional as F
    mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
    out = []
    with torch.no_grad():
        for i in range(0, len(frames), batch):
            x = torch.from_numpy(frames[i:i + batch]).permute(0, 3, 1, 2).float() / 255.0
            x = F.interpolate(x, size=(224, 224), mode="bilinear", antialias=True, align_corners=False)
            out.append(model((x - mean) / std).numpy())
    return np.concatenate(out)


def nw_smooth(y, gamma=0.08):
    t = np.arange(len(y), dtype=float)
    W = np.exp(-gamma * (t[:, None] - t[None, :]) ** 2)
    return (W @ y) / W.sum(1)


def uvd_milestones(emb, min_interval, gamma=0.08):
    emb = np.asarray(emb, float)
    cur = len(emb) - 1
    goals = [cur]
    while cur > min_interval:
        d = nw_smooth(np.linalg.norm(emb[:cur + 1] - emb[cur], axis=-1), gamma)
        ext = [e for e in argrelextrema(d, np.greater)[0] if cur - e > min_interval]
        if not ext:
            break
        cur = int(ext[-1]) - 1
        if cur < 0:
            break
        goals.append(cur)
    return goals[::-1]


def uvd_boundaries(emb, min_interval, gamma=0.08):
    """Milestone t -> boundary t + 1; the trajectory end is not a cut."""
    N = len(emb)
    return sorted({g + 1 for g in uvd_milestones(emb, min_interval, gamma) if 0 < g + 1 < N})
