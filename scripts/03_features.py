"""Per-frame features for validation and test episodes: wavelet descriptor (501-D),
raw pixels (16x16x3) and HOG (gray, 16-px cells), the last two for the feature ablation."""
import numpy as np
from PIL import Image
from skimage.feature import hog

import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))  # noqa: E702
from common import KITCHEN, manifest
from wkirl.descriptor import sequence_descriptor


def main():
    out = KITCHEN / "desc"
    out.mkdir(exist_ok=True)
    eps = manifest("validation") + manifest("test")
    for i, m in enumerate(eps):
        p = out / f"{m['id']}.npz"
        if p.exists():
            continue
        fr = np.load(KITCHEN / "eps" / f"{m['id']}.npz")["frames"]
        raw = np.stack([np.asarray(Image.fromarray(f).resize((16, 16), Image.Resampling.BILINEAR),
                                   np.float32).ravel() / 255 for f in fr])
        hg = np.stack([hog(f.mean(-1), orientations=9, pixels_per_cell=(16, 16), cells_per_block=(2, 2))
                       for f in fr]).astype(np.float32)
        np.savez(p, full=sequence_descriptor(fr), raw=raw, hog=hg)
        if i % 20 == 0:
            print(i, "/", len(eps), flush=True)


if __name__ == "__main__":
    main()
