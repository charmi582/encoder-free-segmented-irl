"""Download the FrankaKitchen demonstrations (UVD release on Hugging Face) and the R3M ResNet-50 weights.

Kitchen archive: huggingface.co/datasets/zcczhang/UVD, franka_kitchen_demos.zip (10.9 GB),
verified against the published LFS SHA-256. R3M: huggingface.co/surajnair/r3m-50.
Downloads resume from a .partial file.
"""
import hashlib
import urllib.request

import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))  # noqa: E702
from common import DATA, KITCHEN

KITCHEN_URL = "https://huggingface.co/datasets/zcczhang/UVD/resolve/main/franka_kitchen_demos.zip"
KITCHEN_SIZE = 10942218518
KITCHEN_SHA = "5db4a06ddaca6e3cda9905c27e5862f44ee3cffe5c5fec06b7ddcfbfee8352b7"
R3M_URL = "https://huggingface.co/surajnair/r3m-50/resolve/main/pytorch_model.bin"
R3M_SIZE = 94352925


def fetch(url, path, size):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and path.stat().st_size == size:
        return
    part = path.with_suffix(path.suffix + ".partial")
    offset = part.stat().st_size if part.exists() else 0
    req = urllib.request.Request(url, headers={"Range": f"bytes={offset}-"})
    with urllib.request.urlopen(req, timeout=120) as r, part.open("ab" if offset else "wb") as f:
        if offset and r.status != 206:
            raise RuntimeError("server ignored the resume range; delete the .partial file and retry")
        while chunk := r.read(8 << 20):
            f.write(chunk)
    if part.stat().st_size != size:
        raise RuntimeError(f"incomplete download: {path}")
    part.replace(path)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(8 << 20):
            h.update(chunk)
    return h.hexdigest()


if __name__ == "__main__":
    fetch(R3M_URL, DATA / "r3m50" / "pytorch_model.bin", R3M_SIZE)
    z = KITCHEN / "franka_kitchen_demos.zip"
    fetch(KITCHEN_URL, z, KITCHEN_SIZE)
    if sha256(z) != KITCHEN_SHA:
        raise RuntimeError("Kitchen archive SHA-256 mismatch")
    print("downloads verified")
