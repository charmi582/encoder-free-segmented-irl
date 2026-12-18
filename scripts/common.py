import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
DATA = Path(os.environ.get("WKIRL_DATA", ROOT / "data"))
KITCHEN = DATA / "kitchen"
RESULTS = ROOT / "results"
RESULTS.mkdir(exist_ok=True)
SELECTED = ROOT / "configs" / "selected.json"


def manifest(role=None):
    m = json.load(open(KITCHEN / "eps" / "manifest.json"))
    return [e for e in m if role is None or e["role"] == role]


def load_desc(eid, key="full"):
    import numpy as np
    return np.load(KITCHEN / "desc" / f"{eid}.npz")[key].astype(np.float64)


def load_selected():
    return json.load(open(SELECTED))
