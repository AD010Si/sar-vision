"""(Re)write the train/val/test split column of meta.csv without re-downloading tiles.

    python scripts/split_sn6.py --data /tmp/sn6
"""
import argparse
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from sarvision.sn6 import geo_split  # noqa: E402


def split_meta(path, val_frac=0.1, test_frac=0.2):
    meta = pd.read_csv(path)
    meta["split"] = geo_split(meta.minx, meta.maxx, val_frac, test_frac)
    meta.to_csv(path, index=False)
    for s in ("train", "val", "test", "drop"):
        sel = meta[meta.split == s]
        x = ((sel.minx + sel.maxx) / 2)
        span = f"centres {x.min():.0f}-{x.max():.0f} m" if len(sel) else ""
        print(f"{s:5s} {len(sel):5d} tiles, {sel.buildings.sum():6d} building instances  {span}", flush=True)
    return meta


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--val-frac", type=float, default=0.1)
    ap.add_argument("--test-frac", type=float, default=0.2)
    a = ap.parse_args()
    split_meta(os.path.join(a.data, "meta.csv"), a.val_frac, a.test_frac)
