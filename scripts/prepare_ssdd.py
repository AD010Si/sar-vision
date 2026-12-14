"""Convert SSDD (COCO release) to YOLO detect + OBB datasets and check the result.

    python scripts/prepare_ssdd.py --ssdd ~/datasets/SSDD/coco_style --out data/ssdd
"""
import argparse
import glob
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from sarvision.ssdd import convert, load_split, polygon_to_obb  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ssdd", default=os.path.expanduser("~/datasets/SSDD/coco_style"))
    ap.add_argument("--out", default="data/ssdd")
    args = ap.parse_args()

    counts = convert(args.ssdd, args.out)
    for split, (n_img, n_box) in counts.items():
        print(f"{split:5s} {n_img:4d} images {n_box:5d} ships")

    # checks: every image has a label file; polygon extents agree with the official boxes
    for kind in ("det", "obb"):
        for split in counts:
            imgs = glob.glob(os.path.join(args.out, kind, "images", split, "*.jpg"))
            labs = glob.glob(os.path.join(args.out, kind, "labels", split, "*.txt"))
            assert len(imgs) == len(labs) == counts[split][0], (kind, split)
    worst, n_clipped = 0.0, 0
    for name in ("train", "test"):
        for c in load_split(os.path.join(args.ssdd, "annotations", name + ".json")):
            for b, p in zip(c.boxes, c.polygons):
                ext = [p[:, 0].min(), p[:, 1].min(), p[:, 0].max() - p[:, 0].min(), p[:, 1].max() - p[:, 1].min()]
                worst = max(worst, float(np.abs(np.subtract(ext, b)).max()))
                corners = polygon_to_obb(p)[0]
                n_clipped += int(((corners < -0.5) | (corners > [c.width + 0.5, c.height + 0.5])).any())
    print(f"max |polygon extent - official box| = {worst:.2f} px; "
          f"oriented boxes with a corner outside the image (clipped): {n_clipped}")


if __name__ == "__main__":
    main()
