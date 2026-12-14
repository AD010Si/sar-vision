"""SSDD (SAR Ship Detection Dataset) -> YOLO labels, axis-aligned and oriented.

Uses the official BBox_RBox_PSeg_SSDD COCO release: 1,160 Sentinel-1, RadarSat-2 and
TerraSAR-X chips (928 train / 232 test, test split into 46 inshore + 186 offshore),
one class, every ship outlined by a polygon.

Two label sets are written from the same polygons:
- det: axis-aligned boxes  "cls cx cy w h"                (normalised)
- obb: oriented boxes      "cls x1 y1 x2 y2 x3 y3 x4 y4"  (normalised corners), the
       minimum-area rectangle around each ship polygon (cv2.minAreaRect).
Ships are long and thin and often moored side by side at an angle, so an
axis-aligned box around one ship can cover most of its neighbour.
"""
import json
import os
import random
from dataclasses import dataclass, field

import cv2
import numpy as np

CLASSES = ["ship"]


@dataclass
class Chip:
    file_name: str
    width: int
    height: int
    boxes: list = field(default_factory=list)      # COCO [x, y, w, h]
    polygons: list = field(default_factory=list)   # (K, 2) float arrays, pixels


def load_split(ann_path):
    with open(ann_path) as f:
        d = json.load(f)
    chips = {i["id"]: Chip(i["file_name"], i["width"], i["height"]) for i in d["images"]}
    for a in d["annotations"]:
        c = chips[a["image_id"]]
        c.boxes.append(a["bbox"])
        seg = a["segmentation"][0] if isinstance(a["segmentation"][0], list) else a["segmentation"]
        c.polygons.append(np.asarray(seg, float).reshape(-1, 2))
    return sorted(chips.values(), key=lambda c: c.file_name)


def polygon_to_obb(poly):
    """Minimum-area rectangle around a polygon: (4, 2) corners and (w, h, angle in degrees)."""
    rect = cv2.minAreaRect(poly.astype(np.float32))
    return cv2.boxPoints(rect).astype(float), rect[1], rect[2]


def det_line(box, w, h):
    x, y, bw, bh = box
    x1, y1 = max(x, 0), max(y, 0)
    x2, y2 = min(x + bw, w), min(y + bh, h)
    return f"0 {(x1 + x2) / 2 / w:.6f} {(y1 + y2) / 2 / h:.6f} {(x2 - x1) / w:.6f} {(y2 - y1) / h:.6f}"


def obb_line(corners, w, h):
    c = np.clip(corners / [w, h], 0, 1)
    return "0 " + " ".join(f"{v:.6f}" for v in c.ravel())


def _link(src, dst):
    if not os.path.lexists(dst):
        os.symlink(os.path.abspath(src), dst)


def convert(root, out, val_frac=0.1, seed=0):
    """Write out/{det,obb}/{images,labels}/{train,val,test}, subset lists and data YAMLs.

    root: the extracted coco_style folder. Images are symlinked, not copied.
    The validation split is a seeded random 10% of the official train split; the
    official test split is never used for training or model selection.
    """
    train = load_split(os.path.join(root, "annotations", "train.json"))
    test = load_split(os.path.join(root, "annotations", "test.json"))
    rng = random.Random(seed)
    idx = list(range(len(train)))
    rng.shuffle(idx)
    n_val = round(len(train) * val_frac)
    val_set = set(idx[:n_val])
    splits = {"train": [c for i, c in enumerate(train) if i not in val_set],
              "val": [c for i, c in enumerate(train) if i in val_set],
              "test": test}
    counts = {}
    for kind in ("det", "obb"):
        for split, chips in splits.items():
            img_dir = os.path.join(out, kind, "images", split)
            lab_dir = os.path.join(out, kind, "labels", split)
            os.makedirs(img_dir, exist_ok=True)
            os.makedirs(lab_dir, exist_ok=True)
            src_split = "train" if split in ("train", "val") else "test"
            for c in chips:
                _link(os.path.join(root, "images", src_split, c.file_name), os.path.join(img_dir, c.file_name))
                if kind == "det":
                    lines = [det_line(b, c.width, c.height) for b in c.boxes]
                else:
                    lines = [obb_line(polygon_to_obb(p)[0], c.width, c.height) for p in c.polygons]
                with open(os.path.join(lab_dir, os.path.splitext(c.file_name)[0] + ".txt"), "w") as f:
                    f.write("\n".join(lines) + ("\n" if lines else ""))
            counts[split] = (len(chips), sum(len(c.boxes) for c in chips))
        for sub in ("test_inshore", "test_offshore"):  # image lists for per-scene evaluation
            names = [c.file_name for c in load_split(os.path.join(root, "annotations", sub + ".json"))]
            with open(os.path.join(out, kind, sub + ".txt"), "w") as f:
                f.write("\n".join(os.path.abspath(os.path.join(out, kind, "images", "test", n)) for n in names) + "\n")
        with open(os.path.join(out, kind, "data.yaml"), "w") as f:
            f.write(f"path: {os.path.abspath(os.path.join(out, kind))}\ntrain: images/train\nval: images/val\n"
                    f"test: images/test\nnames:\n  0: ship\n")
    return counts
