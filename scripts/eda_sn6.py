"""SpaceNet 6 figure: SAR (false colour HH/VV/HV), optical and building outlines on one tile,
plus whole-dataset statistics from meta.csv.

    python scripts/eda_sn6.py --data data/sn6_sample --tile 2317
"""
import argparse
import os
import sys

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from sarvision.sn6 import touching_border  # noqa: E402

INK, INK2 = "#1f1f1f", "#6b6b6b"


def outlines(inst):
    k = np.ones((3, 3), np.uint8)
    lab = inst.astype(np.float32)
    return (inst > 0) & ((cv2.dilate(lab, k) != lab) | (cv2.erode(lab, k) != lab))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/sn6_sample")
    ap.add_argument("--tile", type=int, default=2317)
    ap.add_argument("--out", default="docs/figures/sn6_tile.png")
    args = ap.parse_args()
    meta = pd.read_csv(os.path.join(args.data, "meta.csv"))
    sar = np.load(os.path.join(args.data, "sar.npy"), mmap_mode="r")
    rgb = np.load(os.path.join(args.data, "rgb.npy"), mmap_mode="r")
    inst = np.load(os.path.join(args.data, "inst.npy"), mmap_mode="r")
    m = meta[meta.tile == args.tile].iloc[0]
    i = int(m.idx)
    s = sar[i].astype(np.float32)
    # false colour: R = HH, G = VV, B = HV, each stretched over its valid 2-98th percentile
    fc = []
    for b in (0, 3, 1):
        v = s[b][s[b] > 0]
        lo, hi = np.percentile(v, [2, 98])
        fc.append(np.clip((s[b] - lo) / (hi - lo), 0, 1))
    fc = np.stack(fc, -1)
    opt = rgb[i].transpose(1, 2, 0)
    ins = np.asarray(inst[i])
    edge, wall = outlines(ins), touching_border(ins)
    over = opt.copy()
    over[edge] = (255, 255, 255)
    over[wall] = (244, 114, 48)
    fig, axs = plt.subplots(1, 3, figsize=(14, 4.9), dpi=130)
    for ax, im, t in zip(axs, (fc, opt, over), ("SAR (HH, VV, HV as red, green, blue)", "optical (pansharpened RGB)",
                                                 f"{ins.max()} building footprints; orange: walls between touching buildings")):
        ax.imshow(im)
        ax.set_title(t, loc="left", color=INK, fontsize=9.5)
        ax.axis("off")
    rot = " (rotated 180° so the radar looks from the same side as other tiles)" if m.rotated else ""
    fig.text(0.01, 0.01, f"SpaceNet 6 tile {args.tile}, 450 m × 450 m at 0.88 m/px{rot}. Black: outside the radar swath.",
             color=INK2, fontsize=8)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(args.out, facecolor="white", bbox_inches="tight", pad_inches=0.1)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
