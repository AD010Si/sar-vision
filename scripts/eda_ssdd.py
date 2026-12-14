"""Figures and numbers describing SSDD (docs/figures/ssdd_*.png).

    python scripts/eda_ssdd.py --ssdd ~/datasets/SSDD/coco_style
"""
import argparse
import os
import sys

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from sarvision.speckle import enl, estimate_cu, lee_filter  # noqa: E402
from sarvision.ssdd import load_split, polygon_to_obb  # noqa: E402

INK, INK2, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"
C1, C2 = "#257de0", "#f47230"  # validated categorical pair (slots 1, 2)


def style(ax):
    ax.grid(True, color=GRID, linewidth=0.8, zorder=0)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=INK2, length=0)


def poly_iou(a, b):
    inter, _ = cv2.intersectConvexConvex(a.astype(np.float32), b.astype(np.float32))
    ua = cv2.contourArea(a.astype(np.float32)) + cv2.contourArea(b.astype(np.float32)) - inter
    return inter / ua if ua > 0 else 0.0


def box_corners(b):
    x, y, w, h = b
    return np.array([[x, y], [x + w, y], [x + w, y + h], [x, y + h]], float)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ssdd", default=os.path.expanduser("~/datasets/SSDD/coco_style"))
    ap.add_argument("--out", default="docs/figures")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    A = lambda n: os.path.join(args.ssdd, "annotations", n + ".json")  # noqa: E731
    groups = {"train": load_split(A("train")), "inshore (test)": load_split(A("test_inshore")),
              "offshore (test)": load_split(A("test_offshore"))}
    inshore_names = {c.file_name for c in groups["inshore (test)"]}

    # --- per-ship geometry
    rows = []
    for g, chips in groups.items():
        for c in chips:
            for b, p in zip(c.boxes, c.polygons):
                corners, (w, h), _ = polygon_to_obb(p)
                long, short = max(w, h), max(min(w, h), 1e-6)
                rows.append((g, np.sqrt(b[2] * b[3]), long / short, (w * h) / max(b[2] * b[3], 1e-6)))
    size = np.array([r[1] for r in rows])
    aspect = np.array([r[2] for r in rows])
    fill = np.array([r[3] for r in rows])
    print(f"ships: {len(rows)}; box size sqrt(w*h): median {np.median(size):.1f} px, "
          f"<16 px {np.mean(size < 16):.0%}, <32 px {np.mean(size < 32):.0%}")
    print(f"aspect ratio (long/short side of rotated box): median {np.median(aspect):.1f}, >3: {np.mean(aspect > 3):.0%}")
    print(f"rotated-box area / axis-aligned-box area: median {np.median(fill):.2f} "
          f"(i.e. {1 - np.median(fill):.0%} of a typical axis-aligned box is not ship-box)")

    # --- crowding: pairs of ships in the same image whose boxes overlap
    for g in ("inshore (test)", "offshore (test)", "train"):
        hb = ob = pairs = 0
        for c in groups[g]:
            for i in range(len(c.boxes)):
                for j in range(i + 1, len(c.boxes)):
                    pairs += 1
                    hb += poly_iou(box_corners(c.boxes[i]), box_corners(c.boxes[j])) > 0.1
                    ob += poly_iou(polygon_to_obb(c.polygons[i])[0], polygon_to_obb(c.polygons[j])[0]) > 0.1
        per = np.mean([len(c.boxes) for c in groups[g]])
        print(f"{g:16s} ships/image {per:.1f}; ship pairs overlapping (IoU>0.1): axis-aligned {hb}, rotated {ob}")

    # --- figure 1: geometry
    fig, axs = plt.subplots(1, 3, figsize=(12, 3.4), dpi=130)
    axs[0].hist(size, bins=np.arange(0, 140, 4), color=C1, edgecolor="white", linewidth=0.5, zorder=2)
    axs[0].set_xlabel("ship box size √(w·h), px", color=INK2)
    axs[0].set_title("Most ships are small", loc="left", color=INK, fontsize=10)
    axs[1].hist(np.clip(aspect, 0, 12), bins=np.arange(1, 12.5, 0.5), color=C1, edgecolor="white", linewidth=0.5, zorder=2)
    axs[1].set_xlabel("rotated box long / short side (clipped at 12)", color=INK2)
    axs[1].set_title("Ships are long and thin", loc="left", color=INK, fontsize=10)
    axs[2].hist(fill, bins=np.linspace(0, 1, 26), color=C2, edgecolor="white", linewidth=0.5, zorder=2)
    axs[2].set_xlabel("rotated-box area / axis-aligned-box area", color=INK2)
    axs[2].set_title("Tilted ships waste axis-aligned box area", loc="left", color=INK, fontsize=10)
    for ax in axs:
        style(ax)
        ax.set_ylabel("ships", color=INK2)
    fig.tight_layout()
    fig.savefig(os.path.join(args.out, "ssdd_geometry.png"), facecolor="white")

    # --- figure 2: examples with both box types
    picks = [c for c in groups["inshore (test)"] if len(c.boxes) >= 4][:2] + \
            [c for c in groups["offshore (test)"] if len(c.boxes) >= 2][:2]
    fig, axs = plt.subplots(1, 4, figsize=(14, 3.8), dpi=130)
    for ax, c in zip(axs, picks):
        img = cv2.imread(os.path.join(args.ssdd, "images", "test", c.file_name), cv2.IMREAD_GRAYSCALE)
        ax.imshow(img, cmap="gray")
        for b, p in zip(c.boxes, c.polygons):
            ax.add_patch(plt.Rectangle(b[:2], b[2], b[3], fill=False, edgecolor=C1, linewidth=1))
            ax.add_patch(plt.Polygon(polygon_to_obb(p)[0], fill=False, edgecolor=C2, linewidth=1.2))
        ax.set_title(("inshore" if c.file_name in inshore_names else "offshore") + f" · {len(c.boxes)} ships",
                     loc="left", color=INK, fontsize=10)
        ax.axis("off")
    axs[0].plot([], [], color=C1, label="axis-aligned box")
    axs[0].plot([], [], color=C2, label="rotated box")
    fig.legend(loc="lower center", ncol=2, frameon=False, labelcolor=INK)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(os.path.join(args.out, "ssdd_examples.png"), facecolor="white")

    # --- speckle: Lee filter on an offshore chip, ENL of a sea patch, target-to-clutter contrast
    c = groups["offshore (test)"][3]
    img = cv2.imread(os.path.join(args.ssdd, "images", "test", c.file_name), cv2.IMREAD_GRAYSCALE)
    mask = np.zeros_like(img, np.uint8)
    for p in c.polygons:
        cv2.fillPoly(mask, [np.round(p).astype(np.int32)], 1)
    sea = cv2.erode((1 - mask).astype(np.uint8), np.ones((15, 15), np.uint8)).astype(bool) & (img > 0)
    filt = lee_filter(img, 7)
    print(f"Lee filter on {c.file_name}: speckle Cu {estimate_cu(img):.2f}; sea ENL {enl(img[sea]):.1f} -> "
          f"{enl(filt[sea]):.1f}; ship/sea mean ratio {img[mask == 1].mean() / img[sea].mean():.1f} -> "
          f"{filt[mask == 1].mean() / filt[sea].mean():.1f}")
    fig, axs = plt.subplots(1, 2, figsize=(9, 3.6), dpi=130)
    for ax, im, t in zip(axs, (img, filt), ("original: speckle", "Lee filter 7×7: sea smoothed, ship edges kept")):
        ax.imshow(im, cmap="gray", vmin=0, vmax=255)
        ax.set_title(t, loc="left", color=INK, fontsize=10)
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(os.path.join(args.out, "ssdd_speckle.png"), facecolor="white")

    # contrast: ship vs surrounding (2-12 px ring) per chip, inshore vs offshore
    for g in ("inshore (test)", "offshore (test)"):
        ratios = []
        for c in groups[g]:
            img = cv2.imread(os.path.join(args.ssdd, "images", "test", c.file_name), cv2.IMREAD_GRAYSCALE).astype(float)
            m = np.zeros(img.shape, np.uint8)
            for p in c.polygons:
                cv2.fillPoly(m, [np.round(p).astype(np.int32)], 1)
            ring = cv2.dilate(m, np.ones((25, 25), np.uint8)).astype(bool) & ~cv2.dilate(m, np.ones((5, 5), np.uint8)).astype(bool)
            if ring.any():
                ratios.append(img[m == 1].mean() / max(img[ring].mean(), 1))
        print(f"{g:16s} ship / surroundings brightness ratio: median {np.median(ratios):.1f}")
    print("figures written to", args.out)


if __name__ == "__main__":
    main()
