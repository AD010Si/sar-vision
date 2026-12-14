"""M2 figure (ordinary vs rotated predictions on a crowded port) and heading/length accuracy.

    python scripts/m2_figures.py
"""
import os
import pickle
import sys

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.insert(0, os.path.dirname(__file__))
from evaluate import ground_truth  # noqa: E402
from sarvision.metrics import iou_rotated  # noqa: E402

INK, INK2 = "#1f1f1f", "#6b6b6b"
GT_C, DET_C, OBB_C = "#ffffff", "#257de0", "#f47230"
SSDD = os.path.expanduser("~/datasets/SSDD/coco_style")


def load(run):
    with open(os.path.join("outputs", "preds", run + ".pkl"), "rb") as f:
        return pickle.load(f)


def long_axis(corners):
    """Heading (degrees, 0-180) and length of a rectangle's long side."""
    e1, e2 = corners[1] - corners[0], corners[2] - corners[1]
    e = e1 if np.linalg.norm(e1) >= np.linalg.norm(e2) else e2
    return np.degrees(np.arctan2(e[1], e[0])) % 180, np.linalg.norm(e), min(np.linalg.norm(e1), np.linalg.norm(e2))


def main():
    gt, subset = ground_truth(SSDD)
    det, obb = load("yolo11s_ssdd"), load("yolo11s-obb_ssdd")

    # heading and length accuracy of matched rotated predictions (conf >= 0.25, rotated IoU >= 0.5)
    ang, rel_len, aspects = [], [], []
    for n, g in gt.items():
        p = obb[n]
        keep = p["conf"] >= 0.25
        if not keep.any() or len(g["obb"]) == 0:
            continue
        iou = iou_rotated(p["obb"][keep], g["obb"])
        for j in range(len(g["obb"])):
            i = int(np.argmax(iou[:, j]))
            if iou[i, j] >= 0.5:
                a_p, l_p, _ = long_axis(p["obb"][keep][i])
                a_g, l_g, s_g = long_axis(g["obb"][j])
                d = abs(a_p - a_g) % 180
                ang.append(min(d, 180 - d))
                rel_len.append(abs(l_p - l_g) / l_g)
                aspects.append(l_g / max(s_g, 1e-6))
    ang, rel_len, aspects = map(np.array, (ang, rel_len, aspects))
    elong = aspects >= 3
    print(f"matched ships: {len(ang)}; heading error median {np.median(ang):.1f} deg, p90 {np.percentile(ang, 90):.1f} deg; "
          f"ships >= 3:1 long: median {np.median(ang[elong]):.1f} deg (n={elong.sum()}); "
          f"length error median {100 * np.median(rel_len):.1f}%")

    # figure: the most crowded inshore image
    name = max((n for n in gt if subset[n] == "inshore"), key=lambda n: (gt[n]["crowded"].sum(), len(gt[n]["aabb"])))
    img = cv2.imread(os.path.join(SSDD, "images", "test", name), cv2.IMREAD_GRAYSCALE)
    fig, axs = plt.subplots(1, 3, figsize=(14, 4.4), dpi=130)
    titles = ["ground truth (rotated)", "axis-aligned model", "rotated-box model"]
    for ax, t in zip(axs, titles):
        ax.imshow(img, cmap="gray")
        ax.set_title(t, loc="left", color=INK, fontsize=10)
        ax.axis("off")
    for c in gt[name]["obb"]:
        axs[0].add_patch(plt.Polygon(c, fill=False, edgecolor=OBB_C, linewidth=1.2))
    d = det[name]
    for b in d["aabb"][d["conf"] >= 0.25]:
        axs[1].add_patch(plt.Rectangle(b[:2], b[2] - b[0], b[3] - b[1], fill=False, edgecolor=DET_C, linewidth=1.2))
    o = obb[name]
    for c in o["obb"][o["conf"] >= 0.25]:
        axs[2].add_patch(plt.Polygon(c, fill=False, edgecolor=OBB_C, linewidth=1.2))
    fig.text(0.01, 0.01, f"SSDD test image {name} (inshore, {len(gt[name]['aabb'])} ships); predictions at confidence ≥ 0.25",
             color=INK2, fontsize=8)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig("docs/figures/ssdd_m2_port.png", facecolor="white", bbox_inches="tight", pad_inches=0.1)
    print("wrote docs/figures/ssdd_m2_port.png from", name)


if __name__ == "__main__":
    main()
