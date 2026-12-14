"""Paired bootstrap: is the difference between two detectors real or test-set noise?

Resamples test images with replacement (the same resample for both models), recomputes
AP for each, and reports the mean difference with a 95% interval. If the interval
contains 0, the test set cannot tell the two models apart. Uses the predictions cached
by scripts/evaluate.py.

    python scripts/compare.py yolo11s_ssdd yolo11s-obb_ssdd --metric aabb
"""
import argparse
import os
import pickle
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.insert(0, os.path.dirname(__file__))
from evaluate import ground_truth, gt_key  # noqa: E402
from sarvision.metrics import average_precision, iou_aabb, iou_rotated, match  # noqa: E402


def per_image(run, gt, metric):
    with open(os.path.join("outputs", "preds", run + ".pkl"), "rb") as f:
        preds = pickle.load(f)
    key = gt_key(preds)
    out = {}
    for n, g in gt.items():
        p = preds[n]
        iou = iou_aabb(p["aabb"], g[key]) if metric == "aabb" else iou_rotated(p["obb"], g["obb"])
        out[n] = (match(iou, p["conf"]), p["conf"], len(g["aabb"]))
    return out


def ap_of(per, names):
    tp = np.concatenate([per[n][0] for n in names])
    conf = np.concatenate([per[n][1] for n in names])
    ap = average_precision(tp, conf, sum(per[n][2] for n in names))
    return ap[0], ap.mean()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("a")
    ap.add_argument("b")
    ap.add_argument("--metric", choices=["aabb", "obb"], default="aabb")
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--ssdd", default=os.path.expanduser("~/datasets/SSDD/coco_style"))
    args = ap.parse_args()
    gt, subset = ground_truth(args.ssdd)
    pa, pb = per_image(args.a, gt, args.metric), per_image(args.b, gt, args.metric)
    rng = np.random.default_rng(0)
    for sub in ("all", "inshore", "offshore"):
        names = np.array(sorted(n for n in gt if sub == "all" or subset[n] == sub))
        base = np.subtract(ap_of(pb, names), ap_of(pa, names))
        diffs = []
        for _ in range(args.n):
            s = names[rng.integers(0, len(names), len(names))]
            diffs.append(np.subtract(ap_of(pb, s), ap_of(pa, s)))
        lo, hi = np.percentile(diffs, [2.5, 97.5], axis=0)
        print(f"{args.metric.upper()} {sub:8s} ({len(names)} images)  {args.b} - {args.a}:  "
              f"AP50 {base[0]:+.3f} [{lo[0]:+.3f}, {hi[0]:+.3f}]   AP50-95 {base[1]:+.3f} [{lo[1]:+.3f}, {hi[1]:+.3f}]",
              flush=True)


if __name__ == "__main__":
    main()
