"""Evaluate SSDD ship detectors on equal terms (axis-aligned and rotated models alike).

For every model and test subset (all / inshore / offshore):
- AABB AP50, AP50-95: every model scored with axis-aligned boxes. A rotated
  prediction is replaced by the axis-aligned box that encloses it and compared with
  the box enclosing the rotated ground truth (the labels that model learned); an
  axis-aligned model is compared with the official boxes (the labels it learned).
  The two ground truths differ for tilted ships: a rectangle's corners stick out
  past the ship outline, so scoring a rotated model against the outline's box would
  penalise it at strict IoU for a labelling convention, not for a mistake.
- OBB AP50, AP50-95: rotated models only, rotated IoU against the rotated ground truth.
- crowded / isolated recall: at confidence >= 0.25, the share of ships found
  (IoU >= 0.5 against the same ground truth as above) among ships whose official
  box overlaps another ship's (IoU > 0.1), and among the rest.
Predictions are cached in outputs/preds/<run>.pkl for scripts/compare.py.

    python scripts/evaluate.py runs/*/weights/best.pt
"""
import argparse
import csv
import os
import pickle
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from sarvision.metrics import average_precision, iou_aabb, iou_rotated, match  # noqa: E402
from sarvision.ssdd import load_split, polygon_to_obb  # noqa: E402


def ground_truth(ssdd):
    gt, subset = {}, {}
    for name in ("test_inshore", "test_offshore"):
        for c in load_split(os.path.join(ssdd, "annotations", name + ".json")):
            boxes = np.array([[x, y, x + w, y + h] for x, y, w, h in c.boxes], float).reshape(-1, 4)
            obbs = np.array([polygon_to_obb(p)[0] for p in c.polygons]).reshape(-1, 4, 2)
            pair = iou_aabb(boxes, boxes)
            np.fill_diagonal(pair, 0)
            rect = np.c_[obbs.min(1), obbs.max(1)] if len(obbs) else np.zeros((0, 4))
            gt[c.file_name] = dict(aabb=boxes, aabb_rect=rect, obb=obbs, crowded=(pair > 0.1).any(1))
            subset[c.file_name] = name.replace("test_", "")
    return gt, subset


def predict(weights, images, imgsz, device):
    from ultralytics import YOLO

    model = YOLO(weights)
    out = {}
    for path in images:
        r = model.predict(path, imgsz=imgsz, conf=0.001, iou=0.7, max_det=300, device=device, verbose=False)[0]
        if r.obb is not None:
            corners = r.obb.xyxyxyxy.cpu().numpy().reshape(-1, 4, 2)
            conf = r.obb.conf.cpu().numpy()
            aabb = np.c_[corners.min(1), corners.max(1)]
        else:
            corners = None
            aabb = r.boxes.xyxy.cpu().numpy()
            conf = r.boxes.conf.cpu().numpy()
        out[os.path.basename(path)] = dict(aabb=aabb, obb=corners, conf=conf)
    return out


def gt_key(preds):
    return "aabb_rect" if any(p["obb"] is not None for p in preds.values()) else "aabb"


def score(preds, gt, names, kind):
    tps, confs, n_gt = [], [], 0
    key = gt_key(preds)
    for n in names:
        p, g = preds[n], gt[n]
        iou = iou_aabb(p["aabb"], g[key]) if kind == "aabb" else iou_rotated(p["obb"], g["obb"])
        tps.append(match(iou, p["conf"]))
        confs.append(p["conf"])
        n_gt += len(g["aabb"])
    return average_precision(np.concatenate(tps), np.concatenate(confs), n_gt)


def crowd_recall(preds, gt, names, conf=0.25):
    found = {True: [0, 0], False: [0, 0]}
    key = gt_key(preds)
    for n in names:
        p, g = preds[n], gt[n]
        keep = p["conf"] >= conf
        tp = match(iou_aabb(p["aabb"][keep], g[key]), p["conf"][keep])[:, 0]
        hit = np.zeros(len(g["aabb"]), bool)
        if keep.any():
            iou = iou_aabb(p["aabb"][keep], g[key])
            for i in np.nonzero(tp)[0]:  # recover which ship each true positive claimed
                cand = np.where(~hit & (iou[i] >= 0.5), iou[i], -1)
                hit[int(np.argmax(cand))] = True
        for c in (True, False):
            m = g["crowded"] == c
            found[c][0] += int(hit[m].sum())
            found[c][1] += int(m.sum())
    return found


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("weights", nargs="+")
    ap.add_argument("--ssdd", default=os.path.expanduser("~/datasets/SSDD/coco_style"))
    ap.add_argument("--images", help="test image folder (default: the original images)")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out", default="outputs/ssdd_eval.csv")
    args = ap.parse_args()

    gt, subset = ground_truth(args.ssdd)
    names = sorted(gt)
    rows = []
    for w in args.weights:
        run = os.path.basename(os.path.dirname(os.path.dirname(os.path.abspath(w))))
        img_dir = args.images or os.path.join(args.ssdd, "images", "test")
        if args.images is None and run.endswith("_lee"):  # Lee models are tested on Lee-filtered images
            img_dir = "data/ssdd_lee/det/images/test"
        cache = os.path.join("outputs", "preds", run + ".pkl")
        if os.path.exists(cache):
            with open(cache, "rb") as f:
                preds = pickle.load(f)
        else:
            preds = predict(w, [os.path.join(img_dir, n) for n in names], args.imgsz, args.device)
            os.makedirs(os.path.dirname(cache), exist_ok=True)
            with open(cache, "wb") as f:
                pickle.dump(preds, f)
        is_obb = any(p["obb"] is not None for p in preds.values())
        for sub in ("all", "inshore", "offshore"):
            sel = [n for n in names if sub == "all" or subset[n] == sub]
            a = score(preds, gt, sel, "aabb")
            o = score(preds, gt, sel, "obb") if is_obb else np.full(10, np.nan)
            cr = crowd_recall(preds, gt, sel)
            row = dict(run=run, subset=sub, images=len(sel), ships=sum(len(gt[n]["aabb"]) for n in sel),
                       aabb_ap50=a[0], aabb_ap50_95=a.mean(), obb_ap50=o[0], obb_ap50_95=o.mean(),
                       crowded_recall=cr[True][0] / max(cr[True][1], 1), crowded_n=cr[True][1],
                       isolated_recall=cr[False][0] / max(cr[False][1], 1), isolated_n=cr[False][1])
            rows.append(row)
            print(f"{run:24s} {sub:8s} AABB AP50 {a[0]:.3f} AP50-95 {a.mean():.3f} | "
                  f"OBB AP50 {o[0]:.3f} AP50-95 {o.mean():.3f} | recall crowded "
                  f"{cr[True][0]}/{cr[True][1]} isolated {cr[False][0]}/{cr[False][1]}", flush=True)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
