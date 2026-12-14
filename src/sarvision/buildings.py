"""Building footprint scoring, SpaceNet style.

A prediction is a binary mask; each connected blob is one predicted building.
The ground truth is an instance map (0 = background, k = building k). A predicted
building counts as found if it overlaps a true building with IoU >= 0.5; buildings
do not overlap, so each blob can match at most one building and vice versa.
Objects smaller than `min_area` pixels are ignored on both sides.
"""
import cv2
import numpy as np


def instances(mask):
    """Binary mask -> instance map (connected components, 8-connectivity)."""
    _, lab = cv2.connectedComponents(mask.astype(np.uint8), connectivity=8)
    return lab


def drop_small(inst, min_area):
    """Zero out instances below min_area pixels and relabel 1..K."""
    ids, counts = np.unique(inst, return_counts=True)
    keep = ids[(ids > 0) & (counts >= min_area)]
    lut = np.zeros(int(inst.max()) + 1, np.int64)
    lut[keep] = np.arange(1, len(keep) + 1)
    return lut[inst]


def match_counts(pred_inst, gt_inst, iou_thr=0.5):
    """Return (true positives, number of predictions, number of ground-truth buildings)."""
    n_p, n_g = int(pred_inst.max()), int(gt_inst.max())
    if n_p == 0 or n_g == 0:
        return 0, n_p, n_g
    pair = np.bincount(pred_inst.ravel().astype(np.int64) * (n_g + 1) + gt_inst.ravel(),
                       minlength=(n_p + 1) * (n_g + 1)).reshape(n_p + 1, n_g + 1)
    inter = pair[1:, 1:]
    area_p, area_g = pair[1:, :].sum(1), pair[:, 1:].sum(0)
    iou = inter / (area_p[:, None] + area_g[None, :] - inter)
    # with IoU >= 0.5 a blob can exceed the threshold with at most one building
    return int((iou >= iou_thr).any(1).sum()), n_p, n_g


def f1(tp, n_pred, n_gt):
    p = tp / n_pred if n_pred else 0.0
    r = tp / n_gt if n_gt else 0.0
    return dict(precision=p, recall=r, f1=2 * p * r / (p + r) if p + r else 0.0)


def matched_gt(pred_inst, gt_inst, iou_thr=0.5):
    """Boolean array over ground-truth ids 1..K: was this building found (IoU >= thr)?"""
    n_p, n_g = int(pred_inst.max()), int(gt_inst.max())
    found = np.zeros(n_g, bool)
    if n_p == 0 or n_g == 0:
        return found
    pair = np.bincount(pred_inst.ravel().astype(np.int64) * (n_g + 1) + gt_inst.ravel(),
                       minlength=(n_p + 1) * (n_g + 1)).reshape(n_p + 1, n_g + 1)
    inter = pair[1:, 1:]
    iou = inter / (pair[1:, :].sum(1)[:, None] + pair[:, 1:].sum(0)[None, :] - inter)
    return (iou >= iou_thr).any(0)
