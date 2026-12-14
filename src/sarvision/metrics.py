"""Single-class detection AP for axis-aligned or rotated boxes (COCO-style, 101-point).

Predictions are matched to ground truth in order of confidence; each ground-truth
ship can be claimed once, by the most confident prediction that overlaps it enough.
The overlap function is the only difference between the two box types:
axis-aligned IoU, or rotated IoU (area of the intersection of two convex polygons).
"""
import cv2
import numpy as np

IOU_THRESHOLDS = np.linspace(0.5, 0.95, 10)


def iou_aabb(a, b):
    """a (N, 4), b (M, 4) as x1, y1, x2, y2."""
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area = lambda r: (r[:, 2] - r[:, 0]) * (r[:, 3] - r[:, 1])  # noqa: E731
    return inter / (area(a)[:, None] + area(b)[None, :] - inter + 1e-9)


def iou_rotated(a, b):
    """a (N, 4, 2), b (M, 4, 2) corner arrays of convex quadrilaterals."""
    out = np.zeros((len(a), len(b)))
    if len(a) == 0 or len(b) == 0:
        return out
    area_a = [cv2.contourArea(p.astype(np.float32)) for p in a]
    area_b = [cv2.contourArea(p.astype(np.float32)) for p in b]
    # cheap pre-check on enclosing boxes: most pairs do not touch at all
    ea = np.c_[a.min(1), a.max(1)]
    eb = np.c_[b.min(1), b.max(1)]
    touch = iou_aabb(ea, eb) > 0
    for i, j in zip(*np.nonzero(touch)):
        inter, _ = cv2.intersectConvexConvex(a[i].astype(np.float32), b[j].astype(np.float32))
        union = area_a[i] + area_b[j] - inter
        out[i, j] = inter / union if union > 0 else 0.0
    return out


def match(iou, conf):
    """iou (P, G), conf (P,) -> (P, 10) true-positive matrix, COCO rule."""
    tp = np.zeros((iou.shape[0], len(IOU_THRESHOLDS)), bool)
    if iou.size == 0:
        return tp
    order = np.argsort(-conf, kind="stable")
    for k, t in enumerate(IOU_THRESHOLDS):
        taken = np.zeros(iou.shape[1], bool)
        for i in order:
            cand = np.where(~taken & (iou[i] >= t), iou[i], -1.0)
            j = int(np.argmax(cand))
            if cand[j] >= t:
                taken[j] = True
                tp[i, k] = True
    return tp


def average_precision(tp, conf, n_gt):
    """AP at each IoU threshold. tp (P, 10) over the whole dataset."""
    if n_gt == 0:
        return np.full(len(IOU_THRESHOLDS), np.nan)
    order = np.argsort(-conf, kind="stable")
    tp = tp[order]
    tpc, fpc = np.cumsum(tp, 0), np.cumsum(~tp, 0)
    recall, precision = tpc / n_gt, tpc / np.maximum(tpc + fpc, 1)
    x = np.linspace(0, 1, 101)
    ap = []
    for k in range(tp.shape[1]):
        mrec = np.r_[0.0, recall[:, k], 1.0]
        mpre = np.flip(np.maximum.accumulate(np.flip(np.r_[1.0, precision[:, k], 0.0])))
        y = np.interp(x, mrec, mpre)
        ap.append(float(np.sum((y[1:] + y[:-1]) / 2 * np.diff(x))))
    return np.array(ap)
