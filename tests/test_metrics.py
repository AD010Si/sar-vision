import numpy as np
import pytest

from sarvision.metrics import average_precision, iou_aabb, iou_rotated, match


def square(cx, cy, s, angle=0.0):
    a = np.deg2rad(angle)
    R = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    return (np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]]) * s / 2) @ R.T + [cx, cy]


def test_rotated_iou_agrees_with_axis_aligned_when_unrotated():
    a = np.array([square(10, 10, 10), square(15, 10, 10)])
    b = np.array([square(10, 10, 10)])
    aa = np.c_[a.min(1), a.max(1)]
    bb = np.c_[b.min(1), b.max(1)]
    assert iou_rotated(a, b) == pytest.approx(iou_aabb(aa, bb), abs=1e-4)
    assert iou_rotated(a, b)[1, 0] == pytest.approx(1 / 3, abs=1e-4)


def test_rotated_iou_of_a_45_degree_turn():
    # a square and itself turned 45 degrees: intersection is a regular octagon
    iou = iou_rotated(np.array([square(0, 0, 2)]), np.array([square(0, 0, 2, 45)]))[0, 0]
    octagon = 8 * (np.sqrt(2) - 1)  # area of the octagon inscribed in a 2x2 square
    assert iou == pytest.approx(octagon / (8 - octagon), abs=1e-3)


def test_match_prefers_confidence_and_ap():
    iou = np.array([[0.6], [0.9]])
    tp = match(iou, np.array([0.9, 0.5]))
    assert tp[0, 0] and not tp[1, 0]          # the confident box claims the ship at IoU 0.5
    assert tp[1, 6] and not tp[0, 6]          # at IoU 0.8 only the tight box qualifies
    ap = average_precision(np.array([[True] * 10]), np.array([0.9]), 1)
    assert ap[0] == pytest.approx(0.995)      # 101-point ceiling, as in Ultralytics
