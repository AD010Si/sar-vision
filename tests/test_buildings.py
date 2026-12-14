import numpy as np

from sarvision.buildings import drop_small, f1, instances, match_counts


def test_building_f1():
    gt = np.zeros((40, 40), int)
    gt[2:12, 2:12] = 1      # found exactly
    gt[20:30, 2:12] = 2     # found only by a too-small blob (IoU 0.25)
    gt[2:12, 20:30] = 3     # missed
    pred = np.zeros((40, 40), bool)
    pred[2:12, 2:12] = True
    pred[20:25, 2:7] = True
    pred[30:38, 30:38] = True   # false alarm
    tp, n_p, n_g = match_counts(instances(pred), gt)
    assert (tp, n_p, n_g) == (1, 3, 3)
    assert abs(f1(tp, n_p, n_g)["f1"] - 1 / 3) < 1e-9


def test_merged_buildings_count_once():
    # two touching houses predicted as one blob: IoU 0.5 with neither -> no match at > 0.5
    gt = np.zeros((10, 20), int)
    gt[:, :10], gt[:, 10:] = 1, 2
    tp, n_p, n_g = match_counts(instances(np.ones((10, 20), bool)), gt)
    assert (n_p, n_g) == (1, 2) and tp == 1      # IoU exactly 0.5 counts (>=), with one house


def test_drop_small():
    inst = np.zeros((10, 10), int)
    inst[0, 0], inst[5:9, 5:9] = 1, 2
    out = drop_small(inst, 4)
    assert out.max() == 1 and (out == 1).sum() == 16
