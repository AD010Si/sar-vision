import json

import numpy as np
import pytest

from sarvision.speckle import enl, estimate_cu, lee_filter
from sarvision.ssdd import convert, det_line, load_split, obb_line, polygon_to_obb


def test_obb_of_rotated_rectangle():
    # a 40x10 rectangle rotated by 30 degrees around (100, 100)
    a = np.deg2rad(30)
    R = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    rect = np.array([[-20, -5], [20, -5], [20, 5], [-20, 5]]) @ R.T + 100
    corners, (w, h), _ = polygon_to_obb(rect)
    assert sorted([w, h]) == pytest.approx([10, 40], abs=0.01)
    assert corners.mean(0) == pytest.approx([100, 100], abs=0.01)


def test_label_lines():
    assert det_line([10, 20, 30, 40], 100, 200) == "0 0.250000 0.200000 0.300000 0.200000"
    assert det_line([-5, 0, 10, 10], 100, 100).startswith("0 0.025000")  # clipped at the border
    line = obb_line(np.array([[0, 0], [50, 0], [50, 20], [0, 20]], float), 100, 100)
    assert line == "0 " + " ".join(f"{v:.6f}" for v in [0, 0, 0.5, 0, 0.5, 0.2, 0, 0.2])


def test_convert_tiny_dataset(tmp_path):
    root = tmp_path / "coco"
    (root / "annotations").mkdir(parents=True)
    for split in ("train", "test"):
        (root / "images" / split).mkdir(parents=True)
    poly = [10, 10, 40, 10, 40, 20, 10, 20]

    def write(name, ids):
        imgs = [{"file_name": f"{i:06d}.jpg", "width": 100, "height": 50, "id": i} for i in ids]
        anns = [{"image_id": i, "bbox": [10, 10, 30, 10], "segmentation": [poly], "id": i} for i in ids]
        (root / "annotations" / f"{name}.json").write_text(json.dumps({"images": imgs, "annotations": anns}))
        for i in ids:
            (root / "images" / ("test" if "test" in name else "train") / f"{i:06d}.jpg").write_bytes(b"")

    write("train", range(1, 11))
    write("test", [11, 12])
    write("test_inshore", [11])
    write("test_offshore", [12])
    counts = convert(str(root), str(tmp_path / "out"))
    assert counts == {"train": (9, 9), "val": (1, 1), "test": (2, 2)}
    lab = (tmp_path / "out" / "obb" / "labels" / "test" / "000011.txt").read_text().split()
    assert len(lab) == 9 and lab[0] == "0"
    assert (tmp_path / "out" / "det" / "test_inshore.txt").read_text().strip().endswith("000011.jpg")
    assert load_split(str(root / "annotations" / "train.json"))[0].polygons[0].shape == (4, 2)


def test_lee_filter_smooths_speckle_but_keeps_a_bright_target():
    rng = np.random.default_rng(0)
    scene = np.full((128, 128), 60.0)
    scene[60:68, 40:90] = 220.0                       # a ship
    speckled = scene * rng.gamma(4, 1 / 4, scene.shape)  # 4-look intensity speckle (Cu = 0.5)
    img = np.clip(speckled, 0, 255).astype(np.uint8)
    out = lee_filter(img, 7)
    sea = (slice(0, 40), slice(0, 128))
    assert estimate_cu(img) == pytest.approx(0.5, abs=0.2)
    assert enl(out[sea]) > 3 * enl(img[sea])
    assert out[62:66, 45:85].mean() > 2.5 * out[sea].mean()
