# SAR Vision: ships and buildings in radar satellite images

![tests](https://github.com/AD010Si/sar-vision/actions/workflows/ci.yml/badge.svg)
![python](https://img.shields.io/badge/python-3.10%2B-blue)

Synthetic aperture radar (SAR) satellites see through cloud and at night, which is why maritime surveillance relies on them. They are also hard to read: the images are grainy with *speckle*, ships are a few dozen pixels long, and ports are cluttered with bright structures. This project detects ships in SAR images, segments buildings by combining SAR with optical imagery, and runs both on full satellite scenes. Work in progress; see [ROADMAP.md](ROADMAP.md).

| Milestone | Status |
|---|---|
| M1 SSDD data pipeline, rotated boxes, SAR analysis | ✅ done |
| M2 Ship detector: axis-aligned vs rotated boxes, speckle filtering (Kaggle GPU) | ⏳ next |
| M3 SpaceNet 6 building segmentation: SAR vs optical vs fused | planned |
| M4 Full-scene tiled inference on georeferenced rasters | planned |
| M5 Showcase | planned |

## Dataset: SSDD

The official SAR Ship Detection Dataset ([Zhang et al., *Remote Sensing* 2021](https://github.com/TianwenZhang0825/Official-SSDD), BBox_RBox_PSeg release): 1,160 image chips from Sentinel-1, RadarSat-2 and TerraSAR-X, one class (ship), every ship outlined by a polygon. The official test split is divided into **inshore** (ships near land and in ports) and **offshore** scenes.

| Split | Images | Ships |
|---|---:|---:|
| train | 835 | 1,850 |
| val (random 10% of official train, seed 0) | 93 | 191 |
| test: inshore | 46 | 172 |
| test: offshore | 186 | 374 |

`scripts/prepare_ssdd.py` writes two YOLO label sets from the same polygons: **axis-aligned boxes**, and **rotated boxes**, the minimum-area rectangle around each ship outline. The polygon extents match the official boxes exactly (0.00 px difference); 19 rotated boxes of ships cut off at the image edge are clipped to it.

### What the data says

<p align="center"><img src="docs/figures/ssdd_examples.png" width="100%"></p>
<p align="center"><img src="docs/figures/ssdd_geometry.png" width="100%"></p>

- **Small targets.** The median ship box is 25 px (√(w·h)); 63% are under 32 px and 22% under 16 px.
- **Long and thin.** The median rotated box is 2.8 times longer than it is wide, and 45% of ships exceed 3:1.
- **Rotated boxes matter in ports, not at sea.** For most ships the axis-aligned box is only slightly larger (the median rotated box covers 84% of it), but 22% of ships are tilted enough that their rotated box is under two thirds of the axis-aligned one. Where that bites is ships moored side by side: in the inshore test scenes, 18 pairs of ships have overlapping axis-aligned boxes (IoU > 0.1) against 5 pairs with rotated boxes. Offshore, no ships overlap either way. Overlapping boxes are exactly what non-maximum suppression deletes, so axis-aligned detectors should lose moored ships.
- **Ports are harder.** Inshore scenes hold 3.7 ships per image against 2.0 offshore, and a ship is 3.3 times brighter than its surroundings inshore against 4.1 offshore, because docks and buildings also reflect strongly.

### Speckle and the Lee filter

<p align="center"><img src="docs/figures/ssdd_speckle.png" width="80%"></p>

Speckle is multiplicative: each pixel's brightness is the true backscatter times random noise. [`speckle.py`](src/sarvision/speckle.py) estimates its strength from the most uniform windows (coefficient of variation 0.46 on the chip above) and applies the Lee filter, which averages where the local variance is what speckle alone explains and keeps pixels where it is not. On the sea, the equivalent number of looks (a smoothness measure) goes from 3.3 to 21.6, while the ship-to-sea brightness ratio barely changes (2.7 → 2.6). Whether a CNN detector benefits, or learns to ignore speckle by itself, is tested in M2.

## Usage

```bash
pip install -r requirements.txt
python scripts/prepare_ssdd.py --ssdd ~/datasets/SSDD/coco_style --out data/ssdd    # convert + check
python scripts/eda_ssdd.py                                                          # figures above
python scripts/make_lee_variant.py                                                  # speckle-filtered copy
python scripts/train.py --task obb --smoke                                          # 1-epoch CPU check
pytest -q
```

GPU training runs on Kaggle: [`notebooks/kaggle_train_ssdd.ipynb`](notebooks/kaggle_train_ssdd.ipynb).

## License

AGPL-3.0, because the project builds on Ultralytics YOLO (AGPL-3.0). SSDD is not redistributed here.
