# SAR Vision: ships and buildings in radar satellite images

![tests](https://github.com/AD010Si/sar-vision/actions/workflows/ci.yml/badge.svg)
![python](https://img.shields.io/badge/python-3.10%2B-blue)

Synthetic aperture radar (SAR) satellites see through cloud and at night, which is why maritime surveillance relies on them. They are also hard to read: the images are grainy with *speckle*, ships are a few dozen pixels long, and ports are cluttered with bright structures. This project detects ships in SAR images, segments buildings by combining SAR with optical imagery, and runs both on full satellite scenes. Work in progress; see [ROADMAP.md](ROADMAP.md).

| Milestone | Status |
|---|---|
| M1 SSDD data pipeline, rotated boxes, SAR analysis | ✅ done |
| M2 Ship detector: axis-aligned vs rotated boxes, speckle filtering (Kaggle GPU) | ✅ done |
| M3 SpaceNet 6 building segmentation: SAR vs optical vs fused | ✅ done |
| M4 Full-scene tiled inference on georeferenced rasters | ⏳ next |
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
- **Rotated boxes matter in ports, not at sea.** For most ships the axis-aligned box is only slightly larger (the median rotated box covers 84% of it), but 22% of ships are tilted enough that their rotated box is under two thirds of the axis-aligned one. Where that bites is ships moored side by side: in the inshore test scenes, 18 pairs of ships have overlapping axis-aligned boxes (IoU > 0.1) against 5 pairs with rotated boxes. Offshore, no ships overlap either way. Overlapping boxes are what non-maximum suppression deletes, so axis-aligned detectors might lose moored ships. (M2 tested this: on SSDD's test split the overlaps are too small for it to happen.)
- **Ports are harder.** Inshore scenes hold 3.7 ships per image against 2.0 offshore, and a ship is 3.3 times brighter than its surroundings inshore against 4.1 offshore, because docks and buildings also reflect strongly.

### Speckle and the Lee filter

<p align="center"><img src="docs/figures/ssdd_speckle.png" width="80%"></p>

Speckle is multiplicative: each pixel's brightness is the true backscatter times random noise. [`speckle.py`](src/sarvision/speckle.py) estimates its strength from the most uniform windows (coefficient of variation 0.46 on the chip above) and applies the Lee filter, which averages where the local variance is what speckle alone explains and keeps pixels where it is not. On the sea, the equivalent number of looks (a smoothness measure) goes from 3.3 to 21.6, while the ship-to-sea brightness ratio barely changes (2.7 → 2.6). Whether a CNN detector benefits, or learns to ignore speckle by itself, is tested in M2.

## M2 results: ship detector

YOLO11s fine-tuned four ways on a Kaggle T4 with identical settings (100 epochs, 640 px, same augmentation, seed 0; 19–21 min each), so each comparison changes one thing: **box type** (axis-aligned vs rotated) and **speckle filtering** (original vs Lee-filtered images). Test split, 232 images, 546 ships ([`scripts/evaluate.py`](scripts/evaluate.py), [raw numbers](docs/results/ssdd_eval.csv)):

| Model | AP50 | AP50-95 | Inshore AP50 / 50-95 | Offshore AP50 / 50-95 | Rotated-box AP50 / 50-95 |
|---|---:|---:|---:|---:|---:|
| Axis-aligned | 0.986 | **0.753** | 0.959 / 0.707 | 0.993 / 0.775 | n/a |
| Rotated | 0.980 | 0.705 | 0.969 / 0.676 | 0.984 / 0.720 | **0.992 / 0.666** |
| Axis-aligned, Lee-filtered | 0.988 | 0.754 | 0.965 / 0.701 | 0.993 / 0.782 | n/a |
| Rotated, Lee-filtered | 0.985 | 0.698 | 0.966 / 0.643 | 0.995 / 0.725 | 0.992 / 0.654 |

The first four columns score every model with axis-aligned boxes: a rotated prediction is replaced by the box enclosing it and compared with the box enclosing its rotated label. Comparing it with the official boxes instead would be unfair: a tilted rectangle's corners stick out past the ship outline, and that alone dropped the rotated model's AP50-95 to 0.46 in a first version of the evaluation.

<p align="center"><img src="docs/figures/ssdd_m2_port.png" width="100%"></p>

**Which differences are real?** Only 46 test images are inshore, so a paired bootstrap (1,000 resamples of the test images, the same resample for both models) gives 95% intervals for each difference ([`scripts/compare.py`](scripts/compare.py), [output](docs/results/ssdd_bootstrap.txt)):

| Comparison | AP50 | AP50-95 |
|---|---|---|
| Rotated − axis-aligned, all | −0.006 [−0.018, +0.006] | **−0.048 [−0.068, −0.028]** |
| Rotated − axis-aligned, inshore | +0.010 [−0.020, +0.035] | −0.031 [−0.073, +0.011] |
| Lee − original, axis-aligned, all | +0.002 [−0.003, +0.007] | +0.001 [−0.009, +0.010] |
| Lee − original, rotated (rotated IoU), inshore | −0.001 [−0.020, +0.014] | **−0.040 [−0.061, −0.020]** |

### What we learned

- **Rotated boxes do not find more ships here; they tell you more about each one.** Detection (AP50) is statistically identical for both box types. The rotated model's boxes are 4.8 points less tight in axis-aligned terms, because a small angle error swings the corners of a long box and inflates the enclosing box. What it adds is **heading and length**: on the 539 test ships it finds, the median heading error is **2.1°** (1.5° for ships longer than 3:1) and the median length error **3.4%** ([`m2_figures.py`](scripts/m2_figures.py)). Heading and length are what a maritime analyst actually needs: course, and ship class from length.
- **The crowding argument from M1 did not survive contact with the test set.** M1 predicted that axis-aligned NMS would delete moored ships. But no two test ships overlap by more than IoU 0.5, while NMS only removes boxes above IoU 0.7, so it cannot happen on SSDD's test split, and crowded-ship recall is the same for both models (30/31 vs 31/31). It would matter in denser ports than SSDD contains.
- **Speckle filtering does not help a CNN.** Lee filtering changes nothing measurable for the axis-aligned model, and makes the rotated model's boxes 4 points less tight in ports. The network learns to see through speckle on its own. The likely reason for the loss in ports (not tested directly) is that the 7×7 filter blurs the boundary between a moored hull and the bright quay next to it, which is exactly what a tight rotated box needs. Classical despeckling is useful for human viewing, not as preprocessing for this detector.
- **False alarms come from land.** In the port above, the rotated model fits every hull tightly but also boxes two bright buildings. For every model, inshore AP50 is 1.5–3.4 points and AP50-95 4–8 points below offshore.

### Limitations

- **SSDD is nearly saturated** (AP50 ≈ 0.98–0.99 for every model), so it separates models only on box tightness. A harder dataset with dense ports (e.g. HRSID) would test the crowding argument properly.
- **One training run per setting.** The bootstrap covers test-set noise, not run-to-run training variation; differences of 1–2 points could change with another seed.

## M3: buildings from SAR, optical, or both

[SpaceNet 6](https://spacenet.ai/sn6-challenge/) covers Rotterdam with aerial quad-polarisation SAR (HH, HV, VH, VV at 0.5 m) and optical imagery of the same ground, with building footprints for every tile (3,401 training tiles, 211,000 footprint instances; tiles overlap, so buildings repeat). The question: how much of what optical imagery sees can radar alone recover, and does adding radar to optical help?

<p align="center"><img src="docs/figures/sn6_tile.png" width="100%"></p>

Pipeline ([`prepare_sn6.py`](scripts/prepare_sn6.py), [`train_seg.py`](scripts/train_seg.py)):

- **Streaming, not downloading.** The SAR alone is 41 GB; the Kaggle notebook reads each of the 3,401 tiles from the public S3 bucket, shrinks it to 512 px (0.88 m/px, SAR quantised to uint8 over 0–80 dB) and discards the original, leaving 8 GB of arrays.
- **Look direction.** The aircraft flew strips in both directions, so building shadows and layover point opposite ways. Tiles from one direction are rotated 180° (as in the SpaceNet 6 baseline), and no flip or rotation augmentation is used, since that would undo it.
- **Geographic split.** Strips overlap, so the same building appears in several tiles. A random split would leak; instead the city is cut by easting into train (west), val (for checkpoints and thresholds) and test (east, scored once).
- **Touching buildings.** 21% of buildings touch another (terraced houses). The U-Net predicts the shared walls as a second channel, and a watershed splits the building mask along them. Feeding the ground truth itself through the scoring shows why: perfect masks give building F1 **0.984** with the wall channel, **0.939** without.
- **Scoring.** SpaceNet's metric: a predicted building counts if it overlaps a true one with IoU ≥ 0.5; buildings under 20 m² are ignored (about half of all footprints are garden sheds of that size), as are those mostly outside the radar swath.
- **Four models, same recipe:** SAR only, optical only, SAR + optical (7-channel input), and SAR initialised from the optical model, the trick the challenge winners used.

### M3 results

Four U-Nets trained on a Kaggle T4 for 40 epochs each (40–45 min). Split: 1,754 train / 341 val / 681 test tiles, 625 dropped as buffers. Building F1 on the test area (31,454 scored buildings) with 95% intervals from a **block bootstrap**: tiles overlap, so the 681 test tiles are resampled as 51 spatial blocks of 450 m, not one by one ([analysis](scripts/m3_analysis.py), [output](docs/results/sn6_analysis.txt), [logs](docs/results/sn6_logs)).

| Model | Building F1 | Precision | Recall | Pixel IoU | Val F1 |
|---|---:|---:|---:|---:|---:|
| SAR only | 0.228 [0.206, 0.250] | 0.303 | 0.182 | 0.446 | 0.347 |
| Optical only | 0.444 [0.416, 0.470] | 0.520 | 0.388 | 0.654 | 0.579 |
| SAR + optical | **0.447** [0.411, 0.481] | 0.539 | 0.383 | 0.645 | 0.578 |
| SAR, initialised from the optical model | 0.234 [0.202, 0.267] | 0.313 | 0.187 | 0.414 | 0.330 |

<p align="center"><img src="docs/figures/sn6_example.png" width="100%"></p>
<p align="center"><img src="docs/figures/sn6_size_recall.png" width="70%"></p>

### What we learned

- **Radar alone gets half of optical** (F1 0.23 vs 0.44, difference +0.217 [+0.197, +0.235]). Pixel IoU is closer (0.45 vs 0.65): SAR finds *where* buildings are, but rarely draws one outline tight enough to match a single building at IoU 0.5.
- **Adding radar to optical changes nothing** (+0.003 [−0.009, +0.014]), and **optical pre-training does not rescue SAR** (+0.007 [−0.010, +0.025]). On clear-sky imagery, optical already carries everything radar adds. Radar's value is when optical is unavailable (night, cloud), not as a booster.
- **Size decides everything.** On the 24 test tiles whose predictions were saved (1,463 buildings), no model finds buildings of 20–50 m² (≤ 3%), the radar model finds 3% of 50–100 m² buildings against 23% for optical, and even above 250 m² radar finds 34% against 61%. At 0.88 m per pixel, a 40 m² shed is about 7 × 7 pixels of speckle.
- **Terraced houses are the main failure.** Houses that touch a neighbour are found far less often than detached ones (optical, ≥ 50 m²: 20% vs 58%; SAR: 9% vs 25%). Models predict fewer buildings than exist (optical: 23,483 vs 31,454) because rows of houses come out as one blob. The wall channel can split perfect masks (ceiling F1 0.984 with it, 0.939 without), but the trained models only partly learn the walls at this resolution.
- **The test area is harder than val.** Every model loses 0.10–0.13 F1 from val to test. The val band (32.7 buildings per tile) is sparser than the test band (74.7), which is denser and more terraced: a geographic split measures this shift, a random one would have hidden it.
- **SAR overfits early.** Its best val F1 came at epoch 9 of 40 and then declined, while optical peaked around epoch 21–24.

### Limitations

- **Resolution.** Tiles are downsampled from 0.5 m to 0.88 m to fit Kaggle's disk and time; full resolution would help small buildings most, SAR especially.
- **One run per model, one encoder (ResNet-34), no test-time augmentation or ensembling**, unlike competitive SpaceNet 6 entries.
- The size and touching-house breakdowns use 24 of 681 test tiles (those whose predictions were saved).

## Usage

```bash
pip install -r requirements.txt
python scripts/prepare_ssdd.py --ssdd ~/datasets/SSDD/coco_style --out data/ssdd    # convert + check
python scripts/eda_ssdd.py                                                          # figures above
python scripts/make_lee_variant.py                                                  # speckle-filtered copy
python scripts/train.py --task obb --smoke                                          # 1-epoch CPU check
python scripts/evaluate.py runs/*/weights/best.pt                                   # equal-terms evaluation
python scripts/compare.py yolo11s_ssdd yolo11s-obb_ssdd                             # paired bootstrap
python scripts/m2_figures.py                                                        # heading/length accuracy, figure
python scripts/prepare_sn6.py --source <SN6 folder> --out data/sn6_sample           # or --source s3 (all tiles)
python scripts/train_seg.py --data data/sn6_sample --modality fusion --smoke          # 1-epoch CPU check
python scripts/m3_analysis.py                                                       # after Kaggle: bootstrap, size recall, figures
pytest -q
```

GPU training runs on Kaggle: [`kaggle_train_ssdd.ipynb`](notebooks/kaggle_train_ssdd.ipynb) (M2), [`kaggle_train_sn6.ipynb`](notebooks/kaggle_train_sn6.ipynb) (M3).

## License

AGPL-3.0, because the project builds on Ultralytics YOLO (AGPL-3.0). SSDD and SpaceNet 6 (CC BY-SA 4.0) are not redistributed here.
