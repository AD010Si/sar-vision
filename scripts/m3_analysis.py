"""M3 analysis from the Kaggle results (runs/seg_*):

1. Paired block bootstrap of test building F1 between models. Test tiles overlap (several
   strips cover the same ground), so tiles are resampled in 450 m spatial blocks, not one by one.
2. Recall by building size on the 24 test tiles whose predictions were saved. Their labels are
   re-made from the SpaceNet GeoJSON (a few KB each, fetched from S3 and cached).
3. Figure: SAR-only vs optical-only result on one tile; chart of recall by size.

    python scripts/m3_analysis.py
"""
import json
import os
import sys
import urllib.request

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from sarvision.buildings import f1, matched_gt  # noqa: E402
from sarvision.seg import gt_instances, postprocess  # noqa: E402
from sarvision.sn6 import S3, TRAIN, process_tile, rasterize_buildings  # noqa: E402

RUNS = ["seg_sar", "seg_rgb", "seg_fusion", "seg_sar_from_rgb"]
LABEL = {"seg_sar": "SAR", "seg_rgb": "optical", "seg_fusion": "SAR + optical", "seg_sar_from_rgb": "SAR, optical init"}
CACHE = "data/sn6_test_examples"
INK, INK2, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"
C1, C2 = "#257de0", "#f47230"
BINS = [(20, 50), (50, 100), (100, 250), (250, 1e9)]


def name(kind, strip, tile):
    folder, part, ext = {"sar": ("SAR-Intensity", "SAR-Intensity", "tif"), "rgb": ("PS-RGB", "PS-RGB", "tif"),
                         "geojson": ("geojson_buildings", "Buildings", "geojson")}[kind]
    return f"{folder}/SN6_Train_AOI_11_Rotterdam_{part}_{strip}_tile_{tile}.{ext}"


def fetch(rel):
    path = os.path.join(CACHE, os.path.basename(rel))
    if not os.path.exists(path):
        os.makedirs(CACHE, exist_ok=True)
        data = urllib.request.urlopen(S3 + TRAIN + rel, timeout=600).read()
        with open(path + ".part", "wb") as f:
            f.write(data)
        os.replace(path + ".part", path)
    return path


def bootstrap(meta, n=2000, seed=0):
    tiles = {r: pd.read_csv(f"runs/{r}/test_tiles.csv").set_index("idx") for r in RUNS}
    m = meta.set_index("idx").loc[tiles[RUNS[0]].index]
    cx, cy = (m.minx + m.maxx) / 2, (m.miny + m.maxy) / 2
    block = (np.floor(cx / 450).astype(int).astype(str) + "_" + np.floor(cy / 450).astype(int).astype(str)).to_numpy()
    blocks = np.unique(block)
    members = [np.nonzero(block == b)[0] for b in blocks]
    sums = {r: t[["tp", "n_pred", "n_gt"]].to_numpy() for r, t in tiles.items()}
    rng = np.random.default_rng(seed)
    samples = []
    for _ in range(n):
        pick = np.concatenate([members[i] for i in rng.integers(0, len(blocks), len(blocks))])
        samples.append({r: f1(*sums[r][pick].sum(0))["f1"] for r in RUNS})
    s = pd.DataFrame(samples)
    full = {r: f1(*sums[r].sum(0))["f1"] for r in RUNS}
    lines = [f"test: {len(m)} tiles in {len(blocks)} spatial blocks of 450 m; {n} block resamples"]
    for r in RUNS:
        lo, hi = np.percentile(s[r], [2.5, 97.5])
        lines.append(f"{LABEL[r]:18s} F1 {full[r]:.3f} [{lo:.3f}, {hi:.3f}]")
    for a, b in (("seg_sar", "seg_rgb"), ("seg_rgb", "seg_fusion"), ("seg_sar", "seg_sar_from_rgb")):
        d = s[b] - s[a]
        lo, hi = np.percentile(d, [2.5, 97.5])
        lines.append(f"{LABEL[b]} - {LABEL[a]}: {full[b] - full[a]:+.3f} [{lo:+.3f}, {hi:+.3f}]")
    return lines


def size_recall(meta, px_m2):
    ex = {r: np.load(f"runs/{r}/test_examples.npz") for r in RUNS}
    idx = ex[RUNS[0]]["idx"]
    res = {r: [] for r in RUNS}
    keep = {}
    for k, i in enumerate(idx):
        m = meta[meta.idx == i].iloc[0]
        gj = json.load(open(fetch(name("geojson", m.strip, m.tile))))
        bounds = (m.minx, m.miny, m.maxx, m.maxy)
        inst = rasterize_buildings(gj, bounds, 512)
        if m.rotated:
            inst = np.ascontiguousarray(np.rot90(inst, 2))
        # No no-data mask here (the SAR is not in the zip). Labels never fall in the no-data
        # area, and on these tiles this gives the same 1,463 buildings as the masked official
        # scoring (240 vs 241 found by the SAR model).
        g = gt_instances(inst, np.ones(inst.shape, bool), 26)
        for r in RUNS:
            th = json.load(open(f"runs/{r}/results.json"))["thresholds"]
            p = ex[r]["prob"][k]
            pred = postprocess(p[0] / 255.0, p[1] / 255.0, None, min_area=26, **th)
            found = matched_gt(pred, g)
            a = np.bincount(g.ravel())[1:] * px_m2
            res[r].append((a, found))
        keep[int(i)] = g
    return idx, res, keep


def main():
    meta = pd.read_csv("runs/meta.csv")
    out = []
    out += bootstrap(meta)
    px_m2 = (450 / 512) ** 2
    idx, res, gts = size_recall(meta, px_m2)
    out.append(f"\nrecall by building size on {len(idx)} saved test tiles (IoU >= 0.5):")
    table = {}
    for r in RUNS:
        a = np.concatenate([x[0] for x in res[r]])
        fnd = np.concatenate([x[1] for x in res[r]])
        row = []
        for lo, hi in BINS:
            sel = (a >= lo) & (a < hi)
            row.append((fnd[sel].mean(), sel.sum()))
        table[r] = row
        out.append(f"{LABEL[r]:18s} " + "  ".join(f"{lo:.0f}-{hi:.0f} m2: {v:.2f} (n={c})".replace("-1000000000", "+") for (lo, hi), (v, c) in zip(BINS, row)))
    txt = "\n".join(out)
    print(txt)
    os.makedirs("docs/results", exist_ok=True)
    open("docs/results/sn6_analysis.txt", "w").write(txt + "\n")
    pd.DataFrame([dict(model=LABEL[r], **{k: v for k, v in json.load(open(f"runs/{r}/results.json"))["test"].items()},
                       val_f1=json.load(open(f"runs/{r}/results.json"))["val"]["f1"],
                       best_epoch=json.load(open(f"runs/{r}/results.json"))["best_epoch"]) for r in RUNS]
                 ).to_csv("docs/results/sn6_test.csv", index=False)

    # chart: recall by size, SAR vs optical
    labels = ["20–50", "50–100", "100–250", "250+"]
    x = np.arange(len(BINS))
    fig, ax = plt.subplots(figsize=(7.2, 3.6), dpi=150)
    for k, (r, c) in enumerate((("seg_sar", C1), ("seg_rgb", C2))):
        v = [t[0] for t in table[r]]
        bars = ax.bar(x + (k - 0.5) * 0.36, v, 0.34, color=c, label=LABEL[r] + " only", edgecolor="white", linewidth=1)
        for b, val in zip(bars, v):
            ax.text(b.get_x() + b.get_width() / 2, val + 0.015, f"{val:.2f}", ha="center", fontsize=8, color=INK)
    ax.set_xticks(x, [f"{l} m²\n(n={table['seg_sar'][i][1]})" for i, l in enumerate(labels)], fontsize=8.5, color=INK)
    ax.set_ylabel("share of buildings found", color=INK, fontsize=9)
    ax.set_ylim(0, 1)
    ax.set_title("Radar misses small buildings; both struggle below 50 m²", loc="left", fontsize=10.5, color=INK)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(INK2)
    ax.tick_params(colors=INK2, length=0, labelsize=8.5)
    ax.legend(frameon=False, fontsize=8.5, loc="upper left")
    fig.text(0.01, 0.01, f"Building footprint area. {len(idx)} test tiles; found = predicted building with IoU ≥ 0.5.",
             fontsize=7.5, color=INK2)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig("docs/figures/sn6_size_recall.png", facecolor="white")

    # figure: one tile, SAR vs optical model, found (blue) / missed (orange) buildings
    best = max(range(len(idx)), key=lambda k: len(res["seg_rgb"][k][0]))
    i = int(idx[best])
    m = meta[meta.idx == i].iloc[0]
    import rasterio
    with rasterio.open(fetch(name("sar", m.strip, m.tile))) as f:
        sar, bounds = f.read(), tuple(f.bounds)
    with rasterio.open(fetch(name("rgb", m.strip, m.tile))) as f:
        rgb = f.read()
    s8, r8, _ = process_tile(sar, rgb, {"features": []}, bounds, 512, bool(m.rotated))
    fc = []
    for b in (0, 3, 1):
        v = s8[b][s8[b] > 0].astype(float)
        lo, hi = np.percentile(v, [2, 98])
        fc.append(np.clip((s8[b] - lo) / (hi - lo), 0, 1))
    fc = np.stack(fc, -1)
    import cv2
    g = gts[i]

    def draw(base, r):
        img = (base * 255).astype(np.uint8).copy() if base.dtype != np.uint8 else base.copy()
        fnd = res[r][best][1]
        for gid in range(1, g.max() + 1):
            mask = (g == gid).astype(np.uint8)
            cs, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(img, cs, -1, (37, 125, 224) if fnd[gid - 1] else (244, 114, 48), 1)
        return img

    fig, axs = plt.subplots(1, 2, figsize=(11, 5.6), dpi=140)
    for ax, im, r in ((axs[0], fc, "seg_sar"), (axs[1], r8.transpose(1, 2, 0), "seg_rgb")):
        fnd = res[r][best][1]
        ax.imshow(draw(im, r))
        ax.set_title(f"{LABEL[r]} model: {fnd.sum()} of {len(fnd)} buildings found", loc="left", fontsize=10, color=INK)
        ax.axis("off")
    fig.text(0.01, 0.01, f"Test tile {m.tile}. Outlines are true buildings ≥ 20 m²: blue = found (IoU ≥ 0.5), orange = missed. "
             "Left drawn on the radar image (HH, VV, HV), right on the optical image.", fontsize=7.5, color=INK2)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig("docs/figures/sn6_example.png", facecolor="white", bbox_inches="tight", pad_inches=0.1)
    print("wrote figures for tile", m.tile)


if __name__ == "__main__":
    main()
