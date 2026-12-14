"""Find buildings in a whole SAR (and optionally optical) scene; write GeoJSON in lon/lat.

    python scripts/infer_scene.py --model runs/seg_sar/best.pt \
        --sar ~/datasets/SN6_scene/SAR-Intensity/*.tif --out outputs/scene_sar.geojson
    python scripts/infer_scene.py --model runs/seg_fusion/best.pt --sar ... --rgb ~/datasets/SN6_scene/PS-RGB/*.tif \
        --labels ~/datasets/SN6_scene/geojson_buildings/*.geojson --out outputs/scene_fusion.geojson

Steps: mosaic the GeoTIFF tiles -> resample to the model's 0.88 m/px -> SAR to uint8 dB as in
training -> rotate 180 degrees if the strip looked from the other side -> overlapping 512 px
windows, blended -> rotate back -> watershed into buildings -> polygons -> GeoJSON (WGS84).
"""
import argparse
import glob
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from sarvision.buildings import f1, match_counts  # noqa: E402
from sarvision.scene import mosaic, polygons, rasterize_labels, resample, sliding_predict, to_geojson  # noqa: E402
from sarvision.seg import MODALITIES, TILE_M, build_model, gt_instances, min_area_px, postprocess  # noqa: E402
from sarvision.sn6 import S3, SAR_DB_MAX, TRAIN, parse_name, parse_orientations  # noqa: E402


def load_model(path, device="cpu"):
    ck = torch.load(path, map_location="cpu")
    model = build_model(len(ck["mean"]), pretrained=False)
    model.load_state_dict({k: v.float() for k, v in ck["model"].items()})
    model.eval().to(device)
    res_path = os.path.join(os.path.dirname(path), "results.json")
    th = json.load(open(res_path))["thresholds"] if os.path.exists(res_path) else {}
    return model, ck, th


def orientation_of(sar_paths, cache="data/SAR_orientations.txt"):
    """1 if the strip of these SAR tiles must be rotated 180 degrees (SpaceNet 6 metadata)."""
    import urllib.request

    if not os.path.exists(cache):
        os.makedirs(os.path.dirname(cache), exist_ok=True)
        open(cache, "wb").write(urllib.request.urlopen(S3 + TRAIN + "SummaryData/SAR_orientations.txt", timeout=60).read())
    orient = parse_orientations(open(cache).read())
    strips = {parse_name(os.path.basename(p))[0] for p in sar_paths}
    vals = {orient.get(s, 0) for s in strips}
    if len(vals) > 1:
        sys.exit("SAR tiles come from strips with different look directions; run them separately")
    return vals.pop()


def prepare(sar_paths, rgb_paths, size):
    """Scene arrays on the model grid: dict of uint8 (C,H,W), transform, crs."""
    res = TILE_M / size
    out = {}
    s, t, crs = mosaic(sar_paths)
    s, t_model = resample(s, t, res)
    out["sar"] = np.clip(np.rint(s * 255.0 / SAR_DB_MAX), 0, 255).astype(np.uint8)
    if rgb_paths:
        r, t2, _ = mosaic(rgb_paths)
        r, t2m = resample(r, t2, res)
        assert np.allclose(tuple(t2m)[:6], tuple(t_model)[:6], atol=1e-3), "SAR and optical grids differ"
        out["rgb"] = np.clip(np.rint(r), 0, 255).astype(np.uint8)
    return out, t_model, crs


def predict_scene(model, ck, arrays, rotate, overlap, device="cpu"):
    mod = ck["modality"]
    x = np.concatenate([arrays[k] for k in MODALITIES[mod]]).astype(np.float32)
    valid = (arrays["sar"] > 0).any(0)
    mean, std = np.array(ck["mean"], np.float32)[:, None, None], np.array(ck["std"], np.float32)[:, None, None]
    x = np.where(valid, (x - mean) / std, 0).astype(np.float32)
    if rotate:
        x = np.ascontiguousarray(x[:, ::-1, ::-1])

    @torch.no_grad()
    def fn(win):
        return torch.sigmoid(model(torch.from_numpy(win[None]).to(device)))[0].cpu().numpy()

    prob, n_win = sliding_predict(fn, x, ck["size"], overlap)
    if rotate:
        prob = np.ascontiguousarray(prob[:, ::-1, ::-1])
    return prob, valid, n_win


def score(inst, label_paths, transform, valid, min_area):
    gj = [json.load(open(p)) for p in label_paths]
    gt = gt_instances(rasterize_labels(gj, transform, valid.shape), valid, min_area)
    return f1(*match_counts(inst, gt)), gt


def save_preview(path, arrays, inst, polys, ck):
    """Background: optical if given (outlines blue), else SAR false colour HH, VV, HV
    (outlines orange); the 450 m tile grid dashed; rows outside the radar swath cropped."""
    import cv2
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if "rgb" in arrays:
        bg, what = arrays["rgb"].transpose(1, 2, 0).copy(), "optical"
    else:
        s = arrays["sar"].astype(np.float32)
        ch = []
        for b in (0, 3, 1):
            v = s[b][s[b] > 0]
            lo, hi = np.percentile(v, [2, 98])
            ch.append(np.clip((s[b] - lo) / (hi - lo), 0, 1))
        bg, what = (np.stack(ch, -1) * 255).astype(np.uint8), "SAR (HH, VV, HV)"
    edge = (inst > 0) & (cv2.dilate(inst.astype(np.float32), np.ones((3, 3))) != inst.astype(np.float32))
    edge |= (inst > 0) & (cv2.erode(inst.astype(np.float32), np.ones((3, 3))) != inst.astype(np.float32))
    bg[edge] = (37, 125, 224) if "rgb" in arrays else (244, 114, 48)   # orange stays visible on SAR
    rows = np.nonzero((arrays["sar"] > 0).any(0).any(1))[0]               # crop the no-data band
    r0, r1 = (rows.min(), rows.max() + 1) if len(rows) else (0, inst.shape[0])
    bg = bg[r0:r1]
    H, W = bg.shape[:2]
    fig, ax = plt.subplots(figsize=(W / 160, H / 160 + 0.5), dpi=160)
    ax.imshow(bg)
    S = ck["size"]
    for x in range(S, W, S):
        ax.axvline(x - 0.5, color="white", lw=0.8, ls=(0, (4, 4)))
    for y in range(S, inst.shape[0], S):
        if r0 < y < r1:
            ax.axhline(y - r0 - 0.5, color="white", lw=0.8, ls=(0, (4, 4)))
    name = {"sar": "SAR", "rgb": "optical", "fusion": "SAR + optical"}[ck["modality"]]
    ax.set_title(f"{len(polys)} buildings found by the {name} model, drawn on the {what} image; "
                 "dashed: 450 m tile edges", loc="left", fontsize=9, color="#1f1f1f")
    ax.axis("off")
    fig.tight_layout()
    fig.savefig(path, facecolor="white", bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--sar", nargs="+", required=True)
    ap.add_argument("--rgb", nargs="*")
    ap.add_argument("--labels", nargs="*", help="SpaceNet label GeoJSONs, to score the scene")
    ap.add_argument("--overlap", type=int, default=128)
    ap.add_argument("--orientation", type=int, choices=[0, 1], help="default: from SpaceNet metadata")
    ap.add_argument("--out", default="outputs/scene.geojson")
    ap.add_argument("--prob-tif", help="also write building/wall probabilities as a GeoTIFF")
    ap.add_argument("--preview", help="PNG of the scene with predicted outlines")
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()
    sar = sorted(p for g in args.sar for p in glob.glob(os.path.expanduser(g)))
    rgb = sorted(p for g in (args.rgb or []) for p in glob.glob(os.path.expanduser(g)))

    t0 = time.time()
    model, ck, th = load_model(args.model, args.device)
    if ck["modality"] in ("rgb", "fusion") and not rgb:
        sys.exit(f"the {ck['modality']} model needs --rgb")
    rot = args.orientation if args.orientation is not None else orientation_of(sar)
    arrays, transform, crs = prepare(sar, rgb, ck["size"])
    t1 = time.time()
    prob, valid, n_win = predict_scene(model, ck, arrays, rot, args.overlap, args.device)
    t2 = time.time()
    min_area = min_area_px(ck["size"])
    inst = postprocess(prob[0], prob[1], valid, min_area=min_area, **th)
    polys = polygons(inst, transform)
    mean_p = {k: {"score": round(float(prob[0][inst == k].mean()), 3)} for k, _, _ in polys}
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    json.dump(to_geojson(polys, crs, mean_p), open(args.out, "w"))
    t3 = time.time()
    H, W = valid.shape
    print(f"{len(sar)} tiles -> scene {W}x{H} px ({W * TILE_M / ck['size'] / 1000:.2f} x {H * TILE_M / ck['size'] / 1000:.2f} km), "
          f"{ck['modality']} model, rotated={bool(rot)}, {n_win} windows (overlap {args.overlap})")
    print(f"{len(polys)} buildings -> {args.out}; time: load+mosaic {t1 - t0:.1f}s, model {t2 - t1:.1f}s, polygons {t3 - t2:.1f}s")
    if args.prob_tif:
        import rasterio

        with rasterio.open(args.prob_tif, "w", driver="GTiff", width=W, height=H, count=2, dtype="uint8",
                           crs=crs, transform=transform, compress="deflate") as f:
            f.write((prob * 255).astype(np.uint8))
    if args.preview:
        save_preview(args.preview, arrays, inst, polys, ck)
    if args.labels:
        labels = sorted(p for g in args.labels for p in glob.glob(os.path.expanduser(g)))
        m, gt = score(inst, labels, transform, valid, min_area)
        print(f"scored against {gt.max()} labelled buildings: F1 {m['f1']:.3f} P {m['precision']:.3f} R {m['recall']:.3f}")


if __name__ == "__main__":
    main()
