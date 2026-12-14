"""M4 experiment: does whole-scene inference beat tile-by-tile inference?

On a scene of adjacent SpaceNet 6 test tiles, compare
  per tile      each tile predicted and split into buildings on its own (as in M3)
  stitched      the same per-tile windows (no overlap), post-processed as one scene
  overlap N     overlapping 512 px windows, blended, post-processed as one scene
against scene labels in which buildings cut by tile edges are merged (same Building_ID).

    python scripts/m4_scene_eval.py --scene ~/datasets/SN6_scene
"""
import argparse
import glob
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.insert(0, os.path.dirname(__file__))
from infer_scene import load_model, orientation_of, predict_scene, prepare  # noqa: E402
from sarvision.buildings import f1, match_counts, matched_gt  # noqa: E402
from sarvision.scene import rasterize_labels  # noqa: E402
from sarvision.seg import gt_instances, min_area_px, postprocess  # noqa: E402


def run(model_path, scene, overlaps):
    model, ck, th = load_model(model_path)
    S = ck["size"]
    sar = sorted(glob.glob(os.path.join(scene, "SAR-Intensity", "*.tif")))
    rgb = sorted(glob.glob(os.path.join(scene, "PS-RGB", "*.tif"))) if ck["modality"] != "sar" else []
    rot = orientation_of(sar)
    arrays, transform, crs = prepare(sar, rgb, S)
    valid = (arrays["sar"] > 0).any(0)
    H, W = valid.shape
    ma = min_area_px(S)
    labels = [json.load(open(p)) for p in sorted(glob.glob(os.path.join(scene, "geojson_buildings", "*.geojson")))]
    gt = gt_instances(rasterize_labels(labels, transform, (H, W)), valid, ma)
    # ground-truth buildings crossing an internal tile edge (tiles are 512 px on this grid)
    edges = np.zeros((H, W), bool)
    edges[:, [x for x in range(S, W, S)]] = True
    edges[[y for y in range(S, H, S)], :] = True
    crossing = np.zeros(gt.max(), bool)
    ids = np.unique(gt[edges])
    crossing[ids[ids > 0] - 1] = True

    rows = []

    def record(name, inst, secs):
        m = f1(*match_counts(inst, gt))
        fnd = matched_gt(inst, gt)
        rows.append(dict(method=name, f1=m["f1"], precision=m["precision"], recall=m["recall"],
                         n_pred=int(inst.max()), edge_recall=fnd[crossing].mean(), inner_recall=fnd[~crossing].mean(),
                         seconds=secs))

    # per tile: predict and post-process each tile alone, then place it in the scene
    t0 = time.time()
    inst = np.zeros((H, W), np.int64)
    probs_tiles = np.zeros((2, H, W), np.float32)
    nxt = 0
    for p in sar:
        partner = [r for r in rgb if os.path.basename(p).split("_tile_")[1] == os.path.basename(r).split("_tile_")[1]]
        a, t, _ = prepare([p], partner, S)
        pr, v, _ = predict_scene(model, ck, a, rot, 0)
        r0, c0 = int(round((t.f - transform.f) / transform.e)), int(round((t.c - transform.c) / transform.a))
        probs_tiles[:, r0:r0 + S, c0:c0 + S] = pr
        ti = postprocess(pr[0], pr[1], v, min_area=ma, **th).astype(np.int64)
        inst[r0:r0 + S, c0:c0 + S] = np.where(ti > 0, ti + nxt, 0)
        nxt += int(ti.max())
    record("per tile (M3)", inst, time.time() - t0)
    record("stitched, no overlap", postprocess(probs_tiles[0], probs_tiles[1], valid, min_area=ma, **th), time.time() - t0)
    for ov in overlaps:
        t0 = time.time()
        pr, _, n = predict_scene(model, ck, arrays, rot, ov)
        record(f"overlap {ov} px ({n} windows)", postprocess(pr[0], pr[1], valid, min_area=ma, **th), time.time() - t0)
    return rows, dict(tiles=len(sar), size=(W, H), gt=int(gt.max()), crossing=int(crossing.sum()), modality=ck["modality"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", default=os.path.expanduser("~/datasets/SN6_scene"))
    ap.add_argument("--models", nargs="+", default=["runs/seg_sar/best.pt", "runs/seg_fusion/best.pt"])
    ap.add_argument("--overlaps", type=int, nargs="+", default=[128, 256])
    args = ap.parse_args()
    lines = []
    for mp in args.models:
        rows, info = run(mp, args.scene, args.overlaps)
        lines.append(f"\n{info['modality']} model: {info['tiles']} tiles, scene {info['size'][0]}x{info['size'][1]} px, "
                     f"{info['gt']} labelled buildings ({info['crossing']} cross a tile edge)")
        for r in rows:
            lines.append(f"  {r['method']:28s} F1 {r['f1']:.3f}  P {r['precision']:.3f}  R {r['recall']:.3f}  "
                         f"predicted {r['n_pred']:4d}  recall: edge-crossing {r['edge_recall']:.2f} / other {r['inner_recall']:.2f}  "
                         f"CPU {r['seconds']:.1f}s")
        print("\n".join(lines[-len(rows) - 1:]), flush=True)
    os.makedirs("docs/results", exist_ok=True)
    open("docs/results/scene_eval.txt", "w").write("\n".join(lines).strip() + "\n")


if __name__ == "__main__":
    main()
