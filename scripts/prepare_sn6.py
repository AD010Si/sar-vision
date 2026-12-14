"""Build compact SpaceNet 6 arrays from S3 (streamed, nothing kept) or a local copy.

    python scripts/prepare_sn6.py --source s3 --out /kaggle/working/sn6 --workers 32
    python scripts/prepare_sn6.py --source ~/datasets/SN6_sample/<extracted root> --out data/sn6_sample

Writes sar.npy (N,4,S,S) uint8, rgb.npy (N,3,S,S) uint8, inst.npy (N,S,S) uint16 and meta.csv.
Split: tiles overlap (strips cross the same ground), so a random split would put the same
buildings in train and test. Instead the area is cut into west-to-east bands by easting:
train (west), val (middle, for choosing checkpoints and thresholds) and test (east, reported
once). A tile must lie entirely inside one band; tiles straddling a cut are dropped.
"""
import argparse
import csv
import glob
import io
import json
import os
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from sarvision.sn6 import S3, TRAIN, list_s3, parse_name, parse_orientations, process_tile  # noqa: E402


def fetch(url, tries=4):
    for t in range(tries):
        try:
            return urllib.request.urlopen(url, timeout=120).read()
        except Exception:
            if t == tries - 1:
                raise
            time.sleep(2 ** t)


def read_tif(data):
    import rasterio
    from rasterio.io import MemoryFile

    if isinstance(data, str):
        with rasterio.open(data) as r:
            return r.read(), tuple(r.bounds)
    with MemoryFile(data) as m, m.open() as r:
        return r.read(), tuple(r.bounds)


def index(source):
    """{(strip, tile): {sar, rgb, geojson}} plus the orientation text."""
    tiles = {}
    if source == "s3":
        for folder, kind in (("SAR-Intensity/", "sar"), ("PS-RGB/", "rgb"), ("geojson_buildings/", "geojson")):
            for k in list_s3(TRAIN + folder):
                tiles.setdefault(parse_name(k), {})[kind] = S3 + k
        orient = fetch(S3 + TRAIN + "SummaryData/SAR_orientations.txt").decode()
    else:
        for folder, kind in (("SAR-Intensity", "sar"), ("PS-RGB", "rgb"), ("geojson_buildings", "geojson")):
            for p in glob.glob(os.path.join(source, folder, "*")):
                tiles.setdefault(parse_name(p), {})[kind] = p
        local = glob.glob(os.path.join(source, "SummaryData", "SAR_orientations.txt"))
        # the train_sample tarball omits this 6 KB file; it is the same for every training tile
        orient = open(local[0]).read() if local else fetch(S3 + TRAIN + "SummaryData/SAR_orientations.txt").decode()
    tiles = {k: v for k, v in tiles.items() if len(v) == 3}
    return dict(sorted(tiles.items())), parse_orientations(orient)


def load(path):
    if path.startswith("http"):
        return fetch(path)
    return path if not path.endswith(".geojson") else open(path, "rb").read()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="s3")
    ap.add_argument("--out", required=True)
    ap.add_argument("--size", type=int, default=512)
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--val-frac", type=float, default=0.1)
    ap.add_argument("--test-frac", type=float, default=0.2)
    args = ap.parse_args()

    tiles, orient = index(args.source)
    keys = list(tiles)[: args.limit or None]
    n, S = len(keys), args.size
    print(f"{n} tiles, {sum(orient.get(k[0], 0) for k in keys)} from orientation-1 strips", flush=True)
    os.makedirs(args.out, exist_ok=True)
    mm = lambda name, shape, dt: np.lib.format.open_memmap(os.path.join(args.out, name), "w+", dt, shape)  # noqa: E731
    sar_a, rgb_a, inst_a = mm("sar.npy", (n, 4, S, S), np.uint8), mm("rgb.npy", (n, 3, S, S), np.uint8), mm("inst.npy", (n, S, S), np.uint16)
    meta = [None] * n

    def work(i):
        strip, tile = keys[i]
        f = tiles[keys[i]]
        sar, bounds = read_tif(load(f["sar"]))
        rgb, rgb_bounds = read_tif(load(f["rgb"]))
        assert np.allclose(bounds, rgb_bounds, atol=1.0), (keys[i], bounds, rgb_bounds)
        gj = json.load(io.BytesIO(load(f["geojson"])))
        rot = orient.get(strip, 0) == 1
        s, r, ins = process_tile(sar, rgb, gj, bounds, S, rot)
        sar_a[i], rgb_a[i], inst_a[i] = s, r, ins
        meta[i] = dict(idx=i, strip=strip, tile=tile, rotated=int(rot),
                       minx=bounds[0], miny=bounds[1], maxx=bounds[2], maxy=bounds[3],
                       nodata=float((s == 0).all(0).mean()), buildings=len(np.unique(ins)) - 1)

    t0 = time.time()
    with ThreadPoolExecutor(args.workers) as ex:
        futs = [ex.submit(work, i) for i in range(n)]
        for k, fu in enumerate(as_completed(futs), 1):
            fu.result()
            if k % 200 == 0 or k == n:
                print(f"  {k}/{n} tiles, {time.time() - t0:.0f} s", flush=True)

    minx = np.array([m["minx"] for m in meta])
    maxx = np.array([m["maxx"] for m in meta])
    c1 = np.quantile(minx, 1 - args.test_frac - args.val_frac)   # train | val
    c2 = np.quantile(minx, 1 - args.test_frac)                   # val | test
    for m in meta:
        m["split"] = ("train" if m["maxx"] <= c1 else "val" if c1 <= m["minx"] and m["maxx"] <= c2
                      else "test" if m["minx"] >= c2 else "drop")
    with open(os.path.join(args.out, "meta.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=meta[0].keys())
        w.writeheader()
        w.writerows(meta)
    for s in ("train", "val", "test", "drop"):
        sel = [m for m in meta if m["split"] == s]
        print(f"{s:5s} {len(sel):5d} tiles, {sum(m['buildings'] for m in sel):6d} building instances", flush=True)
    print(f"easting cuts {c1:.0f} m, {c2:.0f} m; tiles span {minx.min():.0f}-{maxx.max():.0f} m")
    for a in (sar_a, rgb_a, inst_a):
        a.flush()


if __name__ == "__main__":
    main()
