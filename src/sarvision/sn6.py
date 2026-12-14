"""SpaceNet 6 (Rotterdam) tiles: SAR + optical + building footprints -> compact arrays.

Each 450 m x 450 m tile has 4-band SAR intensity (HH, HV, VH, VV, float32, already in dB,
0 = no data) and a pansharpened RGB image (uint8) on the same 900 x 900, 0.5 m grid,
plus building polygons in UTM coordinates. `process_tile` resamples both to `size` x `size`,
quantises SAR to uint8 and rasterises an instance map (one id per building).

SAR strips were flown in two opposite directions, so the radar shadow and layover of a
building fall on opposite sides depending on the strip. Following the SpaceNet 6 baseline,
tiles from strips with orientation 1 are rotated 180 degrees so every tile looks the same way.
The rotation is applied to all modalities and labels alike, and recorded in the metadata.
"""
import json
import re
import urllib.parse
import urllib.request

import cv2
import numpy as np

S3 = "https://spacenet-dataset.s3.amazonaws.com/"
TRAIN = "spacenet/SN6_buildings/train/AOI_11_Rotterdam/"
SAR_DB_MAX = 80.0  # SAR dB values (0-75 in practice) are mapped to uint8 as v * 255 / 80
TILE_RE = re.compile(r"_(\d{14}_\d{14})_tile_(\d+)\.")


def parse_name(name):
    """'..._20190804111224_20190804111453_tile_8679.tif' -> ('20190804111224_20190804111453', 8679)."""
    m = TILE_RE.search(name)
    return m.group(1), int(m.group(2))


def list_s3(prefix):
    """All keys under a prefix of the public SpaceNet bucket (ListObjectsV2, paginated)."""
    keys, token = [], None
    while True:
        q = {"list-type": "2", "prefix": prefix}
        if token:
            q["continuation-token"] = token
        xml = urllib.request.urlopen(S3 + "?" + urllib.parse.urlencode(q), timeout=60).read().decode()
        keys += re.findall(r"<Key>([^<]+)</Key>", xml)
        m = re.search(r"<NextContinuationToken>([^<]+)</NextContinuationToken>", xml)
        if not m:
            return keys
        token = m.group(1)


def parse_orientations(text):
    """SAR_orientations.txt lines 'strip orientation' -> {strip: 0 or 1}."""
    out = {}
    for line in text.split("\n"):
        parts = line.split()
        if len(parts) == 2:
            out[parts[0]] = int(parts[1])
    return out


def sar_to_uint8(sar, size):
    """(4, H, W) float32 dB -> (4, size, size) uint8; no-data stays 0."""
    out = np.empty((sar.shape[0], size, size), np.uint8)
    for i, b in enumerate(sar):
        r = cv2.resize(b, (size, size), interpolation=cv2.INTER_AREA)
        out[i] = np.clip(np.rint(r * 255.0 / SAR_DB_MAX), 0, 255)
    return out


def rgb_resize(rgb, size):
    return np.stack([cv2.resize(b, (size, size), interpolation=cv2.INTER_AREA) for b in rgb])


def rasterize_buildings(geojson, bounds, size):
    """Building polygons -> uint16 instance map (0 = background) on the tile grid."""
    from rasterio.features import rasterize
    from rasterio.transform import from_bounds

    feats = geojson["features"] if isinstance(geojson, dict) else json.loads(geojson)["features"]
    shapes = []
    for k, f in enumerate(feats, start=1):
        g = f.get("geometry")
        if not g:
            continue
        strip_z = lambda ring: [pt[:2] for pt in ring]  # noqa: E731
        if g["type"] == "Polygon":
            g = {"type": "Polygon", "coordinates": [strip_z(r) for r in g["coordinates"]]}
        elif g["type"] == "MultiPolygon":
            g = {"type": "MultiPolygon", "coordinates": [[strip_z(r) for r in p] for p in g["coordinates"]]}
        else:
            continue
        shapes.append((g, k))
    if not shapes:
        return np.zeros((size, size), np.uint16)
    return rasterize(shapes, out_shape=(size, size), transform=from_bounds(*bounds, size, size),
                     fill=0, dtype="uint16")


def touching_border(inst, width=3):
    """Pixels of a building that lie within `width` px of a *different* building.

    Rotterdam has long rows of terraced houses; a plain building/background mask merges
    them into one blob. Predicting this border as a second channel lets post-processing
    split touching buildings again.
    """
    k = np.ones((width, width), np.uint8)
    lab = inst.astype(np.int32)
    hi = cv2.dilate(lab.astype(np.float32), k)                       # largest id nearby
    lo_src = np.where(lab == 0, 65535, lab).astype(np.float32)
    lo = cv2.erode(lo_src, k)                                        # smallest building id nearby
    return (lab > 0) & ((hi > lab) | (lo < lab))


def process_tile(sar, rgb, geojson, bounds, size, rotate):
    """Arrays for one tile: sar (4,S,S) uint8, rgb (3,S,S) uint8, inst (S,S) uint16."""
    s, r, i = sar_to_uint8(sar, size), rgb_resize(rgb, size), rasterize_buildings(geojson, bounds, size)
    if rotate:
        s, r, i = (np.ascontiguousarray(np.rot90(a, 2, axes=(-2, -1))) for a in (s, r, i))
    return s, r, i


def geo_split(minx, maxx, val_frac=0.1, test_frac=0.2):
    """West-to-east split by tile centre with a one-tile buffer between bands.

    test = the easternmost test_frac of tiles; val = the next val_frac of tiles west of a
    buffer; train = everything west of a second buffer. A buffer is one tile width, so no
    tile in one split overlaps a tile in another (tiles from different strips overlap the
    same ground). Band widths come from the tile positions themselves, so each split is
    non-empty whatever the spatial layout. Returns an array of 'train'/'val'/'test'/'drop'.
    """
    minx, maxx = np.asarray(minx, float), np.asarray(maxx, float)
    cx, w = (minx + maxx) / 2, float((maxx - minx).max())
    n = len(cx)
    xs = np.sort(cx)
    c2 = xs[n - max(1, int(round(test_frac * n)))]          # test: cx >= c2
    west_of_buf = xs[xs < c2 - w]                            # candidates for val, clear of test
    k = len(west_of_buf) - max(1, int(round(val_frac * n)))
    if k <= 0:
        raise ValueError("area too narrow for a buffered train/val/test split")
    c1 = west_of_buf[k]                                      # val: c1 <= cx < c2 - w
    out = np.full(n, "drop", dtype=object)
    out[cx >= c2] = "test"
    out[(cx >= c1) & (cx < c2 - w)] = "val"
    out[cx < c1 - w] = "train"
    return out
