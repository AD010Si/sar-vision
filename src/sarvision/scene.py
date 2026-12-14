"""Full-scene inference on georeferenced rasters: mosaic, sliding windows, polygons, GeoJSON."""
import cv2
import numpy as np


def mosaic(paths):
    """Merge GeoTIFF tiles (same CRS) into one array. Returns (C,H,W), affine transform, crs."""
    import rasterio
    from rasterio.merge import merge

    srcs = [rasterio.open(p) for p in paths]
    try:
        arr, transform = merge(srcs, nodata=0)
        return arr, transform, srcs[0].crs
    finally:
        for s in srcs:
            s.close()


def resample(arr, transform, res):
    """Resample (C,H,W) to `res` metres per pixel (area averaging). Returns array, transform."""
    from rasterio.transform import Affine

    h, w = arr.shape[1:]
    sx = transform.a
    H, W = int(round(h * abs(transform.e) / res)), int(round(w * sx / res))
    out = np.stack([cv2.resize(b.astype(np.float32), (W, H), interpolation=cv2.INTER_AREA) for b in arr])
    t = transform * Affine.scale(w / W, h / H)
    return out, t


def blend_weight(win, overlap):
    """Weights that fall off linearly over `overlap` px at the window edges (never zero)."""
    if overlap <= 0:
        return np.ones((win, win), np.float32)
    ramp = np.minimum(np.arange(win) + 1, np.arange(win)[::-1] + 1) / overlap
    r = np.clip(ramp, 1e-3, 1).astype(np.float32)
    return np.outer(r, r)


def sliding_predict(fn, x, win=512, overlap=128, out_ch=2):
    """Apply fn((C,win,win)) -> (out_ch,win,win) over a large (C,H,W) array and blend.

    Windows step by win - overlap and the last row/column of windows is shifted to end
    exactly at the image edge, so no padding is fed to the model (except for images smaller
    than one window, which are zero-padded).
    """
    C, H, W = x.shape
    if H < win or W < win:
        pad = np.zeros((C, max(H, win), max(W, win)), x.dtype)
        pad[:, :H, :W] = x
        out, n = sliding_predict(fn, pad, win, overlap, out_ch)
        return out[:, :H, :W], n
    step = win - overlap
    ys = sorted(set(list(range(0, H - win + 1, step)) + [H - win]))
    xs = sorted(set(list(range(0, W - win + 1, step)) + [W - win]))
    acc = np.zeros((out_ch, H, W), np.float32)
    wsum = np.zeros((H, W), np.float32)
    w = blend_weight(win, overlap)
    for y in ys:
        for x0 in xs:
            acc[:, y:y + win, x0:x0 + win] += fn(x[:, y:y + win, x0:x0 + win]) * w
            wsum[y:y + win, x0:x0 + win] += w
    return acc / wsum, len(ys) * len(xs)


def polygons(inst, transform, tolerance_px=0.5):
    """Instance map -> list of (id, exterior ring in map coordinates, area in map units^2).

    Outlines follow pixel edges (rasterio.features.shapes), then drop vertices that deviate
    less than tolerance_px from a straight line (Douglas-Peucker), which removes most of the
    pixel staircase without moving the outline by more than half a pixel.
    """
    from rasterio.features import shapes

    best = {}
    for geom, k in shapes(inst.astype(np.int32), mask=inst > 0, connectivity=4):
        ring = np.array(geom["coordinates"][0], np.float32)
        a = cv2.contourArea(ring)
        if a > best.get(int(k), (0, None))[0]:
            best[int(k)] = (a, ring)
    px_area = abs(transform.a * transform.e)
    counts = np.bincount(inst.ravel().astype(np.int64))
    out = []
    for k in sorted(best):
        ring = best[k][1][:-1]                       # drop the closing point; re-added below
        if tolerance_px > 0:
            ring = cv2.approxPolyDP(ring.reshape(-1, 1, 2), tolerance_px, True)[:, 0, :]
        if len(ring) < 3:
            continue
        c, r = ring[:, 0].astype(np.float64), ring[:, 1].astype(np.float64)
        t = transform
        xs, ys = t.a * c + t.b * r + t.c, t.d * c + t.e * r + t.f
        pts = list(zip(xs, ys))
        pts.append(pts[0])
        out.append((k, pts, float(counts[k]) * px_area))
    return out


def to_geojson(polys, crs, props=None):
    """Polygons in `crs` -> GeoJSON FeatureCollection in WGS84 lon/lat (RFC 7946)."""
    from rasterio.warp import transform as warp

    feats = []
    for k, ring, area in polys:
        lon, lat = warp(crs, "EPSG:4326", [p[0] for p in ring], [p[1] for p in ring])
        p = {"id": int(k), "area_m2": round(area, 1)}
        if props:
            p.update(props.get(k, {}))
        feats.append({"type": "Feature", "properties": p,
                      "geometry": {"type": "Polygon", "coordinates": [[[round(a, 7), round(b, 7)] for a, b in zip(lon, lat)]]}})
    return {"type": "FeatureCollection", "features": feats}


def rasterize_labels(geojsons, transform, shape):
    """Merge SpaceNet tile label files into one instance map on a scene grid. A building cut by
    a tile edge appears in both tiles' files with the same Building_ID; it becomes one instance."""
    from rasterio.features import rasterize

    ids, shapes = {}, []
    for gj in geojsons:
        for f in gj["features"]:
            g = f.get("geometry")
            if not g or g["type"] not in ("Polygon", "MultiPolygon"):
                continue
            b = f["properties"].get("Building_ID")
            k = ids.setdefault(b, len(ids) + 1)
            strip = lambda r: [pt[:2] for pt in r]  # noqa: E731
            coords = ([strip(r) for r in g["coordinates"]] if g["type"] == "Polygon"
                      else [[strip(r) for r in p] for p in g["coordinates"]])
            shapes.append(({"type": g["type"], "coordinates": coords}, k))
    if not shapes:
        return np.zeros(shape, np.int32)
    return rasterize(shapes, out_shape=shape, transform=transform, fill=0, dtype="int32")
