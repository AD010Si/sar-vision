import numpy as np
from rasterio.transform import from_origin

from sarvision.scene import blend_weight, polygons, sliding_predict, to_geojson


def test_sliding_predict_is_exact_for_pointwise_models():
    rng = np.random.default_rng(0)
    x = rng.random((3, 700, 1100)).astype(np.float32)
    fn = lambda t: np.stack([t[0] * 2, t[1] + t[2]])  # noqa: E731
    for ov in (0, 128):
        out, n = sliding_predict(fn, x, 512, ov)
        assert np.allclose(out, fn(x), atol=1e-5)
    assert n == 2 * 3            # rows at 0, 188; cols at 0, 384, 588


def test_small_image_is_padded():
    out, n = sliding_predict(lambda t: t[:2], np.ones((2, 100, 200), np.float32), 512, 128)
    assert out.shape == (2, 100, 200) and n == 1 and np.allclose(out, 1)


def test_blend_weight_positive():
    w = blend_weight(512, 128)
    assert w.min() > 0 and w[256, 256] == 1


def test_polygon_georeferencing():
    inst = np.zeros((20, 20), np.int32)
    inst[5:10, 2:6] = 1                       # 4 x 5 px building
    t = from_origin(600000, 5750000, 1.0, 1.0)  # UTM 31N, 1 m pixels
    (k, ring, area), = polygons(inst, t, 0)
    xs, ys = zip(*ring)
    assert area == 20 and (min(xs), max(xs)) == (600002, 600006) and (min(ys), max(ys)) == (5749990, 5749995)
    assert len(ring) == 5        # a clean rectangle: 4 corners + closing point
    gj = to_geojson([(k, ring, area)], "EPSG:32631")
    lon, lat = gj["features"][0]["geometry"]["coordinates"][0][0]
    assert 4.4 < lon < 4.5 and 51.8 < lat < 51.9   # Rotterdam
