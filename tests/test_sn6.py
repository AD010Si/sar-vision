import numpy as np

from sarvision.sn6 import parse_name, parse_orientations, process_tile, sar_to_uint8, touching_border


def test_parse():
    assert parse_name("SN6_Train_AOI_11_Rotterdam_PS-RGB_20190804111224_20190804111453_tile_8679.tif") == \
        ("20190804111224_20190804111453", 8679)
    assert parse_orientations("a_b 1\nc_d 0\n") == {"a_b": 1, "c_d": 0}


def test_sar_quantisation_keeps_nodata():
    sar = np.full((4, 8, 8), 40.0, np.float32)
    sar[:, :, :4] = 0
    q = sar_to_uint8(sar, 4)
    assert q[0, 0, 0] == 0 and q[0, 0, 3] == round(40 * 255 / 80)


def test_touching_border_only_between_buildings():
    inst = np.zeros((10, 20), np.uint16)
    inst[2:8, 2:9], inst[2:8, 9:16] = 1, 2     # two touching houses
    b = touching_border(inst, 3)
    assert b[4, 8] and b[4, 9]                  # the shared wall
    assert not b[4, 2] and not b[2, 5]          # edges next to background are not borders
    assert not b[0, 0]


def test_rasterise_and_rotate():
    bounds = (0.0, 0.0, 100.0, 100.0)           # 100 m tile, north-up: row 0 is y = 100
    gj = {"features": [{"geometry": {"type": "Polygon", "coordinates": [[[0, 90, 0], [10, 90, 0], [10, 100, 0], [0, 100, 0], [0, 90, 0]]]}}]}
    sar, rgb = np.zeros((4, 100, 100), np.float32), np.zeros((3, 100, 100), np.uint8)
    _, _, inst = process_tile(sar, rgb, gj, bounds, 10, rotate=False)
    assert inst[0, 0] == 1 and inst.sum() == 1   # top-left cell
    _, _, inst = process_tile(sar, rgb, gj, bounds, 10, rotate=True)
    assert inst[9, 9] == 1                        # moved to bottom-right


def test_geo_split_buffers_and_nonempty():
    from sarvision.sn6 import geo_split
    rng = np.random.default_rng(0)
    minx = rng.uniform(0, 4000, 3400)          # 4 km wide area, 450 m tiles: bands narrower than a tile
    maxx = minx + 450
    s = geo_split(minx, maxx, 0.1, 0.2)
    n = {k: (s == k).sum() for k in ("train", "val", "test")}
    assert min(n.values()) > 0
    assert abs(n["test"] / 3400 - 0.2) < 0.01 and abs(n["val"] / 3400 - 0.1) < 0.01
    # no tile in one split overlaps (in x) a tile in another split
    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        assert maxx[s == a].max() <= minx[s == b].min() + 1e-9
