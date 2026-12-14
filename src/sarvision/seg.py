"""Building segmentation: inputs, model, loss and post-processing for SpaceNet 6 arrays."""
import cv2
import numpy as np

from .buildings import drop_small
from .sn6 import touching_border

MODALITIES = {"sar": ("sar",), "rgb": ("rgb",), "fusion": ("sar", "rgb")}
TILE_M = 450.0   # tile side in metres
MIN_AREA_M2 = 20.0  # SpaceNet 6 ignores buildings under 80 px at 0.5 m


def min_area_px(size):
    return int(round(MIN_AREA_M2 / (TILE_M / size) ** 2))


def stack(arrays, modality, i):
    """Channels of tile i for a modality, uint8 (C, S, S)."""
    return np.concatenate([arrays[k][i] for k in MODALITIES[modality]])


def channel_stats(arrays, modality, idx, n=200, seed=0):
    """Per-channel mean/std over valid (non-no-data) pixels of up to n training tiles."""
    rng = np.random.default_rng(seed)
    pick = rng.choice(idx, min(n, len(idx)), replace=False)
    vals = []
    for i in pick:
        x = stack(arrays, modality, i)
        vals.append(x.reshape(x.shape[0], -1)[:, valid_mask(arrays, i).ravel()])
    v = np.concatenate(vals, 1).astype(np.float64)
    return v.mean(1).astype(np.float32), (v.std(1) + 1e-6).astype(np.float32)


def targets(inst):
    """(2, S, S) float32: building, touching border."""
    return np.stack([inst > 0, touching_border(inst)]).astype(np.float32)


def valid_mask(arrays, i):
    return (arrays["sar"][i] > 0).any(0)


def build_model(in_channels, encoder="resnet34", pretrained=True):
    import segmentation_models_pytorch as smp

    return smp.Unet(encoder, encoder_weights="imagenet" if pretrained else None,
                    in_channels=in_channels, classes=2)


def load_except_first_conv(model, state):
    """Copy weights from a model trained on other inputs; the first conv (input-specific) is kept."""
    own = model.state_dict()
    keep = {k: v for k, v in state.items() if k in own and own[k].shape == v.shape}
    own.update(keep)
    model.load_state_dict(own)
    return len(keep), len(own)


def postprocess(prob, border, valid=None, t_mask=0.5, t_seed=0.6, t_border=0.5, min_area=26):
    """Probabilities -> instance map. Seeds are confident building pixels away from shared walls;
    a watershed grows each seed back over the building mask, splitting touching houses."""
    mask = prob > t_mask
    if valid is not None:
        mask &= valid
    seeds = (prob > t_seed) & (border < t_border) & mask
    n, markers = cv2.connectedComponents(seeds.astype(np.uint8), connectivity=4)
    if n <= 1:
        return np.zeros(prob.shape, np.int32)
    markers = markers.astype(np.int32)
    markers[~mask] = n                                   # background marker
    img = cv2.cvtColor((prob * 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)
    cv2.watershed(255 - img, markers)
    markers[(markers == n) | (markers < 0)] = 0
    markers[~mask] = 0
    return drop_small(markers, min_area)


def gt_instances(inst, valid, min_area):
    """Ground truth for scoring: drop buildings under min_area or mostly in no-data."""
    inst = inst.astype(np.int64)
    if inst.max() == 0:
        return inst
    tot = np.bincount(inst.ravel(), minlength=inst.max() + 1)
    inside = np.bincount(inst[valid], minlength=inst.max() + 1)
    bad = np.nonzero(inside < 0.5 * np.maximum(tot, 1))[0]
    inst = np.where(np.isin(inst, bad), 0, inst)
    return drop_small(inst, min_area)
