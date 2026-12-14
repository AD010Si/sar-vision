"""Speckle: the grainy texture of SAR images, and the Lee filter that reduces it.

A radar resolution cell holds many scatterers whose echoes add with random phases, so
the measured intensity is the true backscatter *multiplied* by random noise. Over a
uniform surface such as calm sea, mean and standard deviation then grow together;
their ratio (coefficient of variation, Cu = 1/sqrt(looks)) is a property of the
sensor's processing, not of the scene.

The Lee filter (Lee, 1980) uses that: in each window it compares the local variance
with what speckle alone would produce. Where they match (flat sea), it outputs the
local mean; where the variance is much higher (a ship's edge, a coastline), it keeps
the pixel. Ordinary blurring cannot tell the two apart.
"""
import cv2
import numpy as np


def local_stats(img, size):
    img = img.astype(np.float64)
    mean = cv2.boxFilter(img, -1, (size, size), borderType=cv2.BORDER_REFLECT)
    sq = cv2.boxFilter(img * img, -1, (size, size), borderType=cv2.BORDER_REFLECT)
    return mean, np.maximum(sq - mean * mean, 0)


def estimate_cu(img, size=7, quantile=0.1):
    """Speckle coefficient of variation from the most uniform windows (lowest local CV)."""
    mean, var = local_stats(img, size)
    cv = np.sqrt(var) / np.maximum(mean, 1e-6)
    valid = mean > 5  # skip near-black borders and no-data
    return float(np.quantile(cv[valid], quantile)) if valid.any() else 0.25


def lee_filter(img, size=7, cu=None):
    """Lee filter on a single-channel image. cu: speckle coefficient of variation (estimated if None)."""
    x = img.astype(np.float64)
    cu = estimate_cu(x, size) if cu is None else cu
    mean, var = local_stats(x, size)
    # weight -> 0 where the local variance is what speckle alone explains, -> 1 at real structure
    k = (var - (mean * cu) ** 2) / np.maximum(var * (1 + cu ** 2), 1e-9)
    k = np.clip(k, 0, 1)
    out = mean + k * (x - mean)
    return np.clip(out, 0, 255).astype(img.dtype) if img.dtype == np.uint8 else out


def enl(region):
    """Equivalent number of looks of a uniform region: mean^2 / variance (higher = less speckle)."""
    r = region.astype(np.float64)
    return float(r.mean() ** 2 / max(r.var(), 1e-9))
