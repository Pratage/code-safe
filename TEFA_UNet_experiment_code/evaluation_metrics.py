import math

import numpy as np
from scipy import ndimage


REGION_NAMES = ("WT", "TC", "ET")


def binary_dice(pred, target):
    pred = pred.astype(bool)
    target = target.astype(bool)
    denom = pred.sum() + target.sum()
    if denom == 0:
        return 1.0
    return 2.0 * np.logical_and(pred, target).sum() / denom


def hd95_numpy(pred, target):
    pred = pred.astype(bool)
    target = target.astype(bool)
    if not pred.any() and not target.any():
        return 0.0
    if not pred.any() or not target.any():
        return np.nan
    structure = ndimage.generate_binary_structure(pred.ndim, 1)
    pred_surface = np.logical_xor(
        pred, ndimage.binary_erosion(pred, structure=structure, border_value=0)
    )
    target_surface = np.logical_xor(
        target, ndimage.binary_erosion(target, structure=structure, border_value=0)
    )
    pred_distance = ndimage.distance_transform_edt(~pred_surface)
    target_distance = ndimage.distance_transform_edt(~target_surface)
    distances = np.concatenate([
        target_distance[pred_surface],
        pred_distance[target_surface],
    ])
    return float(np.percentile(distances, 95))


def summarize(values):
    values = np.asarray(values, dtype=np.float64)
    values = values[np.isfinite(values)]
    if values.size == 0:
        return np.nan, np.nan, np.nan, np.nan, 0
    mean = float(values.mean())
    sd = float(values.std(ddof=1)) if values.size > 1 else 0.0
    ci = 1.96 * sd / math.sqrt(values.size) if values.size > 1 else 0.0
    return mean, sd, mean - ci, mean + ci, int(values.size)
