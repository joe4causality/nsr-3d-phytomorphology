"""Phytomorphological traits from metric (rescaled) point clouds.

The paper extracted traits in CloudCompare (v2.14). The functions here are
Python equivalents of those steps, for scripted use on the released clouds:

* ``height_bbox``      - Z_max - Z_min of the cloud (bounding-box height).
* ``volume_2_5d``      - rasterise onto a 1 mm grid along Z, cell height = mean
                         Z of the points in the cell, integrate down to the
                         basal plane (includes intra-canopy empty space).
* ``projected_area``   - occupied area of that same grid (top-down footprint).
* ``volume_occupancy`` - subsample to 1 mm minimum spacing (voxel occupancy);
                         each kept point counts as 1 mm^3 ("3D volume").
* ``green_stats``      - mean and mode of the 8-bit green channel.

Small numerical differences from CloudCompare are expected (e.g. its spatial
subsampling is a minimum-distance filter, here approximated by voxel
occupancy at the same resolution).
"""
from __future__ import annotations

import numpy as np

GRID_STEP_M = 0.001  # 1 mm, as in the paper


def height_bbox(points: np.ndarray) -> float:
    z = np.asarray(points)[:, 2]
    return float(z.max() - z.min())


def _grid_heights(points: np.ndarray, step: float = GRID_STEP_M):
    pts = np.asarray(points, dtype=np.float64)
    ij = np.floor(pts[:, :2] / step).astype(np.int64)
    _, inv = np.unique(ij, axis=0, return_inverse=True)
    inv = inv.ravel()
    sums = np.bincount(inv, weights=pts[:, 2])
    counts = np.bincount(inv)
    return sums / counts  # mean Z per occupied cell


def projected_area(points: np.ndarray, step: float = GRID_STEP_M) -> float:
    """Top-down projected area (m^2) of occupied grid cells."""
    return float(len(_grid_heights(points, step)) * step * step)


def volume_2_5d(points: np.ndarray, step: float = GRID_STEP_M,
                base_z: float | None = None) -> float:
    """2.5D height-field volume (m^3) between the canopy surface and ``base_z``.

    ``base_z`` defaults to the minimum Z of the cloud.
    """
    pts = np.asarray(points)
    base = pts[:, 2].min() if base_z is None else base_z
    h = _grid_heights(pts, step) - base
    return float(np.clip(h, 0, None).sum() * step * step)


def volume_occupancy(points: np.ndarray, step: float = GRID_STEP_M) -> float:
    """Occupancy ('3D') volume in m^3: number of occupied voxels x step^3."""
    vox = np.unique(np.floor(np.asarray(points) / step).astype(np.int64), axis=0)
    return float(len(vox) * step ** 3)


def green_stats(colors: np.ndarray) -> tuple[float, int]:
    """Mean and mode of the green channel on the 0-255 scale.

    ``colors`` may be floats in [0, 1] (Open3D) or integers in [0, 255].
    """
    c = np.asarray(colors)
    g = c[:, 1] * 255.0 if c.dtype.kind == "f" and c.max() <= 1.0 else c[:, 1].astype(float)
    g8 = np.clip(np.rint(g), 0, 255).astype(int)
    return float(g.mean()), int(np.bincount(g8, minlength=256).argmax())


def all_traits(points: np.ndarray, colors: np.ndarray | None = None,
               step: float = GRID_STEP_M) -> dict:
    out = {
        "height_m": height_bbox(points),
        "projected_area_m2": projected_area(points, step),
        "volume_2_5d_m3": volume_2_5d(points, step),
        "volume_3d_m3": volume_occupancy(points, step),
        "n_points": int(len(points)),
    }
    if colors is not None and len(colors):
        out["green_mean"], out["green_mode"] = green_stats(colors)
    return out
