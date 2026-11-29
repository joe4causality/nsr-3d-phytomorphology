"""Reference-based metric scale calibration for neural-rendered point clouds.

Neural scene reconstruction (NeRF / 3DGS via Nerfstudio) produces point clouds
in arbitrary, non-metric units. Each scene in the 2024 greenhouse study holds a
strip of green tape of known length (0.91 m). We

1. segment the tape in HSV colour space,
2. take the extent of the segmented points along their first principal axis
   as the tape's digital length ``L_digital``, and
3. compute the global scale factor ``S = L_real / L_digital``.

This module reproduces the method described in Section 2 of the paper
(HSV bounds: hue 0.22-0.45, saturation >= 0.2, value >= 0.3).
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

# Default HSV window for the green reference tape (all values in [0, 1]).
HUE_MIN = 0.22
HUE_MAX = 0.45
SAT_MIN = 0.2
VAL_MIN = 0.3
TAPE_LENGTH_M = 0.91
MIN_POINTS = 10


@dataclass
class ScaleInfo:
    source_ply: str
    real_length_m: float
    measured_length_units: float
    scale_factor: float
    n_tape_points: int

    def save(self, path: str | Path) -> None:
        with open(path, "w") as f:
            json.dump(asdict(self), f, indent=4)


def rgb_to_hsv(rgb: np.ndarray) -> np.ndarray:
    """Vectorised RGB -> HSV for an (N, 3) array in [0, 1].

    Matches ``matplotlib.colors.rgb_to_hsv`` (hue in [0, 1)).
    """
    rgb = np.asarray(rgb, dtype=np.float64)
    r, g, b = rgb[:, 0], rgb[:, 1], rgb[:, 2]
    maxc = rgb.max(axis=1)
    minc = rgb.min(axis=1)
    delta = maxc - minc
    v = maxc
    s = np.where(maxc > 0, delta / np.where(maxc > 0, maxc, 1), 0.0)

    h = np.zeros_like(maxc)
    nz = delta > 0
    safe = np.where(nz, delta, 1.0)
    rc = (maxc - r) / safe
    gc = (maxc - g) / safe
    bc = (maxc - b) / safe
    h = np.where(r == maxc, bc - gc, h)
    h = np.where((g == maxc) & (r != maxc), 2.0 + rc - bc, h)
    h = np.where((b == maxc) & (r != maxc) & (g != maxc), 4.0 + gc - rc, h)
    h = np.where(nz, (h / 6.0) % 1.0, 0.0)
    return np.stack([h, s, v], axis=1)


def green_mask(
    colors: np.ndarray,
    hue_min: float = HUE_MIN,
    hue_max: float = HUE_MAX,
    sat_min: float = SAT_MIN,
    val_min: float = VAL_MIN,
) -> np.ndarray:
    """Boolean mask of points whose colour falls in the green-tape HSV window."""
    hsv = rgb_to_hsv(colors)
    return (
        (hsv[:, 0] >= hue_min)
        & (hsv[:, 0] <= hue_max)
        & (hsv[:, 1] >= sat_min)
        & (hsv[:, 2] >= val_min)
    )


def principal_extent(points: np.ndarray) -> float:
    """Extent of ``points`` along their first principal component."""
    points = np.asarray(points, dtype=np.float64)
    centered = points - points.mean(axis=0)
    cov = np.cov(centered.T)
    eigvals, eigvecs = np.linalg.eigh(cov)
    axis = eigvecs[:, np.argmax(eigvals)]
    proj = centered @ axis
    return float(proj.max() - proj.min())


def estimate_scale(
    points: np.ndarray,
    colors: np.ndarray,
    real_length_m: float = TAPE_LENGTH_M,
    **hsv_kwargs,
) -> tuple[float, float, int]:
    """Return ``(scale_factor, measured_length_units, n_tape_points)``.

    Raises ``ValueError`` if fewer than ``MIN_POINTS`` tape points are found.
    """
    mask = green_mask(colors, **hsv_kwargs)
    n = int(mask.sum())
    if n < MIN_POINTS:
        raise ValueError(f"only {n} green-tape points found; cannot calibrate scale")
    measured = principal_extent(np.asarray(points)[mask])
    return real_length_m / measured, measured, n


def calibrate_ply(
    tape_ply: str | Path,
    real_length_m: float = TAPE_LENGTH_M,
    out_json: str | Path | None = None,
    **hsv_kwargs,
) -> ScaleInfo:
    """Estimate the scale factor from an exported green-tape point cloud."""
    import open3d as o3d

    tape_ply = Path(tape_ply)
    pcd = o3d.io.read_point_cloud(str(tape_ply))
    if not pcd.has_points() or not pcd.has_colors():
        raise ValueError(f"{tape_ply} has no coloured points")
    scale, measured, n = estimate_scale(
        np.asarray(pcd.points), np.asarray(pcd.colors), real_length_m, **hsv_kwargs
    )
    info = ScaleInfo(tape_ply.name, real_length_m, measured, scale, n)
    if out_json is not None:
        info.save(out_json)
    return info
