"""Unit tests on synthetic data (no dataset or GPU needed). Run: pytest -q"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from nsr_phyto.scale_calibration import estimate_scale, green_mask, principal_extent, rgb_to_hsv  # noqa: E402
from nsr_phyto.traits import height_bbox, projected_area, volume_2_5d, volume_occupancy, green_stats  # noqa: E402


def test_rgb_to_hsv_matches_reference():
    rgb = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1], [0.5, 0.5, 0.5], [0.2, 0.6, 0.3]])
    hsv = rgb_to_hsv(rgb)
    assert np.allclose(hsv[0], [0, 1, 1])
    assert np.allclose(hsv[1], [1 / 3, 1, 1])
    assert np.allclose(hsv[2], [2 / 3, 1, 1])
    assert np.allclose(hsv[3], [0, 0, 0.5])
    # green-ish colour: hue = (2 + (b-r)/delta)/6 with delta = 0.4
    assert np.isclose(hsv[4, 0], (2 + (0.3 - 0.2) / 0.4) / 6)


def test_green_mask_selects_tape():
    cols = np.array([[0.2, 0.7, 0.2], [0.6, 0.4, 0.3], [0.05, 0.1, 0.05]])
    assert green_mask(cols).tolist() == [True, False, False]


def test_principal_extent_rotation_invariant():
    rng = np.random.default_rng(0)
    line = np.c_[np.linspace(0, 2.0, 500), rng.normal(0, 1e-3, 500), rng.normal(0, 1e-3, 500)]
    theta = 0.7
    R = np.array([[np.cos(theta), -np.sin(theta), 0], [np.sin(theta), np.cos(theta), 0], [0, 0, 1]])
    assert abs(principal_extent(line @ R.T) - 2.0) < 0.01


def test_estimate_scale_recovers_known_factor():
    rng = np.random.default_rng(1)
    true_scale = 1.86                       # median scale in the 2024 data
    digital_len = 0.91 / true_scale
    tape = np.c_[np.linspace(0, digital_len, 2000), rng.normal(0, 2e-3, 2000), np.zeros(2000)]
    soil = rng.uniform(-1, 1, (3000, 3))
    pts = np.vstack([tape, soil])
    cols = np.vstack([np.tile([0.2, 0.7, 0.25], (2000, 1)), np.tile([0.45, 0.35, 0.25], (3000, 1))])
    s, measured, n = estimate_scale(pts, cols)
    assert n == 2000
    assert abs(s - true_scale) / true_scale < 0.01


def test_traits_on_unit_box():
    step = 0.01
    g = np.arange(0, 0.1, step) + step / 2
    xx, yy, zz = np.meshgrid(g, g, g, indexing="ij")
    cube = np.c_[xx.ravel(), yy.ravel(), zz.ravel()]  # 10x10x10 voxels, 0.1 m side
    assert np.isclose(height_bbox(cube), 0.09)
    assert np.isclose(projected_area(cube, step), 0.01)
    assert np.isclose(volume_occupancy(cube, step), 1e-3)
    assert volume_2_5d(cube, step) > 0


def test_green_stats_float_and_int():
    cols_f = np.array([[0, 100 / 255, 0], [0, 100 / 255, 0], [0, 200 / 255, 0]])
    mean, mode = green_stats(cols_f)
    assert mode == 100 and np.isclose(mean, 400 / 3)
    mean_i, mode_i = green_stats((cols_f * 255).round().astype(np.uint8))
    assert mode_i == 100
