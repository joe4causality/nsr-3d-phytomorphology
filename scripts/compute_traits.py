#!/usr/bin/env python
"""Compute height, projected area, 2.5D / 3D volume and green-channel stats.

Usage
  python scripts/compute_traits.py data/sample/*.ply -o traits.csv
  python scripts/compute_traits.py --glob "/path/GH2024/segmented/**/*.ply" -o traits.csv

Input clouds must already be in metres (i.e. rescaled).
"""
from __future__ import annotations

import argparse
import csv
import glob
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from nsr_phyto.traits import GRID_STEP_M, all_traits  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("plys", nargs="*")
    ap.add_argument("--glob", default=None, help="recursive glob pattern for .ply files")
    ap.add_argument("--step", type=float, default=GRID_STEP_M, help="grid / voxel size in metres")
    ap.add_argument("-o", "--out", default="traits.csv")
    a = ap.parse_args()

    import open3d as o3d

    files = list(a.plys) + (glob.glob(a.glob, recursive=True) if a.glob else [])
    if not files:
        sys.exit("no input .ply files")
    rows = []
    for f in sorted(files):
        pcd = o3d.io.read_point_cloud(f)
        if not pcd.has_points():
            continue
        cols = np.asarray(pcd.colors) if pcd.has_colors() else None
        rows.append({"file": Path(f).name, **all_traits(np.asarray(pcd.points), cols, a.step)})
        print(rows[-1])
    keys = sorted({k for r in rows for k in r}, key=lambda k: (k != "file", k))
    with open(a.out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {len(rows)} rows to {a.out}")


if __name__ == "__main__":
    main()
