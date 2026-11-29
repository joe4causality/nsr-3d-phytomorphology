"""Denoising and metric rescaling of exported plant point clouds."""
from __future__ import annotations

import json
from pathlib import Path

# Double-pass statistical outlier removal (SOR) settings used in the paper.
SOR_NB_NEIGHBORS = 20
SOR_STD_RATIO = 1.0
SOR_PASSES = 2


def denoise_and_rescale(pcd, scale_factor: float,
                        nb_neighbors: int = SOR_NB_NEIGHBORS,
                        std_ratio: float = SOR_STD_RATIO,
                        passes: int = SOR_PASSES):
    """Apply ``passes`` rounds of SOR, then scale about the origin.

    ``pcd`` is an ``open3d.geometry.PointCloud``; a new cloud is returned.
    """
    for _ in range(passes):
        pcd, _ = pcd.remove_statistical_outlier(nb_neighbors=nb_neighbors, std_ratio=std_ratio)
    pcd.scale(scale_factor, center=(0.0, 0.0, 0.0))
    return pcd


def rescale_folder(scene_dir: str | Path, overwrite: bool = False) -> Path | None:
    """Rescale ``cropped_plants_pot_*.ply`` in one exported scene folder.

    Reads ``scale_info.json`` from the same folder and writes
    ``rescaled_<name>.ply``. Returns the output path, or ``None`` if skipped.
    """
    import open3d as o3d

    scene_dir = Path(scene_dir)
    plants = sorted(scene_dir.glob("cropped_plants_pot_*.ply"))
    info_path = scene_dir / "scale_info.json"
    if not plants or not info_path.exists():
        return None
    src = plants[0]
    out = scene_dir / f"rescaled_{src.name}"
    if out.exists() and not overwrite:
        return out
    scale = json.loads(info_path.read_text())["scale_factor"]
    pcd = o3d.io.read_point_cloud(str(src))
    if not pcd.has_points():
        return None
    pcd = denoise_and_rescale(pcd, scale)
    o3d.io.write_point_cloud(str(out), pcd)
    return out
