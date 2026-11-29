"""Thin, resumable wrappers around the Nerfstudio CLI.

Each step skips work that already exists, so the whole pipeline can be re-run
safely after an interruption. Folder naming follows the released dataset.
"""
from __future__ import annotations

import shlex
import subprocess
from pathlib import Path
from typing import Iterable

from .config import Config

METHODS = ("nerfacto", "splatfacto")


def run(cmd: list[str], dry_run: bool = False) -> bool:
    print("$", " ".join(shlex.quote(c) for c in cmd), flush=True)
    if dry_run:
        return True
    return subprocess.run(cmd).returncode == 0


def latest_config(method_dir: Path) -> Path | None:
    configs = list(method_dir.glob("**/config.yml")) + list(method_dir.glob("**/config.yaml"))
    return max(configs, key=lambda p: p.stat().st_mtime) if configs else None


def pots(cfg: Config, selected: Iterable[str] | None = None) -> list[str]:
    root = cfg.path("raw_videos")
    names = sorted(p.name for p in root.iterdir() if p.is_dir()) if root.exists() else []
    return [n for n in names if not selected or n in set(selected)]


# --------------------------------------------------------------------------- #
def process(cfg: Config, pot: str, dry_run: bool = False) -> None:
    """COLMAP pose estimation + frame extraction (ns-process-data video)."""
    out_pot = cfg.path("colmap") / f"{pot}_ns_colmap"
    for vid in sorted((cfg.path("raw_videos") / pot).glob("*.mp4")):
        target = out_pot / f"{vid.stem}_ns_colmap"
        if (target / "transforms.json").exists():
            print(f"skip {vid.name}: already processed")
            continue
        run(["ns-process-data", "video", "--data", str(vid), "--output-dir", str(target)], dry_run)


def train(cfg: Config, pot: str, method: str, dry_run: bool = False) -> None:
    in_pot = cfg.path("colmap") / f"{pot}_ns_colmap"
    out_pot = cfg.path("train") / f"{pot}_ns_train"
    if not in_pot.exists():
        print(f"no COLMAP data for {pot}; run `process` first")
        return
    for ds in sorted(d for d in in_pot.iterdir() if (d / "transforms.json").exists()):
        exp = f"{ds.name.replace('_ns_colmap', '')}_ns_train"
        if latest_config(out_pot / exp / method):
            print(f"skip {exp}: already trained with {method}")
            continue
        run([
            "ns-train", method, "--data", str(ds),
            "--max-num-iterations", str(cfg["train"]["max_num_iterations"]),
            "--output-dir", str(out_pot), "--experiment-name", exp,
            "--viewer.quit-on-train-completion", "True",
        ], dry_run)


def evaluate(cfg: Config, pot: str, dry_run: bool = False) -> None:
    train_pot = cfg.path("train") / f"{pot}_ns_train"
    if not train_pot.exists():
        return
    for exp in sorted(d for d in train_pot.iterdir() if d.is_dir()):
        video = exp.name.replace("_ns_train", "")
        for method in METHODS:
            c = latest_config(exp / method)
            if not c:
                continue
            out = cfg.path("eval") / f"{pot}_ns_eval" / f"{method}_eval" / f"{video}.json"
            if out.exists():
                continue
            out.parent.mkdir(parents=True, exist_ok=True)
            run(["ns-eval", "--load-config", str(c), "--output-path", str(out)], dry_run)


def export(cfg: Config, pot: str, crop: str, dry_run: bool = False) -> None:
    """Export a cropped nerfacto point cloud. ``crop`` is 'green_tape' or 'plants'."""
    ex = cfg["export"]
    box = ex[crop]
    train_pot = cfg.path("train") / f"{pot}_ns_train"
    if not train_pot.exists():
        return
    for exp in sorted(d for d in train_pot.iterdir() if d.is_dir()):
        video = exp.name.replace("_ns_train", "")
        c = latest_config(exp / "nerfacto")
        if not c:
            continue
        out_dir = cfg.path("export") / f"{pot}_ns_export" / "nerfacto_pcd" / f"{video}_pcd"
        target = out_dir / f"{box['prefix']}_{video}.ply"
        if target.exists():
            continue
        out_dir.mkdir(parents=True, exist_ok=True)
        ok = run([
            "ns-export", "pointcloud", "--load-config", str(c), "--output-dir", str(out_dir),
            "--num-points", str(box["num_points"]),
            "--remove-outliers", str(ex["remove_outliers"]),
            "--normal-method", ex["normal_method"],
            "--save-world-frame", str(ex["save_world_frame"]),
            "--obb-center", *map(str, box["obb_center"]),
            "--obb-rotation", *map(str, box["obb_rotation"]),
            "--obb-scale", *map(str, box["obb_scale"]),
        ], dry_run)
        default = out_dir / "point_cloud.ply"
        if ok and default.exists():
            default.replace(target)


def render(cfg: Config, pot: str, dry_run: bool = False) -> None:
    """Render aligned RGB and depth images for every trained nerfacto model."""
    train_pot = cfg.path("train") / f"{pot}_ns_train"
    if not train_pot.exists():
        return
    for exp in sorted(d for d in train_pot.iterdir() if d.is_dir()):
        video = exp.name.replace("_ns_train", "")
        c = latest_config(exp / "nerfacto")
        if not c:
            continue
        out = cfg.path("render") / f"{pot}_ns_render" / f"{video}_ns_render"
        out.mkdir(parents=True, exist_ok=True)
        run(["ns-render", "dataset", "--load-config", str(c), "--output-path", str(out)], dry_run)
