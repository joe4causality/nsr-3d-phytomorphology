#!/usr/bin/env python
"""End-to-end video -> metric point cloud pipeline.

Steps (run all, or pick with --steps):
  process   COLMAP poses + frames          (ns-process-data video)
  train     nerfacto / splatfacto models   (ns-train, 30k iterations)
  eval      PSNR / SSIM / LPIPS / FPS       (ns-eval)
  export    cropped green-tape + plant clouds (ns-export pointcloud)
  scale     green-tape HSV + PCA scale factor -> scale_info.json
  rescale   2x SOR denoise + metric rescale -> rescaled_cropped_plants_pot_*.ply
  render    aligned RGB + depth images       (ns-render dataset)

Examples
  python scripts/run_pipeline.py --data-root /path/to/GH2024 --pots pot_24 pot_55
  python scripts/run_pipeline.py --steps scale rescale --data-root /path/to/GH2024
  python scripts/run_pipeline.py --dry-run          # print commands only
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from nsr_phyto import nerfstudio_runner as ns  # noqa: E402
from nsr_phyto.config import load_config  # noqa: E402
from nsr_phyto.denoise import rescale_folder  # noqa: E402
from nsr_phyto.scale_calibration import calibrate_ply  # noqa: E402

ALL_STEPS = ["process", "train", "eval", "export", "scale", "rescale", "render"]


def scale_step(cfg, pot: str) -> None:
    root = cfg.path("export") / f"{pot}_ns_export" / "nerfacto_pcd"
    s = cfg["scale"]
    for scene in sorted(d for d in root.glob("*_pcd") if d.is_dir()):
        tapes = sorted(scene.glob("green_tape_*.ply"))
        if not tapes:
            continue
        try:
            info = calibrate_ply(tapes[0], s["real_length_m"], scene / "scale_info.json", **s["hsv"])
            print(f"{scene.name}: measured {info.measured_length_units:.4f} -> S = {info.scale_factor:.4f}")
        except ValueError as e:
            print(f"{scene.name}: {e}")


def rescale_step(cfg, pot: str) -> None:
    root = cfg.path("export") / f"{pot}_ns_export" / "nerfacto_pcd"
    for scene in sorted(d for d in root.glob("*_pcd") if d.is_dir()):
        out = rescale_folder(scene)
        print(f"{scene.name}: {'-> ' + out.name if out else 'skipped (no plant cloud or scale_info.json)'}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None, help="pipeline YAML (default: configs/pipeline.yaml)")
    ap.add_argument("--data-root", default=None, help="dataset root (overrides config / NSR_DATA_ROOT)")
    ap.add_argument("--pots", nargs="*", help="pot folders to process (default: all)")
    ap.add_argument("--steps", nargs="*", choices=ALL_STEPS, default=ALL_STEPS)
    ap.add_argument("--methods", nargs="*", choices=ns.METHODS, default=None)
    ap.add_argument("--dry-run", action="store_true", help="print Nerfstudio commands without running")
    a = ap.parse_args()

    cfg = load_config(a.config, a.data_root)
    methods = a.methods or cfg["train"]["methods"]
    pots = a.pots or ns.pots(cfg)
    if not pots:
        sys.exit(f"no pot folders found under {cfg.path('raw_videos')}")

    for pot in pots:
        print(f"\n=== {pot} ===")
        if "process" in a.steps:
            ns.process(cfg, pot, a.dry_run)
        if "train" in a.steps:
            for m in methods:
                ns.train(cfg, pot, m, a.dry_run)
        if "eval" in a.steps:
            ns.evaluate(cfg, pot, a.dry_run)
        if "export" in a.steps:
            ns.export(cfg, pot, "green_tape", a.dry_run)
            ns.export(cfg, pot, "plants", a.dry_run)
        if "scale" in a.steps and not a.dry_run:
            scale_step(cfg, pot)
        if "rescale" in a.steps and not a.dry_run:
            rescale_step(cfg, pot)
        if "render" in a.steps:
            ns.render(cfg, pot, a.dry_run)


if __name__ == "__main__":
    main()
