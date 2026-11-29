"""Load ``configs/pipeline.yaml`` and resolve dataset paths."""
from __future__ import annotations

import os
from pathlib import Path

import yaml

DEFAULT_CONFIG = Path(__file__).resolve().parents[2] / "configs" / "pipeline.yaml"


class Config(dict):
    def __init__(self, data: dict, data_root: Path):
        super().__init__(data)
        self.data_root = data_root

    def path(self, key: str) -> Path:
        p = Path(self["layout"][key])
        return p if p.is_absolute() else self.data_root / p


def load_config(path: str | Path | None = None, data_root: str | Path | None = None) -> Config:
    path = Path(path) if path else DEFAULT_CONFIG
    with open(path) as f:
        data = yaml.safe_load(f)
    root = data_root or os.environ.get("NSR_DATA_ROOT") or data.get("data_root", "data")
    root = Path(root)
    if not root.is_absolute():
        root = (path.parent.parent / root).resolve()
    return Config(data, root)
