"""Chargement de la configuration YAML."""

from __future__ import annotations

import os
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]


def load_config(path: str | os.PathLike | None = None) -> dict:
    """Charge configs/config.yaml (ou le fichier indiqué par CREDITRISK_CONFIG)."""
    p = Path(path or os.environ.get("CREDITRISK_CONFIG", ROOT / "configs" / "config.yaml"))
    with open(p, encoding="utf-8") as f:
        return yaml.safe_load(f)
