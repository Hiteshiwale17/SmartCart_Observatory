"""Configuration loading and canonical project paths."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_RAW_DIR = PROJECT_ROOT / "data" / "raw"
CONFIG_DIR = PROJECT_ROOT / "config"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
DOCS_DIR = PROJECT_ROOT / "docs"


def load_yaml(path: Path) -> dict[str, Any]:
    """Load a YAML configuration file and validate it parses to a dictionary."""
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")
    with path.open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    if not isinstance(data, dict):
        raise ValueError(f"Expected YAML mapping in {path}, got {type(data).__name__}")
    return data


def load_features_config(path: Path | None = None) -> dict[str, Any]:
    """Load `config/features.yaml`."""
    return load_yaml(path or (CONFIG_DIR / "features.yaml"))


def load_playbooks_config(path: Path | None = None) -> dict[str, Any]:
    """Load `config/playbooks.yaml`."""
    return load_yaml(path or (CONFIG_DIR / "playbooks.yaml"))
