"""Paths and constants shared across the package."""

from __future__ import annotations

import os
from pathlib import Path

#: Environment variable that overrides the data directory.
DATA_DIR_ENV = "ACB_DATA_DIR"

#: Tracking frame rate (frames per second).
FPS = 25

#: Default quality gate: positions with a larger expected error (feet) are flagged.
MAX_PRED_ERROR_FT = 3.0


def data_dir() -> Path:
    """Return the SkillCorner data directory.

    Uses ``$ACB_DATA_DIR`` when set, otherwise ``<repo>/data`` (where
    ``scripts/get_data.py`` puts it).
    """
    env = os.environ.get(DATA_DIR_ENV)
    path = Path(env) if env else Path(__file__).resolve().parents[2] / "data"
    if not path.is_dir():
        raise FileNotFoundError(
            f"Data directory {path} not found. Run `python scripts/get_data.py` "
            f"or set {DATA_DIR_ENV}."
        )
    return path


def cache_dir() -> Path:
    """Directory for derived parquet caches (inside the gitignored data dir)."""
    path = data_dir() / "cache"
    path.mkdir(exist_ok=True)
    return path
