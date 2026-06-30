"""Configuration loading for the pipeline.

Parameters that control data preparation, feature engineering, model training,
and optimization live in ``configs/config.yaml`` at the repository root. Scripts
read them through :func:`load_config` so the same settings drive both the Python
and Julia stages.
"""

from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = REPO_ROOT / "configs" / "config.yaml"


def load_config(path: str | Path | None = None) -> dict[str, Any]:
    """Read the YAML configuration file and return it as a dict.

    Parameters
    ----------
    path : str or Path, optional
        Path to the YAML file. Defaults to ``configs/config.yaml``.
    """
    path = Path(path) if path is not None else DEFAULT_CONFIG_PATH
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")
    with open(path) as f:
        return yaml.safe_load(f)
