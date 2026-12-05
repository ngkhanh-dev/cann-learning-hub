"""Project-wide utility functions.

Centralizes common functionality independent of specific model logic,
including:
1. Project path management;
2. Directory creation;
3. JSON serialization;
4. Random seed initialization.
"""

from __future__ import annotations

import json
import random
from dataclasses import asdict, is_dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = PROJECT_ROOT / "src" / "data"
OUTPUT_ROOT = PROJECT_ROOT / "src" / "outputs"


def ensure_dir(path: Path) -> Path:
    """Ensure the directory exists, creating it automatically if needed."""

    path.mkdir(parents=True, exist_ok=True)
    return path


def set_seed(seed: int = 42) -> None:
    """Set random seeds uniformly across libraries."""

    # Defer MindSpore import so file-only scripts are not blocked by framework dependencies.
    import mindspore as ms

    random.seed(seed)
    np.random.seed(seed)
    ms.set_seed(seed)


def timestamp() -> str:
    """Generate a timestamp string suitable for filenames."""

    return datetime.now().strftime("%Y%m%d_%H%M%S")


def save_json(data: Any, path: Path) -> Path:
    """Save an object as a UTF-8 encoded JSON file."""

    ensure_dir(path.parent)

    if is_dataclass(data):
        data = asdict(data)

    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def load_json(path: Path) -> Any:
    """Read a JSON file and return the parsed Python object."""

    return json.loads(path.read_text(encoding="utf-8"))
