from __future__ import annotations

import json
from pathlib import Path
import re
from typing import Any

_SAFE_CONFIG_NAME_RE = re.compile(r"^[A-Za-z0-9_.-]+$")
_CONFIG_DIR = Path(__file__).resolve().parent / "config"


def load_task_config(name: str) -> dict[str, Any]:
    if not isinstance(name, str) or not name or name in {".", ".."} or not _SAFE_CONFIG_NAME_RE.match(name):
        raise ValueError(f"Invalid task_config name: {name!r}")
    path = _CONFIG_DIR / f"{name}.json"
    if not path.is_file():
        raise FileNotFoundError(f"Task config not found: {name!r} ({path})")
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Task config {path} must be a JSON object")
    return data
