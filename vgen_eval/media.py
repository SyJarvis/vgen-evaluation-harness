from __future__ import annotations

import hashlib
import os
from pathlib import Path
import tempfile
from typing import Any

from .utils import sha256_file


def save_image_atomic(image: Any, path: str | Path) -> tuple[Path, str]:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=target.parent,
            prefix=f".{target.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            tmp_path = Path(handle.name)
            image.save(handle, format="PNG")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, target)
        tmp_path = None
    finally:
        if tmp_path is not None and tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
    return target, sha256_file(target)


def create_mock_png(prompt: str, seed: int, width: int, height: int) -> Any:
    from PIL import Image

    digest = hashlib.sha256(f"{prompt}:{seed}".encode("utf-8")).digest()
    rgb = (digest[0], digest[1], digest[2])
    return Image.new("RGB", (width, height), color=rgb)


def verify_artifact(path: str | Path, expected_sha256: str | None) -> bool:
    if not expected_sha256:
        return False
    target = Path(path)
    if not target.is_file():
        return False
    return sha256_file(target) == expected_sha256


def verify_png_readable(path: str | Path) -> tuple[int, int]:
    from PIL import Image

    target = Path(path)
    if not target.is_file():
        raise FileNotFoundError(f"artifact not found: {target}")
    with Image.open(target) as img:
        img.load()
        return img.size
