from __future__ import annotations

from pathlib import Path
from typing import Any, Protocol

from ..sample import EvalSample, GenerationResult


class GenerationBackend(Protocol):
    def load(self) -> float: ...

    def warmup(self, sample: EvalSample) -> float: ...

    def generate(self, sample: EvalSample, output_path: Path) -> GenerationResult: ...

    def public_config(self) -> dict[str, Any]: ...

    def close(self) -> None: ...
