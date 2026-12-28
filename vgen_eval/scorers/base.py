from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping, Protocol, Sequence

from ..sample import EvalSample, ScoreResult


class Scorer(Protocol):
    def score_task(
        self,
        task_dir: Path,
        samples: Sequence[EvalSample],
        responses: Mapping[str, Mapping[str, Any]],
    ) -> dict[str, ScoreResult]: ...

    def public_config(self) -> dict[str, Any]: ...

    def close(self) -> None: ...
