from __future__ import annotations

from typing import Any, Mapping

from .base import Scorer
from .geneval_subprocess import GenEvalSubprocessScorer
from .mock import MockGenEvalScorer


def create_scorer(scorer_config: Mapping[str, Any]) -> Scorer:
    backend = scorer_config.get("backend")
    if backend == "mock":
        return MockGenEvalScorer(scorer_config)
    if backend == "geneval_subprocess":
        return GenEvalSubprocessScorer(scorer_config)
    raise ValueError(f"Unsupported scorer backend: {backend!r}")


__all__ = ["GenEvalSubprocessScorer", "MockGenEvalScorer", "Scorer", "create_scorer"]
