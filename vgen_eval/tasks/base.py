from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

from ..sample import EvalSample, ScoreResult


@dataclass(frozen=True)
class DatasetConfig:
    task_id: str
    task_name: str
    task_config: str
    hub: str
    dataset_path: str
    split: str
    revision: str | None
    generation: dict[str, Any]
    runtime: dict[str, Any]


class DatasetAdapter(ABC):
    name: str

    @abstractmethod
    def load_samples(self, config: DatasetConfig) -> list[EvalSample]:
        raise NotImplementedError

    @abstractmethod
    def prepare_artifacts(self, task_dir: Path, samples: Sequence[EvalSample]) -> None:
        raise NotImplementedError

    @abstractmethod
    def evaluate(
        self,
        records: Sequence[Mapping[str, Any]],
        score_map: Mapping[str, ScoreResult],
    ) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        raise NotImplementedError

    @abstractmethod
    def protocol_info(self, config: DatasetConfig) -> dict[str, Any]:
        raise NotImplementedError
