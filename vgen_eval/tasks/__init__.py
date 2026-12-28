from __future__ import annotations

from .base import DatasetAdapter, DatasetConfig
from .geneval import GenEvalAdapter

ADAPTERS: dict[str, type[DatasetAdapter]] = {
    "geneval": GenEvalAdapter,
}


def get_adapter(name: str) -> DatasetAdapter:
    if name not in ADAPTERS:
        raise ValueError(f"Unknown task adapter: {name!r}. Available: {sorted(ADAPTERS)}")
    return ADAPTERS[name]()


__all__ = ["ADAPTERS", "DatasetAdapter", "DatasetConfig", "GenEvalAdapter", "get_adapter"]
