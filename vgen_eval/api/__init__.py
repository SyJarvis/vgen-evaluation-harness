from __future__ import annotations

from typing import Any, Mapping

from .base import GenerationBackend
from .local_flux2_klein import Flux2KleinBackend
from .mock import MockGenerationBackend
from .openai_image import OpenAIImageBackend


def create_backend(model_config: Mapping[str, Any]) -> GenerationBackend:
    backend = model_config.get("backend")
    if backend == "mock":
        return MockGenerationBackend(model_config)
    if backend == "local_flux2_klein":
        return Flux2KleinBackend(model_config)
    if backend == "openai_image":
        return OpenAIImageBackend(model_config)
    raise ValueError(f"Unsupported model backend: {backend!r}")


__all__ = [
    "Flux2KleinBackend",
    "GenerationBackend",
    "MockGenerationBackend",
    "OpenAIImageBackend",
    "create_backend",
]
