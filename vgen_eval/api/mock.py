from __future__ import annotations

from pathlib import Path
import time
from typing import Any, Mapping

from ..media import create_mock_png, save_image_atomic
from ..sample import EvalSample, GenerationResult


class MockGenerationBackend:
    def __init__(self, model_config: Mapping[str, Any]) -> None:
        self.model_name = str(model_config["name"])
        self.device = str(model_config.get("device", "cpu"))
        self.dtype = str(model_config.get("dtype", "float32"))

    def load(self) -> float:
        t0 = time.perf_counter()
        return time.perf_counter() - t0

    def warmup(self, sample: EvalSample) -> float:
        t0 = time.perf_counter()
        width = int(sample.generation["width"])
        height = int(sample.generation["height"])
        _ = create_mock_png(sample.prompt, sample.seed, width, height)
        return time.perf_counter() - t0

    def generate(self, sample: EvalSample, output_path: Path) -> GenerationResult:
        width = int(sample.generation["width"])
        height = int(sample.generation["height"])
        t0 = time.perf_counter()
        image = create_mock_png(sample.prompt, sample.seed, width, height)
        latency = time.perf_counter() - t0
        _, digest = save_image_atomic(image, output_path)
        return GenerationResult(
            id=sample.id,
            artifact_relpath=sample.artifact_relpath,
            artifact_sha256=digest,
            seed=sample.seed,
            width=width,
            height=height,
            latency_seconds=latency,
            denoise_seconds=latency,
            peak_vram_allocated_mb=None,
            peak_vram_reserved_mb=None,
            error=None,
        )

    def public_config(self) -> dict[str, Any]:
        return {
            "backend": "mock",
            "model_name": self.model_name,
            "device": self.device,
            "dtype": self.dtype,
        }

    def close(self) -> None:
        return None
