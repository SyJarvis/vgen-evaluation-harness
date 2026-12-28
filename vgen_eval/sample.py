from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class EvalSample:
    id: str
    prompt_id: str
    prompt_index: int
    image_index: int
    prompt: str
    seed: int
    tag: str
    metadata: dict[str, Any]
    artifact_relpath: str
    metadata_relpath: str
    generation: dict[str, Any]

    def to_snapshot(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "prompt_id": self.prompt_id,
            "prompt_index": self.prompt_index,
            "image_index": self.image_index,
            "prompt": self.prompt,
            "seed": self.seed,
            "tag": self.tag,
            "metadata": self.metadata,
            "artifact_relpath": self.artifact_relpath,
            "metadata_relpath": self.metadata_relpath,
            "generation": self.generation,
        }


@dataclass
class GenerationResult:
    id: str
    artifact_relpath: str | None = None
    artifact_sha256: str | None = None
    seed: int | None = None
    width: int | None = None
    height: int | None = None
    latency_seconds: float | None = None
    denoise_seconds: float | None = None
    peak_vram_allocated_mb: float | None = None
    peak_vram_reserved_mb: float | None = None
    error: str | None = None
    actual_prompt: str | None = None

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "id": self.id,
            "artifact_relpath": self.artifact_relpath,
            "artifact_sha256": self.artifact_sha256,
            "seed": self.seed,
            "width": self.width,
            "height": self.height,
            "latency_seconds": self.latency_seconds,
            "denoise_seconds": self.denoise_seconds,
            "peak_vram_allocated_mb": self.peak_vram_allocated_mb,
            "peak_vram_reserved_mb": self.peak_vram_reserved_mb,
            "error": self.error,
        }
        if self.actual_prompt is not None:
            payload["actual_prompt"] = self.actual_prompt
        return payload


@dataclass
class ScoreResult:
    id: str
    correct: bool | None = None
    score: float | None = None
    reason: str | None = None
    details: dict[str, Any] = field(default_factory=dict)
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "correct": self.correct,
            "score": self.score,
            "reason": self.reason,
            "details": self.details,
            "error": self.error,
        }
