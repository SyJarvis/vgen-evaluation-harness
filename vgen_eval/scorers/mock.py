from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping, Sequence

from ..media import verify_png_readable
from ..sample import EvalSample, ScoreResult


class MockGenEvalScorer:
    def __init__(self, scorer_config: Mapping[str, Any]) -> None:
        self.mock_mode = str(scorer_config.get("mock_mode", "all_pass"))
        if self.mock_mode not in {"all_pass", "all_fail", "alternating"}:
            raise ValueError(f"Unsupported mock_mode: {self.mock_mode!r}")

    def score_task(
        self,
        task_dir: Path,
        samples: Sequence[EvalSample],
        responses: Mapping[str, Mapping[str, Any]],
    ) -> dict[str, ScoreResult]:
        results: dict[str, ScoreResult] = {}
        for idx, sample in enumerate(samples):
            resp = responses.get(sample.id)
            if not resp or resp.get("error") is not None:
                continue
            relpath = resp.get("artifact_relpath")
            if not relpath:
                results[sample.id] = ScoreResult(
                    id=sample.id,
                    correct=None,
                    score=None,
                    error="missing artifact_relpath in generation response",
                )
                continue
            artifact_path = task_dir / str(relpath)
            try:
                width, height = verify_png_readable(artifact_path)
            except Exception as exc:
                results[sample.id] = ScoreResult(
                    id=sample.id,
                    correct=None,
                    score=None,
                    error=f"unreadable artifact: {exc}",
                )
                continue

            if self.mock_mode == "all_pass":
                correct = True
            elif self.mock_mode == "all_fail":
                correct = False
            else:
                correct = (idx % 2) == 0

            results[sample.id] = ScoreResult(
                id=sample.id,
                correct=correct,
                score=1.0 if correct else 0.0,
                reason="" if correct else f"mock_{self.mock_mode}",
                details={"width": width, "height": height, "mock_mode": self.mock_mode},
                error=None,
            )
        return results

    def public_config(self) -> dict[str, Any]:
        return {
            "backend": "mock",
            "mock_mode": self.mock_mode,
        }

    def close(self) -> None:
        return None
