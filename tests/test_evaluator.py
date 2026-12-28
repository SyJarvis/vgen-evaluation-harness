from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import pytest

from vgen_eval import evaluator
from vgen_eval.api.mock import MockGenerationBackend
from vgen_eval.run_config import resolve_config
from vgen_eval.run_store import RunStore
from vgen_eval.sample import EvalSample, GenerationResult, ScoreResult
from vgen_eval.scorers.mock import MockGenEvalScorer

SMOKE_DATA = Path(__file__).parent / "data" / "smoke_geneval.jsonl"


def _make_store(
    tmp_path: Path,
    *,
    limit: int = 2,
    num_images: int = 2,
    warmup: int = 0,
    dataset_path: str | Path = SMOKE_DATA,
) -> RunStore:
    resolved = resolve_config(
        {
            "run": {"name": "eval-test", "output_root": str(tmp_path / "runs")},
            "model": {
                "name": "mock/t2i",
                "backend": "mock",
                "device": "cpu",
                "dtype": "float32",
                "height": 64,
                "width": 64,
                "num_inference_steps": 1,
                "guidance_scale": 1.0,
                "num_images_per_prompt": num_images,
                "seed": 42,
            },
            "scorer": {"backend": "mock", "mock_mode": "all_pass"},
            "runtime": {"concurrency": 1, "limit": limit, "warmup": warmup},
            "tasks": [
                {
                    "id": "geneval",
                    "name": "geneval",
                    "dataset_path": str(dataset_path),
                }
            ],
        }
    )
    return RunStore.create(resolved)


def test_two_phase_gpu_lifecycle_closes_backend_before_scoring(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    lifecycle: list[str] = []

    class TrackingBackend(MockGenerationBackend):
        def load(self) -> float:
            lifecycle.append("backend.load")
            return super().load()

        def generate(self, sample: EvalSample, output_path: Path) -> GenerationResult:
            lifecycle.append(f"backend.generate:{sample.id}")
            return super().generate(sample, output_path)

        def close(self) -> None:
            lifecycle.append("backend.close")
            super().close()

    class TrackingScorer(MockGenEvalScorer):
        def score_task(
            self,
            task_dir: Path,
            samples: Sequence[EvalSample],
            responses: Mapping[str, Mapping[str, Any]],
        ) -> dict[str, ScoreResult]:
            lifecycle.append("scorer.score_task")
            return super().score_task(task_dir, samples, responses)

        def close(self) -> None:
            lifecycle.append("scorer.close")
            super().close()

    monkeypatch.setattr(evaluator, "create_backend", lambda cfg: TrackingBackend(cfg))
    monkeypatch.setattr(evaluator, "create_scorer", lambda cfg: TrackingScorer(cfg))

    store = _make_store(tmp_path, limit=1, num_images=2)
    events: list[dict[str, Any]] = []
    rc = evaluator.run_suite(store, mode="run", emit=events.append, show_progress=False)

    assert rc == 0
    assert "backend.close" in lifecycle
    assert "scorer.score_task" in lifecycle
    assert lifecycle.index("backend.close") < lifecycle.index("scorer.score_task")
    assert lifecycle.index("scorer.score_task") < lifecycle.index("scorer.close")


def test_failure_and_resume_reuses_valid_samples(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    generated_run1: list[str] = []
    generated_run2: list[str] = []

    class FlakyBackend(MockGenerationBackend):
        def generate(self, sample: EvalSample, output_path: Path) -> GenerationResult:
            generated_run1.append(sample.id)
            if sample.id == "00000__img0001":
                raise RuntimeError("simulated CUDA OOM")
            return super().generate(sample, output_path)

    class HealthyBackend(MockGenerationBackend):
        def generate(self, sample: EvalSample, output_path: Path) -> GenerationResult:
            generated_run2.append(sample.id)
            return super().generate(sample, output_path)

    monkeypatch.setattr(evaluator, "create_backend", lambda cfg: FlakyBackend(cfg))
    store = _make_store(tmp_path, limit=2, num_images=2)
    events1: list[dict[str, Any]] = []
    rc1 = evaluator.run_suite(store, mode="run", emit=events1.append, show_progress=False)

    assert rc1 == 1
    assert len(generated_run1) == 4

    task_sum1 = json.loads((store.task_dir("geneval") / "summary.json").read_text(encoding="utf-8"))
    assert task_sum1["score_valid"] is False
    assert task_sum1["num_errors"] == 1
    assert store.task_is_done("geneval") is False

    # Resume with healthy backend: must reuse the 3 valid samples and only regenerate the failed one
    monkeypatch.setattr(evaluator, "create_backend", lambda cfg: HealthyBackend(cfg))
    reopened = RunStore.open(store.root)
    events2: list[dict[str, Any]] = []
    rc2 = evaluator.run_suite(reopened, mode="resume", emit=events2.append, show_progress=False)

    assert rc2 == 0
    assert generated_run2 == ["00000__img0001"]

    task_sum2 = json.loads((reopened.task_dir("geneval") / "summary.json").read_text(encoding="utf-8"))
    assert task_sum2["score_valid"] is True
    assert task_sum2["num_errors"] == 0
    assert task_sum2["metrics"]["overall"] == pytest.approx(1.0)


def test_corrupted_artifact_sha256_triggers_regeneration_on_resume(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    regenerated: list[str] = []

    class CountingBackend(MockGenerationBackend):
        def generate(self, sample: EvalSample, output_path: Path) -> GenerationResult:
            regenerated.append(sample.id)
            return super().generate(sample, output_path)

    monkeypatch.setattr(evaluator, "create_backend", lambda cfg: CountingBackend(cfg))
    store = _make_store(tmp_path, limit=1, num_images=2)
    events: list[dict[str, Any]] = []
    rc = evaluator.run_suite(store, mode="run", emit=events.append, show_progress=False)
    assert rc == 0
    assert regenerated == ["00000__img0000", "00000__img0001"]

    # Corrupt artifact 0000.png on disk and mark task incomplete so resume re-enters run_task
    corrupted_png = store.task_dir("geneval") / "artifacts" / "00000" / "samples" / "0000.png"
    corrupted_png.write_bytes(b"corrupted-bytes-not-a-valid-png")
    store.set_task_status("geneval", "failed", error="interrupted")

    regenerated.clear()
    reopened = RunStore.open(store.root)
    rc2 = evaluator.run_suite(reopened, mode="resume", emit=events.append, show_progress=False)
    assert rc2 == 0
    # Only the corrupted sample should be regenerated; 00000__img0001 stays cached
    assert regenerated == ["00000__img0000"]


def test_dataset_snapshot_drift_raises_value_error_on_resume(tmp_path: Path) -> None:
    ds_file = tmp_path / "prompts.jsonl"
    ds_file.write_text(
        json.dumps({"tag": "single_object", "include": [], "prompt": "a photo of a cat"}) + "\n",
        encoding="utf-8",
    )
    store = _make_store(tmp_path, limit=1, num_images=1, dataset_path=ds_file)
    events: list[dict[str, Any]] = []
    rc = evaluator.run_suite(store, mode="run", emit=events.append, show_progress=False)
    assert rc == 0

    # Mutate dataset file and force re-run of task
    ds_file.write_text(
        json.dumps({"tag": "single_object", "include": [], "prompt": "a photo of a dog"}) + "\n",
        encoding="utf-8",
    )
    store.set_task_status("geneval", "failed", error="force-resume")

    reopened = RunStore.open(store.root)
    with pytest.raises(ValueError, match="Dataset snapshot drift"):
        evaluator.run_task(reopened, reopened.config["tasks"][0], events.append, show_progress=False)


def test_warmup_records_cold_start_seconds(tmp_path: Path) -> None:
    store = _make_store(tmp_path, limit=1, num_images=1, warmup=1)
    events: list[dict[str, Any]] = []
    rc = evaluator.run_suite(store, mode="run", emit=events.append, show_progress=False)
    assert rc == 0

    task_summary = json.loads((store.task_dir("geneval") / "summary.json").read_text(encoding="utf-8"))
    perf = task_summary["perf"]
    assert isinstance(perf["cold_start_seconds"], float)
    assert perf["cold_start_seconds"] >= 0.0
    assert isinstance(perf["load_seconds"], float)
    assert perf["num_planned"] == 1
    assert perf["num_generated"] == 1
    assert perf["num_scored"] == 1
