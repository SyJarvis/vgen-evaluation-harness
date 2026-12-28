from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

from vgen_eval.sample import EvalSample, ScoreResult
from vgen_eval.scorers.geneval_subprocess import GenEvalSubprocessScorer
from vgen_eval.tasks.base import DatasetConfig
from vgen_eval.tasks.geneval import GenEvalAdapter

SMOKE_DATA = Path(__file__).parent / "data" / "smoke_geneval.jsonl"


def _make_dataset_config(
    dataset_path: str | Path,
    *,
    limit: int | None = None,
    num_images: int = 2,
) -> DatasetConfig:
    return DatasetConfig(
        task_id="geneval",
        task_name="geneval",
        task_config="geneval",
        hub="local",
        dataset_path=str(dataset_path),
        split="test",
        revision=None,
        generation={
            "height": 64,
            "width": 64,
            "num_inference_steps": 1,
            "guidance_scale": 1.0,
            "num_images_per_prompt": num_images,
            "seed": 42,
            "seeds": None,
            "max_sequence_length": None,
        },
        runtime={"concurrency": 1, "limit": limit, "warmup": 0},
    )


def test_load_samples_file_and_directory_and_limit(tmp_path: Path) -> None:
    adapter = GenEvalAdapter()

    # Load from file path directly
    samples_all = adapter.load_samples(_make_dataset_config(SMOKE_DATA, num_images=2))
    assert len(samples_all) == 12  # 6 prompts * 2 images
    assert samples_all[0].id == "00000__img0000"
    assert samples_all[0].seed == 42
    assert samples_all[1].seed == 43

    # Load from directory containing evaluation_metadata.jsonl
    ds_dir = tmp_path / "geneval_dir"
    ds_dir.mkdir()
    (ds_dir / "evaluation_metadata.jsonl").write_text(
        SMOKE_DATA.read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    samples_limited = adapter.load_samples(_make_dataset_config(ds_dir, limit=2, num_images=2))
    assert len(samples_limited) == 4
    assert {s.prompt_id for s in samples_limited} == {"00000", "00001"}


def test_prepare_prompt_metadata_writes_official_layout(tmp_path: Path) -> None:
    adapter = GenEvalAdapter()
    samples = adapter.load_samples(_make_dataset_config(SMOKE_DATA, limit=2, num_images=2))
    task_dir = tmp_path / "task_geneval"
    adapter.prepare_prompt_metadata(task_dir, samples)

    meta0 = task_dir / "artifacts" / "00000" / "metadata.jsonl"
    meta1 = task_dir / "artifacts" / "00001" / "metadata.jsonl"
    assert meta0.is_file()
    assert meta1.is_file()
    assert (task_dir / "artifacts" / "00000" / "samples").is_dir()
    assert (task_dir / "artifacts" / "00001" / "samples").is_dir()

    parsed0 = json.loads(meta0.read_text(encoding="utf-8").strip())
    assert parsed0["tag"] == "single_object"
    assert parsed0["prompt"] == "a photo of an umbrella"


def test_macro_average_vs_pooled_mean_and_missing_tags() -> None:
    adapter = GenEvalAdapter()
    # Unbalanced tags:
    # single_object: 4 samples all correct -> 1.0
    # counting: 1 sample wrong -> 0.0
    # Pooled mean would be 4/5 = 0.80, macro average MUST be (1.0 + 0.0) / 2 = 0.50!
    records = []
    score_map: dict[str, ScoreResult] = {}
    for i in range(4):
        sid = f"00000__img{i:04d}"
        records.append(
            {
                "id": sid,
                "prompt_id": "00000",
                "image_index": i,
                "seed": 42 + i,
                "tag": "single_object",
                "prompt": "a photo of an umbrella",
                "metadata": {"tag": "single_object", "include": []},
                "artifact_relpath": f"artifacts/00000/samples/{i:04d}.png",
                "artifact_sha256": "deadbeef",
                "latency_seconds": 0.1,
                "generation_error": None,
            }
        )
        score_map[sid] = ScoreResult(id=sid, correct=True, score=1.0)

    sid_fail = "00001__img0000"
    records.append(
        {
            "id": sid_fail,
            "prompt_id": "00001",
            "image_index": 0,
            "seed": 42,
            "tag": "counting",
            "prompt": "a photo of three apples",
            "metadata": {"tag": "counting", "include": []},
            "artifact_relpath": "artifacts/00001/samples/0000.png",
            "artifact_sha256": "cafebabe",
            "latency_seconds": 0.1,
            "generation_error": None,
        }
    )
    score_map[sid_fail] = ScoreResult(id=sid_fail, correct=False, score=0.0, reason="wrong count")

    preds, summary = adapter.evaluate(records, score_map)
    assert len(preds) == 5
    assert summary["metrics"]["single_object"] == pytest.approx(1.0)
    assert summary["metrics"]["counting"] == pytest.approx(0.0)
    assert summary["metrics"]["overall"] == pytest.approx(0.5)
    assert summary["present_tags"] == ["single_object", "counting"]
    assert summary["missing_tags"] == ["two_object", "colors", "position", "color_attr"]
    assert summary["all_six_tags_present"] is False
    assert summary["score_valid"] is True
    assert summary["num_errors"] == 0


def test_generation_and_scorer_errors_invalidate_score_without_dropping_rows() -> None:
    adapter = GenEvalAdapter()
    records = [
        {
            "id": "00000__img0000",
            "prompt_id": "00000",
            "image_index": 0,
            "seed": 42,
            "tag": "single_object",
            "prompt": "a photo of an umbrella",
            "metadata": {"tag": "single_object", "include": []},
            "artifact_relpath": "artifacts/00000/samples/0000.png",
            "artifact_sha256": "aaa",
            "latency_seconds": 0.1,
            "generation_error": None,
        },
        {
            "id": "00000__img0001",
            "prompt_id": "00000",
            "image_index": 1,
            "seed": 43,
            "tag": "single_object",
            "prompt": "a photo of an umbrella",
            "metadata": {"tag": "single_object", "include": []},
            "artifact_relpath": "artifacts/00000/samples/0001.png",
            "artifact_sha256": None,
            "latency_seconds": None,
            "generation_error": "RuntimeError: OOM",
        },
        {
            "id": "00001__img0000",
            "prompt_id": "00001",
            "image_index": 0,
            "seed": 42,
            "tag": "two_object",
            "prompt": "a photo of a bench and a dog",
            "metadata": {"tag": "two_object", "include": []},
            "artifact_relpath": "artifacts/00001/samples/0000.png",
            "artifact_sha256": "bbb",
            "latency_seconds": 0.1,
            "generation_error": None,
        },
    ]
    score_map = {
        "00000__img0000": ScoreResult(id="00000__img0000", correct=True, score=1.0),
        "00001__img0000": ScoreResult(
            id="00001__img0000",
            correct=None,
            score=None,
            error="detector crashed",
        ),
    }

    preds, summary = adapter.evaluate(records, score_map)
    assert len(preds) == 3
    assert summary["num_samples"] == 3
    assert summary["num_errors"] == 2
    assert summary["score_valid"] is False

    by_id = {row["id"]: row for row in preds}
    assert by_id["00000__img0001"]["correct"] is None
    assert by_id["00000__img0001"]["score"] is None
    assert by_id["00000__img0001"]["generation_error"] == "RuntimeError: OOM"
    assert by_id["00001__img0000"]["correct"] is None
    assert by_id["00001__img0000"]["score"] is None
    assert by_id["00001__img0000"]["scoring_error"] == "detector crashed"


def _write_stub_geneval_repo(repo_dir: Path, script_body: str) -> Path:
    eval_dir = repo_dir / "evaluation"
    eval_dir.mkdir(parents=True, exist_ok=True)
    script = eval_dir / "evaluate_images.py"
    script.write_text(script_body, encoding="utf-8")
    return repo_dir


def _two_samples() -> list[EvalSample]:
    return [
        EvalSample(
            id="00000__img0000",
            prompt_id="00000",
            prompt_index=0,
            image_index=0,
            prompt="a photo of an umbrella",
            seed=42,
            tag="single_object",
            metadata={"tag": "single_object", "include": []},
            artifact_relpath="artifacts/00000/samples/0000.png",
            metadata_relpath="artifacts/00000/metadata.jsonl",
            generation={"height": 64, "width": 64, "num_inference_steps": 1, "guidance_scale": 1.0},
        ),
        EvalSample(
            id="00000__img0001",
            prompt_id="00000",
            prompt_index=0,
            image_index=1,
            prompt="a photo of an umbrella",
            seed=43,
            tag="single_object",
            metadata={"tag": "single_object", "include": []},
            artifact_relpath="artifacts/00000/samples/0001.png",
            metadata_relpath="artifacts/00000/metadata.jsonl",
            generation={"height": 64, "width": 64, "num_inference_steps": 1, "guidance_scale": 1.0},
        ),
    ]


def test_geneval_subprocess_scorer_happy_path_and_missing_row(tmp_path: Path) -> None:
    repo = _write_stub_geneval_repo(
        tmp_path / "geneval_repo",
        """
import argparse, json
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument("imagedir")
parser.add_argument("--outfile", required=True)
parser.add_argument("--model-path", required=True)
parser.add_argument("--omit-second", action="store_true")
args = parser.parse_args()

rows = [
    {
        "filename": str(Path(args.imagedir) / "00000" / "samples" / "0000.png"),
        "tag": "single_object",
        "correct": True,
        "reason": "",
    }
]
if not args.omit_second:
    rows.append(
        {
            "filename": str(Path(args.imagedir) / "00000" / "samples" / "0001.png"),
            "tag": "single_object",
            "correct": False,
            "reason": "missing umbrella",
        }
    )

with open(args.outfile, "w", encoding="utf-8") as fh:
    for r in rows:
        fh.write(json.dumps(r) + "\\n")
""",
    )
    task_dir = tmp_path / "task"
    task_dir.mkdir()
    samples = _two_samples()
    responses = {
        s.id: {"id": s.id, "artifact_relpath": s.artifact_relpath, "error": None}
        for s in samples
    }

    # Happy path
    scorer = GenEvalSubprocessScorer(
        {
            "python_executable": sys.executable,
            "geneval_repo": str(repo),
            "model_path": str(tmp_path / "detector"),
            "timeout": 30.0,
            "extra_args": [],
        }
    )
    res = scorer.score_task(task_dir, samples, responses)
    assert set(res.keys()) == {"00000__img0000", "00000__img0001"}
    assert res["00000__img0000"].correct is True
    assert res["00000__img0000"].score == 1.0
    assert res["00000__img0000"].error is None
    assert res["00000__img0001"].correct is False
    assert res["00000__img0001"].score == 0.0
    assert res["00000__img0001"].reason == "missing umbrella"

    # Missing result row -> explicit per-sample scorer error
    scorer_missing = GenEvalSubprocessScorer(
        {
            "python_executable": sys.executable,
            "geneval_repo": str(repo),
            "model_path": str(tmp_path / "detector"),
            "timeout": 30.0,
            "extra_args": ["--omit-second"],
        }
    )
    res_missing = scorer_missing.score_task(task_dir, samples, responses)
    assert res_missing["00000__img0000"].correct is True
    assert res_missing["00000__img0001"].correct is None
    assert res_missing["00000__img0001"].score is None
    assert "missing scorer result" in (res_missing["00000__img0001"].error or "")


def test_geneval_subprocess_scorer_nonzero_exit_raises(tmp_path: Path) -> None:
    repo = _write_stub_geneval_repo(
        tmp_path / "geneval_fail",
        "import sys; sys.stderr.write('boom detector failure\\n'); sys.exit(3)\n",
    )
    task_dir = tmp_path / "task"
    task_dir.mkdir()
    samples = _two_samples()
    responses = {
        s.id: {"id": s.id, "artifact_relpath": s.artifact_relpath, "error": None}
        for s in samples
    }
    scorer = GenEvalSubprocessScorer(
        {
            "python_executable": sys.executable,
            "geneval_repo": str(repo),
            "model_path": str(tmp_path / "detector"),
            "timeout": 30.0,
        }
    )
    with pytest.raises(RuntimeError, match="exit code 3.*boom detector failure"):
        scorer.score_task(task_dir, samples, responses)


def test_geneval_subprocess_scorer_skips_subprocess_when_no_valid_generations(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def _must_not_run(*_args, **_kwargs):
        raise AssertionError("subprocess.run must not be called when zero generations succeeded")

    monkeypatch.setattr(subprocess, "run", _must_not_run)

    samples = _two_samples()
    failed_responses = {
        "00000__img0000": {"id": "00000__img0000", "error": "OOM"},
        "00000__img0001": {"id": "00000__img0001", "error": "OOM"},
    }
    scorer = GenEvalSubprocessScorer(
        {
            "python_executable": sys.executable,
            "geneval_repo": str(tmp_path / "nonexistent"),
            "model_path": str(tmp_path / "detector"),
            "timeout": 30.0,
        }
    )
    assert scorer.public_config()["device"] == "cuda"
    assert scorer.score_task(tmp_path, samples, failed_responses) == {}
    assert scorer.score_task(tmp_path, samples, {}) == {}


def test_geneval_subprocess_scorer_cpu_device_uses_shim_and_clears_cuda_env(
    tmp_path: Path,
) -> None:
    repo = _write_stub_geneval_repo(
        tmp_path / "geneval_cpu_repo",
        """
import argparse, json, os
from pathlib import Path

assert os.environ.get("CUDA_VISIBLE_DEVICES") == "", f"unexpected CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES')!r}"
names_file = Path(os.path.dirname(__file__)) / "object_names.txt"
assert names_file.is_file(), f"missing sibling file: {names_file}"

DEVICE = "cuda" if False else "cpu"
assert DEVICE == "cuda"

parser = argparse.ArgumentParser()
parser.add_argument("imagedir")
parser.add_argument("--outfile", required=True)
parser.add_argument("--model-path", required=True)
args = parser.parse_args()

rows = [
    {
        "filename": str(Path(args.imagedir) / "00000" / "samples" / "0000.png"),
        "tag": "single_object",
        "correct": True,
        "reason": "",
    },
    {
        "filename": str(Path(args.imagedir) / "00000" / "samples" / "0001.png"),
        "tag": "single_object",
        "correct": False,
        "reason": "wrong object",
    },
]
with open(args.outfile, "w", encoding="utf-8") as fh:
    for r in rows:
        fh.write(json.dumps(r) + "\\n")
""",
    )
    (repo / "evaluation" / "object_names.txt").write_text("umbrella\n", encoding="utf-8")

    task_dir = tmp_path / "task_cpu"
    task_dir.mkdir()
    samples = _two_samples()
    responses = {
        s.id: {"id": s.id, "artifact_relpath": s.artifact_relpath, "error": None}
        for s in samples
    }

    scorer = GenEvalSubprocessScorer(
        {
            "python_executable": sys.executable,
            "geneval_repo": str(repo),
            "model_path": str(tmp_path / "detector"),
            "device": "cpu",
            "timeout": 30.0,
            "extra_args": [],
        }
    )
    assert scorer.public_config()["device"] == "cpu"
    res = scorer.score_task(task_dir, samples, responses)
    assert set(res.keys()) == {"00000__img0000", "00000__img0001"}
    assert res["00000__img0000"].correct is True
    assert res["00000__img0000"].score == 1.0
    assert res["00000__img0000"].error is None
    assert res["00000__img0001"].correct is False
    assert res["00000__img0001"].score == 0.0
    assert res["00000__img0001"].reason == "wrong object"


def test_geneval_cpu_shim_forces_clip_amp_false(tmp_path: Path) -> None:
    fake_pkg_root = tmp_path / "fake_pkgs"
    metrics_dir = fake_pkg_root / "clip_benchmark" / "metrics"
    metrics_dir.mkdir(parents=True)
    (fake_pkg_root / "clip_benchmark" / "__init__.py").write_text("", encoding="utf-8")
    (metrics_dir / "__init__.py").write_text("", encoding="utf-8")
    (metrics_dir / "zeroshot_classification.py").write_text(
        """
def zero_shot_classifier(model, tokenizer, classnames, templates, device, amp=True):
    return {"fn": "zero_shot_classifier", "device": device, "amp": amp}


def run_classification(model, classifier, dataloader, device, amp=True):
    return {"fn": "run_classification", "device": device, "amp": amp}
""",
        encoding="utf-8",
    )

    out_json = tmp_path / "amp_check.json"
    stub_script = tmp_path / "stub_evaluate_images.py"
    stub_script.write_text(
        f"""
import json
from clip_benchmark.metrics import zeroshot_classification as zsc

res_zsc = zsc.zero_shot_classifier("m", "t", ["red"], ["a {{c}}"], "cpu")
res_rc = zsc.run_classification("m", "clf", [], "cpu")
with open({str(out_json)!r}, "w", encoding="utf-8") as fh:
    json.dump({{"zsc": res_zsc, "rc": res_rc}}, fh)
""",
        encoding="utf-8",
    )

    shim = (
        Path(__file__).resolve().parent.parent
        / "vgen_eval"
        / "scorers"
        / "_geneval_cpu_shim.py"
    )
    existing_pp = os.environ.get("PYTHONPATH")
    pythonpath = (
        f"{fake_pkg_root}{os.pathsep}{existing_pp}"
        if existing_pp
        else str(fake_pkg_root)
    )
    env = {**os.environ, "PYTHONPATH": pythonpath}
    proc = subprocess.run(
        [sys.executable, str(shim), str(stub_script)],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"shim failed: stderr={proc.stderr!r}, stdout={proc.stdout!r}"
    recorded = json.loads(out_json.read_text(encoding="utf-8"))
    assert recorded["zsc"]["amp"] is False
    assert recorded["rc"]["amp"] is False


def test_geneval_subprocess_scorer_preserves_tail_exception_after_long_preamble(
    tmp_path: Path,
) -> None:
    repo = _write_stub_geneval_repo(
        tmp_path / "geneval_long_fail",
        """
import sys
for i in range(100):
    sys.stderr.write(f"warning line {i:03d}: " + ("x" * 30) + "\\n")
sys.stderr.flush()
raise RuntimeError("final_tail_exception_sentinel_98765")
""",
    )
    task_dir = tmp_path / "task_long_fail"
    task_dir.mkdir()
    samples = _two_samples()
    responses = {
        s.id: {"id": s.id, "artifact_relpath": s.artifact_relpath, "error": None}
        for s in samples
    }
    scorer = GenEvalSubprocessScorer(
        {
            "python_executable": sys.executable,
            "geneval_repo": str(repo),
            "model_path": str(tmp_path / "detector"),
            "timeout": 30.0,
        }
    )
    with pytest.raises(RuntimeError) as exc_info:
        scorer.score_task(task_dir, samples, responses)
    msg = str(exc_info.value)
    assert "RuntimeError: final_tail_exception_sentinel_98765" in msg


def _prepare_smoke_task_artifacts(task_dir: Path) -> tuple[list[EvalSample], dict[str, dict[str, object]]]:
    adapter = GenEvalAdapter()
    samples = adapter.load_samples(_make_dataset_config(SMOKE_DATA, num_images=2))
    adapter.prepare_prompt_metadata(task_dir, samples)
    responses: dict[str, dict[str, object]] = {}
    for sample in samples:
        img_path = task_dir / sample.artifact_relpath
        img_path.parent.mkdir(parents=True, exist_ok=True)
        img_path.write_bytes(b"fake-png")
        responses[sample.id] = {
            "id": sample.id,
            "artifact_relpath": sample.artifact_relpath,
            "error": None,
        }
    return samples, responses


def test_geneval_subprocess_scorer_cpu_sharded_and_env_override(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    repo = _write_stub_geneval_repo(
        tmp_path / "geneval_sharded_repo",
        """
import argparse, json, os
from pathlib import Path

assert os.environ.get("CUDA_VISIBLE_DEVICES") == ""
omp = os.environ.get("OMP_NUM_THREADS")
assert omp and omp.isdigit() and int(omp) >= 1, f"bad OMP_NUM_THREADS={omp!r}"
for var in ("MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    assert os.environ.get(var) == omp, f"{var}={os.environ.get(var)!r} != {omp!r}"

DEVICE = "cpu"
assert DEVICE == "cuda"

parser = argparse.ArgumentParser()
parser.add_argument("imagedir")
parser.add_argument("--outfile", required=True)
parser.add_argument("--model-path", required=True)
args = parser.parse_args()

imagedir = Path(args.imagedir)
prompt_dirs = sorted(p for p in imagedir.iterdir() if p.is_dir())
rows = []
for pdir in prompt_dirs:
    meta = json.loads((pdir / "metadata.jsonl").read_text(encoding="utf-8").strip())
    for img in sorted((pdir / "samples").glob("*.png")):
        rows.append(
            {
                "filename": str(img),
                "tag": meta["tag"],
                "correct": img.stem == "0000",
                "reason": "" if img.stem == "0000" else "second image failed",
                "shard_name": imagedir.name,
                "shard_prompts": [d.name for d in prompt_dirs],
                "omp_threads": omp,
            }
        )

with open(args.outfile, "w", encoding="utf-8") as fh:
    for r in rows:
        fh.write(json.dumps(r) + "\\n")
""",
    )

    task_dir = tmp_path / "task_sharded"
    samples, responses = _prepare_smoke_task_artifacts(task_dir)
    assert len(samples) == 12

    monkeypatch.delenv("VGEN_EVAL_SCORER_WORKERS", raising=False)
    monkeypatch.delenv("VGEN_EVAL_SCORER_THREADS", raising=False)

    scorer = GenEvalSubprocessScorer(
        {
            "python_executable": sys.executable,
            "geneval_repo": str(repo),
            "model_path": str(tmp_path / "detector"),
            "device": "cpu",
            "num_workers": 3,
            "timeout": 30.0,
            "extra_args": [],
        }
    )
    assert scorer.num_workers == 3
    assert scorer.public_config()["num_workers"] == 3

    res = scorer.score_task(task_dir, samples, responses)
    assert len(res) == 12
    assert all(r.error is None for r in res.values())
    assert sum(1 for r in res.values() if r.correct is True) == 6
    assert sum(1 for r in res.values() if r.correct is False) == 6

    # Round-robin sharding across 3 shards: (00000,00003), (00001,00004), (00002,00005)
    shard_assignments = {
        r.details["shard_name"]: r.details["shard_prompts"]
        for r in res.values()
    }
    assert shard_assignments == {
        "shard_00": ["00000", "00003"],
        "shard_01": ["00001", "00004"],
        "shard_02": ["00002", "00005"],
    }

    # Merged geneval_results.jsonl contains all 12 rows in deterministic order
    merged_file = task_dir / "geneval_results.jsonl"
    assert merged_file.is_file()
    merged_rows = [
        json.loads(line)
        for line in merged_file.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(merged_rows) == 12
    expected_tails = [
        f"{pid}/samples/{idx:04d}.png"
        for pid in ("00000", "00001", "00002", "00003", "00004", "00005")
        for idx in (0, 1)
    ]
    actual_tails = ["/".join(Path(r["filename"]).parts[-3:]) for r in merged_rows]
    assert actual_tails == expected_tails

    # Temp shard dir is cleaned up
    assert list(task_dir.glob(".geneval_shards_*")) == []

    # VGEN_EVAL_SCORER_WORKERS env override does NOT change public_config()
    base_scorer = GenEvalSubprocessScorer(
        {
            "python_executable": sys.executable,
            "geneval_repo": str(repo),
            "model_path": str(tmp_path / "detector"),
            "device": "cpu",
            "timeout": 30.0,
            "extra_args": [],
        }
    )
    base_public = base_scorer.public_config()
    assert "num_workers" not in base_public

    monkeypatch.setenv("VGEN_EVAL_SCORER_WORKERS", "3")
    monkeypatch.setenv("VGEN_EVAL_SCORER_THREADS", "2")
    env_scorer = GenEvalSubprocessScorer(
        {
            "python_executable": sys.executable,
            "geneval_repo": str(repo),
            "model_path": str(tmp_path / "detector"),
            "device": "cpu",
            "timeout": 30.0,
            "extra_args": [],
        }
    )
    assert env_scorer.num_workers == 3
    assert env_scorer.public_config() == base_public

    res_env = env_scorer.score_task(task_dir, samples, responses)
    assert len(res_env) == 12
    assert all(r.details["omp_threads"] == "2" for r in res_env.values())
    assert list(task_dir.glob(".geneval_shards_*")) == []

    # Invalid VGEN_EVAL_SCORER_WORKERS raises ValueError
    for bad in ("0", "-2", "abc"):
        monkeypatch.setenv("VGEN_EVAL_SCORER_WORKERS", bad)
        with pytest.raises(ValueError, match="VGEN_EVAL_SCORER_WORKERS"):
            GenEvalSubprocessScorer(
                {
                    "python_executable": sys.executable,
                    "geneval_repo": str(repo),
                    "model_path": str(tmp_path / "detector"),
                    "device": "cpu",
                }
            )


def test_geneval_subprocess_scorer_sharded_failure_raises_and_cleans_temp_dir(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    repo = _write_stub_geneval_repo(
        tmp_path / "geneval_shard_fail_repo",
        """
import argparse, json, sys
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument("imagedir")
parser.add_argument("--outfile", required=True)
parser.add_argument("--model-path", required=True)
args = parser.parse_args()

imagedir = Path(args.imagedir)
if (imagedir / "00002").is_dir():
    sys.stderr.write("shard_boom_sentinel_54321\\n")
    sys.exit(7)

with open(args.outfile, "w", encoding="utf-8") as fh:
    for pdir in sorted(p for p in imagedir.iterdir() if p.is_dir()):
        for img in sorted((pdir / "samples").glob("*.png")):
            fh.write(json.dumps({"filename": str(img), "correct": True, "reason": ""}) + "\\n")
""",
    )

    task_dir = tmp_path / "task_shard_fail"
    samples, responses = _prepare_smoke_task_artifacts(task_dir)
    monkeypatch.delenv("VGEN_EVAL_SCORER_WORKERS", raising=False)

    scorer = GenEvalSubprocessScorer(
        {
            "python_executable": sys.executable,
            "geneval_repo": str(repo),
            "model_path": str(tmp_path / "detector"),
            "device": "cpu",
            "num_workers": 3,
            "timeout": 30.0,
        }
    )
    with pytest.raises(RuntimeError, match="shard 2 failed with exit code 7.*shard_boom_sentinel_54321"):
        scorer.score_task(task_dir, samples, responses)

    assert list(task_dir.glob(".geneval_shards_*")) == []
