from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
from typing import Any

import pytest
import yaml

from vgen_eval.run_store import safe_name

REPO_ROOT = Path(__file__).resolve().parent.parent
SMOKE_DATA = REPO_ROOT / "tests" / "data" / "smoke_geneval.jsonl"


def _run_cli(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-m", "vgen_eval", *args],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )


def _write_yaml(path: Path, data: dict[str, Any]) -> Path:
    path.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
    return path


def _parse_jsonl(stdout: str) -> list[dict[str, Any]]:
    lines = [line for line in stdout.splitlines() if line.strip()]
    return [json.loads(line) for line in lines]


def _base_smoke_cfg(
    *,
    output_root: Path | None = None,
    output_dir: Path | None = None,
    run_name: str = "smoke-mock-geneval",
    mock_mode: str = "all_pass",
    dataset_path: str | Path = SMOKE_DATA,
) -> dict[str, Any]:
    run_section: dict[str, Any] = {"name": run_name}
    if output_root is not None:
        run_section["output_root"] = str(output_root)
    if output_dir is not None:
        run_section["output_dir"] = str(output_dir)
    return {
        "run": run_section,
        "model": {
            "name": "mock/smoke-t2i",
            "backend": "mock",
            "device": "cpu",
            "dtype": "float32",
            "height": 64,
            "width": 64,
            "num_inference_steps": 1,
            "guidance_scale": 1.0,
            "num_images_per_prompt": 2,
            "seed": 42,
        },
        "scorer": {
            "backend": "mock",
            "mock_mode": mock_mode,
        },
        "runtime": {
            "concurrency": 1,
            "warmup": 0,
        },
        "tasks": [
            {
                "id": "geneval",
                "name": "geneval",
                "dataset_path": str(dataset_path),
            }
        ],
    }


def test_cli_describe() -> None:
    proc = _run_cli("describe")
    assert proc.returncode == 0
    payload = json.loads(proc.stdout)
    for key in (
        "protocol_version",
        "engine",
        "version",
        "backends",
        "scorers",
        "tasks",
        "metric_units",
        "metric_direction",
        "events",
        "event_types",
        "exit_codes",
        "official_alignment",
    ):
        assert key in payload
    assert payload["protocol_version"] == 1
    assert payload["engine"] == "vgen-evaluation-harness"
    assert payload["events"] == "jsonl"
    assert payload["metric_direction"] == "higher"
    assert payload["official_alignment"] == "unverified"


def test_cli_run_smoke_and_resume_skips_completed(tmp_path: Path) -> None:
    cfg_path = _write_yaml(
        tmp_path / "smoke.yaml",
        _base_smoke_cfg(output_root=tmp_path / "runs"),
    )
    proc = _run_cli("run", str(cfg_path))
    assert proc.returncode == 0, proc.stderr
    assert "run directory:" in proc.stderr

    events = _parse_jsonl(proc.stdout)
    event_names = [e["event"] for e in events]
    for required in ("run_start", "start", "item", "progress", "stage", "done", "run_done"):
        assert required in event_names

    run_start = next(e for e in events if e["event"] == "run_start")
    run_done = next(e for e in events if e["event"] == "run_done")
    assert run_done["score_valid"] is True
    assert run_done["num_valid"] == 1

    run_dir = Path(run_start["run_dir"])
    manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    task_summary = json.loads(
        (run_dir / "tasks" / "geneval" / "summary.json").read_text(encoding="utf-8")
    )
    assert manifest["model"] == "mock/smoke-t2i"
    assert summary["model"] == "mock/smoke-t2i"
    assert task_summary["num_samples"] == 12
    assert task_summary["all_six_tags_present"] is True
    assert task_summary["metrics"]["overall"] == pytest.approx(1.0)

    # Resume on completed valid run emits task_skipped and exits 0
    proc_resume = _run_cli("resume", str(run_dir))
    assert proc_resume.returncode == 0, proc_resume.stderr
    resume_events = _parse_jsonl(proc_resume.stdout)
    skipped = [e for e in resume_events if e["event"] == "task_skipped"]
    assert len(skipped) == 1
    assert skipped[0]["task_id"] == "geneval"
    assert skipped[0]["reason"] == "completed_valid_score"


def test_cli_run_flat_output_dir(tmp_path: Path) -> None:
    out_dir = tmp_path / "engine-output"
    cfg_path = _write_yaml(
        tmp_path / "flat.yaml",
        _base_smoke_cfg(output_dir=out_dir, run_name="Platform Run 01"),
    )
    proc = _run_cli("run", str(cfg_path))
    assert proc.returncode == 0, proc.stderr

    manifest = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["run_id"] == safe_name("Platform Run 01")
    assert (out_dir / "config.yaml").is_file()
    assert (out_dir / "summary.json").is_file()
    assert (out_dir / "tasks" / "geneval" / "predictions.jsonl").is_file()

    # Re-running against same output_dir exits 2 with empty stdout
    proc_dup = _run_cli("run", str(cfg_path))
    assert proc_dup.returncode == 2
    assert proc_dup.stdout == ""


def test_cli_run_limit_override(tmp_path: Path) -> None:
    cfg_path = _write_yaml(
        tmp_path / "limit.yaml",
        _base_smoke_cfg(output_root=tmp_path / "runs"),
    )
    proc = _run_cli("run", str(cfg_path), "--limit", "2")
    assert proc.returncode == 0, proc.stderr

    events = _parse_jsonl(proc.stdout)
    run_start = next(e for e in events if e["event"] == "run_start")
    start_evt = next(e for e in events if e["event"] == "start")
    assert start_evt["total"] == 4  # 2 prompts * 2 images

    task_summary = json.loads(
        (Path(run_start["run_dir"]) / "tasks" / "geneval" / "summary.json").read_text(
            encoding="utf-8"
        )
    )
    assert task_summary["num_prompts"] == 2
    assert task_summary["num_samples"] == 4
    assert task_summary["all_six_tags_present"] is False


def test_cli_run_mock_all_fail_is_valid_zero_score(tmp_path: Path) -> None:
    cfg_path = _write_yaml(
        tmp_path / "all_fail.yaml",
        _base_smoke_cfg(output_root=tmp_path / "runs", mock_mode="all_fail"),
    )
    proc = _run_cli("run", str(cfg_path), "--limit", "2")
    assert proc.returncode == 0, proc.stderr

    events = _parse_jsonl(proc.stdout)
    run_start = next(e for e in events if e["event"] == "run_start")
    task_summary = json.loads(
        (Path(run_start["run_dir"]) / "tasks" / "geneval" / "summary.json").read_text(
            encoding="utf-8"
        )
    )
    assert task_summary["metrics"]["overall"] == pytest.approx(0.0)
    assert task_summary["num_errors"] == 0
    assert task_summary["score_valid"] is True


def test_cli_run_invalid_score_exits_1(tmp_path: Path) -> None:
    # Stub geneval_subprocess that omits one sample so task completes with score_valid=False
    repo_dir = tmp_path / "stub_geneval"
    eval_dir = repo_dir / "evaluation"
    eval_dir.mkdir(parents=True)
    (eval_dir / "evaluate_images.py").write_text(
        """
import argparse, json
from pathlib import Path
p = argparse.ArgumentParser()
p.add_argument("imagedir")
p.add_argument("--outfile", required=True)
p.add_argument("--model-path", required=True)
a = p.parse_args()
# Only emit result for 0000.png, omit 0001.png
with open(a.outfile, "w", encoding="utf-8") as fh:
    fh.write(json.dumps({
        "filename": str(Path(a.imagedir) / "00000" / "samples" / "0000.png"),
        "correct": True,
        "reason": ""
    }) + "\\n")
""",
        encoding="utf-8",
    )

    cfg = _base_smoke_cfg(output_root=tmp_path / "runs")
    cfg["scorer"] = {
        "backend": "geneval_subprocess",
        "python_executable": sys.executable,
        "geneval_repo": str(repo_dir),
        "model_path": str(tmp_path / "detector"),
        "timeout": 30.0,
    }
    cfg_path = _write_yaml(tmp_path / "partial_scorer.yaml", cfg)
    proc = _run_cli("run", str(cfg_path), "--limit", "1")
    assert proc.returncode == 1

    events = _parse_jsonl(proc.stdout)
    run_done = next(e for e in events if e["event"] == "run_done")
    assert run_done["score_valid"] is False
    assert run_done["num_invalid"] == 1

    # Also check broken dataset path triggers runtime failure -> exit 1
    broken_cfg = _base_smoke_cfg(
        output_root=tmp_path / "runs_broken",
        dataset_path=tmp_path / "does_not_exist.jsonl",
    )
    broken_path = _write_yaml(tmp_path / "broken.yaml", broken_cfg)
    proc_broken = _run_cli("run", str(broken_path))
    assert proc_broken.returncode == 1
    broken_events = _parse_jsonl(proc_broken.stdout)
    assert any(e["event"] == "run_failed" for e in broken_events)


def test_cli_invalid_flags_and_unknown_config_key_exit_2(tmp_path: Path) -> None:
    # Unknown flag
    proc_flag = _run_cli("run", "configs/smoke_mock.yaml", "--unknown-flag")
    assert proc_flag.returncode == 2
    assert proc_flag.stdout == ""

    # Abbreviated flag must be rejected because allow_abbrev=False
    proc_abbrev = _run_cli("run", "configs/smoke_mock.yaml", "--lim", "1")
    assert proc_abbrev.returncode == 2
    assert proc_abbrev.stdout == ""

    # Unknown config key
    bad_cfg = _base_smoke_cfg(output_root=tmp_path / "runs")
    bad_cfg["model"]["api_key"] = "forbidden"
    bad_path = _write_yaml(tmp_path / "bad.yaml", bad_cfg)
    proc_cfg = _run_cli("run", str(bad_path))
    assert proc_cfg.returncode == 2
    assert proc_cfg.stdout == ""
