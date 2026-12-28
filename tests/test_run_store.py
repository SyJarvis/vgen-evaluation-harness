from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path

import pytest

from vgen_eval.run_config import ConfigError, resolve_config
from vgen_eval.run_store import RunStore, safe_name
from vgen_eval.utils import atomic_write_json


def _make_resolved(
    *,
    name: str = "my/model run!",
    output_root: Path | None = None,
    output_dir: Path | None = None,
) -> dict:
    run_cfg: dict[str, str] = {"name": name}
    if output_root is not None:
        run_cfg["output_root"] = str(output_root)
    if output_dir is not None:
        run_cfg["output_dir"] = str(output_dir)
    return resolve_config(
        {
            "run": run_cfg,
            "model": {
                "name": "black-forest-labs/FLUX.2-klein-4B",
                "backend": "mock",
            },
            "scorer": {"backend": "mock", "mock_mode": "all_pass"},
            "tasks": [
                {
                    "id": "geneval",
                    "name": "geneval",
                    "dataset_path": "tests/data/smoke_geneval.jsonl",
                }
            ],
        }
    )


def test_output_root_naming_and_collision(tmp_path: Path) -> None:
    fixed_now = datetime(2026, 12, 27, 16, 0, 0, tzinfo=timezone.utc)
    resolved = _make_resolved(name="flux2 klein/test", output_root=tmp_path)

    store1 = RunStore.create(resolved, now=fixed_now)
    store2 = RunStore.create(resolved, now=fixed_now)
    store3 = RunStore.create(resolved, now=fixed_now)

    assert store1.root.name == "20261227T160000Z__flux2_klein_test"
    assert store1.run_id == store1.root.name
    assert store2.root.name == "20261227T160000Z__flux2_klein_test_1"
    assert store2.run_id == store2.root.name
    assert store3.root.name == "20261227T160000Z__flux2_klein_test_2"


def test_flat_output_dir_layout_and_already_initialized(tmp_path: Path) -> None:
    out_dir = tmp_path / "engine-output"
    resolved = _make_resolved(name="Platform Run #1", output_dir=out_dir)

    store = RunStore.create(resolved)
    assert store.root == out_dir
    assert store.run_id == safe_name("Platform Run #1")
    assert (out_dir / "manifest.json").is_file()
    assert (out_dir / "config.yaml").is_file()
    assert (out_dir / "summary.json").is_file()
    assert (out_dir / "tasks").is_dir()

    # Refuses re-init if manifest.json or config.yaml exists
    with pytest.raises(FileExistsError):
        RunStore.create(resolved)

    (out_dir / "manifest.json").unlink()
    with pytest.raises(FileExistsError):
        RunStore.create(resolved)


def test_manifest_and_summary_protocol_v1_contract(tmp_path: Path) -> None:
    resolved = _make_resolved(name="proto-check", output_root=tmp_path)
    store = RunStore.create(resolved)

    manifest = json.loads(store.manifest_path.read_text(encoding="utf-8"))
    summary = json.loads(store.summary_path.read_text(encoding="utf-8"))

    assert manifest["protocol_version"] == 1
    assert manifest["engine"] == "vgen-evaluation-harness"
    assert manifest["model"] == "black-forest-labs/FLUX.2-klein-4B"
    assert isinstance(manifest["model"], str)

    assert summary["protocol_version"] == 1
    assert summary["engine"] == "vgen-evaluation-harness"
    assert summary["model"] == "black-forest-labs/FLUX.2-klein-4B"
    assert isinstance(summary["model"], str)
    assert summary["tasks"][0]["status"] == "pending"
    assert summary["tasks"][0]["score_valid"] is False


def test_open_rejects_modified_config_sha256(tmp_path: Path) -> None:
    resolved = _make_resolved(name="tamper-test", output_root=tmp_path)
    store = RunStore.create(resolved)

    # Opening unmodified store succeeds
    reopened = RunStore.open(store.root)
    assert reopened.run_id == store.run_id

    # Tamper with config.yaml (change seed)
    text = store.config_path.read_text(encoding="utf-8").replace("seed: 42", "seed: 99")
    store.config_path.write_text(text, encoding="utf-8")

    with pytest.raises(ConfigError, match="config_sha256 mismatch"):
        RunStore.open(store.root)


def test_start_task_context_drift_and_task_is_done_semantics(tmp_path: Path) -> None:
    resolved = _make_resolved(name="resume-semantics", output_root=tmp_path)
    store = RunStore.create(resolved)

    ctx = {"backend": {"backend": "mock"}, "generation": {"seed": 42}}
    store.start_task("geneval", ctx)
    # Same context allowed on retry
    store.start_task("geneval", ctx)
    # Different context rejected
    with pytest.raises(ValueError, match="context mismatch"):
        store.start_task("geneval", {"backend": {"backend": "local_flux2_klein"}})

    task_summary_path = store.task_dir("geneval") / "summary.json"
    task_summary_path.parent.mkdir(parents=True, exist_ok=True)

    # Status still generating, even with valid summary -> task_is_done False & suite score_valid False
    atomic_write_json(
        task_summary_path,
        {"score_valid": True, "num_errors": 0, "num_samples": 4, "metrics": {"overall": 1.0}},
    )
    assert store.task_is_done("geneval") is False
    suite_sum = store.write_summary()
    assert suite_sum["tasks"][0]["score_valid"] is False

    # Completed but num_errors > 0 -> task_is_done False & suite score_valid False
    store.set_task_status("geneval", "completed")
    atomic_write_json(
        task_summary_path,
        {"score_valid": True, "num_errors": 1, "num_samples": 4, "metrics": {"overall": 0.75}},
    )
    assert store.task_is_done("geneval") is False
    suite_sum = store.write_summary()
    assert suite_sum["tasks"][0]["score_valid"] is False

    # Completed and score_valid False -> False
    atomic_write_json(
        task_summary_path,
        {"score_valid": False, "num_errors": 0, "num_samples": 4, "metrics": {"overall": 0.0}},
    )
    assert store.task_is_done("geneval") is False
    suite_sum = store.write_summary()
    assert suite_sum["tasks"][0]["score_valid"] is False

    # Completed + score_valid True + num_errors == 0 -> True
    atomic_write_json(
        task_summary_path,
        {"score_valid": True, "num_errors": 0, "num_samples": 4, "metrics": {"overall": 1.0}},
    )
    assert store.task_is_done("geneval") is True
    suite_sum = store.write_summary()
    assert suite_sum["tasks"][0]["score_valid"] is True
    assert suite_sum["tasks"][0]["metrics"] == {"overall": 1.0}
