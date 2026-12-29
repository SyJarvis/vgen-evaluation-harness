from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import pytest
import yaml

from vgen_eval.run_config import (
    ConfigError,
    config_sha256,
    dump_config,
    load_config,
    model_api_key,
    resolve_config,
)


def _base_mock_config() -> dict[str, Any]:
    return {
        "run": {"name": "test-run", "output_root": "runs"},
        "model": {
            "name": "mock/t2i",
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
            "mock_mode": "all_pass",
        },
        "runtime": {
            "concurrency": 1,
            "warmup": 0,
        },
        "tasks": [
            {
                "id": "geneval",
                "name": "geneval",
                "dataset_path": "tests/data/smoke_geneval.jsonl",
            }
        ],
    }


@pytest.mark.parametrize(
    "mutator",
    [
        lambda c: c.__setitem__("extra_top", 1),
        lambda c: c["run"].__setitem__("unknown_run_key", "x"),
        lambda c: c["model"].__setitem__("api_key", "secret-should-fail"),
        lambda c: c["model"].__setitem__("unknown_model_key", 123),
        lambda c: c["scorer"].__setitem__("unknown_scorer_key", True),
        lambda c: c["runtime"].__setitem__("unknown_runtime_key", 2),
        lambda c: c["tasks"][0].__setitem__("unknown_task_key", "abc"),
        lambda c: c["tasks"][0].__setitem__("generation", {"bad_gen": 1}),
        lambda c: c["tasks"][0].__setitem__("runtime", {"bad_rt": 1}),
        lambda c: c["tasks"][0].__setitem__("scorer", {"bad_sc": 1}),
    ],
)
def test_reject_unknown_keys(mutator: Any) -> None:
    cfg = _base_mock_config()
    mutator(cfg)
    with pytest.raises(ConfigError, match="Unknown keys"):
        resolve_config(cfg)


@pytest.mark.parametrize(
    ("section", "key", "value"),
    [
        ("model", "height", True),
        ("model", "width", False),
        ("model", "seed", False),
        ("model", "num_inference_steps", True),
        ("model", "num_images_per_prompt", True),
        ("model", "guidance_scale", True),
        ("runtime", "concurrency", True),
        ("runtime", "warmup", False),
        ("runtime", "limit", True),
        ("scorer", "timeout", True),
    ],
)
def test_reject_bool_masquerading_as_number(section: str, key: str, value: bool) -> None:
    cfg = _base_mock_config()
    cfg[section][key] = value
    with pytest.raises(ConfigError):
        resolve_config(cfg)


@pytest.mark.parametrize("dim", [0, -16, 15, 65, 1000])
def test_dimensions_must_be_positive_multiples_of_16(dim: int) -> None:
    cfg = _base_mock_config()
    cfg["model"]["height"] = dim
    with pytest.raises(ConfigError):
        resolve_config(cfg)

    cfg2 = _base_mock_config()
    cfg2["model"]["width"] = dim
    with pytest.raises(ConfigError):
        resolve_config(cfg2)


def test_seeds_length_must_match_num_images_per_prompt() -> None:
    cfg = _base_mock_config()
    cfg["model"]["num_images_per_prompt"] = 3
    cfg["model"]["seeds"] = [10, 20]
    with pytest.raises(ConfigError, match="seeds length"):
        resolve_config(cfg)

    cfg["model"]["seeds"] = [10, 20, 30]
    resolved = resolve_config(cfg)
    assert resolved["tasks"][0]["generation"]["seeds"] == [10, 20, 30]


def test_output_root_and_output_dir_mutually_exclusive() -> None:
    cfg = _base_mock_config()
    cfg["run"] = {
        "name": "both-set",
        "output_root": "runs",
        "output_dir": "custom_dir",
    }
    with pytest.raises(ConfigError, match="mutually exclusive"):
        resolve_config(cfg)


def test_geneval_subprocess_requires_repo_and_model_path() -> None:
    # Missing both
    cfg = _base_mock_config()
    cfg["scorer"] = {"backend": "geneval_subprocess"}
    with pytest.raises(ConfigError, match="geneval_repo"):
        resolve_config(cfg)

    # Missing model_path
    cfg2 = copy.deepcopy(cfg)
    cfg2["scorer"] = {"backend": "geneval_subprocess", "geneval_repo": "/opt/geneval"}
    with pytest.raises(ConfigError, match="model_path"):
        resolve_config(cfg2)

    # Valid at top-level scorer
    cfg3 = copy.deepcopy(cfg)
    cfg3["scorer"] = {
        "backend": "geneval_subprocess",
        "geneval_repo": "/opt/geneval",
        "model_path": "/opt/geneval/detector",
    }
    res3 = resolve_config(cfg3)
    assert res3["tasks"][0]["scorer"]["geneval_repo"] == "/opt/geneval"
    assert res3["tasks"][0]["scorer"]["model_path"] == "/opt/geneval/detector"

    # Valid when supplied at task-level scorer
    cfg4 = _base_mock_config()
    del cfg4["scorer"]
    cfg4["tasks"][0]["scorer"] = {
        "backend": "geneval_subprocess",
        "geneval_repo": "/opt/task-geneval",
        "model_path": "/opt/task-geneval/detector",
    }
    res4 = resolve_config(cfg4)
    assert res4["tasks"][0]["scorer"]["geneval_repo"] == "/opt/task-geneval"
    assert res4["tasks"][0]["scorer"]["model_path"] == "/opt/task-geneval/detector"


def test_resolve_config_strict_idempotency_and_sha256() -> None:
    cfg = _base_mock_config()
    resolved = resolve_config(cfg)
    dumped = dump_config(resolved)
    reloaded = yaml.safe_load(dumped)
    resolved_again = resolve_config(reloaded)

    assert resolved_again == resolved
    assert config_sha256(resolved_again) == config_sha256(resolved)


def test_flux2_klein_4b_defaults() -> None:
    minimal = {
        "model": {"name": "black-forest-labs/FLUX.2-klein-4B"},
        "scorer": {
            "backend": "geneval_subprocess",
            "geneval_repo": "/opt/geneval",
            "model_path": "/opt/geneval/object_detector",
        },
        "tasks": [
            {
                "name": "geneval",
                "dataset_path": "data/geneval/evaluation_metadata.jsonl",
            }
        ],
    }
    resolved = resolve_config(minimal)
    assert resolved["model"]["backend"] == "local_flux2_klein"
    assert resolved["model"]["dtype"] == "bfloat16"
    assert resolved["model"]["device"] == "cuda:0"
    assert resolved["model"]["cpu_offload"] is False
    gen = resolved["tasks"][0]["generation"]
    assert gen["height"] == 1024
    assert gen["width"] == 1024
    assert gen["num_inference_steps"] == 4
    assert gen["guidance_scale"] == 1.0
    assert gen["num_images_per_prompt"] == 4
    assert gen["seed"] == 42
    assert resolved["tasks"][0]["scorer"]["device"] == "cuda"


def test_scorer_device_validation_and_idempotency() -> None:
    cfg = _base_mock_config()
    resolved_default = resolve_config(cfg)
    assert resolved_default["tasks"][0]["scorer"]["device"] == "cuda"

    cfg_cpu = _base_mock_config()
    cfg_cpu["scorer"]["device"] = "cpu"
    resolved_cpu = resolve_config(cfg_cpu)
    assert resolved_cpu["tasks"][0]["scorer"]["device"] == "cpu"
    assert resolve_config(yaml.safe_load(dump_config(resolved_cpu))) == resolved_cpu

    cfg_invalid = _base_mock_config()
    cfg_invalid["scorer"]["device"] = "cuda:0"
    with pytest.raises(ConfigError, match="device"):
        resolve_config(cfg_invalid)


def test_scorer_num_workers_backward_compat_idempotency_and_validation() -> None:
    cfg_omitted = _base_mock_config()
    resolved_omitted = resolve_config(cfg_omitted)
    assert "num_workers" not in resolved_omitted["tasks"][0]["scorer"]

    cfg_one = _base_mock_config()
    cfg_one["scorer"]["num_workers"] = 1
    resolved_one = resolve_config(cfg_one)
    assert "num_workers" not in resolved_one["tasks"][0]["scorer"]
    assert resolved_one == resolved_omitted
    assert config_sha256(resolved_one) == config_sha256(resolved_omitted)
    assert resolve_config(yaml.safe_load(dump_config(resolved_one))) == resolved_one

    cfg_none = _base_mock_config()
    cfg_none["scorer"]["num_workers"] = None
    resolved_none = resolve_config(cfg_none)
    assert resolved_none == resolved_omitted
    assert config_sha256(resolved_none) == config_sha256(resolved_omitted)

    cfg_multi = _base_mock_config()
    cfg_multi["scorer"]["num_workers"] = 8
    resolved_multi = resolve_config(cfg_multi)
    assert resolved_multi["tasks"][0]["scorer"]["num_workers"] == 8
    assert config_sha256(resolved_multi) != config_sha256(resolved_omitted)
    reloaded_multi = resolve_config(yaml.safe_load(dump_config(resolved_multi)))
    assert reloaded_multi == resolved_multi
    assert config_sha256(reloaded_multi) == config_sha256(resolved_multi)


@pytest.mark.parametrize("bad_workers", [0, -1, True, False, "4", 1.5])
def test_scorer_num_workers_rejects_invalid_values(bad_workers: Any) -> None:
    cfg = _base_mock_config()
    cfg["scorer"]["num_workers"] = bad_workers
    with pytest.raises(ConfigError, match="num_workers"):
        resolve_config(cfg)


def _base_openai_image_config() -> dict[str, Any]:
    return {
        "run": {"name": "openai-img-test", "output_root": "runs"},
        "model": {
            "name": "FLUX.2-klein-4B",
            "backend": "openai_image",
            "base_url": "http://127.0.0.1:8000/v1",
            "height": 1024,
            "width": 1024,
            "num_inference_steps": 4,
            "guidance_scale": 1.0,
            "num_images_per_prompt": 4,
            "seed": 42,
        },
        "scorer": {"backend": "mock", "mock_mode": "all_pass"},
        "runtime": {"concurrency": 2, "warmup": 0},
        "tasks": [
            {
                "id": "geneval",
                "name": "geneval",
                "dataset_path": "tests/data/smoke_geneval.jsonl",
            }
        ],
    }


def test_openai_image_defaults_and_strict_idempotency() -> None:
    cfg = _base_openai_image_config()
    resolved = resolve_config(cfg)

    model = resolved["model"]
    assert set(model.keys()) == {
        "name",
        "backend",
        "base_url",
        "api_key_env",
        "timeout",
        "max_retries",
        "response_format",
        "send_diffusion_params",
        "extra_body",
        "extra_body_sha256",
    }
    assert model["backend"] == "openai_image"
    assert model["base_url"] == "http://127.0.0.1:8000/v1"
    assert model["api_key_env"] == "OPENAI_API_KEY"
    assert model["timeout"] == 300.0
    assert model["max_retries"] == 3
    assert model["response_format"] == "b64_json"
    assert model["send_diffusion_params"] is True
    assert model["extra_body"] == {}

    reloaded = resolve_config(yaml.safe_load(dump_config(resolved)))
    assert reloaded == resolved
    assert config_sha256(reloaded) == config_sha256(resolved)


def test_openai_image_requires_base_url_and_validates_fields() -> None:
    cfg = _base_openai_image_config()
    del cfg["model"]["base_url"]
    with pytest.raises(ConfigError, match="base_url"):
        resolve_config(cfg)

    cfg_blank = _base_openai_image_config()
    cfg_blank["model"]["base_url"] = "   "
    with pytest.raises(ConfigError, match="base_url"):
        resolve_config(cfg_blank)

    cfg_secret = _base_openai_image_config()
    cfg_secret["model"]["api_key"] = "sk-should-fail"
    with pytest.raises(ConfigError, match="Unknown keys"):
        resolve_config(cfg_secret)


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("response_format", "png"),
        ("response_format", ""),
        ("timeout", 0),
        ("timeout", -5.0),
        ("timeout", True),
        ("timeout", float("nan")),
        ("timeout", float("inf")),
        ("max_retries", -1),
        ("max_retries", True),
        ("max_retries", False),
        ("max_retries", 1.5),
        ("send_diffusion_params", "true"),
        ("send_diffusion_params", 1),
        ("extra_body", ["not", "a", "mapping"]),
        ("extra_body", {1: "non-str-key"}),
    ],
)
def test_openai_image_rejects_invalid_model_fields(key: str, value: Any) -> None:
    cfg = _base_openai_image_config()
    cfg["model"][key] = value
    with pytest.raises(ConfigError):
        resolve_config(cfg)


def test_backward_compat_mock_and_local_model_keys_and_sha256_unchanged() -> None:
    mock_resolved = resolve_config(_base_mock_config())
    assert set(mock_resolved["model"].keys()) == {
        "name",
        "backend",
        "device",
        "dtype",
        "cpu_offload",
        "local_files_only",
        "api_key_env",
    }
    assert mock_resolved["model"]["api_key_env"] is None

    local_resolved = resolve_config(
        {
            "model": {"name": "black-forest-labs/FLUX.2-klein-4B"},
            "scorer": {"backend": "mock"},
            "tasks": [
                {
                    "name": "geneval",
                    "dataset_path": "tests/data/smoke_geneval.jsonl",
                }
            ],
        }
    )
    assert set(local_resolved["model"].keys()) == {
        "name",
        "backend",
        "device",
        "dtype",
        "cpu_offload",
        "local_files_only",
        "api_key_env",
    }
    assert local_resolved["model"]["api_key_env"] is None
    assert resolve_config(yaml.safe_load(dump_config(local_resolved))) == local_resolved

    # Verify config_sha256 matches the canonical legacy 7-key model representation
    expected_legacy = copy.deepcopy(mock_resolved)
    assert config_sha256(mock_resolved) == config_sha256(expected_legacy)


def test_model_api_key_helper(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("CUSTOM_IMG_KEY", raising=False)

    assert model_api_key({"backend": "mock", "api_key_env": "OPENAI_API_KEY"}) is None
    assert model_api_key({"backend": "local_flux2_klein", "api_key_env": "OPENAI_API_KEY"}) is None
    assert model_api_key({"backend": "openai_image", "api_key_env": "OPENAI_API_KEY"}) is None

    monkeypatch.setenv("OPENAI_API_KEY", "   ")
    assert model_api_key({"backend": "openai_image", "api_key_env": "OPENAI_API_KEY"}) is None

    monkeypatch.setenv("CUSTOM_IMG_KEY", "sk-test-123")
    assert (
        model_api_key({"backend": "openai_image", "api_key_env": "CUSTOM_IMG_KEY"})
        == "sk-test-123"
    )


def test_example_openai_image_config_file_resolves_cleanly() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    resolved = load_config(repo_root / "configs" / "openai_image_geneval.yaml")
    assert resolved["model"]["backend"] == "openai_image"
    assert resolved["model"]["base_url"] == "http://127.0.0.1:8000/v1"
    assert resolved["model"]["api_key_env"] == "OPENAI_API_KEY"
    assert resolved["model"]["send_diffusion_params"] is True
    assert resolved["tasks"][0]["runtime"]["concurrency"] == 4
    assert resolve_config(yaml.safe_load(dump_config(resolved))) == resolved


def test_openai_image_redacted_extra_body_sha256() -> None:
    import hashlib
    import json
    import pytest
    from vgen_eval.run_config import ConfigError, resolve_config

    def _make_cfg(extra_body: dict, digest: str) -> dict:
        return {
            "model": {
                "name": "FLUX.2-klein-4B",
                "backend": "openai_image",
                "base_url": "http://127.0.0.1:8000/v1",
                "extra_body": extra_body,
                "extra_body_sha256": digest,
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

    payload = {"chat_template_kwargs": {"thinking": True}}
    digest = hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    ).hexdigest()

    resolved_redacted = resolve_config(_make_cfg({}, digest))
    assert resolved_redacted["model"]["extra_body"] == {}
    assert resolved_redacted["model"]["extra_body_sha256"] == digest

    with pytest.raises(ConfigError, match="64-character lowercase hex sha256"):
        resolve_config(_make_cfg({}, "not-a-valid-sha256"))

    with pytest.raises(ConfigError, match="does not match extra_body"):
        resolve_config(_make_cfg({"chat_template_kwargs": {"thinking": False}}, digest))

    resolved_matching = resolve_config(_make_cfg(payload, digest))
    assert resolved_matching["model"]["extra_body"] == payload
    assert resolved_matching["model"]["extra_body_sha256"] == digest
