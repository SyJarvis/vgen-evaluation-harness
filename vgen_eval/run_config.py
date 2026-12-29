from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
import re
from typing import Any, Mapping

from .task_config import load_task_config
from .tasks import ADAPTERS

class ConfigError(ValueError):
    pass


_TOP_LEVEL_KEYS = frozenset({"run", "model", "scorer", "runtime", "tasks"})
_RUN_KEYS = frozenset({"name", "output_root", "output_dir"})
_MODEL_IDENTITY_KEYS = frozenset(
    {
        "name",
        "backend",
        "device",
        "dtype",
        "cpu_offload",
        "local_files_only",
        "api_key_env",
        "base_url",
        "timeout",
        "max_retries",
        "response_format",
        "send_diffusion_params",
        "extra_body",
        "extra_body_sha256",
    }
)
_GENERATION_KEYS = frozenset(
    {
        "height",
        "width",
        "num_inference_steps",
        "guidance_scale",
        "num_images_per_prompt",
        "seed",
        "seeds",
        "max_sequence_length",
    }
)
_MODEL_KEYS = _MODEL_IDENTITY_KEYS | _GENERATION_KEYS
_SCORER_KEYS = frozenset(
    {
        "backend",
        "python_executable",
        "geneval_repo",
        "model_path",
        "device",
        "timeout",
        "extra_args",
        "mock_mode",
        "num_workers",
    }
)
_RUNTIME_KEYS = frozenset({"concurrency", "limit", "warmup"})
_TASK_KEYS = frozenset(
    {
        "id",
        "name",
        "task_config",
        "hub",
        "dataset_path",
        "split",
        "revision",
        "generation",
        "runtime",
        "scorer",
    }
)

_MODEL_BACKENDS = frozenset({"local_flux2_klein", "mock", "openai_image"})
_DTYPES = frozenset({"bfloat16", "float16", "float32"})
_RESPONSE_FORMATS = frozenset({"b64_json", "url"})
_SCORER_BACKENDS = frozenset({"geneval_subprocess", "mock"})
_SCORER_DEVICES = frozenset({"cuda", "cpu"})
_MOCK_MODES = frozenset({"all_pass", "all_fail", "alternating"})
_TASK_ID_RE = re.compile(r"^[A-Za-z0-9_.-]+$")
_SECRET_KEY_PARTS = ("key", "token", "secret", "password", "authorization", "credential")


def _has_secret_field(value: Any) -> bool:
    if isinstance(value, Mapping):
        return any(any(part in str(key).casefold() for part in _SECRET_KEY_PARTS)
                   or _has_secret_field(item) for key, item in value.items())
    if isinstance(value, list):
        return any(_has_secret_field(item) for item in value)
    return False


def validate_extra_body(value: Any) -> None:
    _require_mapping(value, "model.extra_body")
    if _has_secret_field(value):
        raise ConfigError("model.extra_body may not contain credentials")


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _require_mapping(value: Any, path: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ConfigError(f"{path} must be a mapping")
    return value


def _optional_mapping(value: Any, path: str) -> Mapping[str, Any]:
    if value is None:
        return {}
    return _require_mapping(value, path)


def _reject_unknown_keys(mapping: Mapping[str, Any], allowed: frozenset[str], path: str) -> None:
    unknown = sorted(str(k) for k in mapping.keys() if k not in allowed)
    if unknown:
        raise ConfigError(f"Unknown keys in {path}: {', '.join(unknown)}")


def _require_nonempty_str(value: Any, path: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ConfigError(f"{path} must be a non-empty string")
    return value.strip()


def _optional_nonempty_str(value: Any, path: str) -> str | None:
    if value is None:
        return None
    return _require_nonempty_str(value, path)


def _require_bool(value: Any, path: str) -> bool:
    if not isinstance(value, bool):
        raise ConfigError(f"{path} must be a boolean")
    return value


def _require_pos_int(value: Any, path: str) -> int:
    if not _is_int(value) or value <= 0:
        raise ConfigError(f"{path} must be a positive integer")
    return int(value)


def _require_nonneg_int(value: Any, path: str) -> int:
    if not _is_int(value) or value < 0:
        raise ConfigError(f"{path} must be a non-negative integer")
    return int(value)


def _require_dim_multiple_of_16(value: Any, path: str) -> int:
    dim = _require_pos_int(value, path)
    if dim % 16 != 0:
        raise ConfigError(f"{path} must be a positive multiple of 16, got {dim}")
    return dim


def _require_nonneg_finite_float(value: Any, path: str) -> float:
    if not _is_number(value) or value < 0:
        raise ConfigError(f"{path} must be a finite non-negative number")
    return float(value)


def _require_pos_finite_float(value: Any, path: str) -> float:
    if not _is_number(value) or value <= 0:
        raise ConfigError(f"{path} must be a finite positive number")
    return float(value)


def _resolve_generation(
    defaults: Mapping[str, Any],
    override: Mapping[str, Any],
    default_num_images: int,
    path: str,
) -> dict[str, Any]:
    _reject_unknown_keys(override, _GENERATION_KEYS, path)
    merged = dict(defaults)
    merged.update(override)

    height = _require_dim_multiple_of_16(merged.get("height", 1024), f"{path}.height")
    width = _require_dim_multiple_of_16(merged.get("width", 1024), f"{path}.width")
    num_steps = _require_pos_int(
        merged.get("num_inference_steps", 4),
        f"{path}.num_inference_steps",
    )
    guidance = _require_nonneg_finite_float(
        merged.get("guidance_scale", 1.0),
        f"{path}.guidance_scale",
    )
    num_images = _require_pos_int(
        merged.get("num_images_per_prompt", default_num_images),
        f"{path}.num_images_per_prompt",
    )
    seed = _require_nonneg_int(merged.get("seed", 42), f"{path}.seed")

    raw_seeds = merged.get("seeds", None)
    seeds: list[int] | None
    if raw_seeds is None:
        seeds = None
    else:
        if not isinstance(raw_seeds, list):
            raise ConfigError(f"{path}.seeds must be a list of non-negative integers or null")
        seeds = [
            _require_nonneg_int(item, f"{path}.seeds[{idx}]")
            for idx, item in enumerate(raw_seeds)
        ]
        if len(seeds) != num_images:
            raise ConfigError(
                f"{path}.seeds length ({len(seeds)}) must equal num_images_per_prompt ({num_images})"
            )

    raw_max_seq = merged.get("max_sequence_length", None)
    max_seq = (
        None
        if raw_max_seq is None
        else _require_pos_int(raw_max_seq, f"{path}.max_sequence_length")
    )

    return {
        "height": height,
        "width": width,
        "num_inference_steps": num_steps,
        "guidance_scale": guidance,
        "num_images_per_prompt": num_images,
        "seed": seed,
        "seeds": seeds,
        "max_sequence_length": max_seq,
    }


def _resolve_runtime(
    defaults: Mapping[str, Any],
    override: Mapping[str, Any],
    limit_override: int | None,
    path: str,
) -> dict[str, Any]:
    _reject_unknown_keys(override, _RUNTIME_KEYS, path)
    merged = dict(defaults)
    merged.update(override)
    if limit_override is not None:
        merged["limit"] = limit_override

    concurrency = _require_pos_int(merged.get("concurrency", 1), f"{path}.concurrency")
    raw_limit = merged.get("limit", None)
    limit = None if raw_limit is None else _require_pos_int(raw_limit, f"{path}.limit")
    warmup = _require_nonneg_int(merged.get("warmup", 0), f"{path}.warmup")

    return {
        "concurrency": concurrency,
        "limit": limit,
        "warmup": warmup,
    }


def _resolve_scorer(
    defaults: Mapping[str, Any],
    override: Mapping[str, Any],
    path: str,
) -> dict[str, Any]:
    _reject_unknown_keys(override, _SCORER_KEYS, path)
    merged = dict(defaults)
    merged.update(override)

    backend = _require_nonempty_str(merged.get("backend", "geneval_subprocess"), f"{path}.backend")
    if backend not in _SCORER_BACKENDS:
        raise ConfigError(
            f"{path}.backend must be one of {sorted(_SCORER_BACKENDS)}, got {backend!r}"
        )

    python_executable = _optional_nonempty_str(
        merged.get("python_executable", None),
        f"{path}.python_executable",
    )
    geneval_repo = _optional_nonempty_str(
        merged.get("geneval_repo", None),
        f"{path}.geneval_repo",
    )
    model_path = _optional_nonempty_str(
        merged.get("model_path", None),
        f"{path}.model_path",
    )
    device = _require_nonempty_str(merged.get("device", "cuda"), f"{path}.device")
    if device not in _SCORER_DEVICES:
        raise ConfigError(
            f"{path}.device must be one of {sorted(_SCORER_DEVICES)}, got {device!r}"
        )
    timeout = _require_pos_finite_float(merged.get("timeout", 1800.0), f"{path}.timeout")

    raw_extra_args = merged.get("extra_args", [])
    if raw_extra_args is None:
        raw_extra_args = []
    if not isinstance(raw_extra_args, list):
        raise ConfigError(f"{path}.extra_args must be a list of strings")
    extra_args: list[str] = []
    for idx, item in enumerate(raw_extra_args):
        if not isinstance(item, str):
            raise ConfigError(f"{path}.extra_args[{idx}] must be a string")
        extra_args.append(item)

    mock_mode = _require_nonempty_str(merged.get("mock_mode", "all_pass"), f"{path}.mock_mode")
    if mock_mode not in _MOCK_MODES:
        raise ConfigError(
            f"{path}.mock_mode must be one of {sorted(_MOCK_MODES)}, got {mock_mode!r}"
        )

    raw_num_workers = merged.get("num_workers", None)
    num_workers = (
        1
        if raw_num_workers is None
        else _require_pos_int(raw_num_workers, f"{path}.num_workers")
    )

    if backend == "geneval_subprocess":
        if not geneval_repo:
            raise ConfigError(f"{path}.geneval_repo is required when scorer.backend='geneval_subprocess'")
        if not model_path:
            raise ConfigError(f"{path}.model_path is required when scorer.backend='geneval_subprocess'")

    resolved = {
        "backend": backend,
        "python_executable": python_executable,
        "geneval_repo": geneval_repo,
        "model_path": model_path,
        "device": device,
        "timeout": timeout,
        "extra_args": extra_args,
        "mock_mode": mock_mode,
    }
    if num_workers > 1:
        resolved["num_workers"] = num_workers
    return resolved


def resolve_config(raw: Mapping[str, Any], *, limit: int | None = None) -> dict[str, Any]:
    root = _require_mapping(raw, "config")
    _reject_unknown_keys(root, _TOP_LEVEL_KEYS, "config")

    if limit is not None:
        limit = _require_pos_int(limit, "limit")

    # Model section (required)
    if "model" not in root:
        raise ConfigError("config.model is required")
    raw_model = _require_mapping(root["model"], "model")
    _reject_unknown_keys(raw_model, _MODEL_KEYS, "model")

    model_name = _require_nonempty_str(raw_model.get("name"), "model.name")
    model_backend = _require_nonempty_str(
        raw_model.get("backend", "local_flux2_klein"),
        "model.backend",
    )
    if model_backend not in _MODEL_BACKENDS:
        raise ConfigError(
            f"model.backend must be one of {sorted(_MODEL_BACKENDS)}, got {model_backend!r}"
        )
    if model_backend == "openai_image":
        base_url = _require_nonempty_str(raw_model.get("base_url"), "model.base_url")
        raw_api_key_env = raw_model.get("api_key_env", None)
        api_key_env = (
            "OPENAI_API_KEY"
            if raw_api_key_env is None
            else _require_nonempty_str(raw_api_key_env, "model.api_key_env")
        )
        timeout = _require_pos_finite_float(raw_model.get("timeout", 300.0), "model.timeout")
        max_retries = _require_nonneg_int(raw_model.get("max_retries", 3), "model.max_retries")
        response_format = _require_nonempty_str(
            raw_model.get("response_format", "b64_json"),
            "model.response_format",
        )
        if response_format not in _RESPONSE_FORMATS:
            raise ConfigError(
                f"model.response_format must be one of {sorted(_RESPONSE_FORMATS)}, "
                f"got {response_format!r}"
            )
        send_diffusion_params = _require_bool(
            raw_model.get("send_diffusion_params", True),
            "model.send_diffusion_params",
        )
        raw_extra_body = _optional_mapping(raw_model.get("extra_body", None), "model.extra_body")
        for key in raw_extra_body:
            if any(part in str(key).casefold() for part in _SECRET_KEY_PARTS):
                raise ConfigError("model.extra_body may not contain credentials")
        extra_body: dict[str, Any] = {}
        for key, value in raw_extra_body.items():
            if not isinstance(key, str) or not key.strip():
                raise ConfigError("model.extra_body keys must be non-empty strings")
            extra_body[key] = value
        extra_body_digest = _optional_nonempty_str(
            raw_model.get("extra_body_sha256"), "model.extra_body_sha256"
        )
        if extra_body_digest:
            if not re.fullmatch(r"[0-9a-f]{64}", extra_body_digest):
                raise ConfigError("model.extra_body_sha256 must be a 64-character lowercase hex sha256")
            if extra_body:
                actual_digest = hashlib.sha256(
                    json.dumps(extra_body, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
                ).hexdigest()
                if extra_body_digest != actual_digest:
                    raise ConfigError("model.extra_body_sha256 does not match extra_body")

        resolved_model: dict[str, Any] = {
            "name": model_name,
            "backend": model_backend,
            "base_url": base_url,
            "api_key_env": api_key_env,
            "timeout": timeout,
            "max_retries": max_retries,
            "response_format": response_format,
            "send_diffusion_params": send_diffusion_params,
            "extra_body": extra_body,
            "extra_body_sha256": extra_body_digest,
        }
    else:
        device = _require_nonempty_str(raw_model.get("device", "cuda:0"), "model.device")
        dtype = _require_nonempty_str(raw_model.get("dtype", "bfloat16"), "model.dtype")
        if dtype not in _DTYPES:
            raise ConfigError(f"model.dtype must be one of {sorted(_DTYPES)}, got {dtype!r}")
        cpu_offload = _require_bool(raw_model.get("cpu_offload", False), "model.cpu_offload")
        local_files_only = _require_bool(
            raw_model.get("local_files_only", False),
            "model.local_files_only",
        )
        api_key_env = _optional_nonempty_str(raw_model.get("api_key_env", None), "model.api_key_env")
        if "base_url" in raw_model:
            _optional_nonempty_str(raw_model["base_url"], "model.base_url")
        if "timeout" in raw_model and raw_model["timeout"] is not None:
            _require_pos_finite_float(raw_model["timeout"], "model.timeout")
        if "max_retries" in raw_model and raw_model["max_retries"] is not None:
            _require_nonneg_int(raw_model["max_retries"], "model.max_retries")
        if "response_format" in raw_model and raw_model["response_format"] is not None:
            rf = _require_nonempty_str(raw_model["response_format"], "model.response_format")
            if rf not in _RESPONSE_FORMATS:
                raise ConfigError(
                    f"model.response_format must be one of {sorted(_RESPONSE_FORMATS)}, got {rf!r}"
                )
        if "send_diffusion_params" in raw_model and raw_model["send_diffusion_params"] is not None:
            _require_bool(raw_model["send_diffusion_params"], "model.send_diffusion_params")
        if "extra_body" in raw_model and raw_model["extra_body"] is not None:
            raw_extra = _require_mapping(raw_model["extra_body"], "model.extra_body")
            for key in raw_extra.keys():
                if not isinstance(key, str) or not key.strip():
                    raise ConfigError("model.extra_body keys must be non-empty strings")

        resolved_model = {
            "name": model_name,
            "backend": model_backend,
            "device": device,
            "dtype": dtype,
            "cpu_offload": cpu_offload,
            "local_files_only": local_files_only,
            "api_key_env": api_key_env,
        }
    model_gen_defaults = {k: raw_model[k] for k in _GENERATION_KEYS if k in raw_model}

    # Run section (optional)
    raw_run = _optional_mapping(root.get("run"), "run")
    _reject_unknown_keys(raw_run, _RUN_KEYS, "run")
    default_run_name = model_name.split("/")[-1] or "run"
    run_name = _require_nonempty_str(raw_run.get("name", default_run_name), "run.name")
    output_root = _optional_nonempty_str(raw_run.get("output_root", None), "run.output_root")
    output_dir = _optional_nonempty_str(raw_run.get("output_dir", None), "run.output_dir")
    if output_root is not None and output_dir is not None:
        raise ConfigError("run.output_root and run.output_dir are mutually exclusive")
    if output_dir is not None:
        resolved_run: dict[str, Any] = {"name": run_name, "output_dir": output_dir}
    else:
        resolved_run = {"name": run_name, "output_root": output_root or "runs"}

    # Optional top-level scorer and runtime defaults (sunk into each task)
    raw_scorer_defaults = _optional_mapping(root.get("scorer"), "scorer")
    _reject_unknown_keys(raw_scorer_defaults, _SCORER_KEYS, "scorer")

    raw_runtime_defaults = _optional_mapping(root.get("runtime"), "runtime")
    _reject_unknown_keys(raw_runtime_defaults, _RUNTIME_KEYS, "runtime")

    # Tasks section (required non-empty list)
    raw_tasks = root.get("tasks")
    if not isinstance(raw_tasks, list) or not raw_tasks:
        raise ConfigError("config.tasks must be a non-empty list")

    seen_ids: set[str] = set()
    resolved_tasks: list[dict[str, Any]] = []
    for idx, item in enumerate(raw_tasks):
        tpath = f"tasks[{idx}]"
        raw_task = _require_mapping(item, tpath)
        _reject_unknown_keys(raw_task, _TASK_KEYS, tpath)

        task_name = _require_nonempty_str(raw_task.get("name"), f"{tpath}.name")
        if task_name not in ADAPTERS:
            raise ConfigError(
                f"{tpath}.name must be one of {sorted(ADAPTERS)}, got {task_name!r}"
            )

        task_id = _require_nonempty_str(raw_task.get("id", task_name), f"{tpath}.id")
        if task_id in {".", ".."} or not _TASK_ID_RE.match(task_id):
            raise ConfigError(
                f"{tpath}.id must match ^[A-Za-z0-9_.-]+$ and not be '.' or '..', got {task_id!r}"
            )
        if task_id in seen_ids:
            raise ConfigError(f"Duplicate task id: {task_id!r}")
        seen_ids.add(task_id)

        task_config_name = _require_nonempty_str(
            raw_task.get("task_config", task_name),
            f"{tpath}.task_config",
        )
        try:
            task_proto = load_task_config(task_config_name)
        except (ValueError, FileNotFoundError) as exc:
            raise ConfigError(f"{tpath}.task_config invalid: {exc}") from exc

        hub = _require_nonempty_str(raw_task.get("hub", "local"), f"{tpath}.hub")
        if hub != "local":
            raise ConfigError(f"{tpath}.hub must be 'local', got {hub!r}")

        dataset_path = _require_nonempty_str(
            raw_task.get("dataset_path"),
            f"{tpath}.dataset_path",
        )
        default_split = str(task_proto.get("default_split", "test"))
        split = _require_nonempty_str(raw_task.get("split", default_split), f"{tpath}.split")
        revision = _optional_nonempty_str(raw_task.get("revision", None), f"{tpath}.revision")

        task_gen_raw = _optional_mapping(raw_task.get("generation"), f"{tpath}.generation")
        default_num_images = int(task_proto.get("default_num_images_per_prompt", 4))
        generation = _resolve_generation(
            model_gen_defaults,
            task_gen_raw,
            default_num_images,
            f"{tpath}.generation",
        )

        task_rt_raw = _optional_mapping(raw_task.get("runtime"), f"{tpath}.runtime")
        runtime = _resolve_runtime(raw_runtime_defaults, task_rt_raw, limit, f"{tpath}.runtime")

        task_sc_raw = _optional_mapping(raw_task.get("scorer"), f"{tpath}.scorer")
        scorer = _resolve_scorer(raw_scorer_defaults, task_sc_raw, f"{tpath}.scorer")

        resolved_tasks.append(
            {
                "id": task_id,
                "name": task_name,
                "task_config": task_config_name,
                "hub": hub,
                "dataset_path": dataset_path,
                "split": split,
                "revision": revision,
                "generation": generation,
                "runtime": runtime,
                "scorer": scorer,
            }
        )

    return {
        "run": resolved_run,
        "model": resolved_model,
        "tasks": resolved_tasks,
    }


def model_api_key(model_config: Mapping[str, Any]) -> str | None:
    if model_config.get("backend") != "openai_image":
        return None
    env_name = model_config.get("api_key_env") or "OPENAI_API_KEY"
    if not isinstance(env_name, str) or not env_name.strip():
        return None
    value = os.environ.get(env_name.strip())
    if value is None or not value.strip():
        return None
    return value


def config_sha256(resolved: Mapping[str, Any]) -> str:
    canonical = json.dumps(
        resolved,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    ).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def dump_config(resolved: Mapping[str, Any]) -> str:
    import yaml

    return yaml.safe_dump(dict(resolved), sort_keys=False, allow_unicode=True)


def load_config(path: str | Path, *, limit: int | None = None) -> dict[str, Any]:
    import yaml

    cfg_path = Path(path)
    if not cfg_path.is_file():
        raise FileNotFoundError(f"Config file not found: {cfg_path}")
    text = cfg_path.read_text(encoding="utf-8")
    try:
        raw = yaml.safe_load(text)
    except yaml.YAMLError as exc:
        raise ConfigError(f"Failed to parse YAML config {cfg_path}: {exc}") from exc
    if not isinstance(raw, Mapping):
        raise ConfigError(f"Config file {cfg_path} must contain a top-level YAML mapping")
    return resolve_config(raw, limit=limit)
