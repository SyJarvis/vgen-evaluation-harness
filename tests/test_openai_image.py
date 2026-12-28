from __future__ import annotations

import base64
from io import BytesIO
import json
from pathlib import Path
import sys
import types
from typing import Any

from PIL import Image
import pytest

from vgen_eval import evaluator
from vgen_eval.api import create_backend
from vgen_eval.api.openai_image import OpenAIImageBackend
from vgen_eval.media import verify_artifact, verify_png_readable
from vgen_eval.protocol import describe
from vgen_eval.run_config import resolve_config
from vgen_eval.run_store import RunStore
from vgen_eval.sample import EvalSample, GenerationResult

SMOKE_DATA = Path(__file__).parent / "data" / "smoke_geneval.jsonl"


def _make_png_bytes(width: int = 64, height: int = 64, color: tuple[int, int, int] = (20, 40, 60)) -> bytes:
    buf = BytesIO()
    Image.new("RGB", (width, height), color=color).save(buf, format="PNG")
    return buf.getvalue()


def _make_b64_png(width: int = 64, height: int = 64, color: tuple[int, int, int] = (20, 40, 60)) -> str:
    return base64.b64encode(_make_png_bytes(width, height, color)).decode("ascii")


def _make_sample(
    *,
    width: int = 1024,
    height: int = 1024,
    seed: int = 42,
    steps: int = 4,
    guidance: float = 1.0,
    max_seq_len: int | None = None,
) -> EvalSample:
    return EvalSample(
        id="00000__img0000",
        prompt_id="00000",
        prompt_index=0,
        image_index=0,
        prompt="a photo of a blue car",
        seed=seed,
        tag="colors",
        metadata={"tag": "colors", "include": []},
        artifact_relpath="artifacts/00000/samples/0000.png",
        metadata_relpath="artifacts/00000/metadata.jsonl",
        generation={
            "height": height,
            "width": width,
            "num_inference_steps": steps,
            "guidance_scale": guidance,
            "max_sequence_length": max_seq_len,
        },
    )


def _install_fake_openai(
    monkeypatch: pytest.MonkeyPatch,
    *,
    response_factory: Any = None,
) -> dict[str, Any]:
    state: dict[str, Any] = {
        "init_calls": [],
        "generate_calls": [],
        "close_calls": 0,
    }

    class _FakeImages:
        def generate(self, **kwargs: Any) -> Any:
            state["generate_calls"].append(dict(kwargs))
            if response_factory is not None:
                return response_factory(kwargs)
            size_str = kwargs.get("size", "64x64")
            w_s, h_s = size_str.split("x")
            b64 = _make_b64_png(int(w_s), int(h_s))
            return types.SimpleNamespace(
                created=1735344000,
                data=[types.SimpleNamespace(b64_json=b64, url=None, revised_prompt=None)],
                usage=None,
            )

    class _FakeOpenAI:
        def __init__(self, **kwargs: Any) -> None:
            state["init_calls"].append(dict(kwargs))
            self.images = _FakeImages()

        def close(self) -> None:
            state["close_calls"] += 1

    fake_mod = types.ModuleType("openai")
    fake_mod.OpenAI = _FakeOpenAI  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "openai", fake_mod)
    return state


def test_describe_lists_openai_image_backend() -> None:
    info = describe()
    assert "openai_image" in info["backends"]


def test_load_reads_api_key_env_and_rejects_unset(monkeypatch: pytest.MonkeyPatch) -> None:
    state = _install_fake_openai(monkeypatch)
    monkeypatch.delenv("TEST_IMG_KEY", raising=False)

    backend = create_backend(
        {
            "name": "FLUX.2-klein-4B",
            "backend": "openai_image",
            "base_url": "http://127.0.0.1:8000/v1",
            "api_key_env": "TEST_IMG_KEY",
            "timeout": 120.0,
            "max_retries": 2,
            "response_format": "b64_json",
            "send_diffusion_params": True,
            "extra_body": {},
        }
    )
    assert isinstance(backend, OpenAIImageBackend)

    with pytest.raises(ValueError, match="TEST_IMG_KEY"):
        backend.load()

    monkeypatch.setenv("TEST_IMG_KEY", "sk-super-secret-value")
    elapsed = backend.load()
    assert elapsed >= 0.0
    assert state["init_calls"] == [
        {
            "base_url": "http://127.0.0.1:8000/v1",
            "api_key": "sk-super-secret-value",
            "timeout": 120.0,
            "max_retries": 2,
        }
    ]

    pub = backend.public_config()
    assert pub["backend"] == "openai_image"
    assert pub["api_key_env"] == "TEST_IMG_KEY"
    assert "sk-super-secret-value" not in json.dumps(pub)

    backend.close()
    assert state["close_calls"] == 1


def test_generate_b64_json_diffusion_params_revised_prompt_and_usage(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    b64_png = _make_b64_png(1024, 1024, color=(12, 34, 56))
    state = _install_fake_openai(
        monkeypatch,
        response_factory=lambda _kw: types.SimpleNamespace(
            created=1735344000,
            data=[
                types.SimpleNamespace(
                    b64_json=b64_png,
                    url=None,
                    revised_prompt="a crisp studio photo of a blue car",
                )
            ],
            usage={
                "denoise_seconds": 0.42,
                "peak_vram_allocated_mb": 14500.5,
                "peak_vram_reserved_mb": 16384.0,
            },
        ),
    )
    monkeypatch.setenv("OPENAI_API_KEY", "EMPTY")

    backend = OpenAIImageBackend(
        {
            "name": "FLUX.2-klein-4B",
            "base_url": "http://127.0.0.1:8000/v1",
            "api_key_env": "OPENAI_API_KEY",
            "response_format": "b64_json",
            "send_diffusion_params": True,
            "extra_body": {},
        }
    )
    sample = _make_sample(width=1024, height=1024, seed=42, steps=4, guidance=1.0)
    out_path = tmp_path / sample.artifact_relpath
    result = backend.generate(sample, out_path)

    assert len(state["generate_calls"]) == 1
    call = state["generate_calls"][0]
    assert call == {
        "model": "FLUX.2-klein-4B",
        "prompt": "a photo of a blue car",
        "size": "1024x1024",
        "n": 1,
        "response_format": "b64_json",
        "extra_body": {
            "seed": 42,
            "num_inference_steps": 4,
            "guidance_scale": 1.0,
        },
    }

    assert result.error is None
    assert result.width == 1024
    assert result.height == 1024
    assert result.seed == 42
    assert result.latency_seconds is not None and result.latency_seconds >= 0.0
    assert result.denoise_seconds == pytest.approx(0.42)
    assert result.peak_vram_allocated_mb == pytest.approx(14500.5)
    assert result.peak_vram_reserved_mb == pytest.approx(16384.0)
    assert result.actual_prompt == "a crisp studio photo of a blue car"
    assert result.to_dict()["actual_prompt"] == "a crisp studio photo of a blue car"
    assert verify_artifact(out_path, result.artifact_sha256)
    assert verify_png_readable(out_path) == (1024, 1024)

    # Verify GenerationResult.to_dict() omits actual_prompt when None (backward compat)
    plain = GenerationResult(id="plain").to_dict()
    assert "actual_prompt" not in plain


def test_send_diffusion_params_false_and_extra_body_precedence(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    state = _install_fake_openai(monkeypatch)
    monkeypatch.setenv("OPENAI_API_KEY", "EMPTY")

    # send_diffusion_params=False and empty extra_body -> no extra_body kwarg
    backend_strict = OpenAIImageBackend(
        {
            "name": "gpt-image-1",
            "base_url": "https://api.example.com/v1",
            "send_diffusion_params": False,
            "extra_body": {},
        }
    )
    sample = _make_sample(width=64, height=64, max_seq_len=256)
    backend_strict.generate(sample, tmp_path / "strict.png")
    assert state["generate_calls"][0] == {
        "model": "gpt-image-1",
        "prompt": "a photo of a blue car",
        "size": "64x64",
        "n": 1,
        "response_format": "b64_json",
    }

    # send_diffusion_params=False with user extra_body -> only user extra_body sent
    backend_custom = OpenAIImageBackend(
        {
            "name": "gpt-image-1",
            "base_url": "https://api.example.com/v1",
            "send_diffusion_params": False,
            "extra_body": {"quality": "high"},
        }
    )
    backend_custom.generate(sample, tmp_path / "custom.png")
    assert state["generate_calls"][1]["extra_body"] == {"quality": "high"}

    # send_diffusion_params=True with user extra_body override + max_sequence_length
    backend_override = OpenAIImageBackend(
        {
            "name": "FLUX.2-klein-4B",
            "base_url": "http://127.0.0.1:8000/v1",
            "send_diffusion_params": True,
            "extra_body": {"guidance_scale": 3.5, "negative_prompt": "blurry"},
        }
    )
    backend_override.generate(sample, tmp_path / "override.png")
    assert state["generate_calls"][2]["extra_body"] == {
        "seed": 42,
        "num_inference_steps": 4,
        "guidance_scale": 3.5,
        "max_sequence_length": 256,
        "negative_prompt": "blurry",
    }


def test_url_response_format_scheme_validation_and_missing_payload(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    png_bytes = _make_png_bytes(64, 64, color=(99, 10, 20))
    fetched_urls: list[tuple[str, float]] = []

    class _FakeResp:
        def __enter__(self) -> _FakeResp:
            return self

        def __exit__(self, *_args: Any) -> None:
            return None

        def read(self) -> bytes:
            return png_bytes

    def _fake_urlopen(url: str, timeout: float = 0.0) -> _FakeResp:
        fetched_urls.append((url, timeout))
        return _FakeResp()

    monkeypatch.setattr("vgen_eval.api.openai_image.urlopen", _fake_urlopen)
    monkeypatch.setenv("OPENAI_API_KEY", "EMPTY")

    # Valid https URL
    _install_fake_openai(
        monkeypatch,
        response_factory=lambda _kw: types.SimpleNamespace(
            data=[types.SimpleNamespace(b64_json=None, url="https://cdn.example.com/out.png")],
            usage=types.SimpleNamespace(
                denoise_seconds=0.25,
                peak_vram_allocated_mb=float("nan"),
                peak_vram_reserved_mb=True,
            ),
        ),
    )
    backend = OpenAIImageBackend(
        {
            "name": "FLUX.2-klein-4B",
            "base_url": "http://127.0.0.1:8000/v1",
            "response_format": "url",
            "timeout": 45.0,
        }
    )
    sample = _make_sample(width=64, height=64)
    res = backend.generate(sample, tmp_path / "from_url.png")
    assert fetched_urls == [("https://cdn.example.com/out.png", 45.0)]
    assert verify_artifact(tmp_path / "from_url.png", res.artifact_sha256)
    assert res.denoise_seconds == pytest.approx(0.25)
    assert res.peak_vram_allocated_mb is None
    assert res.peak_vram_reserved_mb is None

    # Disallowed file:// URL must be rejected
    _install_fake_openai(
        monkeypatch,
        response_factory=lambda _kw: types.SimpleNamespace(
            data=[types.SimpleNamespace(b64_json=None, url="file:///etc/passwd")],
            usage=None,
        ),
    )
    backend_bad_url = OpenAIImageBackend(
        {
            "name": "FLUX.2-klein-4B",
            "base_url": "http://127.0.0.1:8000/v1",
            "response_format": "url",
        }
    )
    with pytest.raises(ValueError, match="Unsupported image URL scheme"):
        backend_bad_url.generate(sample, tmp_path / "bad_scheme.png")

    # Neither b64_json nor url -> RuntimeError
    _install_fake_openai(
        monkeypatch,
        response_factory=lambda _kw: types.SimpleNamespace(
            data=[types.SimpleNamespace(b64_json=None, url=None)],
            usage=None,
        ),
    )
    backend_empty = OpenAIImageBackend(
        {
            "name": "FLUX.2-klein-4B",
            "base_url": "http://127.0.0.1:8000/v1",
        }
    )
    with pytest.raises(RuntimeError, match="neither b64_json nor url"):
        backend_empty.generate(sample, tmp_path / "empty.png")


def test_end_to_end_run_suite_with_openai_image_and_mock_scorer(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    state = _install_fake_openai(
        monkeypatch,
        response_factory=lambda kw: types.SimpleNamespace(
            created=1735344000,
            data=[
                types.SimpleNamespace(
                    b64_json=_make_b64_png(64, 64),
                    url=None,
                    revised_prompt=f"revised: {kw['prompt']}",
                )
            ],
            usage={"denoise_seconds": 0.15},
        ),
    )
    monkeypatch.setenv("VGEN_TEST_SECRET_KEY", "sk-never-leak-this-secret")

    resolved = resolve_config(
        {
            "run": {"name": "openai-e2e", "output_root": str(tmp_path / "runs")},
            "model": {
                "name": "FLUX.2-klein-4B",
                "backend": "openai_image",
                "base_url": "http://127.0.0.1:8000/v1",
                "api_key_env": "VGEN_TEST_SECRET_KEY",
                "height": 64,
                "width": 64,
                "num_inference_steps": 4,
                "guidance_scale": 1.0,
                "num_images_per_prompt": 2,
                "seed": 42,
            },
            "scorer": {"backend": "mock", "mock_mode": "all_pass"},
            "runtime": {"concurrency": 2, "limit": 2, "warmup": 1},
            "tasks": [
                {
                    "id": "geneval",
                    "name": "geneval",
                    "dataset_path": str(SMOKE_DATA),
                }
            ],
        }
    )
    store = RunStore.create(resolved)
    events: list[dict[str, Any]] = []
    rc = evaluator.run_suite(store, mode="run", emit=events.append, show_progress=False)

    assert rc == 0
    # 1 warmup + 2 prompts * 2 images = 5 calls
    assert len(state["generate_calls"]) == 5
    assert state["close_calls"] == 1

    suite_summary = json.loads((store.root / "summary.json").read_text(encoding="utf-8"))
    task_summary = json.loads(
        (store.task_dir("geneval") / "summary.json").read_text(encoding="utf-8")
    )
    assert suite_summary["protocol_version"] == 1
    assert suite_summary["tasks"][0]["score_valid"] is True
    assert task_summary["score_valid"] is True
    assert task_summary["num_samples"] == 4
    assert task_summary["num_errors"] == 0
    assert task_summary["metrics"]["overall"] == pytest.approx(1.0)
    assert task_summary["perf"]["cold_start_seconds"] is not None
    assert task_summary["perf"]["denoise_seconds"]["mean"] == pytest.approx(0.15)

    # Verify responses.jsonl contains actual_prompt and zero secret leakage across all text artifacts
    responses_lines = (
        (store.task_dir("geneval") / "responses.jsonl").read_text(encoding="utf-8").splitlines()
    )
    assert len(responses_lines) == 4
    for line in responses_lines:
        row = json.loads(line)
        assert row["actual_prompt"].startswith("revised: ")

    for artifact_file in (
        store.root / "config.yaml",
        store.root / "manifest.json",
        store.root / "summary.json",
        store.task_dir("geneval") / "responses.jsonl",
        store.task_dir("geneval") / "predictions.jsonl",
        store.task_dir("geneval") / "summary.json",
    ):
        text = artifact_file.read_text(encoding="utf-8")
        assert "sk-never-leak-this-secret" not in text
