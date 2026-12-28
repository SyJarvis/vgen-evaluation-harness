from __future__ import annotations

from pathlib import Path
import sys
import time
import types
from typing import Any

from PIL import Image
import pytest

from vgen_eval.api.local_flux2_klein import Flux2KleinBackend
from vgen_eval.media import verify_artifact, verify_png_readable
from vgen_eval.sample import EvalSample


class _FakeDevice:
    def __init__(self, spec: Any) -> None:
        self.spec = str(spec)
        self.type = "cuda" if self.spec.startswith("cuda") else "cpu"


class _FakeGenerator:
    def __init__(self, device: str = "cpu") -> None:
        self.device = device
        self.seed: int | None = None

    def manual_seed(self, seed: int) -> _FakeGenerator:
        self.seed = seed
        return self


def _install_fake_torch_and_diffusers(
    monkeypatch: pytest.MonkeyPatch,
    *,
    reject_callback: bool = False,
    has_progress_bar_config: bool = True,
) -> dict[str, Any]:
    state: dict[str, Any] = {
        "from_pretrained_calls": [],
        "to_calls": [],
        "cpu_offload_calls": 0,
        "progress_bar_config_calls": [],
        "pipe_calls": [],
        "empty_cache_calls": 0,
        "sync_calls": 0,
        "reset_peak_calls": 0,
    }

    fake_torch = types.ModuleType("torch")
    fake_torch.bfloat16 = "FAKE_BF16"  # type: ignore[attr-defined]
    fake_torch.float16 = "FAKE_FP16"  # type: ignore[attr-defined]
    fake_torch.float32 = "FAKE_FP32"  # type: ignore[attr-defined]
    fake_torch.device = _FakeDevice  # type: ignore[attr-defined]
    fake_torch.Generator = _FakeGenerator  # type: ignore[attr-defined]

    fake_cuda = types.SimpleNamespace(
        is_available=lambda: True,
        synchronize=lambda _dev=None: state.__setitem__("sync_calls", state["sync_calls"] + 1),
        reset_peak_memory_stats=lambda _dev=None: state.__setitem__(
            "reset_peak_calls", state["reset_peak_calls"] + 1
        ),
        max_memory_allocated=lambda _dev=None: 512 * 1024 * 1024,
        max_memory_reserved=lambda _dev=None: 1024 * 1024 * 1024,
        empty_cache=lambda: state.__setitem__(
            "empty_cache_calls", state["empty_cache_calls"] + 1
        ),
    )
    fake_torch.cuda = fake_cuda  # type: ignore[attr-defined]

    class _FakePipe:
        def to(self, device: str) -> _FakePipe:
            state["to_calls"].append(device)
            return self

        def enable_model_cpu_offload(self) -> None:
            state["cpu_offload_calls"] += 1

        def __call__(self, **kwargs: Any) -> Any:
            state["pipe_calls"].append(dict(kwargs))
            if reject_callback and "callback_on_step_end" in kwargs:
                raise TypeError("unexpected keyword argument 'callback_on_step_end'")
            cb = kwargs.get("callback_on_step_end")
            steps = int(kwargs.get("num_inference_steps", 4))
            if cb is not None:
                for step_idx in range(steps):
                    time.sleep(0.001)
                    cb(self, step_idx, step_idx, {})
            width = int(kwargs["width"])
            height = int(kwargs["height"])
            img = Image.new("RGB", (width, height), color=(12, 34, 56))
            return types.SimpleNamespace(images=[img])

    if has_progress_bar_config:
        def _set_progress_bar_config(self: _FakePipe, **kwargs: Any) -> None:
            state["progress_bar_config_calls"].append(dict(kwargs))

        _FakePipe.set_progress_bar_config = _set_progress_bar_config  # type: ignore[attr-defined]

    class _FakeFlux2KleinPipeline:
        @classmethod
        def from_pretrained(cls, model_name: str, **kwargs: Any) -> _FakePipe:
            state["from_pretrained_calls"].append((model_name, dict(kwargs)))
            return _FakePipe()

    fake_diffusers = types.ModuleType("diffusers")
    fake_diffusers.Flux2KleinPipeline = _FakeFlux2KleinPipeline  # type: ignore[attr-defined]

    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "diffusers", fake_diffusers)
    return state


def _make_sample() -> EvalSample:
    return EvalSample(
        id="00000__img0000",
        prompt_id="00000",
        prompt_index=0,
        image_index=0,
        prompt="a photo of a blue car",
        seed=42,
        tag="colors",
        metadata={"tag": "colors", "include": []},
        artifact_relpath="artifacts/00000/samples/0000.png",
        metadata_relpath="artifacts/00000/metadata.jsonl",
        generation={
            "height": 1024,
            "width": 1024,
            "num_inference_steps": 4,
            "guidance_scale": 1.0,
            "max_sequence_length": None,
        },
    )


def test_load_device_placement_cpu_offload_and_env_override(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    state = _install_fake_torch_and_diffusers(monkeypatch)
    monkeypatch.delenv("VGEN_EVAL_DEVICE", raising=False)

    # Standard GPU placement (cpu_offload=False)
    backend = Flux2KleinBackend(
        {
            "name": "black-forest-labs/FLUX.2-klein-4B",
            "device": "cuda:0",
            "dtype": "bfloat16",
            "cpu_offload": False,
            "local_files_only": True,
        }
    )
    elapsed = backend.load()
    assert elapsed >= 0.0
    assert state["from_pretrained_calls"] == [
        (
            "black-forest-labs/FLUX.2-klein-4B",
            {"torch_dtype": "FAKE_BF16", "local_files_only": True},
        )
    ]
    assert state["to_calls"] == ["cuda:0"]
    assert state["cpu_offload_calls"] == 0
    assert state["progress_bar_config_calls"] == [{"disable": True}]
    assert backend.public_config()["generator_device"] == "cuda:0"

    # cpu_offload=True
    backend_offload = Flux2KleinBackend(
        {
            "name": "black-forest-labs/FLUX.2-klein-4B",
            "device": "cuda:0",
            "dtype": "bfloat16",
            "cpu_offload": True,
        }
    )
    backend_offload.load()
    assert state["cpu_offload_calls"] == 1
    assert len(state["to_calls"]) == 1  # unchanged
    assert backend_offload.public_config()["generator_device"] == "cpu"

    # VGEN_EVAL_DEVICE overrides configured device
    monkeypatch.setenv("VGEN_EVAL_DEVICE", "cuda:1")
    backend_env = Flux2KleinBackend(
        {
            "name": "black-forest-labs/FLUX.2-klein-4B",
            "device": "cuda:0",
            "dtype": "bfloat16",
            "cpu_offload": False,
        }
    )
    backend_env.load()
    assert backend_env.device == "cuda:1"
    assert state["to_calls"][-1] == "cuda:1"


def test_generate_with_callback_and_close_clears_cuda_cache(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    state = _install_fake_torch_and_diffusers(monkeypatch, reject_callback=False)
    monkeypatch.delenv("VGEN_EVAL_DEVICE", raising=False)

    backend = Flux2KleinBackend(
        {
            "name": "black-forest-labs/FLUX.2-klein-4B",
            "device": "cuda:0",
            "dtype": "bfloat16",
            "cpu_offload": False,
        }
    )
    backend.load()
    sample = _make_sample()
    out_path = tmp_path / sample.artifact_relpath
    result = backend.generate(sample, out_path)

    assert result.error is None
    assert result.width == 1024
    assert result.height == 1024
    assert result.seed == 42
    assert result.latency_seconds is not None and result.latency_seconds >= 0.0
    assert result.denoise_seconds is not None and result.denoise_seconds >= 0.0
    assert result.peak_vram_allocated_mb == pytest.approx(512.0)
    assert result.peak_vram_reserved_mb == pytest.approx(1024.0)
    assert verify_artifact(out_path, result.artifact_sha256)
    assert verify_png_readable(out_path) == (1024, 1024)

    call_kwargs = state["pipe_calls"][0]
    assert call_kwargs["prompt"] == "a photo of a blue car"
    assert call_kwargs["height"] == 1024
    assert call_kwargs["width"] == 1024
    assert call_kwargs["num_inference_steps"] == 4
    assert call_kwargs["guidance_scale"] == 1.0
    assert isinstance(call_kwargs["generator"], _FakeGenerator)
    assert call_kwargs["generator"].seed == 42
    assert call_kwargs["generator"].device == "cuda:0"

    backend.close()
    assert backend._pipe is None
    assert state["empty_cache_calls"] == 1


def test_generate_fallback_on_callback_type_error(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    state = _install_fake_torch_and_diffusers(monkeypatch, reject_callback=True)
    monkeypatch.delenv("VGEN_EVAL_DEVICE", raising=False)

    backend = Flux2KleinBackend(
        {
            "name": "black-forest-labs/FLUX.2-klein-4B",
            "device": "cuda:0",
            "dtype": "bfloat16",
            "cpu_offload": False,
        }
    )
    backend.load()
    sample = _make_sample()
    out_path = tmp_path / sample.artifact_relpath
    result = backend.generate(sample, out_path)

    assert result.error is None
    assert result.denoise_seconds is None
    assert verify_artifact(out_path, result.artifact_sha256)
    # First call tried callback_on_step_end, second call fell back without it
    assert len(state["pipe_calls"]) == 2
    assert "callback_on_step_end" in state["pipe_calls"][0]
    assert "callback_on_step_end" not in state["pipe_calls"][1]
    assert state["pipe_calls"][1]["generator"].seed == 42


def test_load_handles_pipeline_without_progress_bar_config(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    state = _install_fake_torch_and_diffusers(monkeypatch, has_progress_bar_config=False)
    monkeypatch.delenv("VGEN_EVAL_DEVICE", raising=False)

    backend = Flux2KleinBackend(
        {
            "name": "black-forest-labs/FLUX.2-klein-4B",
            "device": "cuda:0",
            "dtype": "bfloat16",
            "cpu_offload": False,
        }
    )
    backend.load()
    assert state["progress_bar_config_calls"] == []
