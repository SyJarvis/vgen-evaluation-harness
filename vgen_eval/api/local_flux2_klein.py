from __future__ import annotations

import gc
import os
from pathlib import Path
import time
from typing import Any, Mapping

from ..media import save_image_atomic
from ..perf import cuda_sync, peak_memory_mb, reset_peak_memory
from ..sample import EvalSample, GenerationResult


class Flux2KleinBackend:
    def __init__(self, model_config: Mapping[str, Any]) -> None:
        self.model_name = str(model_config["name"])
        env_device = os.environ.get("VGEN_EVAL_DEVICE", "").strip()
        self.device = env_device or str(model_config.get("device", "cuda:0"))
        self.dtype_name = str(model_config.get("dtype", "bfloat16"))
        self.cpu_offload = bool(model_config.get("cpu_offload", False))
        self.local_files_only = bool(model_config.get("local_files_only", False))
        self._generator_device = (
            "cpu" if (self.cpu_offload or not self.device.startswith("cuda")) else self.device
        )
        self._pipe: Any = None
        self._torch: Any = None

    def load(self) -> float:
        if self._pipe is not None:
            return 0.0

        import torch  # type: ignore[import-not-found]
        from diffusers import Flux2KleinPipeline  # type: ignore[import-not-found]

        dtype_map = {
            "bfloat16": torch.bfloat16,
            "float16": torch.float16,
            "float32": torch.float32,
        }
        if self.dtype_name not in dtype_map:
            raise ValueError(f"Unsupported dtype: {self.dtype_name!r}")

        t0 = time.perf_counter()
        pipe = Flux2KleinPipeline.from_pretrained(
            self.model_name,
            torch_dtype=dtype_map[self.dtype_name],
            local_files_only=self.local_files_only,
        )
        if self.cpu_offload:
            pipe.enable_model_cpu_offload()
        else:
            pipe = pipe.to(self.device)
        if hasattr(pipe, "set_progress_bar_config"):
            pipe.set_progress_bar_config(disable=True)
        cuda_sync(self.device)
        elapsed = time.perf_counter() - t0

        self._torch = torch
        self._pipe = pipe
        return elapsed

    def _run_pipeline(
        self,
        sample: EvalSample,
    ) -> tuple[Any, float, float | None, float | None, float | None]:
        if self._pipe is None:
            self.load()

        generator = self._torch.Generator(device=self._generator_device).manual_seed(int(sample.seed))
        gen = sample.generation
        base_kwargs: dict[str, Any] = {
            "prompt": sample.prompt,
            "height": int(gen["height"]),
            "width": int(gen["width"]),
            "num_inference_steps": int(gen["num_inference_steps"]),
            "guidance_scale": float(gen["guidance_scale"]),
            "generator": generator,
        }
        if gen.get("max_sequence_length") is not None:
            base_kwargs["max_sequence_length"] = int(gen["max_sequence_length"])

        step_end_times: list[float] = []

        def _on_step_end(
            _pipe: Any,
            _step_index: int,
            _timestep: Any,
            callback_kwargs: dict[str, Any],
        ) -> dict[str, Any]:
            cuda_sync(self.device)
            step_end_times.append(time.perf_counter())
            return callback_kwargs

        cuda_sync(self.device)
        reset_peak_memory(self.device)
        t0 = time.perf_counter()
        try:
            output = self._pipe(
                **base_kwargs,
                callback_on_step_end=_on_step_end,
                callback_on_step_end_tensor_inputs=[],
            )
        except TypeError:
            step_end_times.clear()
            generator = self._torch.Generator(device=self._generator_device).manual_seed(int(sample.seed))
            base_kwargs["generator"] = generator
            cuda_sync(self.device)
            reset_peak_memory(self.device)
            t0 = time.perf_counter()
            output = self._pipe(**base_kwargs)

        cuda_sync(self.device)
        latency = time.perf_counter() - t0
        alloc_mb, reserved_mb = peak_memory_mb(self.device)

        denoise_seconds: float | None = None
        if len(step_end_times) >= 2:
            span = step_end_times[-1] - step_end_times[0]
            per_step = span / (len(step_end_times) - 1)
            denoise_seconds = min(latency, max(0.0, per_step * len(step_end_times)))

        image = output.images[0]
        return image, latency, denoise_seconds, alloc_mb, reserved_mb

    def warmup(self, sample: EvalSample) -> float:
        _, latency, _, _, _ = self._run_pipeline(sample)
        return latency

    def generate(self, sample: EvalSample, output_path: Path) -> GenerationResult:
        image, latency, denoise_seconds, alloc_mb, reserved_mb = self._run_pipeline(sample)
        _, digest = save_image_atomic(image, output_path)
        return GenerationResult(
            id=sample.id,
            artifact_relpath=sample.artifact_relpath,
            artifact_sha256=digest,
            seed=sample.seed,
            width=int(sample.generation["width"]),
            height=int(sample.generation["height"]),
            latency_seconds=latency,
            denoise_seconds=denoise_seconds,
            peak_vram_allocated_mb=alloc_mb,
            peak_vram_reserved_mb=reserved_mb,
            error=None,
        )

    def public_config(self) -> dict[str, Any]:
        return {
            "backend": "local_flux2_klein",
            "model_name": self.model_name,
            "device": self.device,
            "generator_device": self._generator_device,
            "dtype": self.dtype_name,
            "cpu_offload": self.cpu_offload,
            "local_files_only": self.local_files_only,
        }

    def close(self) -> None:
        self._pipe = None
        gc.collect()
        if self._torch is not None and self._torch.cuda.is_available():
            self._torch.cuda.empty_cache()
