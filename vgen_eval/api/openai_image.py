from __future__ import annotations

import base64
from io import BytesIO
import json
import math
import os
from pathlib import Path
import threading
import time
from typing import Any, Mapping
from urllib.parse import urlparse
from urllib.request import urlopen

from ..media import save_image_atomic
from ..sample import EvalSample, GenerationResult


def _extract_field(obj: Any, key: str) -> Any:
    if obj is None:
        return None
    if isinstance(obj, Mapping):
        return obj.get(key)
    return getattr(obj, key, None)


def _extract_finite_float(obj: Any, key: str) -> float | None:
    value = _extract_field(obj, key)
    if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value):
        return float(value)
    return None


class OpenAIImageBackend:
    def __init__(self, model_config: Mapping[str, Any]) -> None:
        self.model_name = str(model_config["name"])
        self.base_url = str(model_config["base_url"])
        self.api_key_env = str(model_config.get("api_key_env") or "OPENAI_API_KEY")
        self.timeout = float(model_config.get("timeout", 300.0))
        self.max_retries = int(model_config.get("max_retries", 3))
        self.response_format = str(model_config.get("response_format", "b64_json"))
        self.send_diffusion_params = bool(model_config.get("send_diffusion_params", True))
        raw_extra = model_config.get("extra_body") or {}
        env_extra = os.environ.get("MODEL_BENCH_VGEN_EXTRA_BODY_JSON", "")
        if env_extra:
            parsed_extra = json.loads(env_extra)
            if not isinstance(parsed_extra, dict):
                raise ValueError("MODEL_BENCH_VGEN_EXTRA_BODY_JSON must contain an object")
        self.extra_body: dict[str, Any] = dict(raw_extra)
        self._client: Any = None
        self._load_lock = threading.Lock()

    def load(self) -> float:
        with self._load_lock:
            if self._client is not None:
                return 0.0

            api_key = os.environ.get(self.api_key_env)
            if not api_key or not api_key.strip():
                raise ValueError(
                    f"API key env ${self.api_key_env} is not set "
                    f"(set {self.api_key_env}=EMPTY for unauthenticated local servers)"
                )

            from openai import OpenAI  # type: ignore[import-not-found]

            t0 = time.perf_counter()
            self._client = OpenAI(
                base_url=self.base_url,
                api_key=api_key,
                timeout=self.timeout,
                max_retries=self.max_retries,
            )
            return time.perf_counter() - t0

    def _build_request_kwargs(self, sample: EvalSample) -> dict[str, Any]:
        gen = sample.generation
        width = int(gen["width"])
        height = int(gen["height"])
        size = f"{width}x{height}"

        extra_body = dict(self.extra_body)
        if self.send_diffusion_params:
            extra_body.setdefault("seed", int(sample.seed))
            extra_body.setdefault("num_inference_steps", int(gen["num_inference_steps"]))
            extra_body.setdefault("guidance_scale", float(gen["guidance_scale"]))
            if gen.get("max_sequence_length") is not None:
                extra_body.setdefault("max_sequence_length", int(gen["max_sequence_length"]))

        kwargs: dict[str, Any] = {
            "model": self.model_name,
            "prompt": sample.prompt,
            "size": size,
            "n": 1,
            "response_format": self.response_format,
        }
        if extra_body:
            kwargs["extra_body"] = extra_body
        return kwargs

    def _download_image_bytes(self, url: str) -> bytes:
        parsed = urlparse(url)
        if parsed.scheme not in {"http", "https"} or not parsed.netloc:
            raise ValueError(f"Unsupported image URL scheme: {parsed.scheme!r}")
        with urlopen(url, timeout=self.timeout) as resp:
            return resp.read()

    def _decode_image(self, item: Any) -> Any:
        from PIL import Image

        b64_data = _extract_field(item, "b64_json")
        url_data = _extract_field(item, "url")
        if isinstance(b64_data, str) and b64_data.strip():
            raw = base64.b64decode(b64_data)
        elif isinstance(url_data, str) and url_data.strip():
            raw = self._download_image_bytes(url_data.strip())
        else:
            raise RuntimeError("image response contained neither b64_json nor url")

        with Image.open(BytesIO(raw)) as img:
            img.load()
            return img.copy()

    def warmup(self, sample: EvalSample) -> float:
        if self._client is None:
            self.load()
        kwargs = self._build_request_kwargs(sample)
        t0 = time.perf_counter()
        _ = self._client.images.generate(**kwargs)
        return time.perf_counter() - t0

    def generate(self, sample: EvalSample, output_path: Path) -> GenerationResult:
        if self._client is None:
            self.load()

        kwargs = self._build_request_kwargs(sample)
        t0 = time.perf_counter()
        response = self._client.images.generate(**kwargs)
        latency = time.perf_counter() - t0

        data = _extract_field(response, "data")
        if not data:
            raise RuntimeError("image response contained empty data")
        item = data[0]

        image = self._decode_image(item)
        _, digest = save_image_atomic(image, output_path)
        actual_width, actual_height = image.size

        revised_prompt = _extract_field(item, "revised_prompt")
        actual_prompt = (
            revised_prompt
            if isinstance(revised_prompt, str) and revised_prompt.strip()
            else None
        )

        usage = _extract_field(response, "usage")
        denoise_seconds = _extract_finite_float(usage, "denoise_seconds")
        peak_vram_allocated_mb = _extract_finite_float(usage, "peak_vram_allocated_mb")
        peak_vram_reserved_mb = _extract_finite_float(usage, "peak_vram_reserved_mb")

        return GenerationResult(
            id=sample.id,
            artifact_relpath=sample.artifact_relpath,
            artifact_sha256=digest,
            seed=sample.seed,
            width=actual_width,
            height=actual_height,
            latency_seconds=latency,
            denoise_seconds=denoise_seconds,
            peak_vram_allocated_mb=peak_vram_allocated_mb,
            peak_vram_reserved_mb=peak_vram_reserved_mb,
            error=None,
            actual_prompt=actual_prompt,
        )

    def public_config(self) -> dict[str, Any]:
        return {
            "backend": "openai_image",
            "model_name": self.model_name,
            "base_url": self.base_url,
            "api_key_env": self.api_key_env,
            "timeout": self.timeout,
            "max_retries": self.max_retries,
            "response_format": self.response_format,
            "send_diffusion_params": self.send_diffusion_params,
            "extra_body": dict(self.extra_body),
        }

    def close(self) -> None:
        client = self._client
        self._client = None
        if client is not None and hasattr(client, "close"):
            client.close()
