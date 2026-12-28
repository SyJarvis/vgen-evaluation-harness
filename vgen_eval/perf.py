from __future__ import annotations

import math
import statistics
from typing import Any, Mapping, Sequence


def _import_torch() -> Any | None:
    try:
        import torch  # type: ignore[import-not-found]
    except ImportError:
        return None
    return torch


def _resolve_cuda_device(torch_mod: Any, device: Any) -> Any | None:
    if torch_mod is None or not torch_mod.cuda.is_available():
        return None
    if device is None:
        return None
    dev = torch_mod.device(device)
    if dev.type != "cuda":
        return None
    return dev


def cuda_sync(device: Any = None) -> None:
    torch_mod = _import_torch()
    if torch_mod is None or not torch_mod.cuda.is_available():
        return
    if device is None:
        torch_mod.cuda.synchronize()
        return
    cuda_dev = _resolve_cuda_device(torch_mod, device)
    if cuda_dev is not None:
        torch_mod.cuda.synchronize(cuda_dev)


def reset_peak_memory(device: Any = None) -> None:
    torch_mod = _import_torch()
    if torch_mod is None or not torch_mod.cuda.is_available():
        return
    if device is None:
        torch_mod.cuda.reset_peak_memory_stats()
        return
    cuda_dev = _resolve_cuda_device(torch_mod, device)
    if cuda_dev is not None:
        torch_mod.cuda.reset_peak_memory_stats(cuda_dev)


def peak_memory_mb(device: Any = None) -> tuple[float | None, float | None]:
    torch_mod = _import_torch()
    if torch_mod is None or not torch_mod.cuda.is_available():
        return (None, None)
    if device is None:
        alloc = torch_mod.cuda.max_memory_allocated() / (1024.0 * 1024.0)
        res = torch_mod.cuda.max_memory_reserved() / (1024.0 * 1024.0)
        return (alloc, res)
    cuda_dev = _resolve_cuda_device(torch_mod, device)
    if cuda_dev is None:
        return (None, None)
    alloc = torch_mod.cuda.max_memory_allocated(cuda_dev) / (1024.0 * 1024.0)
    res = torch_mod.cuda.max_memory_reserved(cuda_dev) / (1024.0 * 1024.0)
    return (alloc, res)


def _finite_floats(records: Sequence[Mapping[str, Any]], key: str) -> list[float]:
    vals: list[float] = []
    for rec in records:
        v = rec.get(key)
        if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v):
            vals.append(float(v))
    return vals


def _percentile(sorted_vals: Sequence[float], pct: float) -> float:
    if len(sorted_vals) == 1:
        return sorted_vals[0]
    pos = (pct / 100.0) * (len(sorted_vals) - 1)
    lo = math.floor(pos)
    hi = math.ceil(pos)
    if lo == hi:
        return sorted_vals[lo]
    frac = pos - lo
    return sorted_vals[lo] + (sorted_vals[hi] - sorted_vals[lo]) * frac


def _series_stats(values: list[float]) -> dict[str, float | None]:
    if not values:
        return {
            "median": None,
            "mean": None,
            "p95": None,
            "min": None,
            "max": None,
        }
    ordered = sorted(values)
    return {
        "median": float(statistics.median(ordered)),
        "mean": float(statistics.fmean(ordered)),
        "p95": float(_percentile(ordered, 95.0)),
        "min": float(ordered[0]),
        "max": float(ordered[-1]),
    }


def _is_generated(rec: Mapping[str, Any]) -> bool:
    if "generated" in rec and isinstance(rec["generated"], bool):
        return rec["generated"]
    if "generation_error" in rec:
        return rec.get("generation_error") is None and bool(
            rec.get("artifact_path") or rec.get("artifact_relpath") or rec.get("pred")
        )
    if "artifact_path" in rec or "artifact_relpath" in rec or "pred" in rec:
        return bool(rec.get("artifact_path") or rec.get("artifact_relpath") or rec.get("pred"))
    return rec.get("error") is None


def _is_scored(rec: Mapping[str, Any]) -> bool:
    if "scored" in rec and isinstance(rec["scored"], bool):
        return rec["scored"]
    if rec.get("error") is not None:
        return False
    return rec.get("correct") is not None or rec.get("score") is not None


def summarize_perf(
    records: Sequence[Mapping[str, Any]],
    *,
    load_seconds: float | None = None,
    cold_start_seconds: float | None = None,
    total_wall_seconds: float | None = None,
) -> dict[str, Any]:
    num_planned = len(records)
    num_generated = sum(1 for rec in records if _is_generated(rec))
    num_scored = sum(1 for rec in records if _is_scored(rec))

    latencies = _finite_floats(records, "latency_seconds")
    denoises = _finite_floats(records, "denoise_seconds")
    alloc_mb = _finite_floats(records, "peak_vram_allocated_mb")
    reserved_mb = _finite_floats(records, "peak_vram_reserved_mb")

    throughput: float | None = None
    if num_generated > 0:
        if total_wall_seconds is not None and math.isfinite(total_wall_seconds) and total_wall_seconds > 0:
            throughput = num_generated / float(total_wall_seconds)
        elif latencies:
            total_lat = sum(latencies)
            if total_lat > 0:
                throughput = num_generated / total_lat

    return {
        "num_planned": num_planned,
        "num_generated": num_generated,
        "num_scored": num_scored,
        "generation_completion_rate": (num_generated / num_planned) if num_planned > 0 else 0.0,
        "scoring_coverage_rate": (num_scored / num_planned) if num_planned > 0 else 0.0,
        "latency_seconds": _series_stats(latencies),
        "denoise_seconds": _series_stats(denoises),
        "throughput_images_per_sec": throughput,
        "peak_vram_allocated_mb_max": max(alloc_mb) if alloc_mb else None,
        "peak_vram_reserved_mb_max": max(reserved_mb) if reserved_mb else None,
        "load_seconds": load_seconds,
        "cold_start_seconds": cold_start_seconds,
        "total_wall_seconds": total_wall_seconds,
    }
