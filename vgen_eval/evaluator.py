from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
import os
import sys
import threading
import time
from typing import Any, Callable, TextIO

from .api import create_backend
from .api.openai_image import OpenAIImageBackend
from .run_config import validate_extra_body
from .media import verify_artifact
from .perf import summarize_perf
from .protocol import ENGINE_NAME, PROTOCOL_VERSION
from .run_store import RunStore
from .sample import EvalSample, GenerationResult
from .scorers import create_scorer
from .tasks import DatasetConfig, get_adapter
from .utils import append_jsonl, atomic_write_json, atomic_write_jsonl, load_latest_jsonl, read_jsonl

EventEmitter = Callable[[dict[str, Any]], None]


def make_stdout_emitter(stream: TextIO | None = None) -> EventEmitter:
    out = stream or sys.stdout

    def _emit(event: dict[str, Any]) -> None:
        out.write(json.dumps(event, ensure_ascii=False) + "\n")
        out.flush()

    return _emit


def _truncate_error(message: str, limit: int = 160) -> str:
    compact = " ".join(message.split())
    if len(compact) <= limit:
        return compact
    return compact[: limit - 3] + "..."


def _make_progress_bar(total: int, initial: int, desc: str, enabled: bool) -> Any | None:
    if not enabled:
        return None
    try:
        from tqdm import tqdm
    except ImportError:
        return None
    return tqdm(total=total, initial=initial, desc=desc, file=sys.stderr, leave=False)


def run_task(
    store: RunStore,
    task_cfg: dict[str, Any],
    emit: EventEmitter,
    *,
    show_progress: bool = True,
) -> dict[str, Any]:
    task_id = str(task_cfg["id"])
    task_dir = store.task_dir(task_id)
    task_dir.mkdir(parents=True, exist_ok=True)

    adapter = get_adapter(task_cfg["name"])
    ds_config = DatasetConfig(
        task_id=task_id,
        task_name=task_cfg["name"],
        task_config=task_cfg["task_config"],
        hub=task_cfg["hub"],
        dataset_path=task_cfg["dataset_path"],
        split=task_cfg["split"],
        revision=task_cfg["revision"],
        generation=dict(task_cfg["generation"]),
        runtime=dict(task_cfg["runtime"]),
    )

    backend = create_backend(store.config["model"])
    runtime_extra = os.environ.get("MODEL_BENCH_VGEN_EXTRA_BODY_JSON", "")
    expected_extra_digest = store.config["model"].get("extra_body_sha256")
    empty_extra_digest = hashlib.sha256(b"{}").hexdigest()
    if runtime_extra:
        if not isinstance(backend, OpenAIImageBackend):
            raise ValueError("runtime extra_body is only supported by openai_image")
        parsed_extra = json.loads(runtime_extra)
        if not isinstance(parsed_extra, dict):
            raise ValueError("MODEL_BENCH_VGEN_EXTRA_BODY_JSON must contain an object")
        if store.config["model"].get("extra_body"):
            raise ValueError("runtime extra_body is reserved for redacted engine configurations")
        if expected_extra_digest:
            actual_extra_digest = hashlib.sha256(
                json.dumps(parsed_extra, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
            ).hexdigest()
            if actual_extra_digest != expected_extra_digest:
                raise ValueError("MODEL_BENCH_VGEN_EXTRA_BODY_JSON does not match model.extra_body_sha256")
        backend.extra_body.update(parsed_extra)
        validate_extra_body(backend.extra_body)
    elif (
        expected_extra_digest
        and not store.config["model"].get("extra_body")
        and expected_extra_digest != empty_extra_digest
    ):
        raise ValueError("MODEL_BENCH_VGEN_EXTRA_BODY_JSON is required for redacted extra_body")
    scorer = create_scorer(task_cfg["scorer"])

    context = {
        "backend": backend.public_config(),
        "scorer": scorer.public_config(),
        "task_protocol": adapter.protocol_info(ds_config),
        "generation": dict(task_cfg["generation"]),
    }

    try:
        store.start_task(task_id, context)

        samples = adapter.load_samples(ds_config)
        seen_ids: set[str] = set()
        for sample in samples:
            if sample.id in seen_ids:
                raise ValueError(f"Duplicate sample id {sample.id!r} in task {task_id!r}")
            seen_ids.add(sample.id)

        snapshots = [sample.to_snapshot() for sample in samples]
        samples_path = task_dir / "samples.jsonl"
        if samples_path.is_file():
            existing = read_jsonl(samples_path)
            if existing != snapshots:
                raise ValueError(f"Dataset snapshot drift detected for task {task_id!r}")
        else:
            atomic_write_jsonl(samples_path, snapshots)

        total = len(samples)
        emit({"event": "start", "task_id": task_id, "total": total})

        responses_path = task_dir / "responses.jsonl"
        latest_responses = load_latest_jsonl(responses_path, key="id")

        pending_samples: list[EvalSample] = []
        valid_completed = 0
        for sample in samples:
            resp = latest_responses.get(sample.id)
            if (
                resp is not None
                and resp.get("error") is None
                and resp.get("artifact_relpath") == sample.artifact_relpath
                and verify_artifact(task_dir / sample.artifact_relpath, resp.get("artifact_sha256"))
            ):
                valid_completed += 1
            else:
                pending_samples.append(sample)

        adapter.prepare_artifacts(task_dir, samples)

        load_seconds: float | None = None
        cold_start_seconds: float | None = None
        gen_wall_seconds: float | None = None

        if pending_samples:
            done_count = valid_completed
            if done_count > 0:
                emit({"event": "progress", "task_id": task_id, "done": done_count, "total": total})

            concurrency = int(task_cfg["runtime"].get("concurrency", 1))
            warmup_steps = int(task_cfg["runtime"].get("warmup", 0))
            pbar = _make_progress_bar(total=total, initial=done_count, desc=task_id, enabled=show_progress)
            lock = threading.Lock()

            def _generate_one(sample: EvalSample) -> GenerationResult:
                out_path = task_dir / sample.artifact_relpath
                try:
                    return backend.generate(sample, out_path)
                except Exception as exc:
                    return GenerationResult(
                        id=sample.id,
                        seed=sample.seed,
                        width=int(sample.generation["width"]),
                        height=int(sample.generation["height"]),
                        error=f"{type(exc).__name__}: {exc}",
                    )

            def _record_result(res: GenerationResult) -> None:
                nonlocal done_count
                row = res.to_dict()
                with lock:
                    append_jsonl(responses_path, row)
                    latest_responses[res.id] = row
                    done_count += 1
                    item_event: dict[str, Any] = {
                        "event": "item",
                        "task_id": task_id,
                        "id": res.id,
                        "done": done_count,
                        "total": total,
                        "ok": res.error is None,
                        "latency_seconds": res.latency_seconds,
                    }
                    if res.error is not None:
                        item_event["error"] = _truncate_error(res.error)
                    emit(item_event)
                    emit({"event": "progress", "task_id": task_id, "done": done_count, "total": total})
                    if pbar is not None:
                        pbar.update(1)

            try:
                load_seconds = backend.load()
                if warmup_steps > 0:
                    for w_idx in range(warmup_steps):
                        elapsed = backend.warmup(pending_samples[0])
                        if w_idx == 0:
                            cold_start_seconds = elapsed

                t_gen_start = time.perf_counter()
                if concurrency <= 1:
                    for sample in pending_samples:
                        _record_result(_generate_one(sample))
                else:
                    with ThreadPoolExecutor(max_workers=concurrency) as pool:
                        futures = [pool.submit(_generate_one, sample) for sample in pending_samples]
                        for fut in as_completed(futures):
                            _record_result(fut.result())
                gen_wall_seconds = time.perf_counter() - t_gen_start
            finally:
                if pbar is not None:
                    pbar.close()
                backend.close()
        else:
            emit({"event": "progress", "task_id": task_id, "done": total, "total": total})

        # Scoring phase (generation backend is already closed)
        store.set_task_status(task_id, "scoring")
        emit({"event": "stage", "task_id": task_id, "stage": "scoring"})

        try:
            score_map = scorer.score_task(task_dir, samples, latest_responses) if samples else {}
        finally:
            scorer.close()

        records: list[dict[str, Any]] = []
        for sample in samples:
            resp = latest_responses.get(sample.id)
            if resp is None:
                gen_error: str | None = "missing generation response"
                resp_data: dict[str, Any] = {}
            else:
                gen_error = resp.get("error")
                resp_data = resp
            records.append(
                {
                    "id": sample.id,
                    "prompt_id": sample.prompt_id,
                    "prompt_index": sample.prompt_index,
                    "image_index": sample.image_index,
                    "prompt": sample.prompt,
                    "seed": sample.seed,
                    "tag": sample.tag,
                    "metadata": sample.metadata,
                    "artifact_relpath": resp_data.get("artifact_relpath") or sample.artifact_relpath,
                    "artifact_sha256": resp_data.get("artifact_sha256"),
                    "latency_seconds": resp_data.get("latency_seconds"),
                    "denoise_seconds": resp_data.get("denoise_seconds"),
                    "peak_vram_allocated_mb": resp_data.get("peak_vram_allocated_mb"),
                    "peak_vram_reserved_mb": resp_data.get("peak_vram_reserved_mb"),
                    "generation_error": gen_error,
                }
            )

        predictions, raw_summary = adapter.evaluate(records, score_map)
        perf_summary = summarize_perf(
            predictions,
            load_seconds=load_seconds,
            cold_start_seconds=cold_start_seconds,
            total_wall_seconds=gen_wall_seconds,
        )

        task_summary = {
            "protocol_version": PROTOCOL_VERSION,
            "engine": ENGINE_NAME,
            "metric_unit": "fraction",
            "metric_direction": "higher",
            "score_valid": raw_summary["score_valid"],
            "official_alignment": "unverified",
            "task_id": task_id,
            "task": task_cfg["name"],
            "dataset": {
                "hub": task_cfg["hub"],
                "dataset_path": task_cfg["dataset_path"],
                "split": task_cfg["split"],
                "revision": task_cfg["revision"],
                "task_config": task_cfg["task_config"],
            },
            "status": "completed",
            "num_samples": raw_summary["num_samples"],
            "num_errors": raw_summary["num_errors"],
            "num_prompts": raw_summary["num_prompts"],
            "num_images_per_prompt": raw_summary["num_images_per_prompt"],
            "present_tags": raw_summary["present_tags"],
            "missing_tags": raw_summary["missing_tags"],
            "all_six_tags_present": raw_summary["all_six_tags_present"],
            "metrics": raw_summary["metrics"],
            "groups": raw_summary["groups"],
            "perf": perf_summary,
            "generation": dict(task_cfg["generation"]),
            "runtime": dict(task_cfg["runtime"]),
            "scorer": scorer.public_config(),
        }

        atomic_write_jsonl(task_dir / "predictions.jsonl", predictions)
        atomic_write_json(task_dir / "summary.json", task_summary)
        store.set_task_status(task_id, "completed")
        store.write_summary()

        emit(
            {
                "event": "done",
                "task_id": task_id,
                "total": total,
                "num_errors": task_summary["num_errors"],
                "score_valid": task_summary["score_valid"],
                "metric": "overall",
                "value": task_summary["metrics"]["overall"],
            }
        )
        return task_summary
    except Exception as exc:
        store.set_task_status(task_id, "failed", error=f"{type(exc).__name__}: {exc}")
        store.write_summary()
        raise


def run_suite(
    store: RunStore,
    *,
    mode: str,
    emit: EventEmitter,
    show_progress: bool = True,
) -> int:
    emit(
        {
            "event": "run_start",
            "run_id": store.run_id,
            "run_dir": str(store.root),
            "mode": mode,
        }
    )

    num_tasks = len(store.config["tasks"])
    num_valid = 0
    num_invalid = 0

    for task_cfg in store.config["tasks"]:
        task_id = str(task_cfg["id"])
        if mode == "resume" and store.task_is_done(task_id):
            emit(
                {
                    "event": "task_skipped",
                    "task_id": task_id,
                    "reason": "completed_valid_score",
                }
            )
            num_valid += 1
            continue

        try:
            task_summary = run_task(store, task_cfg, emit, show_progress=show_progress)
        except Exception as exc:
            err_msg = f"{type(exc).__name__}: {exc}"
            emit(
                {
                    "event": "run_failed",
                    "run_id": store.run_id,
                    "task_id": task_id,
                    "error": err_msg,
                }
            )
            print(f"error: task {task_id} failed: {err_msg}", file=sys.stderr)
            return 1

        if task_summary.get("score_valid") is True:
            num_valid += 1
        else:
            num_invalid += 1

    all_valid = num_tasks > 0 and num_invalid == 0
    store.write_summary()
    emit(
        {
            "event": "run_done",
            "run_id": store.run_id,
            "num_tasks": num_tasks,
            "num_valid": num_valid,
            "num_invalid": num_invalid,
            "score_valid": all_valid,
        }
    )
    return 0 if all_valid else 1
