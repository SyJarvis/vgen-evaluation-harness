from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from typing import Any, Mapping, Sequence

from ..sample import EvalSample, ScoreResult
from ..utils import atomic_write_jsonl, read_jsonl

_CPU_THREAD_ENV_VARS = (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
)


def _trailing_sample_key(path_str: str) -> str:
    normalized = path_str.replace("\\", "/").strip("/")
    parts = [part for part in normalized.split("/") if part]
    if len(parts) >= 3:
        return "/".join(parts[-3:])
    return normalized


def _parse_pos_int(value: Any, name: str) -> int:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a positive integer, got {value!r}")
    if isinstance(value, int):
        parsed = value
    elif isinstance(value, str):
        try:
            parsed = int(value.strip())
        except ValueError as exc:
            raise ValueError(f"{name} must be a positive integer, got {value!r}") from exc
    else:
        raise ValueError(f"{name} must be a positive integer, got {value!r}")
    if parsed <= 0:
        raise ValueError(f"{name} must be >= 1, got {parsed}")
    return parsed


class GenEvalSubprocessScorer:
    def __init__(self, scorer_config: Mapping[str, Any]) -> None:
        py_exec = scorer_config.get("python_executable")
        self.python_executable = str(py_exec) if py_exec else sys.executable
        self.geneval_repo = str(scorer_config["geneval_repo"])
        self.model_path = str(scorer_config["model_path"])
        self.device = str(scorer_config.get("device", "cuda"))
        if self.device not in {"cuda", "cpu"}:
            raise ValueError(f"Unsupported scorer device: {self.device!r}")
        self.timeout = float(scorer_config.get("timeout", 1800.0))
        self.extra_args = [str(arg) for arg in (scorer_config.get("extra_args") or [])]

        raw_cfg_workers = scorer_config.get("num_workers")
        self._config_num_workers = (
            1
            if raw_cfg_workers is None
            else _parse_pos_int(raw_cfg_workers, "scorer.num_workers")
        )
        env_workers = os.environ.get("VGEN_EVAL_SCORER_WORKERS", "").strip()
        if env_workers:
            self.num_workers = _parse_pos_int(env_workers, "VGEN_EVAL_SCORER_WORKERS")
        else:
            self.num_workers = self._config_num_workers

    def _build_cmd(self, script: Path, imagedir: Path, outfile: Path) -> list[str]:
        if self.device == "cpu":
            shim = Path(__file__).with_name("_geneval_cpu_shim.py")
            return [
                self.python_executable,
                str(shim),
                str(script),
                str(imagedir),
                "--outfile",
                str(outfile),
                "--model-path",
                self.model_path,
                *self.extra_args,
            ]
        return [
            self.python_executable,
            str(script),
            str(imagedir),
            "--outfile",
            str(outfile),
            "--model-path",
            self.model_path,
            *self.extra_args,
        ]

    def _build_sharded_env(self, effective_workers: int) -> dict[str, str]:
        env = os.environ.copy()
        if self.device == "cpu":
            env["CUDA_VISIBLE_DEVICES"] = ""
            user_threads = env.get("VGEN_EVAL_SCORER_THREADS", "").strip()
            if user_threads:
                threads = str(_parse_pos_int(user_threads, "VGEN_EVAL_SCORER_THREADS"))
            else:
                threads = str(
                    max(
                        1,
                        min(8, (os.cpu_count() or effective_workers) // effective_workers),
                    )
                )
            for var in _CPU_THREAD_ENV_VARS:
                env[var] = threads
        return env

    def _run_single(self, script: Path, artifacts_dir: Path, outfile: Path) -> None:
        cmd = self._build_cmd(script, artifacts_dir, outfile)
        env: dict[str, str] | None = (
            {**os.environ, "CUDA_VISIBLE_DEVICES": ""} if self.device == "cpu" else None
        )
        proc = subprocess.run(
            cmd,
            env=env,
            capture_output=True,
            text=True,
            timeout=self.timeout,
            check=False,
        )
        if proc.returncode != 0:
            detail = (proc.stderr or proc.stdout or "").strip()
            raise RuntimeError(
                f"GenEval scorer failed with exit code {proc.returncode}: {detail[-1500:]}"
            )
        if not outfile.is_file():
            raise RuntimeError(f"GenEval scorer did not produce output file: {outfile}")

    def _run_sharded(
        self,
        script: Path,
        task_dir: Path,
        artifacts_dir: Path,
        outfile: Path,
        prompt_ids: Sequence[str],
    ) -> None:
        effective_workers = min(self.num_workers, len(prompt_ids))
        shards = [prompt_ids[i::effective_workers] for i in range(effective_workers)]
        worker_env = self._build_sharded_env(effective_workers)

        tmp_root = Path(tempfile.mkdtemp(prefix=".geneval_shards_", dir=task_dir))
        try:
            for shard_idx, shard_pids in enumerate(shards):
                shard_dir = tmp_root / f"shard_{shard_idx:02d}"
                shard_dir.mkdir(parents=True, exist_ok=True)
                for pid in shard_pids:
                    os.symlink((artifacts_dir / pid).resolve(), shard_dir / pid)

            def _run_shard(shard_idx: int) -> list[dict[str, Any]]:
                shard_dir = tmp_root / f"shard_{shard_idx:02d}"
                shard_out = tmp_root / f"results_{shard_idx:02d}.jsonl"
                cmd = self._build_cmd(script, shard_dir, shard_out)
                proc = subprocess.run(
                    cmd,
                    env=worker_env,
                    capture_output=True,
                    text=True,
                    timeout=self.timeout,
                    check=False,
                )
                if proc.returncode != 0:
                    detail = (proc.stderr or proc.stdout or "").strip()
                    raise RuntimeError(
                        f"GenEval scorer shard {shard_idx} failed with exit code "
                        f"{proc.returncode}: {detail[-1500:]}"
                    )
                if not shard_out.is_file():
                    raise RuntimeError(
                        f"GenEval scorer shard {shard_idx} did not produce output file: "
                        f"{shard_out}"
                    )
                return read_jsonl(shard_out)

            merged_rows: list[dict[str, Any]] = []
            with ThreadPoolExecutor(max_workers=effective_workers) as pool:
                futures = [pool.submit(_run_shard, k) for k in range(effective_workers)]
                for fut in futures:
                    merged_rows.extend(fut.result())

            merged_rows.sort(
                key=lambda row: _trailing_sample_key(str(row.get("filename", "")))
            )
            atomic_write_jsonl(outfile, merged_rows)
        finally:
            shutil.rmtree(tmp_root, ignore_errors=True)

    def score_task(
        self,
        task_dir: Path,
        samples: Sequence[EvalSample],
        responses: Mapping[str, Mapping[str, Any]],
    ) -> dict[str, ScoreResult]:
        if not any(
            (resp := responses.get(sample.id)) is not None and resp.get("error") is None
            for sample in samples
        ):
            return {}

        artifacts_dir = task_dir / "artifacts"
        outfile = task_dir / "geneval_results.jsonl"
        if outfile.exists():
            outfile.unlink()

        script = Path(self.geneval_repo) / "evaluation" / "evaluate_images.py"
        prompt_ids = sorted(
            {
                sample.prompt_id
                for sample in samples
                if (resp := responses.get(sample.id)) is not None
                and resp.get("error") is None
                and (artifacts_dir / sample.prompt_id).is_dir()
            }
        )
        if self.num_workers <= 1 or len(prompt_ids) <= 1:
            self._run_single(script, artifacts_dir, outfile)
        else:
            self._run_sharded(script, task_dir, artifacts_dir, outfile, prompt_ids)

        by_tail: dict[str, dict[str, Any]] = {}
        for row in read_jsonl(outfile):
            filename = row.get("filename")
            if isinstance(filename, str) and filename.strip():
                by_tail[_trailing_sample_key(filename)] = row

        results: dict[str, ScoreResult] = {}
        for sample in samples:
            resp = responses.get(sample.id)
            if not resp or resp.get("error") is not None:
                continue
            relpath = resp.get("artifact_relpath") or sample.artifact_relpath
            key = _trailing_sample_key(str(relpath))
            row = by_tail.get(key)
            if row is None:
                results[sample.id] = ScoreResult(
                    id=sample.id,
                    correct=None,
                    score=None,
                    error=f"missing scorer result for {relpath}",
                )
                continue
            correct = row.get("correct")
            if not isinstance(correct, bool):
                results[sample.id] = ScoreResult(
                    id=sample.id,
                    correct=None,
                    score=None,
                    error=f"invalid scorer result for {relpath}: non-boolean 'correct'",
                )
                continue
            reason = row.get("reason")
            details = {k: v for k, v in row.items() if k not in {"filename", "correct", "reason"}}
            results[sample.id] = ScoreResult(
                id=sample.id,
                correct=correct,
                score=1.0 if correct else 0.0,
                reason=str(reason) if reason is not None else "",
                details=details,
                error=None,
            )
        return results

    def public_config(self) -> dict[str, Any]:
        cfg: dict[str, Any] = {
            "backend": "geneval_subprocess",
            "python_executable": self.python_executable,
            "geneval_repo": self.geneval_repo,
            "model_path": self.model_path,
            "device": self.device,
            "timeout": self.timeout,
            "extra_args": list(self.extra_args),
        }
        if self._config_num_workers > 1:
            cfg["num_workers"] = self._config_num_workers
        return cfg

    def close(self) -> None:
        return None
