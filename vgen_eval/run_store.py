from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import re
from typing import Any

from . import __version__
from .protocol import ENGINE_NAME, PROTOCOL_VERSION
from .run_config import ConfigError, config_sha256, dump_config, load_config
from .utils import atomic_write_json, atomic_write_text, utc_now_iso

TASK_STATUSES = ("pending", "generating", "scoring", "completed", "failed")
_UNSAFE_CHARS_RE = re.compile(r"[^A-Za-z0-9_.-]+")
_MULTI_UNDERSCORE_RE = re.compile(r"_+")


def safe_name(name: str) -> str:
    cleaned = _UNSAFE_CHARS_RE.sub("_", name.strip())
    cleaned = _MULTI_UNDERSCORE_RE.sub("_", cleaned)
    cleaned = cleaned.strip("._")
    if not cleaned or cleaned in {".", ".."}:
        return "run"
    return cleaned


class RunStore:
    def __init__(
        self,
        root: Path,
        resolved: dict[str, Any],
        manifest: dict[str, Any],
    ) -> None:
        self.root = root
        self.config = resolved
        self.manifest = manifest

    @property
    def run_id(self) -> str:
        return str(self.manifest["run_id"])

    @property
    def config_path(self) -> Path:
        return self.root / "config.yaml"

    @property
    def manifest_path(self) -> Path:
        return self.root / "manifest.json"

    @property
    def summary_path(self) -> Path:
        return self.root / "summary.json"

    def task_dir(self, task_id: str) -> Path:
        return self.root / "tasks" / task_id

    @classmethod
    def create(
        cls,
        resolved: dict[str, Any],
        *,
        now: datetime | None = None,
    ) -> RunStore:
        now_dt = now or datetime.now(timezone.utc)
        if now_dt.tzinfo is None:
            now_dt = now_dt.replace(tzinfo=timezone.utc)
        else:
            now_dt = now_dt.astimezone(timezone.utc)

        created_at = now_dt.strftime("%Y-%m-%dT%H:%M:%SZ")
        run_cfg = resolved["run"]
        run_label = safe_name(str(run_cfg["name"]))

        if run_cfg.get("output_dir"):
            root = Path(run_cfg["output_dir"])
            if (root / "manifest.json").exists() or (root / "config.yaml").exists():
                raise FileExistsError(f"Run directory already initialized: {root}")
            root.mkdir(parents=True, exist_ok=True)
            run_id = run_label
        else:
            output_root = Path(run_cfg.get("output_root", "runs"))
            output_root.mkdir(parents=True, exist_ok=True)
            ts = now_dt.strftime("%Y%m%dT%H%M%SZ")
            base_name = f"{ts}__{run_label}"
            root = output_root / base_name
            suffix = 1
            while True:
                try:
                    root.mkdir(parents=False, exist_ok=False)
                    break
                except FileExistsError:
                    root = output_root / f"{base_name}_{suffix}"
                    suffix += 1
            run_id = root.name

        (root / "tasks").mkdir(parents=True, exist_ok=True)
        atomic_write_text(root / "config.yaml", dump_config(resolved))

        manifest = {
            "protocol_version": PROTOCOL_VERSION,
            "engine": ENGINE_NAME,
            "run_id": run_id,
            "created_at": created_at,
            "updated_at": created_at,
            "harness_version": __version__,
            "config_sha256": config_sha256(resolved),
            "model": str(resolved["model"]["name"]),
            "tasks": {
                task["id"]: {
                    "name": task["name"],
                    "status": "pending",
                }
                for task in resolved["tasks"]
            },
        }
        atomic_write_json(root / "manifest.json", manifest)

        store = cls(root, resolved, manifest)
        store.write_summary()
        return store

    @classmethod
    def open(cls, run_dir: str | Path) -> RunStore:
        root = Path(run_dir)
        manifest_path = root / "manifest.json"
        config_path = root / "config.yaml"
        if not manifest_path.is_file():
            raise FileNotFoundError(f"manifest.json not found in {root}")
        if not config_path.is_file():
            raise FileNotFoundError(f"config.yaml not found in {root}")

        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if not isinstance(manifest, dict):
            raise ConfigError(f"manifest.json in {root} must be a JSON object")
        if manifest.get("protocol_version") != PROTOCOL_VERSION:
            raise ConfigError(
                f"Unsupported protocol_version in {manifest_path}: {manifest.get('protocol_version')!r}"
            )
        if manifest.get("engine") != ENGINE_NAME:
            raise ConfigError(
                f"Engine mismatch in {manifest_path}: expected {ENGINE_NAME!r}, got {manifest.get('engine')!r}"
            )

        resolved = load_config(config_path)
        actual_sha = config_sha256(resolved)
        expected_sha = manifest.get("config_sha256")
        if actual_sha != expected_sha:
            raise ConfigError(
                f"config_sha256 mismatch for {root}: expected {expected_sha}, got {actual_sha}"
            )
        return cls(root, resolved, manifest)

    def _save_manifest(self) -> None:
        self.manifest["updated_at"] = utc_now_iso()
        atomic_write_json(self.manifest_path, self.manifest)

    def task_is_done(self, task_id: str) -> bool:
        entry = self.manifest.get("tasks", {}).get(task_id)
        if not isinstance(entry, dict) or entry.get("status") != "completed":
            return False
        summary_file = self.task_dir(task_id) / "summary.json"
        if not summary_file.is_file():
            return False
        try:
            summary = json.loads(summary_file.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return False
        return (
            isinstance(summary, dict)
            and summary.get("score_valid") is True
            and summary.get("num_errors") == 0
        )

    def start_task(self, task_id: str, context: dict[str, Any]) -> None:
        entry = self.manifest["tasks"][task_id]
        if "context" in entry and entry["context"] != context:
            raise ValueError(f"Task {task_id!r} context mismatch on resume")
        entry["context"] = context
        entry["status"] = "generating"
        entry.pop("error", None)
        self._save_manifest()

    def set_task_status(
        self,
        task_id: str,
        status: str,
        *,
        error: str | None = None,
    ) -> None:
        if status not in TASK_STATUSES:
            raise ValueError(f"Invalid task status: {status!r}")
        entry = self.manifest["tasks"][task_id]
        entry["status"] = status
        if error is not None:
            entry["error"] = error
        else:
            entry.pop("error", None)
        self._save_manifest()

    def write_summary(self) -> dict[str, Any]:
        tasks_summary: list[dict[str, Any]] = []
        for task in self.config["tasks"]:
            tid = task["id"]
            t_entry = self.manifest["tasks"].get(tid, {})
            status = t_entry.get("status", "pending")
            summary_file = self.task_dir(tid) / "summary.json"
            task_summary: dict[str, Any] | None = None
            if summary_file.is_file():
                try:
                    loaded = json.loads(summary_file.read_text(encoding="utf-8"))
                    if isinstance(loaded, dict):
                        task_summary = loaded
                except (OSError, json.JSONDecodeError):
                    task_summary = None

            row: dict[str, Any] = {
                "task_id": tid,
                "task": task["name"],
                "status": status,
                "score_valid": (
                    status == "completed"
                    and task_summary is not None
                    and task_summary.get("score_valid") is True
                    and task_summary.get("num_errors") == 0
                ),
                "protocol_version": PROTOCOL_VERSION,
                "metric_unit": "fraction",
                "metric_direction": "higher",
                "official_alignment": "unverified",
            }
            if task_summary is not None:
                row["num_samples"] = task_summary.get("num_samples", 0)
                row["num_errors"] = task_summary.get("num_errors", 0)
                if status == "completed" and isinstance(task_summary.get("metrics"), dict):
                    row["metrics"] = {"overall": task_summary["metrics"].get("overall")}
            if "error" in t_entry:
                row["error"] = t_entry["error"]
            tasks_summary.append(row)

        suite_summary = {
            "protocol_version": PROTOCOL_VERSION,
            "engine": ENGINE_NAME,
            "run_id": self.run_id,
            "model": str(self.config["model"]["name"]),
            "tasks": tasks_summary,
        }
        atomic_write_json(self.summary_path, suite_summary)
        return suite_summary
