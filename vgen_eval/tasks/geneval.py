from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

from ..protocol import OFFICIAL_GENEVAL_TAGS
from ..sample import EvalSample, ScoreResult
from ..task_config import load_task_config
from ..utils import atomic_write_text, read_jsonl
from .base import DatasetAdapter, DatasetConfig


class GenEvalAdapter(DatasetAdapter):
    name = "geneval"

    def _resolve_metadata_path(self, config: DatasetConfig) -> Path:
        task_cfg = load_task_config(config.task_config)
        path = Path(config.dataset_path)
        if path.is_dir():
            default_name = task_cfg.get("default_dataset_filename", "evaluation_metadata.jsonl")
            path = path / default_name
        if not path.is_file():
            raise FileNotFoundError(f"GenEval metadata file not found: {path}")
        return path

    def load_samples(self, config: DatasetConfig) -> list[EvalSample]:
        metadata_path = self._resolve_metadata_path(config)
        raw_prompts = read_jsonl(metadata_path)

        for idx, row in enumerate(raw_prompts):
            prompt = row.get("prompt")
            tag = row.get("tag")
            if not isinstance(prompt, str) or not prompt.strip():
                raise ValueError(f"{metadata_path}:{idx + 1}: missing or invalid 'prompt'")
            if not isinstance(tag, str) or not tag.strip():
                raise ValueError(f"{metadata_path}:{idx + 1}: missing or invalid 'tag'")

        limit = config.runtime.get("limit")
        if limit is not None:
            raw_prompts = raw_prompts[:limit]

        gen = config.generation
        num_images = int(gen["num_images_per_prompt"])
        if gen.get("seeds") is not None:
            seeds = [int(s) for s in gen["seeds"]]
        else:
            base_seed = int(gen["seed"])
            seeds = [base_seed + i for i in range(num_images)]

        resolved_gen = {
            "height": int(gen["height"]),
            "width": int(gen["width"]),
            "num_inference_steps": int(gen["num_inference_steps"]),
            "guidance_scale": float(gen["guidance_scale"]),
            "max_sequence_length": gen.get("max_sequence_length"),
        }

        samples: list[EvalSample] = []
        for p_idx, meta in enumerate(raw_prompts):
            prompt_id = f"{p_idx:05d}"
            metadata_relpath = f"artifacts/{prompt_id}/metadata.jsonl"
            for i_idx, seed in enumerate(seeds):
                samples.append(
                    EvalSample(
                        id=f"{prompt_id}__img{i_idx:04d}",
                        prompt_id=prompt_id,
                        prompt_index=p_idx,
                        image_index=i_idx,
                        prompt=meta["prompt"],
                        seed=seed,
                        tag=meta["tag"],
                        metadata=dict(meta),
                        artifact_relpath=f"artifacts/{prompt_id}/samples/{i_idx:04d}.png",
                        metadata_relpath=metadata_relpath,
                        generation=dict(resolved_gen),
                    )
                )
        return samples

    def prepare_prompt_metadata(self, task_dir: Path, samples: Sequence[EvalSample]) -> None:
        seen_prompts: set[str] = set()
        for sample in samples:
            if sample.prompt_id not in seen_prompts:
                seen_prompts.add(sample.prompt_id)
                meta_path = task_dir / sample.metadata_relpath
                line = json.dumps(sample.metadata, ensure_ascii=False) + "\n"
                atomic_write_text(meta_path, line)
            (task_dir / sample.artifact_relpath).parent.mkdir(parents=True, exist_ok=True)

    def prepare_artifacts(self, task_dir: Path, samples: Sequence[EvalSample]) -> None:
        self.prepare_prompt_metadata(task_dir, samples)

    def protocol_info(self, config: DatasetConfig) -> dict[str, Any]:
        task_cfg = load_task_config(config.task_config)
        return {
            "task": self.name,
            "task_config": config.task_config,
            "kind": task_cfg.get("kind", "t2i_compositional"),
            "split": config.split,
            "revision": config.revision,
            "num_images_per_prompt": int(config.generation["num_images_per_prompt"]),
            "tags": list(task_cfg.get("tags", OFFICIAL_GENEVAL_TAGS)),
        }

    def evaluate(
        self,
        records: Sequence[Mapping[str, Any]],
        score_map: Mapping[str, ScoreResult],
    ) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        predictions: list[dict[str, Any]] = []
        by_tag_rows: dict[str, list[dict[str, Any]]] = {}

        for rec in records:
            sample_id = str(rec["id"])
            gen_error = rec.get("generation_error")
            if gen_error is None and "error" in rec:
                gen_error = rec.get("error")

            sc = score_map.get(sample_id)
            scoring_error: str | None = None
            reason = ""
            artifact_relpath = rec.get("artifact_relpath") or rec.get("artifact_path")

            if gen_error is not None:
                error: str | None = str(gen_error)
                correct: bool | None = None
                score: float | None = None
                pred: str | None = None
                artifact_path: str | None = None
                artifact_sha256: str | None = None
            elif sc is None:
                scoring_error = "missing score result"
                error = scoring_error
                correct = None
                score = None
                pred = artifact_relpath
                artifact_path = artifact_relpath
                artifact_sha256 = rec.get("artifact_sha256")
            elif sc.error is not None:
                scoring_error = str(sc.error)
                error = scoring_error
                correct = None
                score = None
                reason = sc.reason or ""
                pred = artifact_relpath
                artifact_path = artifact_relpath
                artifact_sha256 = rec.get("artifact_sha256")
            else:
                error = None
                correct = bool(sc.correct)
                score = 1.0 if correct else 0.0
                reason = sc.reason or ""
                pred = artifact_relpath
                artifact_path = artifact_relpath
                artifact_sha256 = rec.get("artifact_sha256")

            meta = rec.get("metadata") if isinstance(rec.get("metadata"), Mapping) else {}
            gold = {
                "prompt": rec["prompt"],
                "tag": rec["tag"],
                "include": list(meta.get("include", [])) if isinstance(meta.get("include"), list) else [],
                "exclude": list(meta.get("exclude", [])) if isinstance(meta.get("exclude"), list) else [],
            }

            row = {
                "id": sample_id,
                "pred": pred,
                "gold": gold,
                "correct": correct,
                "score": score,
                "error": error,
                "latency_seconds": rec.get("latency_seconds"),
                "prompt_id": rec["prompt_id"],
                "image_index": rec["image_index"],
                "seed": rec["seed"],
                "tag": rec["tag"],
                "prompt": rec["prompt"],
                "reason": reason,
                "artifact_path": artifact_path,
                "artifact_sha256": artifact_sha256,
                "denoise_seconds": rec.get("denoise_seconds"),
                "peak_vram_allocated_mb": rec.get("peak_vram_allocated_mb"),
                "peak_vram_reserved_mb": rec.get("peak_vram_reserved_mb"),
                "generation_error": str(gen_error) if gen_error is not None else None,
                "scoring_error": scoring_error,
            }
            predictions.append(row)
            by_tag_rows.setdefault(str(rec["tag"]), []).append(row)

        official_present = [tag for tag in OFFICIAL_GENEVAL_TAGS if tag in by_tag_rows]
        extra_present = sorted(tag for tag in by_tag_rows if tag not in OFFICIAL_GENEVAL_TAGS)
        present_tags = official_present + extra_present
        missing_tags = [tag for tag in OFFICIAL_GENEVAL_TAGS if tag not in by_tag_rows]
        all_six_tags_present = len(missing_tags) == 0

        tag_metrics: dict[str, float] = {}
        by_tag_groups: dict[str, dict[str, Any]] = {}
        for tag in present_tags:
            rows = by_tag_rows[tag]
            scored_rows = [r for r in rows if r["error"] is None and r["correct"] is not None]
            num_scored = len(scored_rows)
            num_correct = sum(1 for r in scored_rows if r["correct"])
            acc = (num_correct / num_scored) if num_scored > 0 else 0.0
            tag_metrics[tag] = acc
            by_tag_groups[tag] = {
                "accuracy": acc,
                "num_samples": len(rows),
                "num_scored": num_scored,
                "num_correct": num_correct,
                "num_errors": len(rows) - num_scored,
            }

        overall = (
            sum(tag_metrics[tag] for tag in present_tags) / len(present_tags)
            if present_tags
            else 0.0
        )

        num_samples = len(predictions)
        num_errors = sum(1 for row in predictions if row["error"] is not None)
        prompt_ids = {row["prompt_id"] for row in predictions}
        num_prompts = len(prompt_ids)
        num_images_per_prompt = (
            num_samples // num_prompts
            if num_prompts > 0 and num_samples % num_prompts == 0
            else None
        )

        score_valid = (
            bool(predictions)
            and num_errors == 0
            and bool(present_tags)
            and math.isfinite(overall)
        )

        raw_summary = {
            "metrics": {"overall": overall, **tag_metrics},
            "groups": {"by_tag": by_tag_groups},
            "num_samples": num_samples,
            "num_errors": num_errors,
            "num_prompts": num_prompts,
            "num_images_per_prompt": num_images_per_prompt,
            "present_tags": present_tags,
            "missing_tags": missing_tags,
            "all_six_tags_present": all_six_tags_present,
            "score_valid": score_valid,
        }
        return predictions, raw_summary
