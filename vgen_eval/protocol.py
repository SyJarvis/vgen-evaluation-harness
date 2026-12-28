from __future__ import annotations

from typing import Any

from . import __version__

PROTOCOL_VERSION = 1
ENGINE_NAME = "vgen-evaluation-harness"

OFFICIAL_GENEVAL_TAGS = (
    "single_object",
    "two_object",
    "counting",
    "colors",
    "position",
    "color_attr",
)

METRIC_UNITS: dict[str, str] = {
    "overall": "fraction",
    **{tag: "fraction" for tag in OFFICIAL_GENEVAL_TAGS},
}

EVENT_TYPES = [
    "run_start",
    "start",
    "progress",
    "item",
    "stage",
    "done",
    "task_skipped",
    "run_done",
    "run_failed",
]

EXIT_CODES = {
    "0": "all task scores valid",
    "1": "runtime failure or invalid score",
    "2": "argument or configuration error",
}


def describe() -> dict[str, Any]:
    from .tasks import ADAPTERS

    return {
        "protocol_version": PROTOCOL_VERSION,
        "engine": ENGINE_NAME,
        "version": __version__,
        "backends": ["local_flux2_klein", "mock", "openai_image"],
        "scorers": ["geneval_subprocess", "mock"],
        "tasks": sorted(ADAPTERS),
        "metric_units": dict(METRIC_UNITS),
        "metric_direction": "higher",
        "events": "jsonl",
        "event_types": list(EVENT_TYPES),
        "exit_codes": dict(EXIT_CODES),
        "official_alignment": "unverified",
    }
