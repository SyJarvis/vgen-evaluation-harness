from __future__ import annotations

import argparse
import json
import sys
from typing import Sequence

from .protocol import describe


def _positive_int(raw: str) -> int:
    try:
        value = int(raw)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"invalid positive integer: {raw!r}") from exc
    if value <= 0:
        raise argparse.ArgumentTypeError(f"must be a positive integer, got {value}")
    return value


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="vgen-eval",
        description="Protocol v1 visual generation evaluation harness",
        allow_abbrev=False,
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    subparsers.add_parser("describe", help="Print engine capabilities as JSON", allow_abbrev=False)

    run_parser = subparsers.add_parser(
        "run",
        help="Run evaluation from a YAML config",
        allow_abbrev=False,
    )
    run_parser.add_argument("config", help="Path to YAML config file")
    run_parser.add_argument(
        "--limit",
        type=_positive_int,
        default=None,
        help="Override maximum number of prompts per task",
    )

    resume_parser = subparsers.add_parser(
        "resume",
        help="Resume an existing run directory",
        allow_abbrev=False,
    )
    resume_parser.add_argument("run_dir", help="Path to an existing run directory")

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    try:
        args = parser.parse_args(argv)
    except SystemExit as exc:
        code = exc.code
        return code if isinstance(code, int) else 2

    if args.command == "describe":
        sys.stdout.write(json.dumps(describe(), ensure_ascii=False) + "\n")
        sys.stdout.flush()
        return 0

    from .evaluator import make_stdout_emitter, run_suite
    from .run_config import ConfigError, load_config
    from .run_store import RunStore

    if args.command == "run":
        try:
            resolved = load_config(args.config, limit=args.limit)
            store = RunStore.create(resolved)
        except (ConfigError, FileNotFoundError, FileExistsError, ValueError) as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2
        print(f"run directory: {store.root}", file=sys.stderr)
        return run_suite(store, mode="run", emit=make_stdout_emitter())

    if args.command == "resume":
        try:
            store = RunStore.open(args.run_dir)
        except (ConfigError, FileNotFoundError, ValueError, json.JSONDecodeError) as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2
        print(f"run directory: {store.root}", file=sys.stderr)
        return run_suite(store, mode="resume", emit=make_stdout_emitter())

    parser.error(f"Unknown command: {args.command!r}")
    return 2
