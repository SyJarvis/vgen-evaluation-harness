from __future__ import annotations

import functools
import os
from pathlib import Path
import sys


def _disable_cpu_clip_amp() -> None:
    try:
        from clip_benchmark.metrics import zeroshot_classification as zsc
    except ImportError:
        return

    if hasattr(zsc, "zero_shot_classifier"):
        orig_zsc = zsc.zero_shot_classifier

        @functools.wraps(orig_zsc)
        def _zsc_no_amp(*args, **kwargs):
            if len(args) < 6 and "amp" not in kwargs:
                kwargs["amp"] = False
            return orig_zsc(*args, **kwargs)

        zsc.zero_shot_classifier = _zsc_no_amp

    if hasattr(zsc, "run_classification"):
        orig_rc = zsc.run_classification

        @functools.wraps(orig_rc)
        def _rc_no_amp(*args, **kwargs):
            if len(args) < 5 and "amp" not in kwargs:
                kwargs["amp"] = False
            return orig_rc(*args, **kwargs)

        zsc.run_classification = _rc_no_amp


def main() -> None:
    if len(sys.argv) < 2:
        raise RuntimeError("Usage: _geneval_cpu_shim.py <evaluate_images.py> [args...]")
    script_path = os.path.abspath(sys.argv[1])
    script_file = Path(script_path)
    if not script_file.is_file():
        raise RuntimeError(f"GenEval evaluation script not found: {script_path}")

    source = script_file.read_text(encoding="utf-8")
    patched = "".join(
        line.replace('assert DEVICE == "cuda"', 'assert DEVICE in ("cuda", "cpu")', 1)
        if line.strip() == 'assert DEVICE == "cuda"'
        else line
        for line in source.splitlines(keepends=True)
    )

    script_dir = os.path.dirname(script_path)
    if script_dir not in sys.path:
        sys.path.insert(0, script_dir)
    sys.argv = [script_path, *sys.argv[2:]]

    _disable_cpu_clip_amp()

    code = compile(patched, script_path, "exec")
    exec(code, {"__name__": "__main__", "__file__": script_path})


if __name__ == "__main__":
    main()
