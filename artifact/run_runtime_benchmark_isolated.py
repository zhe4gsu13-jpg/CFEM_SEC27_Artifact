#!/usr/bin/env python3
"""Run one exact-runtime benchmark in a genuinely fresh interpreter.

Invoke this script once per output alphabet.  It replaces itself with the
benchmark process (``exec``), so no long-lived parent interpreter, pipe, or
allocator state is shared across K values.  Merge the resulting per-K CSVs with
``merge_runtime_benchmarks_r9.py`` and run the concurrency experiment
separately with ``run_runtime_concurrency_r9.py``.
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
ALLOWED = (16, 32, 64, 128)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--k", required=True, type=int, choices=ALLOWED)
    parser.add_argument("--repeats", type=int, default=2)
    args = parser.parse_args()
    if args.repeats < 1:
        raise SystemExit("--repeats must be positive")

    env = os.environ.copy()
    env.update(
        {
            "PYTHONUNBUFFERED": "1",
            "R9_KS": str(args.k),
            "R9_REPEATS": str(args.repeats),
            "R9_SKIP_CONCURRENCY": "1",
        }
    )
    command = [sys.executable, str(ROOT / "benchmark_exact_runtime_r9.py")]
    os.execvpe(command[0], command, env)


if __name__ == "__main__":
    main()
