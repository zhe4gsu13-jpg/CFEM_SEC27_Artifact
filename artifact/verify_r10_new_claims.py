#!/usr/bin/env python3
"""Aggregate non-optimizer replay for all R10 headline claims."""
from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
COMMANDS = [
    [sys.executable, "verify_r10_continuous_hierarchy.py"],
    [sys.executable, "verify_r10_norm_breadth.py"],
    [sys.executable, "verify_r10_transfer.py"],
    [sys.executable, "verify_r10_aipo_expanded.py"],
    [sys.executable, "-m", "unittest", "-q", "test_hardened_release_policy.py"],
    [sys.executable, "verify_r9_new_claims.py", "--archived"],
    [sys.executable, "run_runtime_policy_tests_r9.py"],
    [sys.executable, "-m", "unittest", "-q", "test_exact_release_runtime.py"],
]


def main() -> None:
    records: list[dict[str, object]] = []
    for cmd in COMMANDS:
        started = time.perf_counter()
        proc = subprocess.run(cmd, cwd=ROOT, text=True, capture_output=True)
        elapsed = time.perf_counter() - started
        record = {
            "command": " ".join(cmd),
            "seconds": elapsed,
            "returncode": proc.returncode,
            "stdout_tail": proc.stdout[-2000:],
            "stderr_tail": proc.stderr[-2000:],
        }
        records.append(record)
        if proc.returncode != 0:
            print(json.dumps({"status": "FAIL", "records": records}, indent=2))
            raise SystemExit(proc.returncode)
        print(f"PASS {record['command']} ({elapsed:.3f}s)")
    out = ROOT / "results" / "r10_aggregate_verification.json"
    payload = {"schema_version": "cfem-r10-aggregate-verification-v1", "status": "PASS", "records": records}
    out.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"status": "PASS", "commands": len(records), "record": str(out.relative_to(ROOT))}, indent=2))


if __name__ == "__main__":
    main()
