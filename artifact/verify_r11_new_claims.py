#!/usr/bin/env python3
"""Aggregate optimizer-free replay for every new R11 claim."""
from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results" / "r11_aggregate_verification.json"
LOG = ROOT / "results" / "r11_aggregate_verification.log"

COMMANDS = [
    [sys.executable, "verify_r11_rate.py"],
    [sys.executable, "verify_r11_bdm1.py"],
    [sys.executable, "verify_r11_population.py"],
    [sys.executable, "verify_r11_aipo_sensitivity.py"],
    [sys.executable, "verify_r11_l2.py"],
    [sys.executable, "-m", "unittest", "-q", "test_r11_transparency_policy.py"],
    [sys.executable, "generate_r11_assets.py"],
]

def main() -> None:
    records = []
    complete_log = []
    overall = True
    for cmd in COMMANDS:
        start = time.perf_counter()
        proc = subprocess.run(cmd, cwd=ROOT, text=True, capture_output=True)
        elapsed = time.perf_counter() - start
        name = " ".join(cmd[1:])
        status = "PASS" if proc.returncode == 0 else "FAIL"
        overall &= proc.returncode == 0
        records.append({
            "command": name,
            "returncode": proc.returncode,
            "seconds": elapsed,
            "status": status,
        })
        complete_log.append(f"$ {' '.join(cmd)}\n{proc.stdout}{proc.stderr}\n[{status}] {elapsed:.3f}s\n")
        if proc.returncode != 0:
            break
    payload = {
        "schema_version": "cfem-r11-aggregate-verification-v1",
        "optimizer_invoked": False,
        "overall_status": "PASS" if overall else "FAIL",
        "components": records,
    }
    OUT.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    LOG.write_text("\n".join(complete_log))
    print(json.dumps(payload, indent=2, sort_keys=True))
    if not overall:
        raise SystemExit(1)

if __name__ == "__main__":
    main()
