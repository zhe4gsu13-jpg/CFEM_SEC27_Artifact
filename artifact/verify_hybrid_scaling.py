#!/usr/bin/env python3
"""Consistency checks for the archived lazy/full and output-scaling runs."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
OUT = RESULTS / "revision_hybrid_scaling_verification.json"


def require(ok: bool, message: str) -> None:
    if not ok:
        raise AssertionError(message)


def main() -> None:
    frame = pd.read_csv(RESULTS / "revision_hybrid_scaling.csv")
    paired = pd.read_csv(RESULTS / "revision_hybrid_scaling_paired.csv")
    require(len(frame) == 6 and len(paired) == 2, "scaling row count")
    require(bool((frame.audit_ratio <= 1.0 + 2e-10).all()), "privacy audit")
    max_drift = 0.0
    for (n, k), sub in frame[frame.mesh_n.isin((6, 8))].groupby(["mesh_n", "case_outputs"]):
        require(set(sub.requested_mode) == {"full", "lazy"}, f"missing pair n={n} K={k}")
        drift = float(np.ptp(sub.utility_km.to_numpy(float)))
        max_drift = max(max_drift, drift)
        require(drift <= 2e-9, f"objective drift n={n} K={k}")
        lazy = sub[sub.requested_mode == "lazy"].iloc[0]
        full = sub[sub.requested_mode == "full"].iloc[0]
        require(lazy.lazy_constraints < full.full_constraints, "row reduction")
        require(lazy.total_seconds > full.total_seconds, "measured crossover")
        archived = paired[(paired.mesh_n == n) & (paired.outputs == k)].iloc[0]
        require(abs(float(archived.lazy_row_fraction) - float(lazy.constraint_fraction)) < 1e-12, "paired row fraction")
        require(abs(float(archived.lazy_seconds) - float(lazy.total_seconds)) < 1e-12, "paired lazy time")
        require(abs(float(archived.full_seconds) - float(full.total_seconds)) < 1e-12, "paired full time")
    k128 = frame[frame.case_outputs == 128]
    require(len(k128) == 1, "K128 row")
    require(int(k128.iloc[0].variables) == 3200 and int(k128.iloc[0].full_constraints) == 49152, "K128 dimensions")
    summary = {
        "schema": "cfem-hybrid-scaling-verification-v1",
        "status": "PASS",
        "rows": len(frame),
        "maximum_full_lazy_objective_drift": max_drift,
        "k128_variables": int(k128.iloc[0].variables),
        "k128_constraints": int(k128.iloc[0].full_constraints),
    }
    OUT.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
