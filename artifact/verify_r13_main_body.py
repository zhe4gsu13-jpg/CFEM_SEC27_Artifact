#!/usr/bin/env python3
"""Focused replay of main-body records not covered by the R11 endpoint checkers."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from verify_r8_revision import reconstruct_joint_city_scaling

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
SOURCE = ROOT.parent / "source"


def require(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)


def verify_control_table() -> dict[str, object]:
    row = pd.read_csv(RESULTS / "r11_transparency_benchmark.csv").iloc[0]
    table = (SOURCE / "tables" / "r11_control_table.tex").read_text(encoding="utf-8")
    expected = {
        "rotation_bytes": int(row.rotation_bytes),
        "checkpoint_bytes": int(row.checkpoint_bytes),
        "rotation_median": f"{float(row.dual_quorum_rotation_verify_median_ms):.3f}",
        "rotation_p99": f"{float(row.dual_quorum_rotation_verify_p99_ms):.3f}",
        "checkpoint_median": f"{float(row.checkpoint_verify_median_ms):.3f}",
        "checkpoint_p99": f"{float(row.checkpoint_verify_p99_ms):.3f}",
    }
    for value in expected.values():
        require(str(value) in table, f"control table does not contain generated value {value}")
    require(int(row.iterations) == 1000, "control benchmark iteration count changed")
    return expected


def verify_runtime_records() -> dict[str, object]:
    scaling = pd.read_csv(RESULTS / "r9_exact_runtime_scaling.csv")
    concurrency = pd.read_csv(RESULTS / "r9_exact_runtime_concurrency.csv")
    k128 = scaling[scaling.outputs == 128]
    require(len(k128) == 1, "missing K=128 runtime record")
    r = k128.iloc[0]
    require(bool(r.shared_denominator_exactly_matches_fraction_probabilities), "shared denominator mismatch")
    require(float(r.exact_probability_median_ms) > 0, "invalid probability median")
    require(float(r.exact_sample_median_ms) > 0, "invalid sampling median")
    four = concurrency[concurrency.workers == 4]
    require(len(four) == 1 and float(four.iloc[0].speedup_vs_one) > 1.0, "four-worker scaling record invalid")
    return {
        "k128_probability_median_ms": float(r.exact_probability_median_ms),
        "k128_probability_p99_ms": float(r.exact_probability_p99_ms),
        "k128_sampling_median_ms": float(r.exact_sample_median_ms),
        "four_worker_qps": float(four.iloc[0].aggregate_queries_per_second),
    }


def main() -> None:
    joint = reconstruct_joint_city_scaling()
    control = verify_control_table()
    runtime = verify_runtime_records()
    print(json.dumps({
        "status": "PASS",
        "fixed_mesh_output_scaling": joint,
        "control_table": control,
        "runtime_records": runtime,
    }, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
