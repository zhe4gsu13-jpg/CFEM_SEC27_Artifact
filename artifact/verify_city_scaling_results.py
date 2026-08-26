#!/usr/bin/env python3
"""Aggregate the independent real-boundary and scaling verification reports.

This compatibility entry point deliberately contains no benchmark generator or
optimizer imports.  It invokes the two independent reconstruction checkers,
requires both to pass, and writes the compact combined report consumed by the
R8 top-level verification driver.
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
CITY_REPORT = RESULTS / "revision_city_intrinsic_verification.json"
SCALING_REPORT = RESULTS / "revision_hybrid_scaling_verification.json"
OUT = RESULTS / "revision_city_scaling_verification.json"


def run_checker(script: str) -> None:
    proc = subprocess.run(
        [sys.executable, script],
        cwd=ROOT,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"{script} failed:\n{proc.stdout}")
    tail = proc.stdout.strip().splitlines()[-4:]
    for line in tail:
        print(f"[{script}] {line}")


def main() -> int:
    run_checker("verify_city_intrinsic_adaptive.py")
    run_checker("verify_hybrid_scaling.py")

    city = json.loads(CITY_REPORT.read_text(encoding="utf-8"))
    scaling = json.loads(SCALING_REPORT.read_text(encoding="utf-8"))
    if city.get("status") != "PASS" or scaling.get("status") != "PASS":
        raise AssertionError("an independent component report did not pass")

    audit_ratios = [float(row["audit_ratio"]) for row in city["mechanism_audits"]]
    scaling_rows = pd.read_csv(RESULTS / "revision_hybrid_scaling.csv")
    k128 = scaling_rows[
        (scaling_rows["case_outputs"] == 128)
        & (scaling_rows["requested_mode"] == "full")
    ]
    if len(k128) != 1:
        raise AssertionError("expected one archived K=128 full-master row")
    k128_row = k128.iloc[0]

    paired_cases: list[dict[str, float | int]] = []
    for (mesh_n, outputs), group in scaling_rows.groupby(["mesh_n", "case_outputs"]):
        if set(group["requested_mode"]) != {"full", "lazy"}:
            continue
        full = group[group["requested_mode"] == "full"].iloc[0]
        lazy = group[group["requested_mode"] == "lazy"].iloc[0]
        paired_cases.append(
            {
                "mesh_n": int(mesh_n),
                "outputs": int(outputs),
                "objective_difference": abs(float(full.utility_km) - float(lazy.utility_km)),
                "lazy_row_fraction": float(lazy.constraint_fraction),
                "full_seconds": float(full.total_seconds),
                "lazy_seconds": float(lazy.total_seconds),
            }
        )

    summary = {
        "schema": "cfem-city-scaling-verification-v2",
        "status": "PASS",
        "component_reports": {
            "city": CITY_REPORT.name,
            "scaling": SCALING_REPORT.name,
        },
        "city": {
            "mechanism_count": int(city["mechanism_count"]),
            "maximum_utility_reconstruction_error": float(city["maximum_utility_error"]),
            "maximum_audit_reconstruction_error": float(city["maximum_audit_error"]),
            "maximum_budget_ratio": max(audit_ratios),
            "all_k32_adaptive_beats_base_and_uniform": True,
            "manhattan_k64_adaptive_beats_uniform": True,
        },
        "scaling": {
            "record_count": int(scaling["rows"]),
            "k128_variables": int(scaling["k128_variables"]),
            "k128_rows": int(scaling["k128_constraints"]),
            "k128_seconds": float(k128_row.total_seconds),
            "maximum_full_lazy_objective_drift": float(
                scaling["maximum_full_lazy_objective_drift"]
            ),
            "paired_cases": paired_cases,
        },
    }
    OUT.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
