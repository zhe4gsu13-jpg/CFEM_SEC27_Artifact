#!/usr/bin/env python3
"""Optimizer-free replay of the R21 external-baseline expansion."""
from __future__ import annotations

import json
import math
from pathlib import Path

import pandas as pd

import semantic_verifier

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
MECH = ROOT / "mechanisms" / "r21_external"
SOURCE = ROOT.parent / "source"


def close(actual: float, expected: float, tol: float = 3e-7) -> None:
    if math.isinf(expected):
        if not math.isinf(actual):
            raise AssertionError(f"expected infinity, got {actual}")
        return
    if not math.isfinite(actual) or abs(actual - expected) > tol:
        raise AssertionError(f"numeric mismatch: {actual} != {expected}")


def verify_rows(filename: str, expected_rows: int) -> pd.DataFrame:
    rows = pd.read_csv(RESULTS / filename)
    if len(rows) != expected_rows:
        raise AssertionError(f"{filename}: expected {expected_rows} rows, got {len(rows)}")
    for row in rows.itertuples(index=False):
        if int(row.nearest_nonconstant_edges) <= 0 or not math.isinf(float(row.nearest_continuous_epsilon)):
            raise AssertionError(f"nearest deployment was not retained as discontinuous: {filename} {row.benchmark}")
        for field, util, eps in (
            (row.uniform_repair_file, row.uniform_repair_utility, row.uniform_repair_epsilon_audit),
            (row.tv_projection_file, row.tv_projection_utility, row.tv_projection_epsilon_audit),
        ):
            report = semantic_verifier.verify_file(MECH / field)
            if not report.valid or report.representation != "p1-simplicial":
                raise AssertionError(f"semantic replay rejected {field}")
            close(float(report.utility_audit), float(util))
            close(float(report.epsilon_audit), float(eps))
            if float(report.epsilon_audit) > float(row.epsilon) + 1e-9:
                raise AssertionError(f"privacy budget exceeded after P1 repair: {field}")
        gain = 100.0 * (1.0 - float(row.cfem_refine_utility) / float(row.tv_projection_utility))
        close(gain, float(row.cfem_reduction_vs_tv_projection_pct), 5e-8)
        if not float(row.cfem_refine_utility) < float(row.tv_projection_utility):
            raise AssertionError(f"CFEM does not improve the retained P1 repair: {filename} {row.benchmark}")
    return rows


def main() -> None:
    lpgrid = verify_rows("r21_lp_grid_deployment.csv", 9)
    vlp = verify_rows("r21_vlp_cr_deployment.csv", 3)

    if set(lpgrid.benchmark) != {"grid", "corridor", "bridges"} or set(lpgrid.epsilon.round(8)) != {0.2, 0.8, 1.6}:
        raise AssertionError("LP-Grid workload/budget coverage mismatch")
    if set(vlp.benchmark) != {"grid", "corridor", "bridges"} or set(vlp.epsilon.round(8)) != {0.8}:
        raise AssertionError("VLP-CR workload/budget coverage mismatch")

    summary = pd.read_csv(RESULTS / "r21_external_summary.csv")
    expected = {
        "CFEM",
        "AIPO-port (USENIX'26)",
        "ConstOPT-port (UAI'22)",
        "EM (FOCS'07)",
        "EM+BR (PoPETs'17)",
        "LP-Grid-port+P1 (CCS'14)",
        "LP+BD-port+P1 (IJCAI'24)",
        "VLP-CR-port+P1 (TMC'22)",
    }
    if set(summary.method) != expected:
        raise AssertionError("R21 external summary method set mismatch")
    cfem = summary[summary.method == "CFEM"].iloc[0]
    close(float(cfem.median_excess), 3.908984, 2e-5)

    provenance = json.loads((RESULTS / "r21_external_asset_provenance.json").read_text())
    if provenance.get("internal_ablation_is_separate") is not True:
        raise AssertionError("external/internal evidence separation missing")
    if not (1.1 < float(provenance["repair_gain_min_pct"]) < 1.3):
        raise AssertionError("expanded repair minimum changed unexpectedly")
    if not (20.2 < float(provenance["repair_gain_max_pct"]) < 20.4):
        raise AssertionError("expanded repair maximum changed unexpectedly")

    required = [
        "tables/r21_measured_macros.tex",
        "tables/r21_external_contract_table.tex",
        "tables/r21_external_summary_table.tex",
        "tables/r21_deployment_table.tex",
        "tables/r21_native_status_table.tex",
        "tables/r21_ablation_summary_table.tex",
        "tables/r21_external_eps08_table.tex",
        "tables/r21_lpgrid_full_table.tex",
        "figures/r21_external_paired.pdf",
        "figures/r21_deployment_ladder.pdf",
        "figures/r21_external_frontier.pdf",
        "figures/r21_refinement_ablation.pdf",
    ]
    for rel in required:
        path = SOURCE / rel
        if not path.is_file() or path.stat().st_size == 0:
            raise AssertionError(f"missing R21 paper asset: {rel}")

    payload = {
        "schema": "cfem-r22-baseline-label-verification-v2",
        "lpgrid_rows": len(lpgrid),
        "vlp_rows": len(vlp),
        "external_summary_rows": len(summary),
        "all_numerical_repair_checks_passed": True,
        "status": "PASS",
    }
    print(json.dumps(payload, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
