#!/usr/bin/env python3
"""Refresh derived comparison CSVs from primary raw measurements.

This script performs no optimization. It joins the archived primary mechanism
records with the exact-cone and projective records and recomputes only the
comparison columns used by the paper.
"""
from __future__ import annotations
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
R = ROOT / "results"


def exact_comparison() -> pd.DataFrame:
    exact = pd.read_csv(R / "revision_exact_cone_primary.csv")
    primary = pd.read_csv(R / "primary_results.csv")
    poly = primary[(primary.metric_p == 2) & (primary.method == "CFEM-8")][
        ["benchmark", "epsilon", "utility", "total_seconds", "inequalities"]
    ].rename(columns={
        "utility": "poly16_utility",
        "total_seconds": "poly16_total_seconds",
        "inequalities": "poly16_inequalities",
    })
    out = exact.merge(poly, on=["benchmark", "epsilon"], how="left", validate="one_to_one")
    out["poly16_utility_excess_pct"] = (out.poly16_utility / out.utility - 1.0) * 100.0
    out["exact_bracket_pct"] = out.relative_optimality_bracket * 100.0
    out["runtime_ratio_exact_over_poly16"] = out.total_seconds / out.poly16_total_seconds
    cols = [
        "benchmark", "epsilon", "utility", "poly16_utility", "poly16_utility_excess_pct",
        "lp_dual_lower_bound", "lp_dual_objective_raw", "dual_correction_sum",
        "absolute_optimality_bracket", "exact_bracket_pct", "epsilon_audit", "audit_ratio",
        "repair_alpha", "iterations", "total_seconds", "poly16_total_seconds",
        "runtime_ratio_exact_over_poly16", "final_master_rows", "poly16_inequalities",
        "variables", "lp_solver_status", "lp_primal_dual_gap",
        "master_primal_ub_violation", "master_primal_eq_residual",
        "master_primal_nonneg_violation", "master_dual_sign_violation",
        "master_dual_reduced_cost_violation", "master_complementarity_inequality",
        "master_complementarity_lower", "exact_cone_separation_residual",
    ]
    out = out[cols].sort_values(["benchmark", "epsilon"])
    out.to_csv(R / "revision_exact_cone_comparison.csv", index=False)
    return out


def projective_comparison() -> pd.DataFrame:
    proj = pd.read_csv(R / "revision_projective_aipo_optimization.csv")
    primary = pd.read_csv(R / "primary_results.csv")
    exact = pd.read_csv(R / "revision_exact_cone_primary.csv")
    aipo = primary[(primary.metric_p == 2) & (primary.method == "AIPO") & np.isclose(primary.epsilon, 0.8)][
        ["benchmark", "utility"]
    ].rename(columns={"utility": "aipo_cert_utility"})
    cfem = exact[np.isclose(exact.epsilon, 0.8)][["benchmark", "utility"]].rename(
        columns={"utility": "cfem_exact_utility"}
    )
    out = proj[[
        "benchmark", "epsilon", "utility", "projective_ratio", "budget_angle_deg",
        "converged_angles", "angles_searched", "kkt_stationarity_inf",
        "kkt_complementarity_max", "independent_primal_linear_violation",
    ]].rename(columns={"utility": "projective_utility"})
    out = out.merge(aipo, on="benchmark", validate="one_to_one").merge(cfem, on="benchmark", validate="one_to_one")
    out["projective_vs_aipo_cert_reduction_pct"] = (
        1.0 - out.projective_utility / out.aipo_cert_utility
    ) * 100.0
    out["projective_excess_vs_cfem_exact_pct"] = (
        out.projective_utility / out.cfem_exact_utility - 1.0
    ) * 100.0
    out = out.sort_values("benchmark")
    out.to_csv(R / "revision_projective_aipo_comparison.csv", index=False)
    return out


def main() -> None:
    e = exact_comparison()
    p = projective_comparison()
    print(f"refreshed {len(e)} exact-cone and {len(p)} projective comparison rows")


if __name__ == "__main__":
    main()
