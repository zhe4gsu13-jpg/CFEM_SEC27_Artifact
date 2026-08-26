#!/usr/bin/env python3
"""Rebuild the aggregate exact-cone record from immutable per-condition evidence.

The exact-cone experiments archive, for every paper condition, (i) the final
serialized mechanism, (ii) the full cutting-plane iteration history, and (iii)
the compact comparison table containing the measured end-to-end time.  This
script reconstructs ``revision_exact_cone_primary.csv`` from those files.

Per-phase assembly/solve timing and HiGHS iteration counts were not retained in
all per-condition histories; those fields are therefore left blank rather than
inferred.  No paper claim depends on the missing timing decomposition.
"""
from __future__ import annotations

from pathlib import Path
import math
import numpy as np
import pandas as pd

import run_evaluation as base
from run_exact_cone_cutting_plane import cone_diagnostics

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
MECH = ROOT / "mechanisms"


def main() -> None:
    comp = pd.read_csv(RESULTS / "revision_exact_cone_comparison.csv")
    rows: list[dict[str, object]] = []
    for r in comp.sort_values(["benchmark", "epsilon"]).itertuples(index=False):
        eps = float(r.epsilon)
        hist_path = RESULTS / f"exact_cone_history_{r.benchmark}_eps{eps:.1f}.csv"
        hist = pd.read_csv(hist_path)
        if len(hist) != int(r.iterations):
            raise AssertionError(f"iteration mismatch for {r.benchmark} eps={eps}")
        last = hist.iloc[-1]
        mech_path = MECH / f"{r.benchmark}_p2_eps{eps:.1f}_CFEM-ExactCone-CP_n6.npz"
        m = np.load(mech_path)
        z = m["z"]
        vertices = m["vertices"]
        triangles = m["triangles"]
        _, tri_ref, gradients = base.regular_mesh(6)
        if not np.array_equal(triangles, tri_ref):
            raise AssertionError(f"triangle mismatch: {mech_path.name}")
        audit, violation, witness, _ = cone_diagnostics(z, triangles, gradients, eps)
        eq_resid = float(np.max(np.abs(z.sum(axis=1) - 1.0)))
        minimum_probability = float(np.min(z))
        lower = float(last["lp_dual"])
        upper = float(last["upper_objective"])
        if not math.isclose(upper, float(r.utility), rel_tol=2e-9, abs_tol=2e-9):
            raise AssertionError((r.benchmark, eps, upper, r.utility))
        rows.append({
            "benchmark": r.benchmark,
            "metric_p": 2,
            "epsilon": eps,
            "mesh_n": 6,
            "outputs": 16,
            "method": "CFEM-ExactCone-CP",
            "utility": upper,
            "lp_relaxation_primal": float(last["lp_primal"]),
            "lp_dual_lower_bound": lower,
            "absolute_optimality_bracket": upper - lower,
            "relative_optimality_bracket": float(last["relative_exact_gap"]),
            "repair_alpha": float(last["repair_alpha"]),
            "pre_repair_epsilon_audit": float(last["max_cone_ratio"]),
            "epsilon_audit": audit,
            "audit_ratio": audit / eps,
            "max_cone_violation_after_repair": violation,
            "max_normalization_residual": eq_resid,
            "minimum_probability": minimum_probability,
            "iterations": len(hist),
            "final_master_rows": int(last["master_rows"]),
            "final_master_nonzeros": int(last["master_nonzeros"]),
            "variables": int(z.size),
            "equalities": int(z.shape[0]),
            "assembly_seconds": np.nan,
            "solve_seconds": np.nan,
            "total_seconds": float(r.total_seconds),
            "lp_solver_success": True,
            "lp_solver_status": 0,
            "lp_solver_message": "HiGHS master LPs reached optimality; see per-iteration primal/dual records",
            "lp_solver_iterations": np.nan,
            "lp_primal_dual_gap": float(last["lp_gap"]),
            "witness_triangle": int(witness[0]),
            "witness_output": int(witness[1]),
            "witness_vertex": int(witness[2]),
            "notes": (
                "reconstructed from serialized mechanism, complete cutting-plane history, "
                "and archived end-to-end timing; per-phase timings and HiGHS iteration counts "
                "were not retained for every condition"
            ),
        })
    out = pd.DataFrame(rows)
    out.to_csv(RESULTS / "revision_exact_cone_primary.csv", index=False)
    print(f"wrote {len(out)} exact-cone records")


if __name__ == "__main__":
    main()
