#!/usr/bin/env python3
"""Add independently recomputed first-order diagnostics to projective AIPO results.

The projective baseline is nonconvex.  These diagnostics do not prove local
optimality.  They report primal feasibility and an active-set KKT stationarity
residual for the independently privacy-verified local solution selected from
the deterministic angle sweep.
"""
from __future__ import annotations

from pathlib import Path
import math
import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.optimize import nnls

import run_evaluation as base
import run_projective_aipo_optimization as proj

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
MECH = HERE / "mechanisms"


def active_set_kkt(
    x: np.ndarray,
    grad: np.ndarray,
    A: sp.csr_matrix,
    b: np.ndarray,
    *,
    active_tol: float = 2e-5,
    bound: float = 30.0,
) -> dict[str, float | int]:
    """Return an active-set first-order diagnostic for A x <= b and box bounds.

    We solve a nonnegative least-squares problem for multipliers on constraints
    whose slack is at most ``active_tol``.  The resulting stationarity residual
    is a numerical diagnostic only; it is not a proof of a mathematical local
    optimum.
    """
    x = np.asarray(x, float)
    grad = np.asarray(grad, float)
    slack = np.asarray(b - A @ x, float)
    linear_active = np.flatnonzero(slack <= active_tol)
    lower_slack = x + bound
    upper_slack = bound - x
    lower_active = np.flatnonzero(lower_slack <= active_tol)
    upper_active = np.flatnonzero(upper_slack <= active_tol)

    columns: list[np.ndarray] = []
    kinds: list[tuple[str, int]] = []
    if len(linear_active):
        dense_active = A[linear_active].toarray()
        for local_idx, row_idx in enumerate(linear_active):
            columns.append(dense_active[local_idx])
            kinds.append(("linear", int(row_idx)))
    for idx in lower_active:
        col = np.zeros_like(x)
        col[int(idx)] = -1.0
        columns.append(col)
        kinds.append(("lower", int(idx)))
    for idx in upper_active:
        col = np.zeros_like(x)
        col[int(idx)] = 1.0
        columns.append(col)
        kinds.append(("upper", int(idx)))

    if columns:
        normals = np.column_stack(columns)
        multipliers, _ = nnls(normals, -grad, maxiter=max(3 * normals.shape[1], 1000))
        stationarity = grad + normals @ multipliers
    else:
        normals = np.zeros((len(x), 0))
        multipliers = np.zeros(0)
        stationarity = grad.copy()

    complementarity = 0.0
    for mult, (kind, idx) in zip(multipliers, kinds):
        if kind == "linear":
            s = max(float(slack[idx]), 0.0)
        elif kind == "lower":
            s = max(float(lower_slack[idx]), 0.0)
        else:
            s = max(float(upper_slack[idx]), 0.0)
        complementarity = max(complementarity, abs(float(mult)) * s)

    return {
        "kkt_active_tolerance": active_tol,
        "kkt_stationarity_inf": float(np.max(np.abs(stationarity))),
        "kkt_stationarity_l2": float(np.linalg.norm(stationarity)),
        "kkt_multiplier_max": float(np.max(multipliers)) if len(multipliers) else 0.0,
        "kkt_complementarity_max": float(complementarity),
        "kkt_active_linear_constraints": int(len(linear_active)),
        "kkt_active_lower_bounds": int(len(lower_active)),
        "kkt_active_upper_bounds": int(len(upper_active)),
        "independent_primal_linear_violation": float(max(np.max(-slack), 0.0)),
        "independent_primal_bound_violation": float(max(np.max(-lower_slack), np.max(-upper_slack), 0.0)),
    }


def run() -> pd.DataFrame:
    path = RESULTS / "revision_projective_aipo_optimization.csv"
    df = pd.read_csv(path)
    out = []
    for row in df.itertuples(index=False):
        bench = base.build_benchmark(str(row.benchmark))
        n = base.PRIMARY_N
        vertices, _, _ = base.regular_mesh(n)
        ids, weights = base.point_basis(bench.points, n, triangular=False)
        mech_path = MECH / (
            f"revision_{row.benchmark}_p2_eps{float(row.epsilon):.1f}_"
            f"AIPO-Projective-Local_n{n}.npz"
        )
        data = np.load(mech_path)
        x_key = "logit_variables" if "logit_variables" in data.files else "x"
        x = np.asarray(data[x_key], float)
        active = np.asarray(data["active_outputs"], int)
        beta = (float(row.beta_x), float(row.beta_y))
        A, b = proj.constraint_matrix(len(vertices), len(active), n, beta)
        _, grad = proj.objective_and_gradient(
            x, len(vertices), active, ids, weights, bench.prior, bench.loss
        )
        rec = row._asdict()
        rec.update(active_set_kkt(x, grad, A, b))
        rec["deterministic_initialization_candidates"] = "uniform; AIPO-Cert if feasible; previous-angle solution if feasible"
        rec["slsqp_solves_per_angle"] = 1
        rec["candidate_angle_count"] = int(row.angles_searched)
        rec["selection_rule"] = "minimum deployed utility among independently projectively verified angle solutions"
        rec["notes"] = (
            "best independently privacy-verified SLSQP local solution found over "
            f"{int(row.angles_searched)} projective budget angles; first-order residual is diagnostic, not an optimality certificate"
        )
        out.append(rec)
    out_df = pd.DataFrame(out).sort_values(["benchmark", "epsilon"])
    out_df.to_csv(path, index=False)
    print(out_df[[
        "benchmark", "utility", "converged_angles", "projective_ratio",
        "kkt_stationarity_inf", "kkt_complementarity_max",
        "independent_primal_linear_violation", "kkt_active_linear_constraints"
    ]].to_string(index=False))
    return out_df


if __name__ == "__main__":
    run()
