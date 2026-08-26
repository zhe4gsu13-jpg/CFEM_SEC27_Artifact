#!/usr/bin/env python3
"""Exact Euclidean-cone CFEM via LP cutting planes.

The master problem enforces supporting half-spaces a^T g <= eps z_r for a
finite set of unit directions. It is an outer relaxation of each second-order
cone, hence its dual objective lower-bounds the exact SOCP. A separation oracle
adds the direction of every violated element gradient. A final mixture with an
input-independent uniform mechanism produces an exact-cone-feasible upper
bound. The reported lower/upper gap is therefore an a posteriori optimality
bracket, subject to the stated floating-point LP tolerances.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path
from time import perf_counter

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.optimize import linprog

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import run_evaluation as base  # noqa: E402

RESULTS = HERE / "results"
MECH = HERE / "mechanisms"
RESULTS.mkdir(exist_ok=True)
MECH.mkdir(exist_ok=True)


def initial_directions(count: int = 8) -> list[np.ndarray]:
    return [np.array([math.cos(2 * math.pi * j / count), math.sin(2 * math.pi * j / count)]) for j in range(count)]


def direction_key(a: np.ndarray, digits: int = 12) -> tuple[float, float]:
    a = np.asarray(a, dtype=float)
    a /= np.linalg.norm(a)
    return (round(float(a[0]), digits), round(float(a[1]), digits))


def build_cut_matrix(
    triangles: np.ndarray,
    gradients: np.ndarray,
    outputs: int,
    directions: dict[tuple[int, int], list[np.ndarray]],
    epsilon: float,
    vertices_count: int,
) -> sp.csr_matrix:
    rows: list[int] = []
    cols: list[int] = []
    data: list[float] = []
    row = 0
    for ti, tri in enumerate(triangles):
        G = gradients[ti]
        for k in range(outputs):
            for a in directions[(ti, k)]:
                coeff = a @ G
                for r in range(3):
                    for j, vi in enumerate(tri):
                        val = float(coeff[j]) - (epsilon if j == r else 0.0)
                        if abs(val) > 1e-15:
                            rows.append(row)
                            cols.append(int(vi) * outputs + k)
                            data.append(val)
                    row += 1
    return sp.csr_matrix((data, (rows, cols)), shape=(row, vertices_count * outputs))


def cone_diagnostics(z: np.ndarray, triangles: np.ndarray, gradients: np.ndarray, epsilon: float):
    max_ratio = 0.0
    max_violation = -np.inf
    witness = (-1, -1, -1)
    violations: list[tuple[int, int, np.ndarray, float]] = []
    for ti, tri in enumerate(triangles):
        G = gradients[ti]
        for k in range(z.shape[1]):
            g = G @ z[tri, k]
            ng = float(np.linalg.norm(g))
            if ng == 0.0:
                continue
            a = g / ng
            local = z[tri, k]
            for r, m in enumerate(local):
                if m <= 0:
                    ratio = math.inf
                    viol = ng
                else:
                    ratio = ng / float(m)
                    viol = ng - epsilon * float(m)
                if ratio > max_ratio:
                    max_ratio = ratio
                if viol > max_violation:
                    max_violation = viol
                    witness = (ti, k, r)
            if ng - epsilon * float(np.min(local)) > 1e-10:
                violations.append((ti, k, a.copy(), ng - epsilon * float(np.min(local))))
    if max_violation == -np.inf:
        max_violation = 0.0
    return max_ratio, max_violation, witness, violations


def uniform_repair_alpha(z: np.ndarray, triangles: np.ndarray, gradients: np.ndarray, epsilon: float) -> float:
    K = z.shape[1]
    alpha = 0.0
    for ti, tri in enumerate(triangles):
        G = gradients[ti]
        for k in range(K):
            ng = float(np.linalg.norm(G @ z[tri, k]))
            m = float(np.min(z[tri, k]))
            d = ng - epsilon * m
            if d > 0:
                alpha = max(alpha, d / (d + epsilon / K))
    return min(max(alpha, 0.0), 1.0)


def verify_master_primal_dual(
    res, c: np.ndarray, aub: sp.csr_matrix, aeq: sp.csr_matrix, beq: np.ndarray,
    vertices_count: int, outputs: int,
) -> dict[str, float | np.ndarray]:
    """Independently check a HiGHS master primal and construct a dual-feasible bound.

    SciPy reports inequality RHS marginals ``mu <= 0`` for a minimization
    problem with ``A_ub x <= b_ub``.  With nonnegative variables and no upper
    bounds, dual feasibility is

        r = c - A_ub^T mu - A_eq^T nu >= 0.

    We clip any positive inequality marginal to zero, recompute reduced costs,
    and lower each vertex-normalization multiplier by the smallest amount that
    makes all reduced costs in that vertex row nonnegative.  The corrected
    multipliers are therefore independently dual feasible in floating point;
    their objective is a conservative lower bound for the LP master.
    """
    x = np.asarray(res.x, dtype=float)
    mu_raw = np.asarray(res.ineqlin.marginals, dtype=float)
    nu_raw = np.asarray(res.eqlin.marginals, dtype=float)
    mu = np.minimum(mu_raw, 0.0)
    reduced = c - np.asarray(aub.T @ mu).ravel() - np.asarray(aeq.T @ nu_raw).ravel()
    reduced_by_vertex = reduced.reshape(vertices_count, outputs)
    correction = np.maximum(0.0, -np.min(reduced_by_vertex, axis=1))
    nu = nu_raw - correction
    reduced_verified = c - np.asarray(aub.T @ mu).ravel() - np.asarray(aeq.T @ nu).ravel()
    dual_lower = float(beq @ nu)  # b_ub is identically zero.

    ax = np.asarray(aub @ x).ravel()
    eq = np.asarray(aeq @ x - beq).ravel()
    slack = -ax
    primal_ub = float(max(0.0, np.max(ax, initial=-np.inf)))
    primal_eq = float(np.max(np.abs(eq), initial=0.0))
    primal_lb = float(max(0.0, -np.min(x, initial=np.inf)))
    dual_sign = float(max(0.0, np.max(mu_raw, initial=-np.inf)))
    dual_reduced = float(max(0.0, -np.min(reduced_verified, initial=np.inf)))
    comp_ineq = float(np.max(np.abs(mu * slack), initial=0.0))
    comp_lower = float(np.max(np.abs(x * reduced_verified), initial=0.0))
    return {
        "verified_dual_lower_bound": dual_lower,
        "dual_objective_raw": float(beq @ nu_raw),
        "dual_correction_sum": float(np.sum(correction)),
        "master_primal_ub_violation": primal_ub,
        "master_primal_eq_residual": primal_eq,
        "master_primal_nonneg_violation": primal_lb,
        "master_dual_sign_violation": dual_sign,
        "master_dual_reduced_cost_violation": dual_reduced,
        "master_complementarity_inequality": comp_ineq,
        "master_complementarity_lower": comp_lower,
        "verified_reduced_cost_min": float(np.min(reduced_verified, initial=np.inf)),
        "verified_mu_max": float(np.max(mu, initial=-np.inf)),
        "verified_nu": nu,
        "verified_mu": mu,
    }


def solve_exact_cone(
    benchmark: base.Benchmark,
    epsilon: float,
    n: int = base.PRIMARY_N,
    max_iterations: int = 80,
    initial_count: int = 8,
    separation_tolerance: float = 5e-10,
    objective_gap_tolerance: float = 2e-6,
):
    t_all = perf_counter()
    vertices, triangles, gradients = base.regular_mesh(n)
    ids, weights = base.point_basis(benchmark.points, n, triangular=True)
    cmat = base.objective_coefficients(benchmark.prior, benchmark.loss, ids, weights, len(vertices))
    c = cmat.ravel()
    aeq = base.normalization_matrix(len(vertices), benchmark.loss.shape[1])
    beq = np.ones(len(vertices))
    init = initial_directions(initial_count)
    directions: dict[tuple[int, int], list[np.ndarray]] = {}
    keys: dict[tuple[int, int], set[tuple[float, float]]] = {}
    for ti in range(len(triangles)):
        for k in range(benchmark.loss.shape[1]):
            directions[(ti, k)] = [a.copy() for a in init]
            keys[(ti, k)] = {direction_key(a) for a in init}

    history = []
    total_lp = total_assembly = 0.0
    final = None
    for iteration in range(max_iterations):
        ta = perf_counter()
        aub = build_cut_matrix(triangles, gradients, benchmark.loss.shape[1], directions, epsilon, len(vertices))
        total_assembly += perf_counter() - ta
        options = {
            "primal_feasibility_tolerance": 1e-9,
            "dual_feasibility_tolerance": 1e-9,
            "ipm_optimality_tolerance": 1e-9,
            "presolve": True,
        }
        ts = perf_counter()
        res = linprog(c, A_ub=aub, b_ub=np.zeros(aub.shape[0]), A_eq=aeq, b_eq=beq,
                      bounds=(0.0, None), method="highs", options=options)
        total_lp += perf_counter() - ts
        if not res.success:
            raise RuntimeError(f"LP master failed: {res.message}")
        z = res.x.reshape(len(vertices), benchmark.loss.shape[1])
        max_ratio, max_violation, witness, violations = cone_diagnostics(z, triangles, gradients, epsilon)
        alpha = uniform_repair_alpha(z, triangles, gradients, epsilon)
        z_feas = (1.0 - alpha) * z + alpha / benchmark.loss.shape[1]
        feas_ratio, feas_violation, _, _ = cone_diagnostics(z_feas, triangles, gradients, epsilon)
        lower_primal = float(res.fun)
        dual_check = verify_master_primal_dual(
            res, c, aub, aeq, beq, len(vertices), benchmark.loss.shape[1]
        )
        lower_dual = float(dual_check["verified_dual_lower_bound"])
        upper = float(c @ z_feas.ravel())
        rel_gap = max(0.0, upper - lower_dual) / max(1e-15, abs(upper))
        added = 0
        # Add one exact separating direction per violated element-output pair.
        for ti, k, a, violation in violations:
            key = direction_key(a)
            if key not in keys[(ti, k)]:
                directions[(ti, k)].append(a)
                keys[(ti, k)].add(key)
                added += 1
        print(f"  iter={iteration} rows={aub.shape[0]} audit={max_ratio/epsilon:.9f} alpha={alpha:.3e} relgap={rel_gap:.3e} add={added}", flush=True)
        history.append({
            "iteration": iteration,
            "master_rows": aub.shape[0],
            "master_nonzeros": aub.nnz,
            "lp_primal": lower_primal,
            "lp_dual": lower_dual,
            "lp_dual_raw": float(dual_check["dual_objective_raw"]),
            "lp_gap": lower_primal - lower_dual,
            "dual_correction_sum": float(dual_check["dual_correction_sum"]),
            "master_primal_ub_violation": float(dual_check["master_primal_ub_violation"]),
            "master_primal_eq_residual": float(dual_check["master_primal_eq_residual"]),
            "master_primal_nonneg_violation": float(dual_check["master_primal_nonneg_violation"]),
            "master_dual_sign_violation": float(dual_check["master_dual_sign_violation"]),
            "master_dual_reduced_cost_violation": float(dual_check["master_dual_reduced_cost_violation"]),
            "master_complementarity_inequality": float(dual_check["master_complementarity_inequality"]),
            "master_complementarity_lower": float(dual_check["master_complementarity_lower"]),
            "max_cone_ratio": max_ratio,
            "max_cone_violation": max_violation,
            "repair_alpha": alpha,
            "feasible_ratio": feas_ratio,
            "feasible_violation": feas_violation,
            "upper_objective": upper,
            "relative_exact_gap": rel_gap,
            "separating_directions_added": added,
        })
        final = (res, z, z_feas, aub, lower_primal, lower_dual, upper, rel_gap, alpha, max_ratio, feas_ratio, witness, dual_check)
        if rel_gap <= objective_gap_tolerance or added == 0:
            break

    if final is None:
        raise RuntimeError("no iterate")
    res, z, z_feas, aub, lower_primal, lower_dual, upper, rel_gap, alpha, max_ratio, feas_ratio, witness, dual_check = final
    probs = base.deploy_cfem(z_feas, ids, weights)
    deployed_utility = base.utility(benchmark.prior, benchmark.loss, probs)
    if abs(deployed_utility - upper) > 1e-8:
        raise AssertionError((deployed_utility, upper))
    eq_resid = float(np.max(np.abs(aeq @ z_feas.ravel() - beq)))
    min_entry = float(np.min(z_feas))
    max_ratio2, max_violation2, witness2, _ = cone_diagnostics(z_feas, triangles, gradients, epsilon)
    record = {
        "benchmark": benchmark.name,
        "metric_p": 2,
        "epsilon": epsilon,
        "mesh_n": n,
        "outputs": benchmark.loss.shape[1],
        "method": "CFEM-ExactCone-CP",
        "utility": upper,
        "lp_relaxation_primal": lower_primal,
        "lp_dual_lower_bound": lower_dual,
        "lp_dual_objective_raw": float(dual_check["dual_objective_raw"]),
        "dual_correction_sum": float(dual_check["dual_correction_sum"]),
        "absolute_optimality_bracket": upper - lower_dual,
        "relative_optimality_bracket": rel_gap,
        "repair_alpha": alpha,
        "pre_repair_epsilon_audit": max_ratio,
        "epsilon_audit": max_ratio2,
        "audit_ratio": max_ratio2 / epsilon,
        "max_cone_violation_after_repair": max_violation2,
        "max_normalization_residual": eq_resid,
        "minimum_probability": min_entry,
        "iterations": len(history),
        "final_master_rows": aub.shape[0],
        "final_master_nonzeros": aub.nnz,
        "variables": z.size,
        "equalities": aeq.shape[0],
        "assembly_seconds": total_assembly,
        "solve_seconds": total_lp,
        "total_seconds": perf_counter() - t_all,
        "lp_solver_success": bool(res.success),
        "lp_solver_status": int(res.status),
        "lp_solver_message": str(res.message),
        "lp_solver_iterations": int(getattr(res, "nit", -1)),
        "lp_primal_dual_gap": lower_primal - lower_dual,
        "master_primal_ub_violation": float(dual_check["master_primal_ub_violation"]),
        "master_primal_eq_residual": float(dual_check["master_primal_eq_residual"]),
        "master_primal_nonneg_violation": float(dual_check["master_primal_nonneg_violation"]),
        "master_dual_sign_violation": float(dual_check["master_dual_sign_violation"]),
        "master_dual_reduced_cost_violation": float(dual_check["master_dual_reduced_cost_violation"]),
        "master_complementarity_inequality": float(dual_check["master_complementarity_inequality"]),
        "master_complementarity_lower": float(dual_check["master_complementarity_lower"]),
        "exact_cone_separation_residual": max_violation,
        "witness_triangle": int(witness2[0]),
        "witness_output": int(witness2[1]),
        "witness_vertex": int(witness2[2]),
        "notes": "exact Euclidean cone solved by LP separation; independently corrected dual-feasible lower bound and uniform-repair feasible upper bound",
    }
    mechanism_path = MECH / f"{benchmark.name}_p2_eps{epsilon:.1f}_CFEM-ExactCone-CP_n{n}.npz"
    base.save_mechanism(
        mechanism_path,
        z_feas,
        representation="p1-simplicial",
        vertices=np.asarray(vertices, dtype=float),
        triangles=np.asarray(triangles, dtype=np.int64),
        benchmark=benchmark.name,
        p=2,
        epsilon=float(epsilon),
        method="CFEM-ExactCone-CP",
    )

    # Persist a complete, independently checkable final LP-master archive. Sparse
    # matrix storage keeps the nine primary-scale archives compact while
    # allowing verify_artifact.py to recompute primal and dual feasibility
    # without trusting the aggregate CSV or the solver status flag.
    cert_path = MECH / f"{benchmark.name}_p2_eps{epsilon:.1f}_ExactCone-MasterCertificate_n{n}.npz"
    np.savez_compressed(
        cert_path,
        aub_data=aub.data,
        aub_indices=aub.indices,
        aub_indptr=aub.indptr,
        aub_shape=np.asarray(aub.shape, dtype=np.int64),
        c=c,
        master_x=np.asarray(res.x, dtype=float),
        corrected_mu=np.asarray(dual_check["verified_mu"], dtype=float),
        corrected_nu=np.asarray(dual_check["verified_nu"], dtype=float),
        beq=beq,
        repaired_x=z_feas.ravel(),
        repair_alpha=np.asarray(alpha),
        epsilon=np.asarray(epsilon),
        mesh_n=np.asarray(n),
        outputs=np.asarray(benchmark.loss.shape[1]),
        verified_dual_lower_bound=np.asarray(lower_dual),
        master_primal_objective=np.asarray(lower_primal),
        repaired_upper_objective=np.asarray(upper),
    )
    record["certificate_file"] = cert_path.name
    record["mechanism_file"] = mechanism_path.name
    pd.DataFrame(history).to_csv(RESULTS / f"exact_cone_history_{benchmark.name}_eps{epsilon:.1f}.csv", index=False)
    return record


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--network", choices=base.NETWORKS + ("all",), default="all")
    parser.add_argument("--epsilon", type=float, default=None)
    parser.add_argument("--paper-suite", action="store_true",
                        help="run the nine paper conditions: all networks at epsilon 0.2, 0.8, and 1.6")
    parser.add_argument("--n", type=int, default=base.PRIMARY_N)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    out = RESULTS / "revision_exact_cone_primary.csv"
    old = pd.read_csv(out).to_dict("records") if out.exists() else []
    networks = base.NETWORKS if args.network == "all" else (args.network,)
    if args.epsilon is not None and args.paper_suite:
        parser.error("--epsilon and --paper-suite are mutually exclusive")
    if args.epsilon is not None:
        epsilons = (args.epsilon,)
    elif args.paper_suite:
        epsilons = (0.2, 0.8, 1.6)
    else:
        epsilons = base.EPSILONS
    selected = {(name, round(float(eps), 6), int(args.n)) for name in networks for eps in epsilons}
    if args.force:
        old = [r for r in old if (r["benchmark"], round(float(r["epsilon"]), 6), int(r["mesh_n"])) not in selected]
    done = {(r["benchmark"], round(float(r["epsilon"]), 6), int(r["mesh_n"])) for r in old}
    rows = list(old)
    for name in networks:
        bench = base.build_benchmark(name)
        for eps in epsilons:
            key = (name, round(float(eps), 6), args.n)
            if key in done:
                continue
            print(f"[exact-cone] {name} eps={eps} n={args.n}", flush=True)
            rec = solve_exact_cone(bench, float(eps), n=args.n)
            rows.append(rec)
            tmp = out.with_suffix(out.suffix + ".tmp")
            pd.DataFrame(rows).sort_values(["benchmark", "epsilon", "mesh_n"]).to_csv(tmp, index=False)
            tmp.replace(out)
            print(json.dumps(rec, indent=2), flush=True)


if __name__ == "__main__":
    main()
