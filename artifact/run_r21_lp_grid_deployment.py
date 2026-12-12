#!/usr/bin/env python3
"""Continuous-deployment evaluation for the discretized LP baseline.

The source table is the all-pair finite-grid LP used as a paper-derived port of
Bordenabe et al. (CCS 2014).  We evaluate its native nearest-cell deployment,
direct P1 interpolation on the same 7x7 anchors, an analytic uniform repair,
and a prior-weighted minimum-change P1 repair.  The selected repaired field is
independently replayed by the common semantic verifier.  This is not the
authors' native implementation.
"""
from __future__ import annotations

import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.optimize import linprog

import run_evaluation as base
import run_r17_continuous_deployment as dep
import semantic_verifier

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
MECH = ROOT / "mechanisms" / "r21_external"
RESULTS.mkdir(exist_ok=True)
MECH.mkdir(parents=True, exist_ok=True)
BENCHMARKS = ("grid", "corridor", "bridges")
EPSILONS = (0.2, 0.8, 1.6)
MESH_N = base.PRIMARY_N
SUPPORT_MIX = 1e-8


def nearest_deployment(benchmark: base.Benchmark, table: np.ndarray) -> np.ndarray:
    h = base.L / MESH_N
    ix = np.clip(np.rint(benchmark.points[:, 0] / h).astype(int), 0, MESH_N)
    iy = np.clip(np.rint(benchmark.points[:, 1] / h).astype(int), 0, MESH_N)
    return table[iy * (MESH_N + 1) + ix]


def project_direct_p1(
    benchmark: base.Benchmark,
    target_vertices: np.ndarray,
    epsilon: float,
) -> tuple[np.ndarray, dict[str, float | int | str]]:
    """Minimum prior-weighted L1 change of the deployed direct P1 field."""
    _, cone_a, cone_b, norm_a, norm_b, geom, assembly_seconds, _ = base.assemble_cfem(
        benchmark, MESH_N, 1, epsilon
    )
    vertices, triangles, gradients, ids, weights = geom
    v, k = target_vertices.shape
    n = len(benchmark.points)
    target_points = base.deploy_cfem(target_vertices, ids, weights)

    # First V*K variables are repaired vertex probabilities.  The remaining
    # N*K epigraph variables bound absolute deviations at the actual workload
    # points, not merely at anchors.
    zero_cone = sp.csr_matrix((cone_a.shape[0], n * k))
    cone_aug = sp.hstack((cone_a, zero_cone), format="csr")

    rows: list[int] = []
    cols: list[int] = []
    data: list[float] = []
    rhs: list[float] = []
    row = 0
    for point in range(n):
        for out in range(k):
            t_col = v * k + point * k + out
            # p(z)-t <= target
            for a in range(ids.shape[1]):
                rows.append(row)
                cols.append(int(ids[point, a]) * k + out)
                data.append(float(weights[point, a]))
            rows.append(row); cols.append(t_col); data.append(-1.0)
            rhs.append(float(target_points[point, out])); row += 1
            # -p(z)-t <= -target
            for a in range(ids.shape[1]):
                rows.append(row)
                cols.append(int(ids[point, a]) * k + out)
                data.append(-float(weights[point, a]))
            rows.append(row); cols.append(t_col); data.append(-1.0)
            rhs.append(-float(target_points[point, out])); row += 1
    dev = sp.csr_matrix((data, (rows, cols)), shape=(row, v * k + n * k))
    a_ub = sp.vstack((cone_aug, dev), format="csr")
    b_ub = np.concatenate((cone_b, np.asarray(rhs, dtype=float)))
    a_eq = sp.hstack((norm_a, sp.csr_matrix((norm_a.shape[0], n * k))), format="csr")
    objective = np.concatenate((np.zeros(v * k), np.repeat(benchmark.prior, k)))

    start = perf_counter()
    result = linprog(
        objective,
        A_ub=a_ub,
        b_ub=b_ub,
        A_eq=a_eq,
        b_eq=norm_b,
        bounds=(0.0, None),
        method="highs-ipm",
        options={
            "presolve": True,
            "time_limit": 300.0,
            "primal_feasibility_tolerance": 1e-9,
            "dual_feasibility_tolerance": 1e-9,
            "ipm_optimality_tolerance": 1e-9,
        },
    )
    solve_seconds = perf_counter() - start
    if not result.success:
        raise RuntimeError(f"LP-grid P1 projection failed: {result.message}")

    repaired = result.x[: v * k].reshape(v, k)
    repaired[np.abs(repaired) < 1e-13] = 0.0
    repaired = np.maximum(repaired, 0.0)
    repaired /= repaired.sum(axis=1, keepdims=True)
    target_eps = epsilon * (1.0 - base.DESIGN_MARGIN)
    post_alpha = dep.safe_uniform_mix_alpha(repaired, triangles, gradients, target_eps)
    repaired = dep.apply_uniform_mix(repaired, post_alpha)
    audit = base.audit_cfem(repaired, triangles, gradients, 1)
    if not np.isfinite(audit) or audit > epsilon + 2e-7:
        raise AssertionError(f"projected field failed continuous replay: {audit}")

    return repaired, {
        "projection_objective": float(objective @ result.x),
        "projection_assembly_seconds": float(assembly_seconds),
        "projection_solve_seconds": float(solve_seconds),
        "projection_variables": int(len(objective)),
        "projection_inequalities": int(a_ub.shape[0]),
        "projection_equalities": int(a_eq.shape[0]),
        "projection_iterations": int(getattr(result, "nit", -1)),
        "projection_solver": "SciPy linprog/HiGHS-IPM",
        "projection_solver_message": str(result.message),
        "projection_post_mix_alpha": float(post_alpha),
        "projection_epsilon_audit": float(audit),
    }


def run_one(name: str, epsilon: float) -> dict:
    benchmark = base.build_benchmark(name)
    source = ROOT / "mechanisms" / f"{name}_p1_eps{epsilon:.1f}_Grid-LP_n6_m8.npz"
    with np.load(source, allow_pickle=False) as data:
        table = np.asarray(data["z"], dtype=float)
    table = np.maximum(table, 0.0)
    expected_shape = ((MESH_N + 1) ** 2, benchmark.loss.shape[1])
    if table.shape != expected_shape or not np.allclose(table.sum(axis=1), 1.0, atol=2e-8):
        raise AssertionError(f"unexpected discretized-LP table: {source} {table.shape}")

    vertices, triangles, gradients = base.regular_mesh(MESH_N)
    _, _, _, ids, weights = base.assemble_cfem(benchmark, MESH_N, 1, epsilon)[5]
    nearest_probs = nearest_deployment(benchmark, table)
    direct_probs = base.deploy_cfem(table, ids, weights)
    nearest_utility = base.utility(benchmark.prior, benchmark.loss, nearest_probs)
    direct_utility = base.utility(benchmark.prior, benchmark.loss, direct_probs)
    jump = dep.nearest_cell_jump(benchmark, np.maximum(nearest_probs, 1e-300))
    direct_audit = base.audit_cfem(table, triangles, gradients, 1)

    target_epsilon = epsilon * (1 - base.DESIGN_MARGIN)
    alpha = dep.safe_uniform_mix_alpha(table, triangles, gradients, target_epsilon)
    mixed = dep.apply_uniform_mix(table, alpha)
    mixed_audit = base.audit_cfem(mixed, triangles, gradients, 1)
    mixed_probs = base.deploy_cfem(mixed, ids, weights)
    mixed_utility = base.utility(benchmark.prior, benchmark.loss, mixed_probs)

    projected, meta = project_direct_p1(benchmark, table, epsilon)
    projected_probs = base.deploy_cfem(projected, ids, weights)
    projection_utility = base.utility(benchmark.prior, benchmark.loss, projected_probs)

    mixed_name = f"lpgrid_{name}_p1_eps{epsilon:.1f}_uniform_repair.npz"
    projection_name = f"lpgrid_{name}_p1_eps{epsilon:.1f}_tv_projection.npz"
    base.save_mechanism(
        MECH / mixed_name, mixed, representation="p1-simplicial",
        vertices=vertices, triangles=triangles, benchmark=name, p=1,
        epsilon=epsilon, method="LP-Grid-uniform-repair",
    )
    base.save_mechanism(
        MECH / projection_name, projected, representation="p1-simplicial",
        vertices=vertices, triangles=triangles, benchmark=name, p=1,
        epsilon=epsilon, method="LP-Grid-TV-P1-repair",
    )
    for filename, utility in ((mixed_name, mixed_utility), (projection_name, projection_utility)):
        report = semantic_verifier.verify_file(MECH / filename)
        if not report.valid or abs(report.utility_audit - utility) > 2e-7:
            raise AssertionError(f"replay failed for {filename}: {report}")

    refined = pd.read_csv(RESULTS / "r16_refined_cfem.csv")
    cfem_row = refined[(refined.benchmark == name) & np.isclose(refined.epsilon, epsilon)].iloc[0]
    cfem_utility = float(cfem_row.utility)

    row = {
        "schema": "cfem-r21-lp-grid-deployment-v1",
        "benchmark": name,
        "epsilon": epsilon,
        "metric_p": 1,
        "method": "LP-Grid-port",
        "venue": "ACM CCS 2014",
        "nearest_utility": nearest_utility,
        "direct_p1_utility": direct_utility,
        "direct_p1_epsilon_audit": direct_audit,
        "direct_p1_audit_ratio": direct_audit / epsilon,
        "uniform_repair_alpha": alpha,
        "uniform_repair_utility": mixed_utility,
        "uniform_repair_epsilon_audit": mixed_audit,
        "tv_projection_utility": projection_utility,
        "tv_projection_epsilon_audit": meta["projection_epsilon_audit"],
        "cfem_refine_utility": cfem_utility,
        "cfem_reduction_vs_tv_projection_pct": 100 * (1 - cfem_utility / projection_utility),
        "source_node_file": str(source.relative_to(ROOT)),
        "uniform_repair_file": mixed_name,
        "tv_projection_file": projection_name,
        "port_scope": (
            "paper-derived all-pair finite-grid LP on 7x7 representatives; "
            "not native authors' code; only the minimum-change P1 repair enters "
            "the continuous-mechanism ranking"
        ),
        **jump,
        **meta,
    }
    (MECH / projection_name.replace(".npz", ".json")).write_text(
        json.dumps(row, indent=2, sort_keys=True, allow_nan=True) + "\n"
    )
    print(
        name, epsilon, f"nearest={nearest_utility:.6f}",
        f"direct={direct_utility:.6f}", f"ratio={direct_audit/epsilon:.4g}",
        f"repair={projection_utility:.6f}", f"cfem={cfem_utility:.6f}",
        f"gain={row['cfem_reduction_vs_tv_projection_pct']:.3f}%", flush=True,
    )
    return row


def main() -> None:
    rows = [run_one(name, eps) for name in BENCHMARKS for eps in EPSILONS]
    pd.DataFrame(rows).sort_values(["benchmark", "epsilon"]).to_csv(
        RESULTS / "r21_lp_grid_deployment.csv", index=False
    )


if __name__ == "__main__":
    main()
