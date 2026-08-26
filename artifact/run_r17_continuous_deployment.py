#!/usr/bin/env python3
"""R17 apples-to-apples deployment ladder for the LP+BD baseline.

LP+BD-port is optimized only on the 13x13 finite secret nodes.  This script
measures what happens when its retained node table is actually deployed over
the continuous square:

* nearest-cell deployment (discontinuous whenever neighboring rows differ);
* direct P1 interpolation of the node table;
* the smallest uniform mixture that repairs the direct P1 field; and
* a prior-weighted minimum-total-variation projection into the exact P1 cone.

The projection objective is deliberately *not* CFEM's task-loss objective.  It
is the strongest faithful ``change the LP+BD table as little as possible''
repair used in the paper.  The final repaired fields are independently replayed
from their serialized coefficients.  Optimizer output is never a verifier
premise.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.optimize import linprog

import run_evaluation as base
import semantic_verifier

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
MECH = ROOT / "mechanisms" / "r17_deployment"
RESULTS.mkdir(exist_ok=True)
MECH.mkdir(parents=True, exist_ok=True)

BENCHMARKS = ("grid", "corridor", "bridges")
EPSILON = 0.8
MESH_N = 12
SUPPORT_MIX = 1e-8
PROJECTION_TIME_LIMIT = 300.0


def safe_uniform_mix_alpha(
    z: np.ndarray,
    triangles: np.ndarray,
    gradients: np.ndarray,
    target_epsilon: float,
) -> float:
    """Smallest analytic uniform mixture making a P1 field cone feasible."""
    k = int(z.shape[1])
    alpha = 0.0
    for ti, tri in enumerate(triangles):
        local = z[tri]
        g = gradients[ti] @ local
        for out in range(k):
            norm = float(np.max(np.abs(g[:, out])))
            minimum = float(np.min(local[:, out]))
            defect = norm - target_epsilon * minimum
            if defect > 0.0:
                alpha = max(alpha, defect / (defect + target_epsilon / k))
    # A tiny global mixture also closes partial-support columns introduced by
    # floating LP output.  It is included in every repaired utility value.
    return min(1.0, max(alpha + 2e-10, SUPPORT_MIX))


def apply_uniform_mix(z: np.ndarray, alpha: float) -> np.ndarray:
    return (1.0 - alpha) * z + alpha / z.shape[1]


def nearest_cell_jump(benchmark: base.Benchmark, probabilities: np.ndarray) -> dict[str, float]:
    max_log_jump = 0.0
    max_l1_jump = 0.0
    nonconstant_edges = 0
    witness_u = witness_v = -1
    for u, v in benchmark.graph.edges():
        p = np.asarray(probabilities[int(u)], dtype=float)
        q = np.asarray(probabilities[int(v)], dtype=float)
        l1 = float(np.sum(np.abs(p - q)))
        if l1 > 1e-14:
            nonconstant_edges += 1
        jump = float(np.max(np.abs(np.log(p) - np.log(q))))
        if jump > max_log_jump:
            max_log_jump = jump
            max_l1_jump = l1
            witness_u, witness_v = int(u), int(v)
    return {
        "nearest_nonconstant_edges": nonconstant_edges,
        "nearest_max_log_jump": max_log_jump,
        "nearest_witness_l1_jump": max_l1_jump,
        "nearest_witness_u": witness_u,
        "nearest_witness_v": witness_v,
        "nearest_continuous_epsilon": math.inf if max_log_jump > 0.0 else 0.0,
    }


def projection_lp(
    benchmark: base.Benchmark,
    target: np.ndarray,
    epsilon: float,
) -> tuple[np.ndarray, dict[str, float | int | str]]:
    vertices, triangles, gradients = base.regular_mesh(MESH_N)
    v, k = target.shape
    if v != len(vertices) or k != benchmark.loss.shape[1]:
        raise ValueError("LP+BD node table does not match the 13x13 deployment mesh")

    # The first V*K variables are the repaired field z.  The second V*K are
    # absolute-deviation epigraph variables t >= |z-target|.
    _, cone_a, cone_b, norm_a, norm_b, _, assembly_seconds, _ = base.assemble_cfem(
        benchmark, MESH_N, 1, epsilon
    )
    zero = sp.csr_matrix((cone_a.shape[0], v * k))
    cone_aug = sp.hstack((cone_a, zero), format="csr")
    eye = sp.eye(v * k, format="csr")
    dev_pos = sp.hstack((eye, -eye), format="csr")
    dev_neg = sp.hstack((-eye, -eye), format="csr")
    a_ub = sp.vstack((cone_aug, dev_pos, dev_neg), format="csr")
    b_ub = np.concatenate((cone_b, target.ravel(), -target.ravel()))
    a_eq = sp.hstack((norm_a, sp.csr_matrix((norm_a.shape[0], v * k))), format="csr")

    # Prior-weighted total variation at the 169 secret nodes.  Every node is a
    # P1 vertex on this mesh, so no interpolation approximation enters.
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
            "time_limit": PROJECTION_TIME_LIMIT,
            "primal_feasibility_tolerance": 1e-9,
            "dual_feasibility_tolerance": 1e-9,
            "ipm_optimality_tolerance": 1e-9,
        },
    )
    solve_seconds = perf_counter() - start
    if not result.success:
        raise RuntimeError(f"LP+BD P1 projection failed: {result.message}")

    z = result.x[: v * k].reshape(v, k)
    z[np.abs(z) < 1e-13] = 0.0
    if np.any(z < -1e-10):
        raise RuntimeError(f"material negative projected probability: {float(np.min(z))}")
    z = np.maximum(z, 0.0)
    z /= z.sum(axis=1, keepdims=True)

    # The solver tolerance is not a proof.  Mix by the independently computed
    # minimum amount needed for the design-margin cone, then replay exactly.
    target_eps = epsilon * (1.0 - base.DESIGN_MARGIN)
    post_alpha = safe_uniform_mix_alpha(z, triangles, gradients, target_eps)
    z = apply_uniform_mix(z, post_alpha)
    audit = base.audit_cfem(z, triangles, gradients, 1)
    if not math.isfinite(audit) or audit > epsilon + 2e-7:
        raise AssertionError(f"projected field failed continuous replay: {audit}")

    metadata: dict[str, float | int | str] = {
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
    return z, metadata


def run_one(name: str) -> dict[str, object]:
    benchmark = base.build_benchmark(name)
    source = ROOT / "mechanisms" / "r15_recent" / f"lpbd_{name}_p1_eps0.8.npz"
    with np.load(source, allow_pickle=False) as data:
        node = np.asarray(data["probabilities"], dtype=float)
    if np.any(node <= 0.0) or not np.allclose(node.sum(axis=1), 1.0, atol=1e-10, rtol=0):
        raise AssertionError("retained LP+BD table is not a positive normalized node mechanism")

    vertices, triangles, gradients = base.regular_mesh(MESH_N)
    node_utility = base.utility(benchmark.prior, benchmark.loss, node)
    interpolation_audit = base.audit_cfem(node, triangles, gradients, 1)
    if not (interpolation_audit > EPSILON):
        raise AssertionError("direct LP+BD P1 interpolation unexpectedly passed")

    target_eps = EPSILON * (1.0 - base.DESIGN_MARGIN)
    mix_alpha = safe_uniform_mix_alpha(node, triangles, gradients, target_eps)
    mixed = apply_uniform_mix(node, mix_alpha)
    mixed_audit = base.audit_cfem(mixed, triangles, gradients, 1)
    mixed_utility = base.utility(benchmark.prior, benchmark.loss, mixed)

    projected, projection = projection_lp(benchmark, node, EPSILON)
    projected_utility = base.utility(benchmark.prior, benchmark.loss, projected)
    projected_tv = float(np.sum(benchmark.prior[:, None] * np.abs(projected - node)))

    mixed_name = f"lpbd_{name}_p1_eps0.8_uniform_repair.npz"
    projected_name = f"lpbd_{name}_p1_eps0.8_tv_projection.npz"
    base.save_mechanism(
        MECH / mixed_name,
        mixed,
        representation="p1-simplicial",
        vertices=vertices,
        triangles=triangles,
        benchmark=name,
        p=1,
        epsilon=EPSILON,
        method="LP+BD-uniform-repair",
    )
    base.save_mechanism(
        MECH / projected_name,
        projected,
        representation="p1-simplicial",
        vertices=vertices,
        triangles=triangles,
        benchmark=name,
        p=1,
        epsilon=EPSILON,
        method="LP+BD-TV-P1-repair",
    )
    for filename, utility in ((mixed_name, mixed_utility), (projected_name, projected_utility)):
        replay = semantic_verifier.verify_file(MECH / filename)
        if not replay.valid:
            raise AssertionError(f"strict verifier rejected {filename}")
        if abs(replay.utility_audit - utility) > 2e-7:
            raise AssertionError("serialized repair utility mismatch")

    r16 = pd.read_csv(RESULTS / "r16_refined_cfem.csv")
    cfem_row = r16[(r16.benchmark == name) & np.isclose(r16.epsilon, EPSILON)].iloc[0]
    cfem_utility = float(cfem_row.utility)
    cfem_time = float(cfem_row.total_seconds)

    row: dict[str, object] = {
        "schema": "cfem-r17-continuous-deployment-v1",
        "benchmark": name,
        "epsilon": EPSILON,
        "metric_p": 1,
        "node_utility": node_utility,
        "direct_p1_utility": node_utility,
        "direct_p1_epsilon_audit": interpolation_audit,
        "direct_p1_audit_ratio": interpolation_audit / EPSILON,
        "uniform_repair_alpha": mix_alpha,
        "uniform_repair_utility": mixed_utility,
        "uniform_repair_epsilon_audit": mixed_audit,
        "tv_projection_utility": projected_utility,
        "tv_projection_epsilon_audit": float(projection["projection_epsilon_audit"]),
        "tv_projection_prior_weighted_l1": projected_tv,
        "cfem_refine_utility": cfem_utility,
        "cfem_refine_total_seconds": cfem_time,
        "cfem_reduction_vs_tv_projection_pct": 100.0 * (1.0 - cfem_utility / projected_utility),
        "uniform_repair_file": mixed_name,
        "tv_projection_file": projected_name,
        "source_lpbd_file": str(source.relative_to(ROOT)),
        **nearest_cell_jump(benchmark, node),
        **projection,
        "statement": (
            "node utility is not a continuous guarantee; nearest deployment is "
            "discontinuous, direct P1 interpolation exceeds budget, and both "
            "retained repairs pass independent serialized-field replay"
        ),
    }
    (MECH / projected_name.replace(".npz", ".json")).write_text(
        json.dumps(row, indent=2, sort_keys=True, allow_nan=True) + "\n"
    )
    print(
        f"{name:8s} node={node_utility:.6f} direct={interpolation_audit/EPSILON:.3f}x "
        f"mix={mixed_utility:.6f} projection={projected_utility:.6f} "
        f"CFEM={cfem_utility:.6f}",
        flush=True,
    )
    return row


def main() -> None:
    rows = [run_one(name) for name in BENCHMARKS]
    frame = pd.DataFrame(rows).sort_values("benchmark")
    frame.to_csv(RESULTS / "r17_continuous_deployment.csv", index=False)
    provenance = {
        "schema": "cfem-r17-continuous-deployment-provenance-v1",
        "benchmarks": list(BENCHMARKS),
        "epsilon": EPSILON,
        "mesh_n": MESH_N,
        "repair_objective": "prior-weighted nodewise L1 distance to retained LP+BD table",
        "projection_is_not_cfem_objective": True,
        "continuous_guarantee": "pure p=1 mDP after serialized P1 replay",
        "nearest_cell_rule": "any nonzero neighboring probability jump yields unbounded epsilon as cross-boundary separation tends to zero",
    }
    (RESULTS / "r17_continuous_deployment_provenance.json").write_text(
        json.dumps(provenance, indent=2, sort_keys=True) + "\n"
    )


if __name__ == "__main__":
    main()
