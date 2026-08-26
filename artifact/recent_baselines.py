#!/usr/bin/env python3
"""Independent, source-pinned recent baselines for the CFEM R15 evaluation.

The executed matched track contains two explicitly named ports:

* ``ConstOPT-port`` follows Algorithm 1 of Imola et al. (UAI 2022), but
  evaluates the common expected-task objective and fixed 16-report alphabet.
* ``LP+BD-port`` implements the two-stage boundary-master/internal-subproblem
  Benders architecture of Qiu (IJCAI 2024) on a deterministic 2x2 partition.

Neither name denotes the authors' official MATLAB implementation.  PAnDA and
LR-Geo remain source-pinned, guarantee-separated protocols because their
MATLAB/toolbox environment is unavailable in this build.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from time import perf_counter

import numpy as np
import scipy.sparse as sp
from scipy.optimize import linprog

import run_evaluation as base
from r13_exact_chain import exact_dyadic, exp_rational_bounds

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
MECH = ROOT / "mechanisms" / "r15_recent"
RESULTS.mkdir(exist_ok=True)
MECH.mkdir(parents=True, exist_ok=True)

P1_EPSILONS = (0.2, 0.8, 1.6)
BENCHMARKS = ("grid", "corridor", "bridges")
CONSTOPT_CONFIGS = ((4, 0.1), (8, 0.1), (12, 0.1), (12, 1.0))
BENDERS_ABS_GAP = 0.01
BENDERS_MAX_ITERATIONS = 180
SOLVER_OPTIONS = {
    "primal_feasibility_tolerance": 1e-8,
    "dual_feasibility_tolerance": 1e-8,
    "ipm_optimality_tolerance": 1e-8,
    "presolve": True,
}


def node_privacy_audit(probabilities: np.ndarray, epsilon: float | None = None) -> float:
    """Floating complete-edge diagnostic; authoritative replay is exact below."""
    p = np.asarray(probabilities, dtype=float)
    if p.ndim != 2 or not np.all(np.isfinite(p)) or np.any(p < -1e-12):
        return float("inf")
    p = np.maximum(p, 0.0)
    best = 0.0
    for i, j, distance in base.fine_neighbor_edges(1):
        a = p[i]
        b = p[j]
        both_zero = (a == 0.0) & (b == 0.0)
        if np.any((a == 0.0) ^ (b == 0.0)):
            return float("inf")
        mask = ~both_zero
        if np.any(mask):
            value = float(np.max(np.abs(np.log(a[mask] / b[mask])) / distance))
            best = max(best, value)
    if epsilon is not None and best > float(epsilon) + 5e-7:
        return float("inf")
    return best


def exact_node_privacy_audit(probabilities: np.ndarray, epsilon: float) -> dict[str, object]:
    """Prove all stored adjacent-edge inequalities with exact rationals.

    Binary64 probabilities and distances are interpreted as exact dyadic
    rationals.  For x=epsilon*d, a 96-term rational Taylor sum L satisfies
    L <= exp(x).  Proving p_i <= L p_j is a conservative proof of the true
    inequality and does not trust floating-point transcendental evaluation.
    """
    p = np.asarray(probabilities, dtype=np.float64)
    if p.ndim != 2 or not np.all(np.isfinite(p)) or np.any(p < 0):
        raise AssertionError("probability table must be finite and nonnegative")
    eps_q = Fraction(str(float(epsilon)))
    cache: dict[Fraction, tuple[Fraction, Fraction]] = {}
    minimum_margin: Fraction | None = None
    maximum_width = Fraction(0)
    checked = 0
    zeros = 0
    edges = base.fine_neighbor_edges(1)
    for i, j, distance in edges:
        exponent = eps_q * exact_dyadic(float(distance))
        bounds = cache.get(exponent)
        if bounds is None:
            bounds = exp_rational_bounds(exponent)
            cache[exponent] = bounds
        lower, upper = bounds
        maximum_width = max(maximum_width, upper - lower)
        for k in range(p.shape[1]):
            a = exact_dyadic(float(p[i, k]))
            b = exact_dyadic(float(p[j, k]))
            if a == 0 and b == 0:
                zeros += 1
                continue
            if a == 0 or b == 0:
                raise AssertionError(f"support mismatch at edge {(i,j)}, output {k}")
            for lhs, rhs in ((a, b), (b, a)):
                margin = lower * rhs - lhs
                if margin < 0:
                    raise AssertionError(f"exact privacy failure at edge {(i,j)}, output {k}")
                minimum_margin = margin if minimum_margin is None else min(minimum_margin, margin)
                checked += 1
    return {
        "method": "exact-dyadic-taylor-lower-v1",
        "epsilon": str(eps_q),
        "edges": len(edges),
        "outputs": int(p.shape[1]),
        "ordered_inequalities": checked,
        "both_zero_pairs": zeros,
        "distinct_exponents": len(cache),
        "minimum_conservative_margin": str(minimum_margin or Fraction(0)),
        "maximum_taylor_interval_width": str(maximum_width),
        "diagnostic_max_log_ratio_per_distance": node_privacy_audit(p, None),
    }


def _linprog(c, *, A_ub=None, b_ub=None, A_eq=None, b_eq=None):
    start = perf_counter()
    result = linprog(
        c,
        A_ub=A_ub,
        b_ub=b_ub,
        A_eq=A_eq,
        b_eq=b_eq,
        bounds=(0.0, None),
        method="highs",
        options=SOLVER_OPTIONS,
    )
    return result, perf_counter() - start


def constopt_candidate(
    benchmark: base.Benchmark,
    epsilon: float,
    replacement_count: int,
    lambda_multiplier: float,
) -> tuple[dict[str, object], np.ndarray]:
    """Run a matched-objective port of ConstOPTMech Algorithm 1."""
    start = perf_counter()
    n = len(benchmark.points)
    outputs = benchmark.loss.shape[1]
    output_coordinates = benchmark.points[benchmark.outputs]
    distances = base.metric_distance(benchmark.points, output_coordinates, 1)
    r = min(int(replacement_count), outputs)
    nearest = np.argpartition(distances, kth=r - 1, axis=1)[:, :r]
    replacement = np.zeros((n, outputs), dtype=bool)
    replacement[np.arange(n)[:, None], nearest] = True

    half_budget = 0.5 * epsilon * (1.0 - base.DESIGN_MARGIN)
    variables = n * outputs + outputs
    positive_losses = benchmark.loss[benchmark.loss > 0]
    loss_scale = float(np.median(positive_losses)) if positive_losses.size else 1.0
    penalty = float(lambda_multiplier) * loss_scale
    objective = np.zeros(variables)
    objective[: n * outputs] = (
        benchmark.prior[:, None] * (benchmark.loss + penalty)
    ).ravel()

    rows: list[int] = []
    cols: list[int] = []
    data: list[float] = []
    rhs: list[float] = []
    row = 0
    for i, j, distance in base.fine_neighbor_edges(1):
        alpha = math.exp(half_budget * distance)
        for source, target in ((i, j), (j, i)):
            for k in range(outputs):
                rows.extend((row, row))
                cols.extend((source * outputs + k, target * outputs + k))
                data.extend((1.0, -alpha))
                rhs.append(0.0)
                row += 1
    for i in range(n):
        for k in range(outputs):
            rows.append(row)
            cols.append(i * outputs + k)
            data.append(-1.0)
        rhs.append(-1.0)
        row += 1
    a_ub = sp.csr_matrix((data, (rows, cols)), shape=(row, variables))
    b_ub = np.asarray(rhs)

    eq_rows: list[int] = []
    eq_cols: list[int] = []
    eq_data: list[float] = []
    eq_rhs: list[float] = []
    eq_row = 0
    for u in range(n):
        for k in range(outputs):
            if replacement[u, k]:
                continue
            eq_rows.extend((eq_row, eq_row))
            eq_cols.extend((u * outputs + k, n * outputs + k))
            eq_data.extend((1.0, -math.exp(-half_budget * distances[u, k])))
            eq_rhs.append(0.0)
            eq_row += 1
    a_eq = sp.csr_matrix((eq_data, (eq_rows, eq_cols)), shape=(eq_row, variables))
    b_eq = np.asarray(eq_rhs)
    assembly_seconds = perf_counter() - start

    result, solve_seconds = _linprog(
        objective, A_ub=a_ub, b_ub=b_ub, A_eq=a_eq, b_eq=b_eq
    )
    if not result.success or result.x is None:
        raise RuntimeError(
            f"ConstOPT-port failed: {benchmark.name} eps={epsilon} r={r} "
            f"lambda={lambda_multiplier}: {result.message}"
        )
    unnormalized = result.x[: n * outputs].reshape(n, outputs)
    mass = unnormalized.sum(axis=1)
    if np.any(mass <= 0) or not np.all(np.isfinite(mass)):
        raise RuntimeError("ConstOPT-port produced invalid row mass")
    probabilities = unnormalized / mass[:, None]
    audit = node_privacy_audit(probabilities, epsilon)
    if not math.isfinite(audit):
        raise RuntimeError("ConstOPT-port failed complete p=1 privacy screening")
    utility = base.utility(benchmark.prior, benchmark.loss, probabilities)
    return {
        "benchmark": benchmark.name,
        "metric_p": 1,
        "epsilon": float(epsilon),
        "method": "ConstOPT-port",
        "utility": utility,
        "assembly_seconds": assembly_seconds,
        "solve_seconds": solve_seconds,
        "total_seconds": assembly_seconds + solve_seconds,
        "variables": int(variables),
        "inequalities": int(a_ub.shape[0]),
        "equalities": int(a_eq.shape[0]),
        "nonzeros_ub": int(a_ub.nnz),
        "solver_success": True,
        "solver_status": int(result.status),
        "solver_message": str(result.message),
        "iterations": int(getattr(result, "nit", -1)),
        "epsilon_audit": audit,
        "replacement_count": r,
        "lambda_multiplier": float(lambda_multiplier),
        "minimum_row_mass_before_normalization": float(mass.min()),
        "maximum_row_mass_before_normalization": float(mass.max()),
        "active_outputs": base.active_output_count(probabilities),
        "port_scope": "independent Algorithm-1 construction port; matched expected-task objective; not official native code",
    }, probabilities


@dataclass(frozen=True)
class _Subproblem:
    cluster: int
    internal_nodes: tuple[int, ...]
    a_ub: sp.csr_matrix
    d_boundary: sp.csr_matrix
    a_eq: sp.csr_matrix
    objective: np.ndarray


@dataclass(frozen=True)
class _BendersModel:
    boundary_nodes: tuple[int, ...]
    subproblems: tuple[_Subproblem, ...]
    objective: np.ndarray
    a_eq: sp.csr_matrix
    b_eq: np.ndarray
    base_a_ub: sp.csr_matrix
    base_b_ub: np.ndarray


def _benders_model(benchmark: base.Benchmark, epsilon: float, bins: int = 2) -> _BendersModel:
    n = len(benchmark.points)
    outputs = benchmark.loss.shape[1]
    side = base.FINE_N + 1
    edges = base.fine_neighbor_edges(1)
    breakpoints = np.linspace(0, side, bins + 1, dtype=int)
    cluster = np.empty(n, dtype=np.int32)
    for j in range(side):
        for i in range(side):
            bx = min(int(np.searchsorted(breakpoints[1:], i, side="right")), bins - 1)
            by = min(int(np.searchsorted(breakpoints[1:], j, side="right")), bins - 1)
            cluster[j * side + i] = by * bins + bx

    boundary_set: set[int] = set()
    for u, v, _ in edges:
        if cluster[u] != cluster[v]:
            boundary_set.add(u)
            boundary_set.add(v)
    boundary = tuple(sorted(boundary_set))
    boundary_index = {node: idx for idx, node in enumerate(boundary)}
    boundary_variables = len(boundary) * outputs
    master_variables = boundary_variables + bins * bins

    objective = np.zeros(master_variables)
    for node in boundary:
        idx = boundary_index[node]
        objective[idx * outputs : (idx + 1) * outputs] = (
            benchmark.prior[node] * benchmark.loss[node]
        )
    objective[boundary_variables:] = 1.0

    # Boundary row normalization.
    eq_rows: list[int] = []
    eq_cols: list[int] = []
    eq_data: list[float] = []
    for r, node in enumerate(boundary):
        idx = boundary_index[node]
        for k in range(outputs):
            eq_rows.append(r)
            eq_cols.append(idx * outputs + k)
            eq_data.append(1.0)
    a_eq = sp.csr_matrix(
        (eq_data, (eq_rows, eq_cols)), shape=(len(boundary), master_variables)
    )
    b_eq = np.ones(len(boundary))

    # All boundary-boundary privacy inequalities remain in the master.
    mr: list[int] = []
    mc: list[int] = []
    md: list[float] = []
    master_rhs: list[float] = []
    row = 0
    alpha_cache: dict[float, float] = {}
    for u, v, distance in edges:
        if u not in boundary_set or v not in boundary_set:
            continue
        alpha = alpha_cache.setdefault(
            distance, math.exp(epsilon * (1.0 - base.DESIGN_MARGIN) * distance)
        )
        for source, target in ((u, v), (v, u)):
            for k in range(outputs):
                mr.extend((row, row))
                mc.extend((boundary_index[source] * outputs + k, boundary_index[target] * outputs + k))
                md.extend((1.0, -alpha))
                master_rhs.append(0.0)
                row += 1
    base_a_ub = sp.csr_matrix((md, (mr, mc)), shape=(row, master_variables))

    subproblems: list[_Subproblem] = []
    for cid in range(bins * bins):
        internal = tuple(
            int(node) for node in range(n)
            if int(cluster[node]) == cid and node not in boundary_set
        )
        local_index = {node: idx for idx, node in enumerate(internal)}
        internal_variables = len(internal) * outputs
        sr: list[int] = []
        sc: list[int] = []
        sd: list[float] = []
        dr: list[int] = []
        dc: list[int] = []
        dd: list[float] = []
        srow = 0
        for u, v, distance in edges:
            # Include constraints if at least one endpoint is internal to this cluster.
            if u not in local_index and v not in local_index:
                continue
            alpha = alpha_cache.setdefault(
                distance, math.exp(epsilon * (1.0 - base.DESIGN_MARGIN) * distance)
            )
            for source, target in ((u, v), (v, u)):
                for k in range(outputs):
                    if source in local_index:
                        sr.append(srow)
                        sc.append(local_index[source] * outputs + k)
                        sd.append(1.0)
                    else:
                        dr.append(srow)
                        dc.append(boundary_index[source] * outputs + k)
                        dd.append(-1.0)
                    if target in local_index:
                        sr.append(srow)
                        sc.append(local_index[target] * outputs + k)
                        sd.append(-alpha)
                    else:
                        dr.append(srow)
                        dc.append(boundary_index[target] * outputs + k)
                        dd.append(alpha)
                    srow += 1
        a_ub = sp.csr_matrix((sd, (sr, sc)), shape=(srow, internal_variables))
        d_boundary = sp.csr_matrix((dd, (dr, dc)), shape=(srow, boundary_variables))
        er: list[int] = []
        ec: list[int] = []
        ed: list[float] = []
        for r, node in enumerate(internal):
            for k in range(outputs):
                er.append(r)
                ec.append(local_index[node] * outputs + k)
                ed.append(1.0)
        internal_eq = sp.csr_matrix((ed, (er, ec)), shape=(len(internal), internal_variables))
        c = np.concatenate([
            benchmark.prior[node] * benchmark.loss[node] for node in internal
        ]) if internal else np.zeros(0)
        subproblems.append(_Subproblem(cid, internal, a_ub, d_boundary, internal_eq, c))

    return _BendersModel(
        boundary_nodes=boundary,
        subproblems=tuple(subproblems),
        objective=objective,
        a_eq=a_eq,
        b_eq=b_eq,
        base_a_ub=base_a_ub,
        base_b_ub=np.asarray(master_rhs),
    )


def _solve_subproblem(sub: _Subproblem, boundary: np.ndarray):
    return _linprog(
        sub.objective,
        A_ub=sub.a_ub,
        b_ub=sub.d_boundary @ boundary,
        A_eq=sub.a_eq,
        b_eq=np.ones(sub.a_eq.shape[0]),
    )[0]


def _solve_phase_one(sub: _Subproblem, boundary: np.ndarray):
    m = sub.a_ub.shape[0]
    nv = sub.a_ub.shape[1]
    a_ub = sp.hstack([sub.a_ub, -sp.eye(m, format="csr")], format="csr")
    a_eq = sp.hstack([sub.a_eq, sp.csr_matrix((sub.a_eq.shape[0], m))], format="csr")
    c = np.r_[np.zeros(nv), np.ones(m)]
    return _linprog(c, A_ub=a_ub, b_ub=sub.d_boundary @ boundary,
                    A_eq=a_eq, b_eq=np.ones(sub.a_eq.shape[0]))[0]


def _optimality_cut(model: _BendersModel, index: int, sub: _Subproblem, result, boundary: np.ndarray):
    gradient = np.asarray(sub.d_boundary.T @ result.ineqlin.marginals).ravel()
    row = np.zeros(len(model.objective))
    row[: len(boundary)] = gradient
    row[len(boundary) + index] = -1.0
    rhs = float(gradient @ boundary - result.fun)
    return sp.csr_matrix(row[None, :]), rhs


def _feasibility_cut(model: _BendersModel, sub: _Subproblem, result, boundary: np.ndarray):
    gradient = np.asarray(sub.d_boundary.T @ result.ineqlin.marginals).ravel()
    row = np.zeros(len(model.objective))
    row[: len(boundary)] = gradient
    rhs = float(gradient @ boundary - result.fun)
    return sp.csr_matrix(row[None, :]), rhs


def lpbd_port(
    benchmark: base.Benchmark,
    epsilon: float,
    absolute_gap: float = BENDERS_ABS_GAP,
    max_iterations: int = BENDERS_MAX_ITERATIONS,
) -> tuple[dict[str, object], np.ndarray, list[dict[str, float]]]:
    """Execute the independent two-stage Benders port."""
    assembly_start = perf_counter()
    model = _benders_model(benchmark, epsilon)
    assembly_seconds = perf_counter() - assembly_start
    outputs = benchmark.loss.shape[1]
    boundary_variables = len(model.boundary_nodes) * outputs
    cuts: list[sp.csr_matrix] = []
    cut_rhs: list[float] = []
    history: list[dict[str, float]] = []

    boundary = np.full(boundary_variables, 1.0 / outputs)
    initial_values: list[float] = []
    initial_solutions: list[np.ndarray] = []
    for idx, sub in enumerate(model.subproblems):
        result = _solve_subproblem(sub, boundary)
        if not result.success or result.x is None:
            raise RuntimeError("uniform LP+BD seed unexpectedly infeasible")
        initial_values.append(float(result.fun))
        initial_solutions.append(np.asarray(result.x))
        cut, rhs = _optimality_cut(model, idx, sub, result, boundary)
        cuts.append(cut); cut_rhs.append(rhs)
    upper_bound = float(model.objective[:boundary_variables] @ boundary + sum(initial_values))
    best_boundary = boundary.copy()
    best_subs = initial_solutions
    best_upper = upper_bound
    final_lower = float("-inf")
    solve_start = perf_counter()

    for iteration in range(1, max_iterations + 1):
        a_ub = sp.vstack([model.base_a_ub, *cuts], format="csr")
        b_ub = np.r_[model.base_b_ub, np.asarray(cut_rhs)]
        master, _ = _linprog(model.objective, A_ub=a_ub, b_ub=b_ub,
                             A_eq=model.a_eq, b_eq=model.b_eq)
        if not master.success or master.x is None:
            raise RuntimeError(f"LP+BD master failed: {master.message}")
        boundary = np.asarray(master.x[:boundary_variables])
        theta = np.asarray(master.x[boundary_variables:])
        values: list[float] = []
        solutions: list[np.ndarray] = []
        feasible = True
        added = 0
        for idx, sub in enumerate(model.subproblems):
            result = _solve_subproblem(sub, boundary)
            if result.success and result.x is not None:
                values.append(float(result.fun)); solutions.append(np.asarray(result.x))
                if theta[idx] < result.fun - 1e-7:
                    cut, rhs = _optimality_cut(model, idx, sub, result, boundary)
                    cuts.append(cut); cut_rhs.append(rhs); added += 1
            else:
                feasible = False
                phase = _solve_phase_one(sub, boundary)
                if not phase.success:
                    raise RuntimeError(f"LP+BD phase-I failed: {phase.message}")
                cut, rhs = _feasibility_cut(model, sub, phase, boundary)
                cuts.append(cut); cut_rhs.append(rhs); added += 1
        if feasible:
            candidate = float(model.objective[:boundary_variables] @ boundary + sum(values))
            if candidate < upper_bound:
                upper_bound = candidate
                best_boundary = boundary.copy(); best_subs = solutions; best_upper = candidate
        final_lower = float(master.fun)
        gap = upper_bound - final_lower
        history.append({
            "iteration": float(iteration), "lower_bound": final_lower,
            "upper_bound": upper_bound, "absolute_gap": gap,
            "cuts": float(len(cuts)), "new_cuts": float(added),
        })
        if gap <= absolute_gap:
            break
        if added == 0:
            raise RuntimeError("LP+BD stalled before retained gap")
    else:
        raise RuntimeError("LP+BD exceeded iteration limit")

    solve_seconds = perf_counter() - solve_start
    probabilities = np.zeros((len(benchmark.points), outputs))
    probabilities[list(model.boundary_nodes)] = best_boundary.reshape(len(model.boundary_nodes), outputs)
    for sub, solution in zip(model.subproblems, best_subs):
        probabilities[list(sub.internal_nodes)] = solution.reshape(len(sub.internal_nodes), outputs)
    uniform_mix = 1e-6
    probabilities = (1.0 - uniform_mix) * probabilities + uniform_mix / outputs
    audit = node_privacy_audit(probabilities, epsilon)
    if not math.isfinite(audit):
        raise RuntimeError(f"LP+BD privacy screening failed: {node_privacy_audit(probabilities, None)}")
    utility = base.utility(benchmark.prior, benchmark.loss, probabilities)
    repair_delta = utility - best_upper
    repaired_gap = utility - final_lower
    if abs(repair_delta) > 1e-4 or repaired_gap > absolute_gap + 1e-4:
        raise RuntimeError(f"LP+BD reconstruction/gap mismatch: delta={repair_delta}, gap={repaired_gap}")
    return {
        "benchmark": benchmark.name,
        "metric_p": 1,
        "epsilon": float(epsilon),
        "method": "LP+BD-port",
        "utility": utility,
        "assembly_seconds": assembly_seconds,
        "solve_seconds": solve_seconds,
        "total_seconds": assembly_seconds + solve_seconds,
        "variables": int(len(model.objective)),
        "inequalities": int(model.base_a_ub.shape[0] + len(cuts)),
        "equalities": int(model.a_eq.shape[0]),
        "nonzeros_ub": int(model.base_a_ub.nnz + sum(c.nnz for c in cuts)),
        "solver_success": True,
        "solver_status": 0,
        "solver_message": "independent Benders port reached retained absolute gap",
        "iterations": int(history[-1]["iteration"]),
        "epsilon_audit": audit,
        "benders_lower_bound": final_lower,
        "benders_upper_bound": utility,
        "benders_pre_repair_upper_bound": best_upper,
        "benders_uniform_mix": uniform_mix,
        "benders_repair_utility_delta": repair_delta,
        "benders_absolute_gap": repaired_gap,
        "benders_cut_count": int(len(cuts)),
        "boundary_nodes": int(len(model.boundary_nodes)),
        "subproblems": int(len(model.subproblems)),
        "active_outputs": base.active_output_count(probabilities),
        "port_scope": "independent two-stage Benders port with deterministic 2x2 partition; not official MATLAB/k-m-DV",
    }, probabilities, history
