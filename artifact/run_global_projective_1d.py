#!/usr/bin/env python3
"""Globally bounded matched comparison of P1 and projective mechanisms.

Both representation classes use the same domain, anchors, target privacy
budget, empirical prior, output alphabet, loss, and deployed interpolation.
CFEM is solved as an exact LP.  For two outputs, normalized geometric
interpolation is p(x)=sigmoid(s(x)) with piecewise-affine log odds s.  Unlike a
coordinate-budget sufficient condition, this script enforces the *exact* mDP
constraints for both normalized probabilities at both endpoints of every
segment.  A deterministic interval branch-and-bound algorithm combines:

  * interval infeasibility tests for the exact privacy constraints;
  * monotonicity and global-curvature objective lower bounds;
  * feasible SLSQP points used only as upper bounds; and
  * analytic common-shift tail bounds.

The resulting interval is a global certificate for the projective class up to
ABS_TOL; no local optimizer is used as a lower bound.
"""
from __future__ import annotations

import heapq
import json
import math
import os
from fractions import Fraction
from pathlib import Path
from time import perf_counter

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import mpmath as mp
import numpy as np
import pandas as pd
from scipy.optimize import linprog, minimize

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
MECH = HERE / "mechanisms"
CERTS = HERE / "certificates" / "global_projective"
RESULTS.mkdir(exist_ok=True)
MECH.mkdir(exist_ok=True)
CERTS.mkdir(parents=True, exist_ok=True)

ANCHORS = 3
POINTS = 201
EPSILONS = (0.5, 1.0, 2.0, 4.0)
TASKS = ("endpoint_distance", "periodic_service_3")
ABS_TOL = 5e-5
ROUNDING_RESERVE = 1e-8
MAX_NODES = 750_000
SEED = 20270317
BOUND_GUARD = 1e-10
FEASIBILITY_SHRINK = 1e-9


def sigmoid(x: np.ndarray | float):
    x = np.asarray(x, dtype=float)
    return np.exp(-np.logaddexp(0.0, -x))


def benchmark(task: str):
    x = np.linspace(0.0, 1.0, POINTS)
    weights = np.full_like(x, 1.0 / len(x))
    if task == "endpoint_distance":
        loss = np.column_stack((x, 1.0 - x))
    elif task == "periodic_service_3":
        # A bounded binary-service stress test with three complete preference
        # periods.  It is included alongside the monotone distance task so the
        # comparison does not silently assume one favorable objective shape.
        delta = np.cos(6.0 * np.pi * x)
        loss = np.column_stack(((1.0 + delta) / 2.0, (1.0 - delta) / 2.0))
    else:
        raise ValueError(task)
    return x, weights, loss


def interpolation_map(x: np.ndarray, anchors: int = ANCHORS):
    h = 1.0 / (anchors - 1)
    ids = np.minimum(np.floor(x / h).astype(int), anchors - 2)
    t = x / h - ids
    return h, ids, t


def solve_cfem(x: np.ndarray, weights: np.ndarray, loss: np.ndarray, epsilon: float):
    m = ANCHORS
    h, ids, t = interpolation_map(x, m)
    delta_loss = loss[:, 0] - loss[:, 1]
    c = np.zeros(m)
    np.add.at(c, ids, weights * delta_loss * (1.0 - t))
    np.add.at(c, ids + 1, weights * delta_loss * t)
    rows: list[np.ndarray] = []
    rhs: list[float] = []
    # p is the first-output probability and 1-p the second.  Enforce both
    # relative-gradient inequalities at both endpoints of each interval.
    for i in range(m - 1):
        for sign in (-1.0, 1.0):
            for r in (i, i + 1):
                row = np.zeros(m)
                row[i + 1] += sign / h
                row[i] -= sign / h
                row[r] -= epsilon
                rows.append(row)
                rhs.append(0.0)

                row = np.zeros(m)
                row[i + 1] -= sign / h
                row[i] += sign / h
                row[r] += epsilon
                rows.append(row)
                rhs.append(epsilon)
    A_ub = np.asarray(rows)
    b_ub = np.asarray(rhs)
    res = linprog(c, A_ub=A_ub, b_ub=b_ub, bounds=[(0.0, 1.0)] * m, method="highs")
    if not res.success:
        raise RuntimeError(res.message)
    p = np.asarray(res.x)
    deployed = (1.0 - t) * p[ids] + t * p[ids + 1]
    objective = float(np.sum(weights * (loss[:, 0] * deployed + loss[:, 1] * (1.0 - deployed))))
    return objective, p, float(np.max(A_ub @ p - b_ub))


def projective_problem(x: np.ndarray, weights: np.ndarray, loss: np.ndarray, epsilon: float):
    m = ANCHORS
    h, ids, t = interpolation_map(x, m)
    coefficients = weights * (loss[:, 0] - loss[:, 1])
    constant = float(np.sum(weights * loss[:, 1]))

    # v=[a,d0,...], s_i=a+sum_{r<i}d_r.  All coefficients in A and S are
    # nonnegative, simplifying interval propagation.
    A = np.zeros((len(x), m))
    A[:, 0] = 1.0
    for j, (i, tt) in enumerate(zip(ids, t)):
        if i:
            A[j, 1 : 1 + i] = 1.0
        A[j, 1 + i] = tt
    S = np.tril(np.ones((m, m)))

    def objective(v: np.ndarray) -> float:
        return constant + float(np.sum(coefficients * sigmoid(A @ v)))

    def privacy_slacks(v: np.ndarray) -> np.ndarray:
        anchors = S @ v
        out: list[float] = []
        # On a segment, s' is constant and p is monotone.  Hence both
        # |(log p)'|=|s'|(1-p) and |(log(1-p))'|=|s'|p attain their maxima at
        # an endpoint.  These smooth signed inequalities are therefore exact.
        for i in range(m - 1):
            d = v[1 + i]
            for endpoint in (anchors[i], anchors[i + 1]):
                p = float(sigmoid(endpoint))
                out.extend(
                    (
                        epsilon * h - d * p,
                        epsilon * h + d * p,
                        epsilon * h - d * (1.0 - p),
                        epsilon * h + d * (1.0 - p),
                    )
                )
        return np.asarray(out)

    return h, A, S, coefficients, constant, objective, privacy_slacks


def solve_projective_global(
    x: np.ndarray,
    weights: np.ndarray,
    loss: np.ndarray,
    epsilon: float,
    abs_tol: float = ABS_TOL,
):
    h, A, S, coefficients, constant, objective, privacy_slacks = projective_problem(
        x, weights, loss, epsilon
    )
    m = ANCHORS

    # Exact privacy implies |d_i| <= 2 epsilon h because max(p,1-p)>=1/2.
    # The common shift is unbounded; a finite root box plus analytic tails
    # covers the full parameter space.
    B = max(10.0, 2.0 * epsilon + 8.0)
    lower = np.r_[-B, np.full(m - 1, -2.0 * epsilon * h)]
    upper = np.r_[B, np.full(m - 1, 2.0 * epsilon * h)]
    root_width = upper - lower

    # A uniform spectral bound for the objective Hessian. Since
    # max |sigmoid''|=1/(6 sqrt(3)), H is bounded in operator norm by the PSD
    # matrix below. A deliberately large downward guard absorbs binary64
    # evaluation error; the archived tree is checked independently.
    max_sigmoid_second = 1.0 / (6.0 * math.sqrt(3.0))
    hessian_abs = A.T @ ((np.abs(coefficients) * max_sigmoid_second)[:, None] * A)
    hessian_norm_bound = float(np.linalg.eigvalsh(hessian_abs)[-1])

    def objective_lower(lo: np.ndarray, hi: np.ndarray) -> float:
        s_lo = A @ lo
        s_hi = A @ hi
        monotone = constant + float(
            np.sum(
                np.where(
                    coefficients >= 0.0,
                    coefficients * sigmoid(s_lo),
                    coefficients * sigmoid(s_hi),
                )
            )
        )
        center = 0.5 * (lo + hi)
        radius = 0.5 * (hi - lo)
        z = A @ center
        p = sigmoid(z)
        value = constant + float(np.sum(coefficients * p))
        gradient = A.T @ (coefficients * p * (1.0 - p))
        taylor = (
            value
            - float(np.sum(np.abs(gradient) * radius))
            - 0.5 * hessian_norm_bound * float(radius @ radius)
        )
        # ROUNDING_RESERVE dominates the documented binary64 accumulation
        # error bound; shifting downward preserves lower-bound direction.
        return max(monotone, taylor) - BOUND_GUARD - ROUNDING_RESERVE

    def min_abs_interval(lo: float, hi: float) -> float:
        return 0.0 if lo <= 0.0 <= hi else min(abs(lo), abs(hi))

    def box_proven_infeasible(lo: np.ndarray, hi: np.ndarray) -> bool:
        s_lo = S @ lo
        s_hi = S @ hi
        for i in range(m - 1):
            min_abs_d = min_abs_interval(lo[1 + i], hi[1 + i])
            min_max_abs_s = max(
                min_abs_interval(s_lo[i], s_hi[i]),
                min_abs_interval(s_lo[i + 1], s_hi[i + 1]),
            )
            # Exact segment condition is |d| sigmoid(max endpoint |s|)) <= eps h.
            if min_abs_d * float(sigmoid(min_max_abs_s)) > epsilon * h + BOUND_GUARD + ROUNDING_RESERVE:
                return True
        return False

    def mp_float(value: float) -> mp.mpf:
        f = Fraction.from_float(float(value))
        return mp.mpf(f.numerator) / f.denominator

    def high_precision_privacy_slack(v: np.ndarray) -> mp.mpf:
        mp.mp.dps = 100
        vv = [mp_float(z) for z in v]
        anchor_values = [sum(vv[: i + 1], mp.mpf("0")) for i in range(m)]
        target = mp.mpf(str(epsilon)) * mp_float(h)
        worst = mp.inf
        for i in range(m - 1):
            d = vv[1 + i]
            for endpoint in (anchor_values[i], anchor_values[i + 1]):
                p_value = 1 / (1 + mp.exp(-endpoint))
                worst = min(
                    worst,
                    target - abs(d) * p_value,
                    target - abs(d) * (1 - p_value),
                )
        return worst

    def strict_candidate(v: np.ndarray) -> np.ndarray:
        # Scaling all logits by lambda in [0,1] scales |d| by lambda and cannot
        # increase sigmoid(|s|), so every privacy left-hand side weakly falls.
        anchors = S @ v
        maximum_ratio = 0.0
        for i in range(m - 1):
            d = abs(float(v[1 + i]))
            for endpoint in (anchors[i], anchors[i + 1]):
                p_value = float(sigmoid(endpoint))
                maximum_ratio = max(
                    maximum_ratio,
                    d * p_value / (epsilon * h),
                    d * (1.0 - p_value) / (epsilon * h),
                )
        scale = min(1.0, 1.0 / max(maximum_ratio, 1.0)) * (1.0 - FEASIBILITY_SHRINK)
        repaired = np.asarray(v, dtype=float) * scale
        # The high-precision check is normative for the archived incumbent.
        while high_precision_privacy_slack(repaired) < 0:
            repaired *= 1.0 - 10.0 * FEASIBILITY_SHRINK
        return repaired

    def high_precision_objective_upper(v: np.ndarray) -> tuple[float, str]:
        mp.mp.dps = 100
        total = mp_float(constant)
        for j in range(len(coefficients)):
            z = sum(mp_float(A[j, r]) * mp_float(v[r]) for r in range(m))
            total += mp_float(coefficients[j]) / (1 + mp.exp(-z))
        upper_value = float(total)
        while mp.mpf(upper_value) < total:
            upper_value = float(np.nextafter(upper_value, math.inf))
        upper_value = float(np.nextafter(upper_value, math.inf))
        return upper_value, mp.nstr(total, 80)

    # Multiple deterministic starts provide feasible incumbents. SLSQP is
    # never used as a lower certificate.
    incumbent = math.inf
    incumbent_v: np.ndarray | None = None
    incumbent_exact_decimal = ""
    bounds = list(zip(lower, upper))
    rng = np.random.default_rng(SEED)
    starts = [
        np.zeros(m),
        np.r_[2.0 * epsilon, np.full(m - 1, -epsilon)],
        np.r_[-2.0 * epsilon, np.full(m - 1, epsilon)],
        np.r_[0.0, epsilon, -epsilon],
        np.r_[0.0, -epsilon, epsilon],
    ]
    starts.extend(
        np.r_[rng.uniform(-4.0, 4.0), rng.uniform(-epsilon, epsilon, m - 1)]
        for _ in range(20)
    )
    for start in starts:
        local = minimize(
            objective,
            np.clip(start, lower, upper),
            method="SLSQP",
            bounds=bounds,
            constraints={"type": "ineq", "fun": privacy_slacks},
            options={"ftol": 1e-14, "maxiter": 3000, "disp": False},
        )
        if local.success:
            candidate = strict_candidate(np.asarray(local.x))
            candidate_float = objective(candidate)
            if candidate_float < incumbent:
                candidate_upper, candidate_decimal = high_precision_objective_upper(candidate)
                if candidate_upper < incumbent:
                    incumbent = candidate_upper
                    incumbent_v = candidate
                    incumbent_exact_decimal = candidate_decimal
    if incumbent_v is None:
        raise RuntimeError("failed to find a feasible projective incumbent")

    # Across [0,1], the relative shape varies by at most sum |d_i| <= 2 eps.
    # The termwise limits below are valid over both unbounded common-shift tails.
    shape_bound = 2.0 * epsilon

    def tail_bounds(box_B: float):
        plus = constant + float(
            np.sum(
                np.where(
                    coefficients >= 0.0,
                    coefficients * sigmoid(box_B - shape_bound),
                    coefficients,
                )
            )
        ) - BOUND_GUARD - ROUNDING_RESERVE
        minus = constant + float(
            np.sum(
                np.where(
                    coefficients >= 0.0,
                    0.0,
                    coefficients * sigmoid(-box_B + shape_bound),
                )
            )
        ) - BOUND_GUARD - ROUNDING_RESERVE
        return plus, minus

    plus_tail, minus_tail = tail_bounds(B)
    while min(plus_tail, minus_tail) <= incumbent:
        B *= 1.5
        if B > 100.0:
            raise RuntimeError("could not separate common-shift tails from incumbent")
        lower[0] = -B
        upper[0] = B
        root_width = upper - lower
        bounds = list(zip(lower, upper))
        plus_tail, minus_tail = tail_bounds(B)

    # Store a complete binary partition tree. Leaves are either certified
    # infeasible, objective-pruned, or terminal boxes. The separate checker
    # verifies coverage and every leaf condition.
    nodes: dict[int, dict[str, object]] = {}

    def add_node(node_id: int, parent: int, lo: np.ndarray, hi: np.ndarray, lb: float):
        nodes[node_id] = {
            "parent": parent,
            "lo": lo.copy(),
            "hi": hi.copy(),
            "lower": float(lb),
            "status": "active",
            "split_dim": -1,
            "split_mid": math.nan,
            "left": -1,
            "right": -1,
        }

    root_lb = objective_lower(lower, upper)
    add_node(0, -1, lower, upper, root_lb)
    queue: list[tuple[float, int, np.ndarray, np.ndarray]] = [
        (root_lb, 0, lower.copy(), upper.copy())
    ]
    uid = 1
    processed_nodes = 0
    termination_lower: float | None = None
    start_time = perf_counter()
    while queue and processed_nodes < MAX_NODES:
        lb, node_id, lo, hi = heapq.heappop(queue)
        certified_lower = min(lb, plus_tail, minus_tail)
        if incumbent - certified_lower <= abs_tol:
            nodes[node_id]["status"] = "terminal"
            termination_lower = certified_lower
            break
        processed_nodes += 1
        dim = int(np.argmax((hi - lo) / root_width))
        midpoint = 0.5 * (lo[dim] + hi[dim])
        nodes[node_id]["status"] = "split"
        nodes[node_id]["split_dim"] = dim
        nodes[node_id]["split_mid"] = midpoint
        child_ids = []
        for left_side in (True, False):
            child_lo = lo.copy()
            child_hi = hi.copy()
            if left_side:
                child_hi[dim] = midpoint
            else:
                child_lo[dim] = midpoint
            child_lb = objective_lower(child_lo, child_hi)
            child_id = uid
            uid += 1
            child_ids.append(child_id)
            add_node(child_id, node_id, child_lo, child_hi, child_lb)
            if box_proven_infeasible(child_lo, child_hi):
                nodes[child_id]["status"] = "infeasible"
                continue
            if child_lb >= incumbent:
                nodes[child_id]["status"] = "objective_pruned"
                continue
            center = 0.5 * (child_lo + child_hi)
            if float(np.min(privacy_slacks(center))) >= -1e-10:
                candidate = strict_candidate(center)
                candidate_float = objective(candidate)
                if candidate_float < incumbent:
                    candidate_upper, candidate_decimal = high_precision_objective_upper(candidate)
                    if candidate_upper < incumbent:
                        incumbent = candidate_upper
                        incumbent_v = candidate
                        incumbent_exact_decimal = candidate_decimal
            heapq.heappush(queue, (child_lb, child_id, child_lo, child_hi))
        nodes[node_id]["left"], nodes[node_id]["right"] = child_ids

    if processed_nodes >= MAX_NODES:
        best_lb = min(queue[0][0], plus_tail, minus_tail) if queue else incumbent
        raise RuntimeError(f"branch-and-bound node limit reached; gap={incumbent-best_lb}")

    # Mark every still-queued box as a terminal leaf. If the loop broke on a
    # popped node, retain that node's lower bound; omitting it would overstate
    # the global lower endpoint.
    for _, queued_id, _, _ in queue:
        nodes[queued_id]["status"] = "terminal"
    if termination_lower is not None:
        certified_lower = termination_lower
    elif queue:
        certified_lower = min(queue[0][0], plus_tail, minus_tail)
    else:
        certified_lower = min(incumbent, plus_tail, minus_tail)
    gap = max(0.0, incumbent - certified_lower)
    if gap > abs_tol * 1.001:
        raise RuntimeError((gap, abs_tol))

    v = np.asarray(incumbent_v)
    anchor_logits = S @ v
    ordered_ids = sorted(nodes)
    status_codes = {"split": 0, "infeasible": 1, "objective_pruned": 2, "terminal": 3}
    tree = {
        "node_id": np.asarray(ordered_ids, dtype=np.int64),
        "parent": np.asarray([nodes[i]["parent"] for i in ordered_ids], dtype=np.int64),
        "lo": np.asarray([nodes[i]["lo"] for i in ordered_ids], dtype=np.float64),
        "hi": np.asarray([nodes[i]["hi"] for i in ordered_ids], dtype=np.float64),
        "lower": np.asarray([nodes[i]["lower"] for i in ordered_ids], dtype=np.float64),
        "status": np.asarray([status_codes[str(nodes[i]["status"])] for i in ordered_ids], dtype=np.int8),
        "split_dim": np.asarray([nodes[i]["split_dim"] for i in ordered_ids], dtype=np.int8),
        "split_mid": np.asarray([nodes[i]["split_mid"] for i in ordered_ids], dtype=np.float64),
        "left": np.asarray([nodes[i]["left"] for i in ordered_ids], dtype=np.int64),
        "right": np.asarray([nodes[i]["right"] for i in ordered_ids], dtype=np.int64),
    }
    return {
        "objective_upper": incumbent,
        "objective_exact_decimal": incumbent_exact_decimal,
        "objective_lower": certified_lower,
        "absolute_certificate_gap": gap,
        "relative_certificate_gap": gap / max(abs(incumbent), 1e-15),
        "nodes": processed_nodes,
        "tree_nodes": len(nodes),
        "remaining_boxes": int(np.sum(tree["status"] == 3)),
        "seconds": perf_counter() - start_time,
        "tail_lower_plus": plus_tail,
        "tail_lower_minus": minus_tail,
        "shift_box_B": B,
        "anchor_logits": anchor_logits,
        "increments": v[1:],
        "minimum_privacy_slack": float(np.min(privacy_slacks(v))),
        "high_precision_minimum_privacy_slack": mp.nstr(high_precision_privacy_slack(v), 80),
        "hessian_norm_bound": hessian_norm_bound,
        "bound_guard": BOUND_GUARD,
        "feasibility_shrink": FEASIBILITY_SHRINK,
        "tree": tree,
        "incumbent_v": v,
        "root_lower": lower.copy(),
        "root_upper": upper.copy(),
    }

def main():
    rows = []
    archives: dict[str, np.ndarray] = {}
    for task in TASKS:
        x, weights, loss = benchmark(task)
        archives[f"{task}_x"] = x
        archives[f"{task}_weights"] = weights
        archives[f"{task}_loss"] = loss
        for epsilon in EPSILONS:
            print(f"[global-projective] task={task} eps={epsilon}", flush=True)
            cfem_obj, p, cfem_resid = solve_cfem(x, weights, loss, epsilon)
            cert = solve_projective_global(x, weights, loss, epsilon)
            cert_path = CERTS / f"{task}_eps{epsilon:.1f}_projective_global_v1.npz"
            np.savez_compressed(
                cert_path,
                schema_version=np.asarray("cfem-projective-global-certificate-v1"),
                task=np.asarray(task), epsilon_decimal=np.asarray(str(epsilon)),
                x=x, weights=weights, loss=loss, incumbent_v=cert["incumbent_v"],
                objective_upper=np.asarray(cert["objective_upper"]),
                objective_exact_decimal=np.asarray(cert["objective_exact_decimal"]),
                objective_lower=np.asarray(cert["objective_lower"]),
                tail_lower_plus=np.asarray(cert["tail_lower_plus"]),
                tail_lower_minus=np.asarray(cert["tail_lower_minus"]),
                shift_box_B=np.asarray(cert["shift_box_B"]),
                root_lower=cert["root_lower"], root_upper=cert["root_upper"],
                bound_guard=np.asarray(cert["bound_guard"]),
                rounding_reserve=np.asarray(ROUNDING_RESERVE),
                feasibility_shrink=np.asarray(cert["feasibility_shrink"]),
                high_precision_minimum_privacy_slack=np.asarray(cert["high_precision_minimum_privacy_slack"]),
                **{f"tree_{key}": value for key, value in cert["tree"].items()},
            )
            proj_upper = cert["objective_upper"]
            proj_lower = cert["objective_lower"]
            if cfem_obj < proj_lower:
                winner = "CFEM"
            elif proj_upper < cfem_obj:
                winner = "Projective"
            else:
                winner = "Unresolved"
            rows.append(
                {
                    "task": task,
                    "epsilon": epsilon,
                    "anchors": ANCHORS,
                    "outputs": 2,
                    "points": POINTS,
                    "cfem_objective": cfem_obj,
                    "projective_objective_upper": proj_upper,
                    "projective_objective_lower": proj_lower,
                    "projective_certificate_gap": cert["absolute_certificate_gap"],
                    "projective_relative_certificate_gap": cert["relative_certificate_gap"],
                    "projective_minus_cfem_pct": (proj_upper / cfem_obj - 1.0) * 100.0,
                    "winner": winner,
                    "cfem_anchor_p0": json.dumps(p.tolist()),
                    "projective_anchor_logits": json.dumps(cert["anchor_logits"].tolist()),
                    "cfem_max_lp_residual": cfem_resid,
                    "projective_min_privacy_slack": cert["minimum_privacy_slack"],
                    "projective_high_precision_min_privacy_slack": cert["high_precision_minimum_privacy_slack"],
                    "projective_objective_exact_decimal": cert["objective_exact_decimal"],
                    "projective_nodes": cert["nodes"],
                    "projective_tree_nodes": cert["tree_nodes"],
                    "rounding_reserve": ROUNDING_RESERVE,
                    "projective_seconds": cert["seconds"],
                    "tail_lower_plus": cert["tail_lower_plus"],
                    "tail_lower_minus": cert["tail_lower_minus"],
                    "bound_guard": cert["bound_guard"],
                    "certificate_file": str(cert_path.relative_to(HERE)),
                    "notes": (
                        "matched anchors, epsilon, prior, outputs, loss, and deployed interpolants; "
                        "exact normalized-projective mDP constraints; global interval certificate with explicit roundoff reserve"
                    ),
                }
            )
    frame = pd.DataFrame(rows)
    frame.to_csv(RESULTS / "revision_global_projective_1d.csv", index=False)
    np.savez_compressed(
        MECH / "global_projective_1d_inputs.npz",
        schema=np.asarray("cfem-global-projective-inputs-v2"),
        tasks=np.asarray(TASKS),
        epsilons=np.asarray(EPSILONS),
        **archives,
    )
    print(frame.to_string(index=False))


if __name__ == "__main__":
    main()
