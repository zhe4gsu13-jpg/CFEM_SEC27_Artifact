#!/usr/bin/env python3
"""Independent structural checker for global normalized-projective certificates.

The checker does not call the branch-and-bound solver. It reconstructs the
benchmark, validates the complete binary partition tree, recomputes every
terminal/objective lower bound with the archived downward guard, verifies every
infeasibility leaf, checks the unbounded common-shift tails, and evaluates the
incumbent privacy constraints and objective at 100 decimal digits.
"""
from __future__ import annotations

import argparse
import math
from fractions import Fraction
from pathlib import Path

import mpmath as mp
import numpy as np
import pandas as pd
from scipy.optimize import linprog

HERE = Path(__file__).resolve().parent
CERTS = HERE / "certificates" / "global_projective"
RESULTS = HERE / "results"
ANCHORS = 3
POINTS = 201
ABS_TOL = 5e-5


def scalar(data, key: str):
    value = np.asarray(data[key])
    if value.ndim != 0:
        raise RuntimeError(f"{key} must be scalar")
    return value.item()


def sigmoid(x):
    x = np.asarray(x, dtype=float)
    return np.exp(-np.logaddexp(0.0, -x))


def benchmark(task: str):
    x = np.linspace(0.0, 1.0, POINTS)
    weights = np.full_like(x, 1.0 / len(x))
    if task == "endpoint_distance":
        loss = np.column_stack((x, 1.0 - x))
    elif task == "periodic_service_3":
        delta = np.cos(6.0 * np.pi * x)
        loss = np.column_stack(((1.0 + delta) / 2.0, (1.0 - delta) / 2.0))
    else:
        raise RuntimeError(f"unknown task {task}")
    return x, weights, loss


def matrices(x: np.ndarray, weights: np.ndarray, loss: np.ndarray):
    h = 1.0 / (ANCHORS - 1)
    ids = np.minimum(np.floor(x / h).astype(int), ANCHORS - 2)
    t = x / h - ids
    coefficients = weights * (loss[:, 0] - loss[:, 1])
    constant = float(np.sum(weights * loss[:, 1]))
    A = np.zeros((len(x), ANCHORS))
    A[:, 0] = 1.0
    for j, (i, tt) in enumerate(zip(ids, t)):
        if i:
            A[j, 1 : 1 + i] = 1.0
        A[j, 1 + i] = tt
    S = np.tril(np.ones((ANCHORS, ANCHORS)))
    return h, A, S, coefficients, constant




def solve_cfem_reference(x: np.ndarray, weights: np.ndarray, loss: np.ndarray, epsilon: float) -> tuple[float, np.ndarray, float]:
    """Independently assemble and solve the matched three-anchor CFEM LP."""
    h = 1.0 / (ANCHORS - 1)
    ids = np.minimum(np.floor(x / h).astype(int), ANCHORS - 2)
    t = x / h - ids
    delta_loss = loss[:, 0] - loss[:, 1]
    c = np.zeros(ANCHORS, dtype=float)
    np.add.at(c, ids, weights * delta_loss * (1.0 - t))
    np.add.at(c, ids + 1, weights * delta_loss * t)

    rows: list[np.ndarray] = []
    rhs: list[float] = []
    for i in range(ANCHORS - 1):
        for sign in (-1.0, 1.0):
            for r in (i, i + 1):
                # First output p.
                row = np.zeros(ANCHORS, dtype=float)
                row[i + 1] += sign / h
                row[i] -= sign / h
                row[r] -= epsilon
                rows.append(row)
                rhs.append(0.0)

                # Second output 1-p.
                row = np.zeros(ANCHORS, dtype=float)
                row[i + 1] -= sign / h
                row[i] += sign / h
                row[r] += epsilon
                rows.append(row)
                rhs.append(epsilon)

    A_ub = np.asarray(rows, dtype=float)
    b_ub = np.asarray(rhs, dtype=float)
    result = linprog(c, A_ub=A_ub, b_ub=b_ub, bounds=[(0.0, 1.0)] * ANCHORS, method="highs")
    if not result.success:
        raise RuntimeError(f"independent CFEM LP failed: {result.message}")
    anchor_p = np.asarray(result.x, dtype=float)
    deployed = (1.0 - t) * anchor_p[ids] + t * anchor_p[ids + 1]
    objective = float(np.sum(weights * (loss[:, 0] * deployed + loss[:, 1] * (1.0 - deployed))))
    residual = float(np.max(A_ub @ anchor_p - b_ub))
    return objective, anchor_p, residual


def mp_float(value: float) -> mp.mpf:
    f = Fraction.from_float(float(value))
    return mp.mpf(f.numerator) / f.denominator


def verify(path: Path) -> dict[str, object]:
    # Parse archived decimal strings only after raising precision.  mpmath
    # otherwise rounds them at its default precision before the 100-digit
    # incumbent checks below.
    mp.mp.dps = 100
    with np.load(path, allow_pickle=False) as data:
        if str(scalar(data, "schema_version")) != "cfem-projective-global-certificate-v1":
            raise RuntimeError("wrong certificate schema")
        task = str(scalar(data, "task"))
        epsilon_s = str(scalar(data, "epsilon_decimal"))
        epsilon = float(epsilon_s)
        x = np.asarray(data["x"], dtype=np.float64)
        weights = np.asarray(data["weights"], dtype=np.float64)
        loss = np.asarray(data["loss"], dtype=np.float64)
        incumbent_v = np.asarray(data["incumbent_v"], dtype=np.float64)
        upper = float(scalar(data, "objective_upper"))
        exact_decimal = str(scalar(data, "objective_exact_decimal"))
        lower = float(scalar(data, "objective_lower"))
        tail_plus_stored = float(scalar(data, "tail_lower_plus"))
        tail_minus_stored = float(scalar(data, "tail_lower_minus"))
        B = float(scalar(data, "shift_box_B"))
        root_lower = np.asarray(data["root_lower"], dtype=np.float64)
        root_upper = np.asarray(data["root_upper"], dtype=np.float64)
        guard = float(scalar(data, "bound_guard"))
        reserve = float(scalar(data, "rounding_reserve"))
        hp_slack_stored = mp.mpf(str(scalar(data, "high_precision_minimum_privacy_slack")))
        node_id = np.asarray(data["tree_node_id"], dtype=np.int64)
        parent = np.asarray(data["tree_parent"], dtype=np.int64)
        lo = np.asarray(data["tree_lo"], dtype=np.float64)
        hi = np.asarray(data["tree_hi"], dtype=np.float64)
        stored_lb = np.asarray(data["tree_lower"], dtype=np.float64)
        status = np.asarray(data["tree_status"], dtype=np.int8)
        split_dim = np.asarray(data["tree_split_dim"], dtype=np.int8)
        split_mid = np.asarray(data["tree_split_mid"], dtype=np.float64)
        left = np.asarray(data["tree_left"], dtype=np.int64)
        right = np.asarray(data["tree_right"], dtype=np.int64)

    expected_x, expected_weights, expected_loss = benchmark(task)
    if not (np.array_equal(x, expected_x) and np.array_equal(weights, expected_weights) and np.array_equal(loss, expected_loss)):
        raise RuntimeError("certificate benchmark inputs differ from the declared task")
    h, A, S, coefficients, constant = matrices(x, weights, loss)
    headline = pd.read_csv(RESULTS / "revision_global_projective_1d.csv")
    matched = headline[(headline["task"] == task) & (np.isclose(headline["epsilon"], epsilon, atol=0.0, rtol=0.0))]
    if len(matched) != 1:
        raise RuntimeError("missing or duplicate matched headline row")
    headline_row = matched.iloc[0]
    cfem_objective, cfem_anchor_p, cfem_residual = solve_cfem_reference(x, weights, loss, epsilon)
    cfem_error = abs(cfem_objective - float(headline_row["cfem_objective"]))
    if cfem_error > 2e-12 or cfem_residual > 2e-10:
        raise RuntimeError("independent CFEM LP reconstruction disagrees with the headline value")
    if incumbent_v.shape != (ANCHORS,) or root_lower.shape != (ANCHORS,) or root_upper.shape != (ANCHORS,):
        raise RuntimeError("parameter dimension mismatch")

    max_sigmoid_second = 1.0 / (6.0 * math.sqrt(3.0))
    hessian_abs = A.T @ ((np.abs(coefficients) * max_sigmoid_second)[:, None] * A)
    hessian_norm_bound = float(np.linalg.eigvalsh(hessian_abs)[-1])

    def objective_lower(box_lo: np.ndarray, box_hi: np.ndarray) -> float:
        s_lo = A @ box_lo
        s_hi = A @ box_hi
        monotone = constant + float(np.sum(np.where(
            coefficients >= 0.0,
            coefficients * sigmoid(s_lo),
            coefficients * sigmoid(s_hi),
        )))
        center = 0.5 * (box_lo + box_hi)
        radius = 0.5 * (box_hi - box_lo)
        p = sigmoid(A @ center)
        value = constant + float(np.sum(coefficients * p))
        gradient = A.T @ (coefficients * p * (1.0 - p))
        taylor = value - float(np.sum(np.abs(gradient) * radius)) \
            - 0.5 * hessian_norm_bound * float(radius @ radius)
        return max(monotone, taylor) - guard - reserve

    def min_abs_interval(a: float, b: float) -> float:
        return 0.0 if a <= 0.0 <= b else min(abs(a), abs(b))

    def proven_infeasible(box_lo: np.ndarray, box_hi: np.ndarray) -> bool:
        s_lo = S @ box_lo
        s_hi = S @ box_hi
        for i in range(ANCHORS - 1):
            min_abs_d = min_abs_interval(box_lo[1 + i], box_hi[1 + i])
            min_max_abs_s = max(
                min_abs_interval(s_lo[i], s_hi[i]),
                min_abs_interval(s_lo[i + 1], s_hi[i + 1]),
            )
            if min_abs_d * float(sigmoid(min_max_abs_s)) > epsilon * h + guard + reserve:
                return True
        return False

    n = len(node_id)
    arrays = (parent, lo, hi, stored_lb, status, split_dim, split_mid, left, right)
    if not all(len(a) == n for a in arrays) or lo.shape != (n, ANCHORS) or hi.shape != (n, ANCHORS):
        raise RuntimeError("tree array shapes mismatch")
    if not np.array_equal(node_id, np.arange(n, dtype=np.int64)):
        raise RuntimeError("tree node IDs are not canonical")
    if parent[0] != -1 or not np.array_equal(lo[0], root_lower) or not np.array_equal(hi[0], root_upper):
        raise RuntimeError("root mismatch")
    if not np.all(root_lower <= root_upper):
        raise RuntimeError("invalid root bounds")

    seen = set()
    stack = [0]
    feasible_leaf_lowers: list[float] = []
    status_counts = {0: 0, 1: 0, 2: 0, 3: 0}
    max_bound_recompute_error = 0.0
    while stack:
        i = stack.pop()
        if i in seen:
            raise RuntimeError("tree contains a cycle")
        seen.add(i)
        code = int(status[i])
        if code not in status_counts:
            raise RuntimeError("unknown tree status")
        status_counts[code] += 1
        if not np.all(lo[i] <= hi[i]):
            raise RuntimeError("invalid node bounds")
        recomputed = objective_lower(lo[i], hi[i])
        max_bound_recompute_error = max(max_bound_recompute_error, abs(recomputed - stored_lb[i]))
        if abs(recomputed - stored_lb[i]) > 2e-13:
            raise RuntimeError("stored objective lower bound does not reproduce")
        if code == 0:  # split
            d = int(split_dim[i])
            lch, rch = int(left[i]), int(right[i])
            if not (0 <= d < ANCHORS and 0 <= lch < n and 0 <= rch < n and lch != rch):
                raise RuntimeError("invalid split metadata")
            if parent[lch] != i or parent[rch] != i:
                raise RuntimeError("child parent mismatch")
            mid = float(split_mid[i])
            expected_left_lo = lo[i].copy()
            expected_left_hi = hi[i].copy(); expected_left_hi[d] = mid
            expected_right_lo = lo[i].copy(); expected_right_lo[d] = mid
            expected_right_hi = hi[i].copy()
            if not (np.array_equal(lo[lch], expected_left_lo) and np.array_equal(hi[lch], expected_left_hi)
                    and np.array_equal(lo[rch], expected_right_lo) and np.array_equal(hi[rch], expected_right_hi)):
                raise RuntimeError("children do not exactly partition parent")
            stack.extend((rch, lch))
        elif code == 1:  # infeasible
            if not proven_infeasible(lo[i], hi[i]):
                raise RuntimeError("infeasible leaf has no reproducible interval proof")
        else:  # objective-pruned or terminal
            if recomputed + 2e-13 < lower:
                raise RuntimeError("feasible leaf lower bound falls below certificate endpoint")
            feasible_leaf_lowers.append(recomputed)
    if len(seen) != n:
        raise RuntimeError("tree contains unreachable nodes")

    shape_bound = 2.0 * epsilon
    tail_plus = constant + float(np.sum(np.where(
        coefficients >= 0.0,
        coefficients * sigmoid(B - shape_bound),
        coefficients,
    ))) - guard - reserve
    tail_minus = constant + float(np.sum(np.where(
        coefficients >= 0.0,
        0.0,
        coefficients * sigmoid(-B + shape_bound),
    ))) - guard - reserve
    if abs(tail_plus - tail_plus_stored) > 2e-13 or abs(tail_minus - tail_minus_stored) > 2e-13:
        raise RuntimeError("tail lower bounds do not reproduce")
    recomputed_global = min(feasible_leaf_lowers + [tail_plus, tail_minus]) if feasible_leaf_lowers else min(upper, tail_plus, tail_minus)
    if abs(recomputed_global - lower) > 2e-13:
        raise RuntimeError("global lower endpoint is not the minimum certified leaf/tail bound")

    # Exact-float incumbent privacy and objective at 100 decimal digits.
    vv = [mp_float(z) for z in incumbent_v]
    anchors = [sum(vv[: i + 1], mp.mpf("0")) for i in range(ANCHORS)]
    target = mp.mpf(epsilon_s) * mp_float(h)
    hp_slack = mp.inf
    for i in range(ANCHORS - 1):
        d = abs(vv[1 + i])
        for endpoint in (anchors[i], anchors[i + 1]):
            p_value = 1 / (1 + mp.exp(-endpoint))
            hp_slack = min(hp_slack, target - d * p_value, target - d * (1 - p_value))
    if hp_slack < 0 or abs(hp_slack - hp_slack_stored) > mp.mpf("1e-75"):
        raise RuntimeError("high-precision incumbent privacy check failed")

    exact_objective = mp_float(constant)
    for j in range(len(coefficients)):
        z = sum(mp_float(A[j, r]) * vv[r] for r in range(ANCHORS))
        exact_objective += mp_float(coefficients[j]) / (1 + mp.exp(-z))
    if abs(exact_objective - mp.mpf(exact_decimal)) > mp.mpf("1e-75"):
        raise RuntimeError("archived high-precision objective differs")
    if mp.mpf(upper) < exact_objective:
        raise RuntimeError("objective upper endpoint rounded inward")
    if upper - lower > ABS_TOL * 1.001:
        raise RuntimeError("certificate gap exceeds policy")

    return {
        "certificate": path.name,
        "task": task,
        "epsilon": epsilon,
        "tree_nodes": n,
        "split_nodes": status_counts[0],
        "infeasible_leaves": status_counts[1],
        "objective_pruned_leaves": status_counts[2],
        "terminal_leaves": status_counts[3],
        "objective_lower": lower,
        "objective_upper": upper,
        "gap": upper - lower,
        "bound_guard": guard,
        "rounding_reserve": reserve,
        "high_precision_minimum_privacy_slack": float(hp_slack),
        "max_bound_recompute_error": max_bound_recompute_error,
        "cfem_objective_recomputed": cfem_objective,
        "cfem_objective_error": cfem_error,
        "cfem_max_lp_residual": cfem_residual,
        "cfem_anchor_p0_recomputed": repr(cfem_anchor_p.tolist()),
        "status": "PASS",
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("paths", nargs="*", type=Path)
    args = ap.parse_args()
    paths = args.paths or sorted(CERTS.glob("*_projective_global_v1.npz"))
    rows = []
    for path in paths:
        row = verify(path)
        rows.append(row)
        print(f"PASS {path.name}: [{row['objective_lower']:.9f}, {row['objective_upper']:.9f}], tree={row['tree_nodes']}")
    pd.DataFrame(rows).to_csv(RESULTS / "revision_global_projective_verification.csv", index=False)


if __name__ == "__main__":
    main()
