#!/usr/bin/env python3
"""Additional measured experiments for the USENIX Security '27 CFEM revision.

The script extends the controlled artifact without changing its stored primary
results. It produces only deterministic, directly measured or analytically
computed quantities:
  * budget/geometry ablations (CFEM-Half and CFEM-Box),
  * projective audits of the two AIPO calibrations,
  * triangulation sensitivity,
  * reduced exact-cone reference solves,
  * independent finite-precision/fault-injection verification,
  * a boundary-localized Bayesian inference experiment, and
  * output-alphabet scaling.

No result in this script uses the Rome/London/NYC artifact from the source
paper; those datasets are not bundled here.
"""
from __future__ import annotations

import json
import math
import os
import sys
from dataclasses import asdict, replace
from pathlib import Path
from time import perf_counter
from typing import Iterable

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import mpmath as mp
import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.optimize import minimize

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import run_evaluation as base  # noqa: E402

RESULTS = HERE / "results"
MECHANISMS = HERE / "mechanisms"
RESULTS.mkdir(exist_ok=True)
MECHANISMS.mkdir(exist_ok=True)

ABLATION_EPS = (0.4, 0.8, 1.6)
ORIENTATIONS = ("slash", "backslash", "checkerboard")
EXACT_DIRECTIONS = (4, 8, 16, 32, 64)


def regular_mesh_variant(n: int, orientation: str, length: float = base.L):
    xs = np.linspace(0.0, length, n + 1)
    ys = np.linspace(0.0, length, n + 1)
    vertices = np.array([(x, y) for y in ys for x in xs], dtype=float)
    idx = lambda ix, iy: iy * (n + 1) + ix
    triangles: list[tuple[int, int, int]] = []
    for iy in range(n):
        for ix in range(n):
            bl, br = idx(ix, iy), idx(ix + 1, iy)
            tl, tr = idx(ix, iy + 1), idx(ix + 1, iy + 1)
            cell_orientation = orientation
            if orientation == "checkerboard":
                cell_orientation = "slash" if (ix + iy) % 2 == 0 else "backslash"
            if cell_orientation == "slash":
                triangles.extend(((bl, br, tr), (bl, tr, tl)))
            elif cell_orientation == "backslash":
                triangles.extend(((bl, br, tl), (br, tr, tl)))
            else:
                raise ValueError(orientation)
    triangles_a = np.asarray(triangles, dtype=np.int32)
    gradients = np.empty((len(triangles_a), 2, 3), dtype=float)
    for t, tri in enumerate(triangles_a):
        vv = vertices[tri]
        dmat = np.column_stack((vv[1] - vv[0], vv[2] - vv[0]))
        gradients[t] = np.linalg.inv(dmat).T @ np.column_stack((-np.ones(2), np.eye(2)))
    return vertices, triangles_a, gradients


def point_basis_variant(points: np.ndarray, n: int, orientation: str, length: float = base.L):
    h = length / n
    ux = np.clip(points[:, 0] / h, 0.0, float(n))
    uy = np.clip(points[:, 1] / h, 0.0, float(n))
    ix = np.minimum(np.floor(ux).astype(int), n - 1)
    iy = np.minimum(np.floor(uy).astype(int), n - 1)
    tx, ty = ux - ix, uy - iy
    idx = lambda xx, yy: yy * (n + 1) + xx
    bl, br = idx(ix, iy), idx(ix + 1, iy)
    tl, tr = idx(ix, iy + 1), idx(ix + 1, iy + 1)

    cell_slash = np.full(len(points), orientation == "slash", dtype=bool)
    if orientation == "checkerboard":
        cell_slash = ((ix + iy) % 2 == 0)
    elif orientation not in {"slash", "backslash"}:
        raise ValueError(orientation)

    ids = np.empty((len(points), 3), dtype=np.int32)
    weights = np.empty((len(points), 3), dtype=float)

    # Slash diagonal bl--tr.
    mask = cell_slash & (ty <= tx)
    ids[mask] = np.column_stack((bl[mask], br[mask], tr[mask]))
    weights[mask] = np.column_stack((1 - tx[mask], tx[mask] - ty[mask], ty[mask]))
    mask = cell_slash & (ty > tx)
    ids[mask] = np.column_stack((bl[mask], tr[mask], tl[mask]))
    weights[mask] = np.column_stack((1 - ty[mask], tx[mask], ty[mask] - tx[mask]))

    # Backslash diagonal br--tl.
    mask = (~cell_slash) & (tx + ty <= 1.0)
    ids[mask] = np.column_stack((bl[mask], br[mask], tl[mask]))
    weights[mask] = np.column_stack((1 - tx[mask] - ty[mask], tx[mask], ty[mask]))
    mask = (~cell_slash) & (tx + ty > 1.0)
    ids[mask] = np.column_stack((br[mask], tr[mask], tl[mask]))
    weights[mask] = np.column_stack((1 - ty[mask], tx[mask] + ty[mask] - 1.0, 1 - tx[mask]))

    if not np.allclose(weights.sum(axis=1), 1.0, atol=1e-12) or np.min(weights) < -1e-12:
        raise AssertionError("invalid barycentric basis")
    return ids, weights


def assemble_cfem_variant(
    benchmark: base.Benchmark,
    n: int,
    p: int,
    epsilon: float,
    directions: int = base.P2_DIRECTIONS,
    orientation: str = "slash",
    margin: float = base.DESIGN_MARGIN,
):
    start = perf_counter()
    vertices, triangles, gradients = regular_mesh_variant(n, orientation)
    v, outputs = len(vertices), benchmark.loss.shape[1]
    ids, weights = point_basis_variant(benchmark.points, n, orientation)
    cmat = base.objective_coefficients(benchmark.prior, benchmark.loss, ids, weights, v)
    if p == 1:
        axes = np.eye(2)
        cone_factor = epsilon * (1.0 - margin)
        note = "exact l1 dual-norm cone"
    elif p == 2:
        axes = np.array(
            [[math.cos(m * math.pi / directions), math.sin(m * math.pi / directions)] for m in range(directions)],
            dtype=float,
        )
        cone_factor = epsilon * (1.0 - margin) * math.cos(math.pi / (2 * directions))
        note = f"{directions}-axis certified inner approximation"
    else:
        raise ValueError(p)

    nrows = len(triangles) * outputs * len(axes) * 2 * 3
    rows: list[int] = []
    cols: list[int] = []
    data: list[float] = []
    row = 0
    for ti, tri in enumerate(triangles):
        grad = gradients[ti]
        for k in range(outputs):
            for axis in axes:
                coeff = axis @ grad
                for sign in (1.0, -1.0):
                    for r in range(3):
                        for a, vi in enumerate(tri):
                            value = sign * coeff[a] - (cone_factor if a == r else 0.0)
                            if abs(value) > 1e-15:
                                rows.append(row)
                                cols.append(int(vi) * outputs + k)
                                data.append(float(value))
                        row += 1
    aub = sp.csr_matrix((data, (rows, cols)), shape=(nrows, v * outputs))
    aeq = base.normalization_matrix(v, outputs)
    matrix_bytes = aub.data.nbytes + aub.indices.nbytes + aub.indptr.nbytes
    return (
        cmat.ravel(), aub, np.zeros(nrows), aeq, np.ones(v),
        (vertices, triangles, gradients, ids, weights),
        perf_counter() - start, note, matrix_bytes,
    )


def solve_cfem_variant(
    benchmark: base.Benchmark,
    p: int,
    epsilon: float,
    *,
    n: int = base.PRIMARY_N,
    directions: int = base.P2_DIRECTIONS,
    orientation: str = "slash",
    margin: float = base.DESIGN_MARGIN,
    label: str = "CFEM",
):
    c, aub, bub, aeq, beq, geom, assembly, note, matrix_bytes = assemble_cfem_variant(
        benchmark, n, p, epsilon, directions, orientation, margin
    )
    res, solve_t = base.solve_lp(c, aub, bub, aeq, beq)
    if not res.success:
        raise RuntimeError(f"{label} failed: {res.message}")
    vertices, triangles, gradients, ids, weights = geom
    z = res.x.reshape(len(vertices), benchmark.loss.shape[1])
    probs = base.deploy_cfem(z, ids, weights)
    util = base.utility(benchmark.prior, benchmark.loss, probs)
    audit = base.audit_cfem(z, triangles, gradients, p)
    return {
        "benchmark": benchmark.name,
        "metric_p": p,
        "epsilon": epsilon,
        "method": label,
        "utility": util,
        "assembly_seconds": assembly,
        "solve_seconds": solve_t,
        "total_seconds": assembly + solve_t,
        "variables": z.size,
        "inequalities": aub.shape[0],
        "equalities": aeq.shape[0],
        "nonzeros_ub": aub.nnz,
        "matrix_bytes": matrix_bytes,
        "max_primal_residual": base.max_residual(res, aub, bub, aeq, beq),
        "epsilon_audit": audit,
        "orientation": orientation,
        "cone_directions": directions if p == 2 else np.nan,
        "globally_active_outputs": base.active_output_count(z),
        "notes": note,
    }, z, geom


def assemble_cfem_box(
    benchmark: base.Benchmark,
    n: int,
    p: int,
    epsilon: float,
    budgets: tuple[float, float],
    orientation: str = "slash",
):
    start = perf_counter()
    vertices, triangles, gradients = regular_mesh_variant(n, orientation)
    v, outputs = len(vertices), benchmark.loss.shape[1]
    ids, weights = point_basis_variant(benchmark.points, n, orientation)
    cmat = base.objective_coefficients(benchmark.prior, benchmark.loss, ids, weights, v)
    nrows = len(triangles) * outputs * 2 * 2 * 3
    rows: list[int] = []
    cols: list[int] = []
    data: list[float] = []
    row = 0
    for ti, tri in enumerate(triangles):
        grad = gradients[ti]
        for k in range(outputs):
            for axis in range(2):
                coeff = grad[axis]
                bound = budgets[axis] * (1.0 - base.DESIGN_MARGIN)
                for sign in (1.0, -1.0):
                    for r in range(3):
                        for a, vi in enumerate(tri):
                            value = sign * coeff[a] - (bound if a == r else 0.0)
                            if abs(value) > 1e-15:
                                rows.append(row)
                                cols.append(int(vi) * outputs + k)
                                data.append(float(value))
                        row += 1
    aub = sp.csr_matrix((data, (rows, cols)), shape=(nrows, v * outputs))
    aeq = base.normalization_matrix(v, outputs)
    return cmat.ravel(), aub, np.zeros(nrows), aeq, np.ones(v), (vertices, triangles, gradients, ids, weights), perf_counter() - start


def solve_cfem_box(benchmark: base.Benchmark, p: int, epsilon: float, n: int = base.PRIMARY_N):
    if p == 2:
        allocations = [
            (epsilon * math.cos(theta), epsilon * math.sin(theta), theta)
            for theta in np.linspace(0.0, math.pi / 2.0, base.AIPO_ANGLES)
        ]
    elif p == 1:
        allocations = [(epsilon, epsilon, math.nan)]
    else:
        raise ValueError(p)
    best = None
    total_assembly = total_solve = 0.0
    last_shape = (0, 0, 0)
    for bx, by, theta in allocations:
        c, aub, bub, aeq, beq, geom, assembly = assemble_cfem_box(benchmark, n, p, epsilon, (bx, by))
        total_assembly += assembly
        res, st = base.solve_lp(c, aub, bub, aeq, beq)
        total_solve += st
        if not res.success:
            continue
        vertices, triangles, gradients, ids, weights = geom
        z = res.x.reshape(len(vertices), benchmark.loss.shape[1])
        util = base.utility(benchmark.prior, benchmark.loss, base.deploy_cfem(z, ids, weights))
        candidate = (util, theta, bx, by, z, geom, res, aub, bub, aeq, beq)
        if best is None or util < best[0] - 1e-12:
            best = candidate
        last_shape = (z.size, aub.shape[0], aeq.shape[0])
    if best is None:
        raise RuntimeError("all CFEM-Box allocations failed")
    util, theta, bx, by, z, geom, res, aub, bub, aeq, beq = best
    _, triangles, gradients, _, _ = geom
    audit = base.audit_cfem(z, triangles, gradients, p)
    matrix_bytes = aub.data.nbytes + aub.indices.nbytes + aub.indptr.nbytes
    return {
        "benchmark": benchmark.name,
        "metric_p": p,
        "epsilon": epsilon,
        "method": "CFEM-Box",
        "utility": util,
        "assembly_seconds": total_assembly,
        "solve_seconds": total_solve,
        "total_seconds": total_assembly + total_solve,
        "variables": last_shape[0],
        "inequalities": last_shape[1],
        "equalities": last_shape[2],
        "nonzeros_ub": aub.nnz,
        "matrix_bytes": matrix_bytes,
        "max_primal_residual": base.max_residual(res, aub, bub, aeq, beq),
        "epsilon_audit": audit,
        "budget_x": bx,
        "budget_y": by,
        "budget_angle_deg": math.degrees(theta) if p == 2 else np.nan,
        "globally_active_outputs": base.active_output_count(z),
        "notes": "piecewise-affine probabilities with one global coordinate box",
    }, z


def stored_primary_row(benchmark: str, p: int, epsilon: float, method: str):
    df = pd.read_csv(RESULTS / "primary_results.csv")
    stored_method = "CFEM-8" if method == "CFEM" and p == 2 else method
    row = df[(df.benchmark == benchmark) & (df.metric_p == p) & (np.isclose(df.epsilon, epsilon)) & (df.method == stored_method)]
    if len(row) != 1:
        raise KeyError((benchmark, p, epsilon, method, len(row)))
    return row.iloc[0].to_dict()


def load_stored_z(benchmark: str, p: int, epsilon: float, method: str):
    return np.load(base.mechanism_path(benchmark, p, epsilon, method), allow_pickle=False)["z"]


def run_ablation(force: bool = False):
    path = RESULTS / "revision_ablation.csv"
    if path.exists() and not force:
        return pd.read_csv(path)
    rows = []
    conditions = [(2, eps) for eps in ABLATION_EPS] + [(1, 0.8)]
    for name in base.NETWORKS:
        bench = base.build_benchmark(name)
        for p, eps in conditions:
            # Stored primary mechanisms, relabeled unambiguously.
            for old, new in (("CFEM", "CFEM"), ("AIPO", "AIPO-Cert"), ("AIPO-R", "AIPO-Full")):
                row = stored_primary_row(name, p, eps, old)
                row["method"] = new
                row["source"] = "stored primary artifact"
                rows.append(row)

            # CFEM-Half at reported target eps is exactly the already measured
            # CFEM mechanism optimized at eps/2.  All requested half budgets
            # lie on the stored 0.2--1.6 grid, so no re-solve is needed.
            half = stored_primary_row(name, p, eps / 2.0, "CFEM")
            half["method"] = "CFEM-Half"
            half["epsilon_solved"] = eps / 2.0
            half["epsilon"] = eps
            half["epsilon_target_reported"] = eps
            half["source"] = "stored primary artifact at epsilon/2"
            rows.append(half)

            # The global-coordinate-box ablation is intentionally restricted
            # to the representative epsilon=0.8 condition to keep the fully
            # searched experiment tractable and clearly scoped.
            if np.isclose(eps, 0.8):
                print("ablation", name, p, eps, "CFEM-Box", flush=True)
                rec, z = solve_cfem_box(bench, p, eps)
                rec["source"] = "new measured solve (37 allocation angles for p=2, matching AIPO-Cert)"
                rows.append(rec)
                np.savez_compressed(MECHANISMS / f"revision_{name}_p{p}_eps{eps:.1f}_CFEM-Box.npz", z=z)
    df = pd.DataFrame(rows)
    df.to_csv(path, index=False)
    return df


def projective_audit(z: np.ndarray, n: int, p: int, tol: float = 1e-12):
    h = base.L / n
    active = np.max(z, axis=0) > tol
    if not np.any(active):
        return 0.0, 0.0, 0.0, -1, -1
    if np.any((z[:, active] <= 0)):
        return math.inf, math.inf, math.inf, -1, -1
    beta = np.zeros(2)
    witness_axis = witness_edge = -1
    edges = base.grid_edges(n)
    for ei, (i, j, axis) in enumerate(edges):
        delta = np.log(z[j, active]) - np.log(z[i, active])
        omega = (float(np.max(delta)) - float(np.min(delta))) / h
        if omega > beta[axis]:
            beta[axis] = omega
            witness_axis, witness_edge = axis, ei
    cert = float(np.linalg.norm(beta)) if p == 2 else float(np.max(beta))
    return cert, float(beta[0]), float(beta[1]), witness_axis, witness_edge


def run_projective_audits(force: bool = False):
    path = RESULTS / "revision_projective_audits.csv"
    if path.exists() and not force:
        return pd.read_csv(path)
    rows = []
    for name in base.NETWORKS:
        for p in (2, 1):
            for eps in base.EPSILONS:
                for old, new in (("AIPO", "AIPO-Cert"), ("AIPO-R", "AIPO-Full")):
                    z = load_stored_z(name, p, float(eps), old)
                    cert, bx, by, axis, edge = projective_audit(z, base.PRIMARY_N, p)
                    primary = stored_primary_row(name, p, float(eps), old)
                    rows.append({
                        "benchmark": name,
                        "metric_p": p,
                        "epsilon": eps,
                        "method": new,
                        "utility": primary["utility"],
                        "projective_epsilon": cert,
                        "projective_ratio": cert / float(eps),
                        "beta_x": bx,
                        "beta_y": by,
                        "certified_at_target": bool(cert <= float(eps) + 1e-10),
                        "witness_axis": axis,
                        "witness_edge_index": edge,
                    })
    df = pd.DataFrame(rows)
    df.to_csv(path, index=False)
    return df


def run_triangulation(force: bool = False):
    path = RESULTS / "revision_triangulation.csv"
    if path.exists() and not force:
        return pd.read_csv(path)
    rows = []
    for name in base.NETWORKS:
        bench = base.build_benchmark(name)
        for eps in (0.8,):
            for orientation in ORIENTATIONS:
                print("triangulation", name, eps, orientation, flush=True)
                rec, z, _ = solve_cfem_variant(bench, 2, eps, orientation=orientation, label=f"CFEM-{orientation}")
                rows.append(rec)
                np.savez_compressed(MECHANISMS / f"revision_{name}_p2_eps{eps:.1f}_CFEM-{orientation}.npz", z=z)
    df = pd.DataFrame(rows)
    df.to_csv(path, index=False)
    return df


def reduced_benchmark(name: str, k: int) -> base.Benchmark:
    bench = base.build_benchmark(name)
    if k == 4:
        select = np.array([0, 3, 12, 15], dtype=int)
    elif k == 9:
        select = np.array([0, 2, 3, 8, 10, 11, 12, 14, 15], dtype=int)
    elif k == 16:
        select = np.arange(16)
    else:
        raise ValueError(k)
    return replace(bench, loss=bench.loss[:, select], outputs=bench.outputs[select])


def exact_cone_reference(benchmark: base.Benchmark, epsilon: float, n: int = 3):
    """Directly solve the exact l2 cone constraints on a reduced problem.

    SLSQP receives the exact equivalent inequalities
      (epsilon*z_r)^2 - ||G z||_2^2 >= 0, z_r >= 0.
    The program is convex although this smooth representation is not itself a
    concave inequality function. We therefore report it only as a checked
    reference solve, not as a native SOCP or as a dual-certified optimum.
    """
    start = perf_counter()
    vertices, triangles, gradients = regular_mesh_variant(n, "slash")
    ids, weights = point_basis_variant(benchmark.points, n, "slash")
    v, outputs = len(vertices), benchmark.loss.shape[1]
    c = base.objective_coefficients(benchmark.prior, benchmark.loss, ids, weights, v).ravel()
    x0 = np.full(v * outputs, 1.0 / outputs)
    target = epsilon * (1.0 - 1e-6)

    aeq = np.zeros((v, v * outputs), dtype=float)
    for vi in range(v):
        aeq[vi, vi * outputs : (vi + 1) * outputs] = 1.0

    specs = [(ti, tri, k, r) for ti, tri in enumerate(triangles) for k in range(outputs) for r in range(3)]

    def eq_fun(x):
        return aeq @ x - 1.0

    def ineq_fun(x):
        z = x.reshape(v, outputs)
        out = np.empty(len(specs), dtype=float)
        for row, (ti, tri, k, r) in enumerate(specs):
            vals = z[tri, k]
            g = gradients[ti] @ vals
            out[row] = (target * vals[r]) ** 2 - float(g @ g)
        return out

    def ineq_jac(x):
        z = x.reshape(v, outputs)
        jac = np.zeros((len(specs), v * outputs), dtype=float)
        for row, (ti, tri, k, r) in enumerate(specs):
            vals = z[tri, k]
            g = gradients[ti] @ vals
            der = -2.0 * (gradients[ti].T @ g)
            der[r] += 2.0 * target * target * vals[r]
            for a, vi in enumerate(tri):
                jac[row, int(vi) * outputs + k] = der[a]
        return jac

    res = minimize(
        lambda x: float(c @ x),
        x0,
        jac=lambda x: c,
        constraints=(
            {"type": "eq", "fun": eq_fun, "jac": lambda x: aeq},
            {"type": "ineq", "fun": ineq_fun, "jac": ineq_jac},
        ),
        bounds=[(0.0, None)] * len(x0),
        method="SLSQP",
        options={"ftol": 1e-11, "maxiter": 2500, "disp": False},
    )
    elapsed = perf_counter() - start
    z_raw = res.x.reshape(v, outputs)
    # SLSQP may leave globally unused outputs at tiny positive values.  The
    # conic support-propagation property permits deleting such a globally
    # negligible column.  We prune only columns whose maximum is below 1e-6,
    # then renormalize every vertex and independently re-audit the result.
    active = np.max(z_raw, axis=0) >= 1e-6
    z = z_raw.copy()
    z[:, ~active] = 0.0
    z /= z.sum(axis=1, keepdims=True)
    audit = base.audit_cfem(z, triangles, gradients, 2)
    util = base.utility(benchmark.prior, benchmark.loss, base.deploy_cfem(z, ids, weights))
    return {
        "benchmark": benchmark.name,
        "epsilon": epsilon,
        "mesh_n": n,
        "outputs": outputs,
        "method": "CFEM-ExactCone-Ref",
        "cone_directions": np.nan,
        "utility": util,
        "total_seconds": elapsed,
        "variables": z.size,
        "inequalities": len(specs),
        "equalities": v,
        "solver_success": bool(res.success),
        "solver_status": int(res.status),
        "solver_message": str(res.message),
        "iterations": int(res.nit),
        "epsilon_audit": audit,
        "max_eq_residual": float(np.max(np.abs(eq_fun(res.x)))),
        "min_cone_residual_squared": float(np.min(ineq_fun(res.x))),
        "pruned_globally_negligible_outputs": int(np.sum(~active)),
        "notes": "direct exact-cone reference with global-support cleanup; no conic dual lower-bound record",
    }, z


def run_exact_cone(force: bool = False):
    path = RESULTS / "revision_exact_cone.csv"
    if path.exists() and not force:
        return pd.read_csv(path)
    rows = []
    for name in base.NETWORKS:
        bench = reduced_benchmark(name, 4)
        for eps in ABLATION_EPS:
            print("exact-cone", name, eps, flush=True)
            rec, z = exact_cone_reference(bench, eps, n=3)
            rows.append(rec)
            np.savez_compressed(MECHANISMS / f"revision_{name}_p2_eps{eps:.1f}_ExactConeRef_n3_k4.npz", z=z)
            for directions in EXACT_DIRECTIONS:
                poly, zp, _ = solve_cfem_variant(
                    bench, 2, eps, n=3, directions=directions, margin=1e-6,
                    label=f"CFEM-Poly{2*directions}"
                )
                rows.append({
                    "benchmark": name,
                    "epsilon": eps,
                    "mesh_n": 3,
                    "outputs": 4,
                    "method": f"CFEM-Poly{2*directions}",
                    "cone_directions": directions,
                    "utility": poly["utility"],
                    "total_seconds": poly["total_seconds"],
                    "variables": poly["variables"],
                    "inequalities": poly["inequalities"],
                    "equalities": poly["equalities"],
                    "solver_success": True,
                    "solver_status": 0,
                    "solver_message": "HiGHS optimal",
                    "iterations": np.nan,
                    "epsilon_audit": poly["epsilon_audit"],
                    "max_eq_residual": poly["max_primal_residual"],
                    "min_cone_residual_squared": np.nan,
                    "notes": "certified polyhedral inner approximation",
                })
    df = pd.DataFrame(rows)
    # Attach gaps relative to the exact-cone reference within each condition.
    refs = df[df.method == "CFEM-ExactCone-Ref"][["benchmark", "epsilon", "utility"]].rename(columns={"utility": "reference_utility"})
    df = df.merge(refs, on=["benchmark", "epsilon"], how="left")
    df["relative_utility_gap"] = df.utility / df.reference_utility - 1.0
    df.to_csv(path, index=False)
    return df


def audit_cfem_detailed(
    z: np.ndarray,
    p: int = 2,
    n: int = base.PRIMARY_N,
    orientation: str = "slash",
    numerical_floor: float = base.NUMERICAL_PROBABILITY_FLOOR,
):
    """Detailed fail-closed audit using exact-zero support semantics."""
    _, triangles, gradients = regular_mesh_variant(n, orientation)
    z = np.asarray(z, dtype=float)
    best = 0.0
    witness = (-1, -1, -1, math.nan, math.nan)
    support_consistent = bool(np.all(np.isfinite(z)) and np.all(z >= 0.0))
    if not support_consistent:
        return math.inf, False, witness
    for k in range(z.shape[1]):
        col = z[:, k]
        if np.all(col == 0.0):
            continue
        if np.any(col == 0.0):
            vi = int(np.flatnonzero(col == 0.0)[0])
            return math.inf, False, (-1, k, vi, math.nan, 0.0)
        tiny = (col > 0.0) & (col <= numerical_floor)
        if np.any(tiny):
            vi = int(np.flatnonzero(tiny)[0])
            return math.inf, True, (-1, k, vi, math.nan, float(col[vi]))
        for ti, tri in enumerate(triangles):
            minimum_index = int(np.argmin(z[tri, k]))
            minimum = float(z[int(tri[minimum_index]), k])
            grad = gradients[ti] @ z[tri, k]
            norm = float(np.max(np.abs(grad))) if p == 1 else float(np.linalg.norm(grad))
            ratio = norm / minimum
            if not math.isfinite(ratio):
                return math.inf, support_consistent, (ti, k, int(tri[minimum_index]), norm, minimum)
            if ratio > best:
                best = ratio
                witness = (ti, k, int(tri[minimum_index]), norm, minimum)
    return best, support_consistent, witness


def audit_cfem_high_precision(z: np.ndarray, n: int = base.PRIMARY_N, dps: int = 80):
    """High-precision Euclidean audit without magnitude-based output skipping."""
    mp.mp.dps = dps
    _, triangles, gradients = regular_mesh_variant(n, "slash")
    z = np.asarray(z, dtype=float)
    if not np.all(np.isfinite(z)) or np.any(z < 0.0):
        return math.inf, (-1, -1)
    best = mp.mpf("0")
    witness = (-1, -1)
    for k in range(z.shape[1]):
        col = z[:, k]
        if np.all(col == 0.0):
            continue
        if np.any(col == 0.0):
            return math.inf, (-1, k)
        for ti, tri in enumerate(triangles):
            vals = [mp.mpf(repr(float(z[int(v), k]))) for v in tri]
            minimum = min(vals)
            if minimum <= 0:
                return math.inf, (ti, k)
            gx = sum(mp.mpf(repr(float(gradients[ti][0, a]))) * vals[a] for a in range(3))
            gy = sum(mp.mpf(repr(float(gradients[ti][1, a]))) * vals[a] for a in range(3))
            ratio = mp.sqrt(gx * gx + gy * gy) / minimum
            if ratio > best:
                best = ratio
                witness = (ti, k)
    return float(best), witness


def renormalize_rows(z: np.ndarray):
    out = np.maximum(z, 0.0).astype(float, copy=True)
    sums = out.sum(axis=1, keepdims=True)
    if np.any(sums <= 0):
        raise ValueError("empty row")
    return out / sums


def verify_variant(label: str, z: np.ndarray, epsilon: float, transformation: str):
    row_error = float(np.max(np.abs(z.sum(axis=1) - 1.0)))
    min_entry = float(np.min(z))
    audit, support, witness = audit_cfem_detailed(z)
    return {
        "variant": label,
        "transformation": transformation,
        "row_sum_error": row_error,
        "minimum_entry": min_entry,
        "support_consistent": support,
        "epsilon_audit": audit,
        "audit_ratio": audit / epsilon,
        "certified_1e-10": bool(row_error <= 1e-10 and min_entry >= -1e-12 and support and audit <= epsilon + 1e-10),
        "witness_triangle": witness[0],
        "witness_output": witness[1],
        "witness_vertex": witness[2],
        "witness_gradient_norm": witness[3],
        "witness_min_probability": witness[4],
    }


def run_fault_injection(force: bool = False):
    path = RESULTS / "revision_fault_injection.csv"
    if path.exists() and not force:
        return pd.read_csv(path)
    eps = 0.8
    z = load_stored_z("corridor", 2, eps, "CFEM")
    rows = [verify_variant("float64-baseline", z.copy(), eps, "stored float64")]
    z32 = z.astype(np.float32).astype(np.float64)
    rows.append(verify_variant("float32-raw", z32, eps, "float32 serialization, no repair"))
    rows.append(verify_variant("float32-renorm", renormalize_rows(z32), eps, "float32 then row renormalization"))
    for decimals in (8, 6, 4, 3, 2):
        zr = renormalize_rows(np.round(z, decimals))
        rows.append(verify_variant(f"round-{decimals}", zr, eps, f"round to {decimals} decimal places, then renormalize"))
    for threshold in (1e-6, 1e-4, 1e-3, 1e-2, 5e-2):
        zc = z.copy()
        zc[zc < threshold] = 0.0
        zc = renormalize_rows(zc)
        rows.append(verify_variant(f"clip-{threshold:g}", zc, eps, f"zero entries below {threshold:g}, then renormalize"))

    # Corrupt the most privacy-critical output at a central vertex.
    base_audit, _, witness = audit_cfem_detailed(z)
    vertex = witness[2]
    output = witness[1]
    for factor in (1.001, 1.01, 1.05):
        zc = z.copy()
        zc[vertex, output] *= factor
        zc[vertex] /= zc[vertex].sum()
        rows.append(verify_variant(f"single-vertex-x{factor:g}", zc, eps, f"multiply witness probability by {factor:g}, then renormalize row"))
    hp, hp_witness = audit_cfem_high_precision(z)
    rows[0]["high_precision_epsilon_audit"] = hp
    rows[0]["high_precision_witness_triangle"] = hp_witness[0]
    rows[0]["high_precision_witness_output"] = hp_witness[1]
    rows[0]["float64_minus_high_precision"] = rows[0]["epsilon_audit"] - hp
    df = pd.DataFrame(rows)
    df.to_csv(path, index=False)
    return df


def posterior_statistics(p0: np.ndarray, p1: np.ndarray):
    """Equal-prior inference statistics with exact support semantics.

    The primary privacy-loss statistic is infinite for every zero/positive
    support mismatch.  A separately named clipped value is retained only for
    finite plotting diagnostics.
    """
    p0 = np.asarray(p0, dtype=float)
    p1 = np.asarray(p1, dtype=float)
    average_success = 0.5 * float(np.sum(np.maximum(p0, p1)))
    denom = p0 + p1
    confidence = np.divide(
        np.maximum(p0, p1), denom, out=np.full_like(denom, 0.5), where=denom > 0.0
    )
    max_confidence = float(np.max(confidence))
    mismatch = (p0 == 0.0) ^ (p1 == 0.0)
    mismatch_count = int(np.sum(mismatch))
    both_positive = (p0 > 0.0) & (p1 > 0.0)
    finite_log_odds = (
        float(np.max(np.abs(np.log(p0[both_positive]) - np.log(p1[both_positive]))))
        if np.any(both_positive) else 0.0
    )
    max_log_odds = math.inf if mismatch_count else finite_log_odds
    clipped_max_log_odds = float(
        np.max(
            np.abs(
                np.log(np.clip(p0, 1e-300, None))
                - np.log(np.clip(p1, 1e-300, None))
            )
        )
    )
    return average_success, max_confidence, max_log_odds, mismatch_count, clipped_max_log_odds


def run_boundary_inference(force: bool = False):
    path = RESULTS / "revision_boundary_inference.csv"
    if path.exists() and not force:
        return pd.read_csv(path)
    bench = base.build_benchmark("corridor")
    eps = 0.8
    ys = np.linspace(0.25, 5.75, 200)
    boundary_x = 2.5
    rows = []
    for delta in (1e-1, 1e-2, 1e-3, 1e-4, 1e-5, 1e-6):
        left = np.column_stack((np.full_like(ys, boundary_x - delta / 2), ys))
        right = np.column_stack((np.full_like(ys, boundary_x + delta / 2), ys))
        for old, label in (("CFEM", "CFEM"), ("AIPO", "AIPO-Cert"), ("AIPO-R", "AIPO-Full"), ("Grid-LP", "Grid-LP")):
            points = np.vstack((left, right))
            probs = base.probabilities_at(points, bench, 2, eps, old)
            avg_success = []
            max_conf = []
            log_odds = []
            mismatch_counts = []
            clipped_log_odds = []
            for i in range(len(ys)):
                a, b, c, mismatches, clipped = posterior_statistics(probs[i], probs[len(ys) + i])
                avg_success.append(a)
                max_conf.append(b)
                log_odds.append(c)
                mismatch_counts.append(mismatches)
                clipped_log_odds.append(clipped)
            max_log_odds = float(np.max(log_odds))
            max_clipped_log_odds = float(np.max(clipped_log_odds))
            rows.append({
                "delta_km": delta,
                "method": label,
                "mean_bayes_success": float(np.mean(avg_success)),
                "max_bayes_success": float(np.max(avg_success)),
                "max_output_confidence": float(np.max(max_conf)),
                "support_mismatch_count": int(np.sum(mismatch_counts)),
                "max_log_odds": max_log_odds,
                "max_ppr": math.inf if math.isinf(max_log_odds) else max_log_odds / delta,
                "clipped_max_log_odds_1e-300": max_clipped_log_odds,
                "clipped_max_ppr_1e-300": max_clipped_log_odds / delta,
            })
    df = pd.DataFrame(rows)
    df.to_csv(path, index=False)
    return df


def benchmark_with_outputs(name: str, k: int) -> base.Benchmark:
    bench = base.build_benchmark(name)
    m = base.FINE_N + 1
    if k == 4:
        positions = (0, 12)
    elif k == 9:
        positions = (0, 6, 12)
    elif k == 16:
        return bench
    elif k == 25:
        positions = (0, 3, 6, 9, 12)
    else:
        raise ValueError(k)
    outputs = np.array([j * m + i for j in positions for i in positions], dtype=np.int32)
    # Keep the original sixteen task locations and task prior; only release candidates vary.
    tasks = bench.outputs
    distance_to_tasks = np.empty((len(bench.points), len(tasks)), dtype=float)
    import networkx as nx
    for q_idx, q in enumerate(tasks):
        dd = nx.single_source_dijkstra_path_length(bench.graph, int(q), weight="weight")
        distance_to_tasks[:, q_idx] = np.fromiter((dd[i] for i in range(len(bench.points))), dtype=float)
    output_distances = distance_to_tasks[outputs]
    loss = np.sum(
        bench.task_prior[None, None, :] * np.abs(distance_to_tasks[:, None, :] - output_distances[None, :, :]),
        axis=2,
    )
    return replace(bench, loss=loss, outputs=outputs)


def online_latency(z: np.ndarray, method: str, points: np.ndarray, n: int, repeats: int = 7):
    if method == "CFEM":
        ids, weights = point_basis_variant(points, n, "slash")
        func = lambda: base.deploy_cfem(z, ids, weights)
    elif method == "AIPO-Cert":
        ids, weights = base.point_basis(points, n, triangular=False)
        func = lambda: base.deploy_aipo(z, ids, weights)
    else:
        raise ValueError(method)
    func()
    times = []
    for _ in range(repeats):
        t = perf_counter(); func(); times.append(perf_counter() - t)
    return float(np.median(times)), float(np.min(times))


def run_output_scaling(force: bool = False):
    path = RESULTS / "revision_output_scaling.csv"
    if path.exists() and not force:
        return pd.read_csv(path)
    rng = np.random.default_rng(base.SEED + 71)
    sample = rng.uniform(0.0, base.L, size=(100_000, 2))
    rows = []
    n = 4
    for k in (4, 9, 16, 25):
        bench = benchmark_with_outputs("corridor", k)
        print("output-scaling", k, "CFEM", flush=True)
        cfem, z, _ = solve_cfem_variant(bench, 2, 0.8, n=n, label="CFEM")
        median, minimum = online_latency(z, "CFEM", sample, n)
        cfem.update({"outputs": k, "mesh_n": n, "online_median_seconds_100k": median, "online_min_seconds_100k": minimum, "mechanism_bytes": z.nbytes})
        rows.append(cfem)
        print("output-scaling", k, "AIPO-Cert", flush=True)
        rec, za = base.solve_aipo_method(bench, 2, 0.8, n=n, relaxed=False)
        median, minimum = online_latency(za, "AIPO-Cert", sample, n)
        d = asdict(rec)
        d.update({"method": "AIPO-Cert", "outputs": k, "mesh_n": n, "online_median_seconds_100k": median, "online_min_seconds_100k": minimum, "mechanism_bytes": za.nbytes})
        rows.append(d)
    df = pd.DataFrame(rows)
    df.to_csv(path, index=False)
    return df


def write_summary():
    ab = pd.read_csv(RESULTS / "revision_ablation.csv")
    proj = pd.read_csv(RESULTS / "revision_projective_audits.csv")
    tri = pd.read_csv(RESULTS / "revision_triangulation.csv")
    exact = pd.read_csv(RESULTS / "revision_exact_cone.csv")
    fault = pd.read_csv(RESULTS / "revision_fault_injection.csv")
    boundary = pd.read_csv(RESULTS / "revision_boundary_inference.csv")
    outputs = pd.read_csv(RESULTS / "revision_output_scaling.csv")

    p2 = ab[ab.metric_p == 2]
    pivot = p2.pivot_table(index=["benchmark", "epsilon"], columns="method", values="utility")
    metrics = {}
    for method in ("AIPO-Cert", "AIPO-Full", "CFEM-Half", "CFEM-Box"):
        rel = pivot[method] / pivot["CFEM"] - 1.0
        rel = rel.dropna()
        metrics[f"{method}_mean_excess_pct"] = float(100 * rel.mean())
        metrics[f"{method}_min_excess_pct"] = float(100 * rel.min())
        metrics[f"{method}_max_excess_pct"] = float(100 * rel.max())
    metrics["aipo_cert_projective_max_ratio"] = float(proj[proj.method == "AIPO-Cert"].projective_ratio.max())
    metrics["aipo_full_projective_max_ratio"] = float(proj[proj.method == "AIPO-Full"].projective_ratio.max())
    metrics["aipo_full_projective_certified_count"] = int(proj[proj.method == "AIPO-Full"].certified_at_target.sum())
    metrics["aipo_full_projective_total_count"] = int((proj.method == "AIPO-Full").sum())
    tri_pivot = tri.pivot_table(index=["benchmark", "epsilon"], columns="orientation", values="utility")
    metrics["triangulation_max_spread_pct"] = float(100 * ((tri_pivot.max(axis=1) / tri_pivot.min(axis=1) - 1).max()))
    poly16 = exact[exact.method == "CFEM-Poly16"]
    metrics["poly16_mean_gap_pct"] = float(100 * poly16.relative_utility_gap.mean())
    metrics["poly16_max_gap_pct"] = float(100 * poly16.relative_utility_gap.max())
    metrics["exact_reference_success_count"] = int(exact[exact.method == "CFEM-ExactCone-Ref"].solver_success.sum())
    metrics["exact_reference_total_count"] = int((exact.method == "CFEM-ExactCone-Ref").sum())
    metrics["fault_certified_count"] = int(fault["certified_1e-10"].sum())
    metrics["fault_total_count"] = int(len(fault))
    grid = boundary[boundary.method == "Grid-LP"].sort_values("delta_km")
    metrics["grid_boundary_privacy_loss_is_infinite_at_1e-6"] = bool(math.isinf(float(grid.iloc[0].max_ppr)))
    metrics["grid_boundary_support_mismatches_at_1e-6"] = int(grid.iloc[0].support_mismatch_count)
    metrics["grid_boundary_clipped_max_ppr_1e-300_at_1e-6"] = float(grid.iloc[0]["clipped_max_ppr_1e-300"])
    metrics["cfem_boundary_max_success_at_1e-6"] = float(boundary[(boundary.method == "CFEM") & np.isclose(boundary.delta_km, 1e-6)].max_bayes_success.iloc[0])
    metrics["output_scaling_cfem_runtime_growth_4_to_25"] = float(outputs[(outputs.method.str.startswith("CFEM")) & (outputs.outputs == 25)].total_seconds.iloc[0] / outputs[(outputs.method.str.startswith("CFEM")) & (outputs.outputs == 4)].total_seconds.iloc[0])
    (RESULTS / "revision_summary.json").write_text(json.dumps(metrics, indent=2, sort_keys=True) + "\n")
    return metrics


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--only", choices=("ablation", "projective", "triangulation", "exact", "fault", "boundary", "outputs", "all"), default="all")
    args = parser.parse_args()
    selected = {args.only} if args.only != "all" else {"ablation", "projective", "triangulation", "exact", "fault", "boundary", "outputs"}
    if "ablation" in selected: run_ablation(args.force)
    if "projective" in selected: run_projective_audits(args.force)
    if "triangulation" in selected: run_triangulation(args.force)
    if "exact" in selected: run_exact_cone(args.force)
    if "fault" in selected: run_fault_injection(args.force)
    if "boundary" in selected: run_boundary_inference(args.force)
    if "outputs" in selected: run_output_scaling(args.force)
    expected = [RESULTS / f for f in (
        "revision_ablation.csv", "revision_projective_audits.csv", "revision_triangulation.csv",
        "revision_exact_cone.csv", "revision_fault_injection.csv",
        "revision_boundary_inference.csv", "revision_output_scaling.csv")]
    if all(p.exists() for p in expected):
        print(json.dumps(write_summary(), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
