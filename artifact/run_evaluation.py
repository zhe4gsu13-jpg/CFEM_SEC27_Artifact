#!/usr/bin/env python3
"""Measured evaluation for CFEM-mDP follow-on work.

All objectives are deterministic under fixed benchmark instances.  The main
l2 implementation uses a regular polygon inner approximation to the local
second-order cone.  The scaling factor cos(pi/(2M)) makes every reported
CFEM-M solution a valid exact l2-mDP mechanism; it may be conservative by at
most sec(pi/(2M))-1 relative to the exact SOC constraint.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import platform
import resource
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from time import perf_counter
from typing import Callable, Iterable

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
import scipy
import scipy.sparse as sp
from scipy.optimize import linprog

import mechanism_format

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
MECH = ROOT / "mechanisms"
FIGURES = ROOT / "figures"
for d in (RESULTS, MECH, FIGURES):
    d.mkdir(parents=True, exist_ok=True)

EPSILONS = np.round(np.arange(0.2, 1.61, 0.2), 1)
NETWORKS = ("grid", "corridor", "bridges")
L = 6.0
FINE_N = 12  # 13x13 graph nodes at 0.5 km spacing
PRIMARY_N = 6  # 7x7 optimization anchors; 1 km spacing
K = 16
DESIGN_MARGIN = 1e-3
P2_DIRECTIONS = 8
AIPO_ANGLES = 37
SEED = 260109946
MECHANISM_SCHEMA_VERSION = mechanism_format.SCHEMA_VERSION
NUMERICAL_PROBABILITY_FLOOR = 1e-15


@dataclass
class SolveRecord:
    benchmark: str
    metric_p: int
    epsilon: float
    method: str
    utility: float
    surrogate_utility: float | None
    assembly_seconds: float
    solve_seconds: float
    total_seconds: float
    variables: int
    inequalities: int
    equalities: int
    nonzeros_ub: int
    solver_success: bool
    solver_status: int
    solver_message: str
    iterations: int | None
    epsilon_audit: float | None
    max_primal_residual: float | None
    budget_angle_deg: float | None
    globally_active_outputs: int
    notes: str


@dataclass
class Benchmark:
    name: str
    points: np.ndarray
    prior: np.ndarray
    loss: np.ndarray
    outputs: np.ndarray
    task_prior: np.ndarray
    graph: nx.Graph


# ---------- geometry and benchmark construction ----------

def regular_mesh(n: int, length: float = L):
    xs = np.linspace(0.0, length, n + 1)
    ys = np.linspace(0.0, length, n + 1)
    vertices = np.array([(x, y) for y in ys for x in xs], dtype=float)
    idx = lambda ix, iy: iy * (n + 1) + ix
    triangles: list[tuple[int, int, int]] = []
    for iy in range(n):
        for ix in range(n):
            bl, br = idx(ix, iy), idx(ix + 1, iy)
            tl, tr = idx(ix, iy + 1), idx(ix + 1, iy + 1)
            triangles.extend(((bl, br, tr), (bl, tr, tl)))
    triangles_a = np.asarray(triangles, dtype=np.int32)
    gradients = np.empty((len(triangles), 2, 3), dtype=float)
    for t, tri in enumerate(triangles_a):
        vv = vertices[tri]
        dmat = np.column_stack((vv[1] - vv[0], vv[2] - vv[0]))
        gradients[t] = np.linalg.inv(dmat).T @ np.column_stack((-np.ones(2), np.eye(2)))
    return vertices, triangles_a, gradients


def point_basis(points: np.ndarray, n: int, triangular: bool, length: float = L):
    h = length / n
    ux = np.clip(points[:, 0] / h, 0.0, float(n))
    uy = np.clip(points[:, 1] / h, 0.0, float(n))
    ix = np.minimum(np.floor(ux).astype(int), n - 1)
    iy = np.minimum(np.floor(uy).astype(int), n - 1)
    tx, ty = ux - ix, uy - iy
    idx = lambda xx, yy: yy * (n + 1) + xx
    bl, br = idx(ix, iy), idx(ix + 1, iy)
    tl, tr = idx(ix, iy + 1), idx(ix + 1, iy + 1)
    if not triangular:
        ids = np.column_stack((bl, br, tl, tr)).astype(np.int32)
        weights = np.column_stack(((1 - tx) * (1 - ty), tx * (1 - ty), (1 - tx) * ty, tx * ty))
        return ids, weights
    lower = ty <= tx
    ids = np.empty((len(points), 3), dtype=np.int32)
    weights = np.empty((len(points), 3), dtype=float)
    ids[lower] = np.column_stack((bl[lower], br[lower], tr[lower]))
    weights[lower] = np.column_stack((1 - tx[lower], tx[lower] - ty[lower], ty[lower]))
    ids[~lower] = np.column_stack((bl[~lower], tr[~lower], tl[~lower]))
    weights[~lower] = np.column_stack((1 - ty[~lower], tx[~lower], ty[~lower] - tx[~lower]))
    return ids, weights


def objective_coefficients(
    prior: np.ndarray, loss: np.ndarray, ids: np.ndarray, weights: np.ndarray, vertices: int
):
    c = np.zeros((vertices, loss.shape[1]), dtype=float)
    for a in range(ids.shape[1]):
        np.add.at(c, ids[:, a], prior[:, None] * weights[:, a, None] * loss)
    return c


def _grid_graph(kind: str, n: int = FINE_N, length: float = L):
    m = n + 1
    h = length / n
    coords = np.array([(i * h, j * h) for j in range(m) for i in range(m)], dtype=float)
    g = nx.Graph()
    g.add_nodes_from(range(m * m))
    bridge_rows = {2, m // 2, m - 3}
    river_col = m // 2 - 1
    for j in range(m):
        for i in range(m):
            u = j * m + i
            if i + 1 < m:
                include = not (kind == "bridges" and i == river_col and j not in bridge_rows)
                if include:
                    weight = h
                    if kind == "corridor":
                        weight = h * (0.45 if j in {3, m - 4} else 1.30)
                    if kind == "bridges" and i == river_col:
                        weight = 0.80 * h
                    g.add_edge(u, u + 1, weight=float(weight))
            if j + 1 < m:
                weight = h
                if kind == "corridor":
                    weight = h * (0.55 if i in {3, m - 4} else 1.45)
                if kind == "bridges" and i in {river_col, river_col + 1}:
                    weight = 1.15 * h
                g.add_edge(u, u + m, weight=float(weight))
    if not nx.is_connected(g):
        raise RuntimeError(f"constructed {kind} graph is disconnected")
    return g, coords


def build_benchmark(kind: str) -> Benchmark:
    g, coords = _grid_graph(kind)
    m = FINE_N + 1
    output_pos = (0, 4, 8, 12)
    outputs = np.array([j * m + i for j in output_pos for i in output_pos], dtype=np.int32)
    tasks = outputs.copy()

    task_prior = np.ones(len(tasks), dtype=float)
    for q, node in enumerate(tasks):
        x, y = coords[node]
        if kind == "corridor":
            task_prior[q] = 1.0 + 3.0 * np.exp(-((y - 1.5) ** 2) / 0.30) + 2.0 * np.exp(-((y - 4.5) ** 2) / 0.30)
        elif kind == "bridges":
            task_prior[q] = 1.0 + 2.0 * (x < 2.0) + 2.0 * (x > 4.0) + 2.0 * np.exp(-((y - 3.0) ** 2) / 0.80)
    task_prior /= task_prior.sum()

    distance_to_tasks = np.empty((len(coords), len(tasks)), dtype=float)
    for q_idx, q in enumerate(tasks):
        dd = nx.single_source_dijkstra_path_length(g, int(q), weight="weight")
        distance_to_tasks[:, q_idx] = np.fromiter((dd[i] for i in range(len(coords))), dtype=float)
    output_distances = distance_to_tasks[outputs]
    loss = np.sum(
        task_prior[None, None, :] * np.abs(distance_to_tasks[:, None, :] - output_distances[None, :, :]),
        axis=2,
    )

    if kind == "grid":
        centers = ((1.5, 1.5, 1.0), (4.5, 4.5, 1.0), (1.5, 4.5, 0.6))
    elif kind == "corridor":
        centers = ((1.5, 1.5, 1.0), (4.5, 1.5, 1.0), (3.0, 4.5, 0.8))
    elif kind == "bridges":
        centers = ((1.2, 3.0, 1.0), (4.8, 3.0, 1.0), (3.0, 1.0, 0.5), (3.0, 5.0, 0.5))
    else:
        raise ValueError(kind)
    prior = np.full(len(coords), 0.15, dtype=float)
    for cx, cy, amp in centers:
        prior += amp * np.exp(-((coords[:, 0] - cx) ** 2 + (coords[:, 1] - cy) ** 2) / (2 * 0.8**2))
    prior /= prior.sum()
    return Benchmark(kind, coords, prior, loss, outputs, task_prior, g)


# ---------- common LP helpers ----------

def normalization_matrix(vertices: int, outputs: int):
    rows = np.repeat(np.arange(vertices, dtype=np.int32), outputs)
    cols = np.arange(vertices * outputs, dtype=np.int32)
    data = np.ones(vertices * outputs, dtype=float)
    return sp.csr_matrix((data, (rows, cols)), shape=(vertices, vertices * outputs))


def solve_lp(c, a_ub, b_ub, a_eq, b_eq, *, time_limit: float | None = None):
    options = {
        "primal_feasibility_tolerance": 1e-9,
        "dual_feasibility_tolerance": 1e-9,
        "ipm_optimality_tolerance": 1e-9,
        "presolve": True,
    }
    if time_limit is not None:
        options["time_limit"] = time_limit
    start = perf_counter()
    res = linprog(
        c,
        A_ub=a_ub,
        b_ub=b_ub,
        A_eq=a_eq,
        b_eq=b_eq,
        bounds=(0.0, None),
        method="highs",
        options=options,
    )
    elapsed = perf_counter() - start
    return res, elapsed


def max_residual(res, a_ub, b_ub, a_eq, b_eq):
    if res.x is None:
        return float("nan")
    ub = float(np.max(a_ub @ res.x - b_ub)) if a_ub.shape[0] else 0.0
    eq = float(np.max(np.abs(a_eq @ res.x - b_eq))) if a_eq.shape[0] else 0.0
    lo = float(max(0.0, -np.min(res.x)))
    return max(ub, eq, lo)


def utility(prior, loss, probabilities):
    return float(np.sum(prior[:, None] * loss * probabilities))


def active_output_count(z, tol=1e-9):
    return int(np.sum(np.max(z, axis=0) > tol))


# ---------- CFEM ----------

def assemble_cfem(benchmark: Benchmark, n: int, p: int, epsilon: float, directions: int = P2_DIRECTIONS):
    start = perf_counter()
    vertices, triangles, gradients = regular_mesh(n)
    v, outputs = len(vertices), benchmark.loss.shape[1]
    ids, weights = point_basis(benchmark.points, n, triangular=True)
    cmat = objective_coefficients(benchmark.prior, benchmark.loss, ids, weights, v)
    if p == 1:
        axes = np.eye(2)
        cone_factor = epsilon * (1.0 - DESIGN_MARGIN)
        note = "exact l1 LP"
    elif p == 2:
        axes = np.array(
            [[math.cos(m * math.pi / directions), math.sin(m * math.pi / directions)] for m in range(directions)],
            dtype=float,
        )
        cone_factor = epsilon * (1.0 - DESIGN_MARGIN) * math.cos(math.pi / (2 * directions))
        note = f"{directions}-axis inner approximation; exact l2 represented-field audit"
    else:
        raise ValueError("only p=1 and p=2 are implemented")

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
    if row != nrows:
        raise AssertionError((row, nrows))
    a_ub = sp.csr_matrix((data, (rows, cols)), shape=(nrows, v * outputs))
    b_ub = np.zeros(nrows)
    a_eq = normalization_matrix(v, outputs)
    b_eq = np.ones(v)
    assembly = perf_counter() - start
    return cmat.ravel(), a_ub, b_ub, a_eq, b_eq, (vertices, triangles, gradients, ids, weights), assembly, note


def deploy_cfem(z, ids, weights):
    return np.sum(z[ids] * weights[:, :, None], axis=1)


def audit_cfem(
    z, triangles, gradients, p: int, numerical_floor: float = NUMERICAL_PROBABILITY_FLOOR
):
    """Fail-closed audit of the exact serialized probability field.

    An output is inactive only when its entire serialized column is exactly
    zero.  A partially supported output, negative value, or positive value at
    or below ``numerical_floor`` is never silently discarded.
    """
    z = np.asarray(z, dtype=float)
    if not np.all(np.isfinite(z)) or np.any(z < 0.0):
        return float("inf")
    best = 0.0
    for k in range(z.shape[1]):
        col = z[:, k]
        if np.all(col == 0.0):
            continue
        if np.any(col == 0.0) or np.any((col > 0.0) & (col <= numerical_floor)):
            return float("inf")
        for ti, tri in enumerate(triangles):
            minimum = float(np.min(z[tri, k]))
            if minimum <= numerical_floor:
                return float("inf")
            grad = gradients[ti] @ z[tri, k]
            norm = float(np.max(np.abs(grad))) if p == 1 else float(np.linalg.norm(grad))
            ratio = norm / minimum
            if not math.isfinite(ratio):
                return float("inf")
            best = max(best, ratio)
    return best


def solve_cfem_method(benchmark: Benchmark, p: int, epsilon: float, n=PRIMARY_N, directions=P2_DIRECTIONS):
    c, aub, bub, aeq, beq, geom, assembly, note = assemble_cfem(benchmark, n, p, epsilon, directions)
    res, solve_t = solve_lp(c, aub, bub, aeq, beq)
    if not res.success:
        raise RuntimeError(f"CFEM failed {benchmark.name} p={p} eps={epsilon}: {res.message}")
    vertices, triangles, gradients, ids, weights = geom
    z = res.x.reshape(len(vertices), benchmark.loss.shape[1])
    probs = deploy_cfem(z, ids, weights)
    util = utility(benchmark.prior, benchmark.loss, probs)
    audit = audit_cfem(z, triangles, gradients, p)
    residual = max_residual(res, aub, bub, aeq, beq)
    rec = SolveRecord(
        benchmark.name,
        p,
        epsilon,
        f"CFEM-{directions}" if p == 2 else "CFEM",
        util,
        util,
        assembly,
        solve_t,
        assembly + solve_t,
        len(res.x),
        aub.shape[0],
        aeq.shape[0],
        aub.nnz,
        bool(res.success),
        int(res.status),
        str(res.message),
        int(getattr(res, "nit", -1)),
        audit,
        residual,
        None,
        active_output_count(z),
        note,
    )
    return rec, z


# ---------- AIPO and relaxed AIPO ----------

def grid_edges(n: int):
    idx = lambda ix, iy: iy * (n + 1) + ix
    edges: list[tuple[int, int, int]] = []
    for iy in range(n + 1):
        for ix in range(n):
            edges.append((idx(ix, iy), idx(ix + 1, iy), 0))
    for iy in range(n):
        for ix in range(n + 1):
            edges.append((idx(ix, iy), idx(ix, iy + 1), 1))
    return edges


def assemble_aipo_base(benchmark: Benchmark, n: int):
    start = perf_counter()
    vertices, _, _ = regular_mesh(n)
    v, outputs = len(vertices), benchmark.loss.shape[1]
    ids, weights = point_basis(benchmark.points, n, triangular=False)
    cmat = objective_coefficients(benchmark.prior, benchmark.loss, ids, weights, v)
    aeq = normalization_matrix(v, outputs)
    base = (vertices, ids, weights, grid_edges(n), cmat, aeq, np.ones(v))
    return base, perf_counter() - start


def assemble_aipo_constraints(vertices_count, outputs, edges, budgets, n):
    h = L / n
    nrows = len(edges) * outputs * 2
    rows = np.repeat(np.arange(nrows, dtype=np.int32), 2)
    cols = np.empty(nrows * 2, dtype=np.int32)
    data = np.empty(nrows * 2, dtype=float)
    row = 0
    ptr = 0
    for i, j, axis in edges:
        alpha = math.exp(float(budgets[axis]) * h)
        for k in range(outputs):
            cols[ptr : ptr + 2] = (i * outputs + k, j * outputs + k)
            data[ptr : ptr + 2] = (1.0, -alpha)
            ptr += 2
            row += 1
            cols[ptr : ptr + 2] = (j * outputs + k, i * outputs + k)
            data[ptr : ptr + 2] = (1.0, -alpha)
            ptr += 2
            row += 1
    return sp.csr_matrix((data, (rows, cols)), shape=(nrows, vertices_count * outputs)), np.zeros(nrows)


def deploy_aipo(z, ids, weights):
    local = z[ids]
    active = np.max(z, axis=0) > 1e-10
    logs = np.full((len(ids), z.shape[1]), -np.inf, dtype=float)
    if np.any(active):
        logs[:, active] = np.sum(
            weights[:, :, None] * np.log(np.clip(local[:, :, active], 1e-300, None)), axis=1
        )
    maximum = np.max(logs, axis=1, keepdims=True)
    scores = np.exp(logs - maximum)
    scores[~np.isfinite(scores)] = 0.0
    denom = scores.sum(axis=1, keepdims=True)
    if np.any(denom <= 0):
        raise RuntimeError("AIPO deployment produced empty support")
    return scores / denom


def solve_aipo_method(benchmark: Benchmark, p: int, epsilon: float, n=PRIMARY_N, relaxed=False):
    base, base_assembly = assemble_aipo_base(benchmark, n)
    vertices, ids, weights, edges, cmat, aeq, beq = base
    v, outputs = len(vertices), benchmark.loss.shape[1]
    angles = np.linspace(0.0, math.pi / 2.0, AIPO_ANGLES) if p == 2 else np.array([math.pi / 4])
    best = None
    total_solve = 0.0
    total_assembly = base_assembly
    max_rows = max_nnz = 0
    messages = []
    for theta in angles:
        if p == 2:
            radius = epsilon if relaxed else epsilon / 2.0
            budgets = (radius * math.cos(theta), radius * math.sin(theta))
        elif p == 1:
            budget = epsilon if relaxed else epsilon / 2.0
            budgets = (budget, budget)
        else:
            raise ValueError(p)
        t0 = perf_counter()
        aub, bub = assemble_aipo_constraints(v, outputs, edges, budgets, n)
        total_assembly += perf_counter() - t0
        max_rows, max_nnz = aub.shape[0], aub.nnz
        res, st = solve_lp(cmat.ravel(), aub, bub, aeq, beq)
        total_solve += st
        messages.append(str(res.message))
        if not res.success:
            continue
        z = res.x.reshape(v, outputs)
        deployed = deploy_aipo(z, ids, weights)
        util = utility(benchmark.prior, benchmark.loss, deployed)
        candidate = (util, float(res.fun), theta, z, res, aub, bub)
        if best is None or candidate[0] < best[0] - 1e-12:
            best = candidate
    if best is None:
        raise RuntimeError(f"all AIPO solves failed {benchmark.name} p={p} eps={epsilon}")
    util, surrogate, theta, z, res, aub, bub = best
    residual = max_residual(res, aub, bub, aeq, beq)
    label = "AIPO-R" if relaxed else "AIPO"
    note = (
        "relaxed pre-normalization budget; no continuous target guarantee"
        if relaxed
        else f"published factor-two sufficient construction; {len(angles)} budget allocations"
    )
    rec = SolveRecord(
        benchmark.name,
        p,
        epsilon,
        label,
        util,
        surrogate,
        total_assembly,
        total_solve,
        total_assembly + total_solve,
        v * outputs,
        max_rows,
        aeq.shape[0],
        max_nnz,
        True,
        int(res.status),
        "; ".join(sorted(set(messages))),
        int(getattr(res, "nit", -1)),
        None,
        residual,
        math.degrees(theta) if p == 2 else None,
        active_output_count(z),
        note,
    )
    return rec, z


# ---------- coarse discretized LP ----------

def assemble_discrete_lp(benchmark: Benchmark, p: int, epsilon: float, n=PRIMARY_N):
    start = perf_counter()
    vertices, _, _ = regular_mesh(n)
    v, outputs = len(vertices), benchmark.loss.shape[1]
    h = L / n
    ix = np.clip(np.rint(benchmark.points[:, 0] / h).astype(int), 0, n)
    iy = np.clip(np.rint(benchmark.points[:, 1] / h).astype(int), 0, n)
    mapping = iy * (n + 1) + ix
    cmat = np.zeros((v, outputs), dtype=float)
    np.add.at(cmat, mapping, benchmark.prior[:, None] * benchmark.loss)

    pair_count = v * (v - 1) // 2
    nrows = pair_count * outputs * 2
    rows = np.repeat(np.arange(nrows, dtype=np.int32), 2)
    cols = np.empty(nrows * 2, dtype=np.int32)
    data = np.empty(nrows * 2, dtype=float)
    ptr = 0
    row = 0
    for i in range(v - 1):
        delta = vertices[i + 1 :] - vertices[i]
        distances = np.sum(np.abs(delta), axis=1) if p == 1 else np.linalg.norm(delta, axis=1)
        for offset, distance in enumerate(distances, 1):
            j = i + offset
            alpha = math.exp(epsilon * (1 - DESIGN_MARGIN) * float(distance))
            for k in range(outputs):
                cols[ptr : ptr + 2] = (i * outputs + k, j * outputs + k)
                data[ptr : ptr + 2] = (1.0, -alpha)
                ptr += 2
                row += 1
                cols[ptr : ptr + 2] = (j * outputs + k, i * outputs + k)
                data[ptr : ptr + 2] = (1.0, -alpha)
                ptr += 2
                row += 1
    aub = sp.csr_matrix((data, (rows, cols)), shape=(nrows, v * outputs))
    aeq = normalization_matrix(v, outputs)
    assembly = perf_counter() - start
    return cmat.ravel(), aub, np.zeros(nrows), aeq, np.ones(v), (vertices, mapping), assembly


def solve_discrete_method(benchmark: Benchmark, p: int, epsilon: float, n=PRIMARY_N):
    c, aub, bub, aeq, beq, geom, assembly = assemble_discrete_lp(benchmark, p, epsilon, n)
    res, st = solve_lp(c, aub, bub, aeq, beq)
    if not res.success:
        raise RuntimeError(f"discrete LP failed: {res.message}")
    vertices, mapping = geom
    z = res.x.reshape(len(vertices), benchmark.loss.shape[1])
    probs = z[mapping]
    util = utility(benchmark.prior, benchmark.loss, probs)
    rec = SolveRecord(
        benchmark.name,
        p,
        epsilon,
        "Grid-LP",
        util,
        util,
        assembly,
        st,
        assembly + st,
        len(res.x),
        aub.shape[0],
        aeq.shape[0],
        aub.nnz,
        True,
        int(res.status),
        str(res.message),
        int(getattr(res, "nit", -1)),
        None,
        max_residual(res, aub, bub, aeq, beq),
        None,
        active_output_count(z),
        "all-pair constraints on coarse representatives; nearest-cell continuous extension",
    )
    return rec, z


# ---------- finite-node LP relaxation lower benchmark ----------

def fine_neighbor_edges(p: int):
    n = FINE_N
    m = n + 1
    offsets = [(1, 0), (0, 1)] if p == 1 else [(1, 0), (0, 1), (1, 1), (1, -1)]
    edges = []
    for j in range(m):
        for i in range(m):
            u = j * m + i
            for di, dj in offsets:
                ii, jj = i + di, j + dj
                if 0 <= ii < m and 0 <= jj < m:
                    v = jj * m + ii
                    dist = (abs(di) + abs(dj)) * (L / n) if p == 1 else math.hypot(di, dj) * (L / n)
                    edges.append((u, v, dist))
    return edges


def solve_node_relaxation(benchmark: Benchmark, p: int, epsilon: float):
    start = perf_counter()
    v = len(benchmark.points)
    outputs = benchmark.loss.shape[1]
    cmat = benchmark.prior[:, None] * benchmark.loss
    edges = fine_neighbor_edges(p)
    nrows = len(edges) * outputs * 2
    rows = np.repeat(np.arange(nrows, dtype=np.int32), 2)
    cols = np.empty(nrows * 2, dtype=np.int32)
    data = np.empty(nrows * 2, dtype=float)
    ptr = 0
    row = 0
    for i, j, dist in edges:
        alpha = math.exp(epsilon * float(dist))
        for k in range(outputs):
            cols[ptr : ptr + 2] = (i * outputs + k, j * outputs + k)
            data[ptr : ptr + 2] = (1.0, -alpha)
            ptr += 2
            row += 1
            cols[ptr : ptr + 2] = (j * outputs + k, i * outputs + k)
            data[ptr : ptr + 2] = (1.0, -alpha)
            ptr += 2
            row += 1
    aub = sp.csr_matrix((data, (rows, cols)), shape=(nrows, v * outputs))
    aeq = normalization_matrix(v, outputs)
    assembly = perf_counter() - start
    res, st = solve_lp(cmat.ravel(), aub, np.zeros(nrows), aeq, np.ones(v))
    if not res.success:
        raise RuntimeError(f"node relaxation failed: {res.message}")
    z = res.x.reshape(v, outputs)
    util_value = float(res.fun)
    rec = SolveRecord(
        benchmark.name,
        p,
        epsilon,
        "Node-LP-LB",
        util_value,
        util_value,
        assembly,
        st,
        assembly + st,
        len(res.x),
        aub.shape[0],
        aeq.shape[0],
        aub.nnz,
        True,
        int(res.status),
        str(res.message),
        int(getattr(res, "nit", -1)),
        None,
        max_residual(res, aub, np.zeros(nrows), aeq, np.ones(v)),
        None,
        active_output_count(z),
        "finite-node relaxation: 4-neighbor (l1) or 8-neighbor (l2); valid lower benchmark for empirical objective",
    )
    return rec, z


# ---------- predefined mechanisms ----------

def metric_distance(points, output_coords, p):
    delta = points[:, None, :] - output_coords[None, :, :]
    return np.sum(np.abs(delta), axis=2) if p == 1 else np.linalg.norm(delta, axis=2)


def exponential_mechanism(benchmark: Benchmark, p: int, epsilon: float):
    output_coords = benchmark.points[benchmark.outputs]
    d = metric_distance(benchmark.points, output_coords, p)
    score = -0.5 * epsilon * d
    score -= score.max(axis=1, keepdims=True)
    probs = np.exp(score)
    probs /= probs.sum(axis=1, keepdims=True)
    return probs


def bayesian_remapping(benchmark: Benchmark, base_probs: np.ndarray):
    joint = benchmark.prior[:, None] * base_probs
    remap = np.empty(base_probs.shape[1], dtype=np.int32)
    for y in range(base_probs.shape[1]):
        expected = np.sum(joint[:, y, None] * benchmark.loss, axis=0)
        remap[y] = int(np.argmin(expected))
    probs = np.zeros_like(base_probs)
    for y, dest in enumerate(remap):
        probs[:, dest] += base_probs[:, y]
    return probs, remap


def predefined_records(benchmark: Benchmark, p: int, epsilon: float):
    start = perf_counter()
    em = exponential_mechanism(benchmark, p, epsilon)
    em_t = perf_counter() - start
    em_rec = SolveRecord(
        benchmark.name,
        p,
        epsilon,
        "EM",
        utility(benchmark.prior, benchmark.loss, em),
        None,
        0.0,
        em_t,
        em_t,
        0,
        0,
        0,
        0,
        True,
        0,
        "closed-form",
        None,
        epsilon,
        0.0,
        None,
        int(np.sum(np.max(em, axis=0) > 1e-12)),
        "epsilon/2 exponential score; analytically epsilon-mDP",
    )
    start = perf_counter()
    rmp, remap = bayesian_remapping(benchmark, em)
    rmp_t = perf_counter() - start
    rmp_rec = SolveRecord(
        benchmark.name,
        p,
        epsilon,
        "RMP",
        utility(benchmark.prior, benchmark.loss, rmp),
        None,
        0.0,
        rmp_t,
        rmp_t,
        0,
        0,
        0,
        0,
        True,
        0,
        "closed-form post-processing",
        None,
        epsilon,
        0.0,
        None,
        int(np.sum(np.max(rmp, axis=0) > 1e-12)),
        f"Bayesian remapping of EM; {len(np.unique(remap))} active reports",
    )
    return (em_rec, em), (rmp_rec, rmp)


# ---------- mechanism persistence and evaluation dispatch ----------

def mechanism_path(benchmark, p, epsilon, method, n=PRIMARY_N, directions=P2_DIRECTIONS):
    safe = method.replace("/", "_").replace(" ", "_")
    return MECH / f"{benchmark}_p{p}_eps{epsilon:.1f}_{safe}_n{n}_m{directions}.npz"


def save_mechanism(
    path: Path,
    z: np.ndarray,
    *,
    representation: str | None = None,
    vertices: np.ndarray | None = None,
    triangles: np.ndarray | None = None,
    active_outputs: np.ndarray | None = None,
    domain: tuple[float, float, float, float] = (0.0, L, 0.0, L),
    **metadata,
):
    """Persist a mechanism; certified representations use the strict v2 schema."""
    if representation is None:
        payload: dict[str, np.ndarray] = {
            "z": np.asarray(z),
            "metadata": np.array(json.dumps(metadata, sort_keys=True)),
        }
        np.savez_compressed(path, **payload)
        return

    if vertices is None:
        raise ValueError("certified representation requires serialized vertices")
    active_mask = None
    if representation == "projective-orthotope":
        if active_outputs is None:
            raise ValueError("projective representation requires active output indices")
        active_mask = np.zeros(np.asarray(z).shape[1], dtype=np.bool_)
        active_mask[np.asarray(active_outputs, dtype=np.int64)] = True

    payload = mechanism_format.build_payload(
        z,
        representation=representation,
        benchmark=str(metadata["benchmark"]),
        method=str(metadata["method"]),
        metric_p=float(metadata["p"]),
        epsilon=float(metadata["epsilon"]),
        vertices=np.asarray(vertices, dtype=float),
        triangles=None if triangles is None else np.asarray(triangles, dtype=np.int64),
        locator_triangles=None if triangles is None else np.asarray(triangles, dtype=np.int64),
        active_mask=active_mask,
        domain=domain,
    )
    mechanism_format.save_payload(path, payload)


def run_primary(force=False):
    all_records: list[SolveRecord] = []
    for name in NETWORKS:
        bench = build_benchmark(name)
        for p in (2, 1):
            for eps in EPSILONS:
                print(f"[{name}] p={p} eps={eps:.1f}", flush=True)
                for method, fn in (
                    ("CFEM", lambda: solve_cfem_method(bench, p, float(eps))),
                    ("AIPO", lambda: solve_aipo_method(bench, p, float(eps), relaxed=False)),
                    ("AIPO-R", lambda: solve_aipo_method(bench, p, float(eps), relaxed=True)),
                    ("Grid-LP", lambda: solve_discrete_method(bench, p, float(eps))),
                    ("Node-LP-LB", lambda: solve_node_relaxation(bench, p, float(eps))),
                ):
                    path = mechanism_path(name, p, float(eps), method)
                    record_json = path.with_suffix(".json")
                    if path.exists() and record_json.exists() and not force:
                        with open(record_json) as f:
                            all_records.append(SolveRecord(**json.load(f)))
                        continue
                    rec, z = fn()
                    if method == "CFEM":
                        vertices, triangles, _ = regular_mesh(PRIMARY_N)
                        save_mechanism(
                            path, z, representation="p1-simplicial",
                            vertices=vertices, triangles=triangles,
                            benchmark=name, p=p, epsilon=float(eps), method=rec.method,
                        )
                    else:
                        save_mechanism(path, z, benchmark=name, p=p, epsilon=float(eps), method=rec.method)
                    with open(record_json, "w") as f:
                        json.dump(asdict(rec), f, indent=2)
                    all_records.append(rec)
                for rec, probs in predefined_records(bench, p, float(eps)):
                    all_records.append(rec)
                    path = mechanism_path(name, p, float(eps), rec.method)
                    save_mechanism(path, probs, benchmark=name, p=p, epsilon=float(eps), method=rec.method, probabilities=True)
    pd.DataFrame([asdict(x) for x in all_records]).to_csv(RESULTS / "primary_results.csv", index=False)
    return all_records


# ---------- probability evaluation at arbitrary points ----------

def load_z(name, p, eps, method, n=PRIMARY_N, directions=P2_DIRECTIONS):
    return np.load(mechanism_path(name, p, eps, method, n, directions), allow_pickle=False)["z"]


def probabilities_at(points, benchmark: Benchmark, p: int, eps: float, method: str, n=PRIMARY_N, directions=P2_DIRECTIONS):
    z = load_z(benchmark.name, p, eps, method, n, directions)
    if method == "CFEM":
        ids, w = point_basis(points, n, triangular=True)
        return deploy_cfem(z, ids, w)
    if method in {"AIPO", "AIPO-R"}:
        ids, w = point_basis(points, n, triangular=False)
        return deploy_aipo(z, ids, w)
    if method == "Grid-LP":
        h = L / n
        ix = np.clip(np.rint(points[:, 0] / h).astype(int), 0, n)
        iy = np.clip(np.rint(points[:, 1] / h).astype(int), 0, n)
        return z[iy * (n + 1) + ix]
    if method in {"EM", "RMP"}:
        # persisted object is already probabilities only at benchmark nodes; recompute for arbitrary points.
        output_coords = benchmark.points[benchmark.outputs]
        d = metric_distance(points, output_coords, p)
        score = -0.5 * eps * d
        score -= score.max(axis=1, keepdims=True)
        em = np.exp(score)
        em /= em.sum(axis=1, keepdims=True)
        if method == "EM":
            return em
        base_nodes = exponential_mechanism(benchmark, p, eps)
        _, remap = bayesian_remapping(benchmark, base_nodes)
        out = np.zeros_like(em)
        for y, dest in enumerate(remap):
            out[:, dest] += em[:, y]
        return out
    raise ValueError(method)


def sampled_ppr(probs, points, pairs, p, epsilon, tol=1e-9):
    i, j = pairs[:, 0], pairs[:, 1]
    delta = points[i] - points[j]
    dist = np.sum(np.abs(delta), axis=1) if p == 1 else np.linalg.norm(delta, axis=1)
    valid = dist > 0
    i, j, dist = i[valid], j[valid], dist[valid]
    active = np.max(probs, axis=0) > 1e-12
    logp = np.log(np.clip(probs[:, active], 1e-300, None))
    max_ppr = 0.0
    violations = 0
    values = np.empty(len(i), dtype=float)
    chunk = 5000
    for s in range(0, len(i), chunk):
        e = min(len(i), s + chunk)
        val = np.max(np.abs(logp[i[s:e]] - logp[j[s:e]]), axis=1) / dist[s:e]
        values[s:e] = val
        max_ppr = max(max_ppr, float(np.max(val)))
        violations += int(np.sum(val > epsilon + tol))
    return max_ppr, violations / len(i), np.quantile(values, [0.5, 0.9, 0.99, 0.999])


def run_privacy(force=False):
    out_path = RESULTS / "privacy_results.csv"
    if out_path.exists() and not force:
        return pd.read_csv(out_path)
    rng = np.random.default_rng(SEED)
    sample_points = rng.uniform(0.0, L, size=(1000, 2))
    pair_count = 100_000
    pairs = rng.integers(0, len(sample_points), size=(pair_count, 2))
    same = pairs[:, 0] == pairs[:, 1]
    pairs[same, 1] = (pairs[same, 1] + 1) % len(sample_points)
    rows = []
    for name in NETWORKS:
        bench = build_benchmark(name)
        for p in (2, 1):
            for eps in EPSILONS:
                for method in ("CFEM", "AIPO", "AIPO-R", "Grid-LP", "EM", "RMP"):
                    probs = probabilities_at(sample_points, bench, p, float(eps), method)
                    mx, vr, qs = sampled_ppr(probs, sample_points, pairs, p, float(eps))
                    rows.append(
                        {
                            "benchmark": name,
                            "metric_p": p,
                            "epsilon": eps,
                            "method": method,
                            "sampled_max_ppr": mx,
                            "pair_violation_ratio": vr,
                            "ppr_median": qs[0],
                            "ppr_p90": qs[1],
                            "ppr_p99": qs[2],
                            "ppr_p999": qs[3],
                            "sample_points": len(sample_points),
                            "sample_pairs": len(pairs),
                        }
                    )
    df = pd.DataFrame(rows)
    df.to_csv(out_path, index=False)
    return df


# ---------- boundary stress ----------

def run_boundary_stress(force=False):
    out_path = RESULTS / "boundary_stress.csv"
    if out_path.exists() and not force:
        return pd.read_csv(out_path)
    name, p, eps = "corridor", 2, 0.8
    bench = build_benchmark(name)
    boundary_x = 3.0  # a primary grid representative boundary under nearest mapping is at 2.5 or 3.5; choose 2.5
    boundary_x = 2.5
    ys = np.linspace(0.25, 5.75, 200)
    rows = []
    for delta in (1e-1, 1e-2, 1e-3, 1e-4, 1e-5):
        left = np.column_stack((np.full_like(ys, boundary_x - delta / 2), ys))
        right = np.column_stack((np.full_like(ys, boundary_x + delta / 2), ys))
        points = np.vstack((left, right))
        pairs = np.column_stack((np.arange(len(ys)), np.arange(len(ys), 2 * len(ys))))
        for method in ("CFEM", "AIPO"):
            probs = probabilities_at(points, bench, p, eps, method)
            mx, vr, qs = sampled_ppr(probs, points, pairs, p, eps)
            rows.append({"delta_km": delta, "method": method, "max_ppr": mx, "violation_ratio": vr})
    df = pd.DataFrame(rows)
    df.to_csv(out_path, index=False)
    return df


# ---------- mesh and cone granularity ----------

def solve_cfem_custom(bench, p, eps, n, directions):
    rec, z = solve_cfem_method(bench, p, eps, n=n, directions=directions)
    return rec, z


def solve_aipo_custom(bench, p, eps, n):
    return solve_aipo_method(bench, p, eps, n=n, relaxed=False)


def run_scaling(force=False):
    out_path = RESULTS / "scaling_results.csv"
    if out_path.exists() and not force:
        return pd.read_csv(out_path)
    bench = build_benchmark("corridor")
    rows = []
    for n in (2, 4, 8, 16):
        for method in ("CFEM", "AIPO"):
            print(f"scaling n={n} {method}", flush=True)
            if method == "CFEM":
                rec, _ = solve_cfem_custom(bench, 2, 0.8, n, P2_DIRECTIONS)
            else:
                rec, _ = solve_aipo_custom(bench, 2, 0.8, n)
            d = asdict(rec)
            d["mesh_n"] = n
            d["cone_directions"] = P2_DIRECTIONS if method == "CFEM" else np.nan
            rows.append(d)
    for directions in (4, 8, 16):
        print(f"cone directions={directions}", flush=True)
        rec, _ = solve_cfem_custom(bench, 2, 0.8, PRIMARY_N, directions)
        d = asdict(rec)
        d["mesh_n"] = PRIMARY_N
        d["cone_directions"] = directions
        d["method"] = f"CFEM-{directions}dir-sensitivity"
        rows.append(d)
    df = pd.DataFrame(rows)
    df.to_csv(out_path, index=False)
    return df


# ---------- 1D convergence ----------

def solve_1d_cfem(n: int, epsilon=2.0):
    """Solve the 1-D benchmark with exact Gauss quadrature.

    Two-point Gauss--Legendre quadrature is exact here because each objective
    integrand is a quadratic loss times a linear basis function (degree 3).
    """
    h = 1.0 / n
    outputs = 2
    cmat = np.zeros((n + 1, outputs), dtype=float)
    # Two-point Gauss--Legendre on each interval; exact through degree three.
    nodes = np.array([-1.0 / math.sqrt(3.0), 1.0 / math.sqrt(3.0)])
    qweights = np.ones(2)
    for i in range(n):
        a, b = i * h, (i + 1) * h
        xq = 0.5 * (a + b) + 0.5 * h * nodes
        wq = 0.5 * h * qweights
        t = (xq - a) / h
        basis = np.column_stack((1.0 - t, t))
        losses = np.column_stack((xq**2, (1.0 - xq) ** 2))
        for local, vi in enumerate((i, i + 1)):
            cmat[vi] += np.sum(wq[:, None] * basis[:, local, None] * losses, axis=0)

    nrows = n * outputs * 2 * 2
    rows = []
    cols = []
    data = []
    row = 0
    bound = epsilon * (1 - DESIGN_MARGIN)
    for i in range(n):
        grad = np.array([-1 / h, 1 / h])
        for k in range(outputs):
            for sign in (1.0, -1.0):
                for r in range(2):
                    for a, vi in enumerate((i, i + 1)):
                        val = sign * grad[a] - (bound if a == r else 0.0)
                        if abs(val) > 1e-15:
                            rows.append(row)
                            cols.append(vi * outputs + k)
                            data.append(val)
                    row += 1
    aub = sp.csr_matrix((data, (rows, cols)), shape=(nrows, (n + 1) * outputs))
    aeq = normalization_matrix(n + 1, outputs)
    res, st = solve_lp(cmat.ravel(), aub, np.zeros(nrows), aeq, np.ones(n + 1))
    if not res.success:
        raise RuntimeError(res.message)
    z = res.x.reshape(n + 1, outputs)
    return float(res.fun), st, (n + 1) * outputs, aub.shape[0], z

def run_convergence(force=False):
    out_path = RESULTS / "convergence_1d.csv"
    if out_path.exists() and not force:
        return pd.read_csv(out_path)
    rows = []
    for n in (4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048):
        print(f"1d n={n}", flush=True)
        util_value, st, vars_count, constraints, _ = solve_1d_cfem(n)
        rows.append({"n": n, "h": 1 / n, "utility": util_value, "solve_seconds": st, "variables": vars_count, "inequalities": constraints})
    df = pd.DataFrame(rows)
    finest = float(df.iloc[-1].utility)
    df["gap_to_finest"] = df.utility - finest
    # local observed order for positive gaps
    order = [np.nan]
    for i in range(1, len(df)):
        g0, g1 = df.gap_to_finest.iloc[i - 1], df.gap_to_finest.iloc[i]
        order.append(np.log(g0 / g1) / np.log(2) if g0 > 0 and g1 > 0 else np.nan)
    df["observed_order"] = order
    df.to_csv(out_path, index=False)
    return df


# ---------- runtime repetitions ----------

def run_runtime_repeats(force=False, target_repetitions: int = 5):
    """Resume deterministic primary timing until each reported method has N runs."""
    out_path = RESULTS / "runtime_repeats.csv"
    if target_repetitions < 3:
        raise ValueError("target_repetitions must be at least three")
    if out_path.exists() and not force:
        old = pd.read_csv(out_path)
    else:
        old = pd.DataFrame(columns=[
            "benchmark", "method", "repetition", "assembly_seconds",
            "solve_seconds", "total_seconds",
        ])
    # Grid-LP rows from earlier bundles may remain in the CSV, but the revised
    # runtime summary reports only CFEM and AIPO-Cert with five repetitions.
    rows = old.to_dict("records")
    done = {
        (str(r["benchmark"]), str(r["method"]), int(r["repetition"]))
        for r in rows
    }
    eps = 0.8
    for name in NETWORKS:
        bench = build_benchmark(name)
        for method in ("CFEM", "AIPO"):
            for repetition in range(target_repetitions):
                key = (name, method, repetition)
                if key in done:
                    continue
                print(f"runtime {name} {method} rep={repetition}", flush=True)
                if method == "CFEM":
                    rec, _ = solve_cfem_method(bench, 2, eps)
                else:
                    rec, _ = solve_aipo_method(bench, 2, eps)
                rows.append({
                    "benchmark": name,
                    "method": method,
                    "repetition": repetition,
                    "assembly_seconds": rec.assembly_seconds,
                    "solve_seconds": rec.solve_seconds,
                    "total_seconds": rec.total_seconds,
                })
                done.add(key)
                pd.DataFrame(rows).sort_values(
                    ["benchmark", "method", "repetition"]
                ).to_csv(out_path, index=False)
    result = pd.DataFrame(rows).sort_values(["benchmark", "method", "repetition"])
    result.to_csv(out_path, index=False)
    return result


# ---------- figures and summaries ----------

def make_figures():
    primary = pd.read_csv(RESULTS / "primary_results.csv")
    privacy = pd.read_csv(RESULTS / "privacy_results.csv")
    boundary = pd.read_csv(RESULTS / "boundary_stress.csv")
    scaling = pd.read_csv(RESULTS / "scaling_results.csv")
    conv = pd.read_csv(RESULTS / "convergence_1d.csv")

    # Utility curves, one figure per benchmark, l2.
    display_methods = ["CFEM-8", "AIPO", "AIPO-R", "Grid-LP", "EM", "RMP", "Node-LP-LB"]
    for name in NETWORKS:
        fig, ax = plt.subplots(figsize=(6.6, 4.2))
        sub = primary[(primary.benchmark == name) & (primary.metric_p == 2)]
        for method in display_methods:
            d = sub[sub.method == method].sort_values("epsilon")
            if len(d):
                ax.plot(d.epsilon, d.utility, marker="o", label=method)
        ax.set_xlabel(r"Privacy budget $\varepsilon$ (km$^{-1}$)")
        ax.set_ylabel("Expected shortest-path loss (km)")
        ax.set_title(name.capitalize())
        ax.grid(True, alpha=0.25)
        ax.legend(fontsize=8, ncol=2)
        fig.tight_layout()
        fig.savefig(FIGURES / f"utility_{name}_l2.pdf", bbox_inches="tight")
        fig.savefig(FIGURES / f"utility_{name}_l2.png", dpi=200, bbox_inches="tight")
        plt.close(fig)

    # Privacy violations at epsilon=.8.
    fig, ax = plt.subplots(figsize=(7.0, 4.2))
    d = privacy[(privacy.metric_p == 2) & (np.isclose(privacy.epsilon, 0.8))]
    methods = ["CFEM", "AIPO", "AIPO-R", "Grid-LP", "EM", "RMP"]
    x = np.arange(len(NETWORKS))
    width = 0.12
    for mi, method in enumerate(methods):
        vals = [float(d[(d.benchmark == n) & (d.method == method)].pair_violation_ratio.iloc[0]) for n in NETWORKS]
        ax.bar(x + (mi - 2.5) * width, vals, width=width, label=method)
    ax.set_xticks(x, [n.capitalize() for n in NETWORKS])
    ax.set_ylabel("Sampled pair violation ratio")
    ax.set_yscale("symlog", linthresh=1e-6)
    ax.legend(fontsize=8, ncol=3)
    ax.grid(True, axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(FIGURES / "privacy_violations_l2_eps08.pdf", bbox_inches="tight")
    fig.savefig(FIGURES / "privacy_violations_l2_eps08.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    # Boundary divergence.
    fig, ax = plt.subplots(figsize=(6.2, 4.0))
    for method in ("CFEM", "AIPO"):
        dd = boundary[boundary.method == method].sort_values("delta_km")
        ax.loglog(dd.delta_km, dd.max_ppr, marker="o", label=method)
    ax.axhline(0.8, linestyle="--", linewidth=1, label=r"target $\varepsilon$")
    ax.set_xlabel("Across-boundary separation (km)")
    ax.set_ylabel("Maximum sampled PPR (km$^{-1}$)")
    ax.grid(True, which="both", alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIGURES / "boundary_stress.pdf", bbox_inches="tight")
    fig.savefig(FIGURES / "boundary_stress.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    # Scaling utility/time.
    fig, ax1 = plt.subplots(figsize=(6.6, 4.2))
    scale_main = scaling[scaling.method.isin(["CFEM-8", "AIPO"])].sort_values("mesh_n")
    for method in ("CFEM-8", "AIPO"):
        dd = scale_main[scale_main.method == method]
        ax1.plot(dd.mesh_n, dd.utility, marker="o", label=f"{method} utility")
    ax1.set_xlabel("Cells per axis")
    ax1.set_ylabel("Expected loss (km)")
    ax2 = ax1.twinx()
    for method in ("CFEM-8", "AIPO"):
        dd = scale_main[scale_main.method == method]
        ax2.plot(dd.mesh_n, dd.total_seconds, marker="s", linestyle="--", label=f"{method} time")
    ax2.set_ylabel("End-to-end optimization time (s)")
    handles = ax1.get_lines() + ax2.get_lines()
    ax1.legend(handles, [h.get_label() for h in handles], fontsize=8, ncol=2)
    ax1.grid(True, alpha=0.25)
    fig.tight_layout()
    fig.savefig(FIGURES / "mesh_scaling.pdf", bbox_inches="tight")
    fig.savefig(FIGURES / "mesh_scaling.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


    # Cone-direction sensitivity at the primary mesh.
    sens = scaling[scaling.method.str.contains("sensitivity", na=False)].sort_values("cone_directions")
    fig, ax1 = plt.subplots(figsize=(6.2, 4.0))
    ax1.plot(sens.cone_directions, sens.utility, marker="o", label="Expected loss")
    ax1.set_xlabel("Undirected cone axes M")
    ax1.set_ylabel("Expected loss (km)")
    ax2 = ax1.twinx()
    ax2.plot(sens.cone_directions, sens.total_seconds, marker="s", linestyle="--", label="Time")
    ax2.set_ylabel("Optimization time (s)")
    handles = ax1.get_lines() + ax2.get_lines()
    ax1.legend(handles, [h.get_label() for h in handles], fontsize=8)
    ax1.grid(True, alpha=0.25)
    fig.tight_layout()
    fig.savefig(FIGURES / "cone_sensitivity.pdf", bbox_inches="tight")
    fig.savefig(FIGURES / "cone_sensitivity.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    # Controlled road-network benchmarks.
    for name in NETWORKS:
        bench = build_benchmark(name)
        fig, ax = plt.subplots(figsize=(4.4, 4.4))
        pos = {i: tuple(bench.points[i]) for i in range(len(bench.points))}
        widths = [0.5 + 1.4 * (0.725 - d["weight"]) / (0.725 - 0.225) if name == "corridor" else 0.8 for _, _, d in bench.graph.edges(data=True)]
        nx.draw_networkx_edges(bench.graph, pos=pos, ax=ax, width=widths, alpha=0.65)
        sizes = 8.0 + 90.0 * bench.prior / bench.prior.max()
        ax.scatter(bench.points[:, 0], bench.points[:, 1], s=sizes, alpha=0.55, label="Input prior")
        out = bench.points[bench.outputs]
        ax.scatter(out[:, 0], out[:, 1], marker="s", s=45, facecolors="none", edgecolors="black", linewidths=0.9, label="Outputs/tasks")
        ax.set_aspect("equal")
        ax.set_xlim(-0.15, L + 0.15); ax.set_ylim(-0.15, L + 0.15)
        ax.set_xlabel("x (km)"); ax.set_ylabel("y (km)")
        ax.set_title(name.capitalize())
        ax.legend(fontsize=8, loc="upper right")
        fig.tight_layout()
        fig.savefig(FIGURES / f"network_{name}.pdf", bbox_inches="tight")
        fig.savefig(FIGURES / f"network_{name}.png", dpi=200, bbox_inches="tight")
        plt.close(fig)
    # 1D convergence.
    fig, ax = plt.subplots(figsize=(6.2, 4.0))
    positive = conv[conv.gap_to_finest > 0]
    ax.loglog(positive.h, positive.gap_to_finest, marker="o", label="measured gap to finest mesh")
    if len(positive) >= 2:
        ref_h = positive.h.to_numpy()
        ref = positive.gap_to_finest.iloc[-1] * (ref_h / ref_h[-1])
        ax.loglog(ref_h, ref, linestyle="--", label=r"$O(h)$ reference")
    ax.set_xlabel("Mesh diameter h")
    ax.set_ylabel("Objective gap")
    ax.grid(True, which="both", alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIGURES / "convergence_1d.pdf", bbox_inches="tight")
    fig.savefig(FIGURES / "convergence_1d.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def write_metadata():
    metadata = {
        "python": sys.version,
        "platform": platform.platform(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "pandas": pd.__version__,
        "networkx": nx.__version__,
        "matplotlib": plt.matplotlib.__version__,
        "seed": SEED,
        "epsilons": EPSILONS.tolist(),
        "primary_mesh_cells_per_axis": PRIMARY_N,
        "fine_graph_edges_per_axis": FINE_N,
        "outputs": K,
        "p2_directions": P2_DIRECTIONS,
        "aipo_budget_angles": AIPO_ANGLES,
        "design_margin": DESIGN_MARGIN,
        "cpu_count": os.cpu_count(),
    }
    with open(RESULTS / "metadata.json", "w") as f:
        json.dump(metadata, f, indent=2)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("primary", "privacy", "boundary", "scaling", "convergence", "runtime", "figures", "all"))
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    write_metadata()
    if args.stage in ("primary", "all"):
        run_primary(args.force)
    if args.stage in ("privacy", "all"):
        run_privacy(args.force)
    if args.stage in ("boundary", "all"):
        run_boundary_stress(args.force)
    if args.stage in ("scaling", "all"):
        run_scaling(args.force)
    if args.stage in ("convergence", "all"):
        run_convergence(args.force)
    if args.stage in ("runtime", "all"):
        run_runtime_repeats(args.force)
    if args.stage in ("figures", "all"):
        make_figures()


if __name__ == "__main__":
    main()
