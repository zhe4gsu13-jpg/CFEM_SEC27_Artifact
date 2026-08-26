#!/usr/bin/env python3
"""Exact P1/BDM1 lower certificates for continuous finite-output mDP.

A BDM1 flux is a full affine vector field on each triangle. Its normal trace
is linear on each edge, so two shared endpoint values per interior edge make
H(div) conformity exact. Boundary endpoint values are fixed to zero. A
triangle-local discontinuous P1 multiplier lambda is paired with the flux.
For p in {1,infinity} and P1 costs, every sign-specific dual residual is
affine, hence vertex checks are necessary and sufficient for pointwise dual
feasibility. Floating solutions are repaired in Fraction arithmetic by a
uniform per-triangle shift of all three lambda values.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from time import perf_counter
from typing import Iterable

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import numpy as np
import scipy.sparse as sp
from scipy.optimize import linprog

from export_signed_release import exact_vertices
from run_city_intrinsic_adaptive import triangle_areas


def _bx(x: float, y: float) -> np.ndarray:
    return np.asarray([1.0, x, y, 0.0, 0.0, 0.0])


def _by(x: float, y: float) -> np.ndarray:
    return np.asarray([0.0, 0.0, 0.0, 1.0, x, y])


def _div() -> np.ndarray:
    return np.asarray([0.0, 1.0, 0.0, 0.0, 0.0, 1.0])


def _bxq(x: Fraction, y: Fraction) -> list[Fraction]:
    z = Fraction(0)
    return [Fraction(1), x, y, z, z, z]


def _byq(x: Fraction, y: Fraction) -> list[Fraction]:
    z = Fraction(0)
    return [z, z, z, Fraction(1), x, y]


def _divq() -> list[Fraction]:
    z = Fraction(0)
    return [z, Fraction(1), z, z, z, Fraction(1)]


def _dotq(a: Iterable[Fraction], b: Iterable[Fraction]) -> Fraction:
    return sum((x * y for x, y in zip(a, b)), Fraction(0))


def _invq(matrix: list[list[Fraction]]) -> list[list[Fraction]]:
    n = len(matrix)
    aug = [row[:] + [Fraction(int(i == j)) for j in range(n)] for i, row in enumerate(matrix)]
    for c in range(n):
        p = max(range(c, n), key=lambda r: abs(aug[r][c]))
        if aug[p][c] == 0:
            raise RuntimeError("singular BDM1 DOF matrix")
        aug[c], aug[p] = aug[p], aug[c]
        d = aug[c][c]
        aug[c] = [v / d for v in aug[c]]
        for r in range(n):
            if r == c:
                continue
            f = aug[r][c]
            if f:
                aug[r] = [a - f * b for a, b in zip(aug[r], aug[c])]
    return [row[n:] for row in aug]


def _matvecq(matrix: list[list[Fraction]], vector: list[Fraction]) -> list[Fraction]:
    return [_dotq(row, vector) for row in matrix]


def _normal(vertices: np.ndarray, edge: tuple[int, int]) -> np.ndarray:
    i, j = edge
    d = vertices[j] - vertices[i]
    scale = float(abs(d[0]) + abs(d[1]))
    if scale <= 0:
        raise RuntimeError("zero edge")
    return np.asarray([d[1] / scale, -d[0] / scale])


def _normalq(vertices: list[tuple[Fraction, Fraction]], edge: tuple[int, int]) -> tuple[Fraction, Fraction]:
    i, j = edge
    dx = vertices[j][0] - vertices[i][0]
    dy = vertices[j][1] - vertices[i][1]
    scale = abs(dx) + abs(dy)
    if not scale:
        raise RuntimeError("zero edge")
    return dy / scale, -dx / scale


@dataclass(frozen=True)
class Structure:
    interior: tuple[tuple[int, int], ...]
    boundary: tuple[tuple[int, int], ...]
    index: dict[tuple[int, int], int]
    touches: dict[tuple[int, int], tuple[int, ...]]
    tri_edges: tuple[tuple[tuple[int, int], tuple[int, int], tuple[int, int]], ...]


def structure(triangles: np.ndarray) -> Structure:
    touch: dict[tuple[int, int], list[int]] = {}
    tri_edges = []
    for ti, tri in enumerate(np.asarray(triangles, dtype=np.int64)):
        edges = []
        for a, b in ((tri[1], tri[2]), (tri[2], tri[0]), (tri[0], tri[1])):
            e = tuple(sorted((int(a), int(b))))
            edges.append(e); touch.setdefault(e, []).append(ti)
        tri_edges.append(tuple(edges))
    if any(len(v) not in (1, 2) for v in touch.values()):
        raise RuntimeError("nonmanifold")
    interior = tuple(sorted(e for e, v in touch.items() if len(v) == 2))
    boundary = tuple(sorted(e for e, v in touch.items() if len(v) == 1))
    return Structure(interior, boundary, {e: i for i, e in enumerate(interior)},
                     {e: tuple(sorted(v)) for e, v in touch.items()}, tuple(tri_edges))


def signs(metric_p: int) -> tuple[tuple[int, int], ...]:
    if metric_p == 1:
        return ((-1, -1), (-1, 1), (1, -1), (1, 1))
    if metric_p == -1:
        return ((-1, 0), (1, 0), (0, -1), (0, 1))
    raise ValueError("metric_p must be 1 or -1 (infinity)")


def local_matrix(vertices: np.ndarray, tri_edges: tuple[tuple[int, int], ...]) -> np.ndarray:
    rows = []
    for e in tri_edges:
        n = _normal(vertices, e)
        for vid in e:
            x, y = vertices[vid]
            rows.append(n[0] * _bx(x, y) + n[1] * _by(x, y))
    m = np.asarray(rows)
    if m.shape != (6, 6):
        raise AssertionError(m.shape)
    return m


def local_matrix_q(vertices: list[tuple[Fraction, Fraction]], tri_edges: tuple[tuple[int, int], ...]) -> list[list[Fraction]]:
    rows = []
    for e in tri_edges:
        nx, ny = _normalq(vertices, e)
        for vid in e:
            x, y = vertices[vid]
            rows.append([nx * a + ny * b for a, b in zip(_bxq(x, y), _byq(x, y))])
    return rows


def _local_form(weights: np.ndarray, variables: list[int | None]) -> dict[int, float]:
    out: dict[int, float] = {}
    for w, idx in zip(weights, variables):
        if idx is not None and abs(w) > 1e-15:
            out[idx] = out.get(idx, 0.0) + float(w)
    return out


def _merge(*parts: tuple[float, dict[int, float]]) -> dict[int, float]:
    out: dict[int, float] = {}
    for s, f in parts:
        for i, v in f.items():
            out[i] = out.get(i, 0.0) + s * v
    return {i: v for i, v in out.items() if abs(v) > 1e-14}


def solve_bdm1_dual(vertices: np.ndarray, triangles: np.ndarray, cost_nodal: np.ndarray,
                    epsilon: float, metric_p: int = 1, method: str = "highs-ipm") -> dict[str, object]:
    started = perf_counter()
    vertices = np.asarray(vertices, dtype=float)
    triangles = np.asarray(triangles, dtype=np.int64)
    cost_nodal = np.asarray(cost_nodal, dtype=float)
    st = structure(triangles)
    T, K, E = len(triangles), cost_nodal.shape[1], len(st.interior)

    edge_vars = 2 * E * K
    lambda_base = edge_vars
    nvars = edge_vars + 3 * T

    def evar(ei: int, ep: int, k: int) -> int:
        return (2 * ei + ep) * K + k

    def lvar(ti: int, r: int) -> int:
        return lambda_base + 3 * ti + r

    areas = triangle_areas(vertices, triangles)
    objective = np.zeros(nvars)
    for ti, a in enumerate(areas):
        objective[lambda_base + 3 * ti:lambda_base + 3 * ti + 3] = -a / 3.0

    rr: list[int] = []; cc: list[int] = []; dd: list[float] = []; bb: list[float] = []
    def add(form: dict[int, float], bound: float) -> None:
        r = len(bb)
        for i, v in form.items():
            rr.append(r); cc.append(i); dd.append(v)
        bb.append(float(bound))

    conds = []
    div_basis = _div()
    for ti, tri in enumerate(triangles):
        M = local_matrix(vertices, st.tri_edges[ti])
        conds.append(float(np.linalg.cond(M)))
        inv = np.linalg.inv(M)
        for k in range(K):
            local_vars: list[int | None] = []
            for e in st.tri_edges[ti]:
                if e in st.index:
                    ei = st.index[e]
                    local_vars.extend((evar(ei, 0, k), evar(ei, 1, k)))
                else:
                    local_vars.extend((None, None))
            div_form = _local_form(div_basis @ inv, local_vars)
            for r, vid in enumerate(tri):
                x, y = vertices[int(vid)]
                px = _local_form(_bx(x, y) @ inv, local_vars)
                py = _local_form(_by(x, y) @ inv, local_vars)
                lam = {lvar(ti, r): 1.0}
                for sx, sy in signs(metric_p):
                    form = _merge((1.0, lam), (1.0, div_form), (epsilon * sx, px), (epsilon * sy, py))
                    add(form, cost_nodal[int(vid), k])

    A = sp.csr_matrix((dd, (rr, cc)), shape=(len(bb), nvars))
    t0 = perf_counter()
    res = linprog(objective, A_ub=A, b_ub=np.asarray(bb), bounds=[(None, None)] * nvars,
                  method=method, options={"primal_feasibility_tolerance": 1e-9,
                                          "dual_feasibility_tolerance": 1e-9,
                                          "ipm_optimality_tolerance": 1e-9,
                                          "presolve": True})
    solve_seconds = perf_counter() - t0
    if not res.success:
        raise RuntimeError(f"BDM1 LP failed: {res.message}")
    edge = np.asarray(res.x[:edge_vars]).reshape(E, 2, K)
    lam = np.asarray(res.x[lambda_base:]).reshape(T, 3)
    t1 = perf_counter()
    cert = exact_repair(vertices, triangles, cost_nodal, epsilon, metric_p, edge, lam)
    repair_seconds = perf_counter() - t1
    maxviol = float(np.max(A @ np.asarray(res.x) - np.asarray(bb)))
    return {"certificate": cert, "exact_lower": float(cert["lower"]),
            "floating_objective": float(-res.fun), "repair_loss": float(-res.fun) - float(cert["lower"]),
            "variables": nvars, "inequalities": len(bb), "interior_edges": E,
            "boundary_edges": len(st.boundary), "solve_seconds": solve_seconds,
            "repair_seconds": repair_seconds, "total_seconds": perf_counter() - started,
            "solver_status": int(res.status), "solver_message": str(res.message),
            "solver_iterations": int(getattr(res, "nit", -1)),
            "floating_max_row_violation": maxviol,
            "max_local_dof_condition": max(conds), "edge_dofs_float": edge, "lambda_float": lam}


def exact_repair(vertices: np.ndarray, triangles: np.ndarray, cost_nodal: np.ndarray,
                 epsilon: float, metric_p: int, edge_float: np.ndarray,
                 lambda_float: np.ndarray) -> dict[str, object]:
    vertices = np.asarray(vertices, dtype=float); triangles = np.asarray(triangles, dtype=np.int64)
    cost_nodal = np.asarray(cost_nodal, dtype=float)
    st = structure(triangles); vf = exact_vertices(vertices)
    cf = [[Fraction.from_float(float(x)) for x in row] for row in cost_nodal]
    eps = Fraction(str(epsilon)); K = cost_nodal.shape[1]
    edge = np.empty(edge_float.shape, dtype=object)
    for idx in np.ndindex(edge_float.shape): edge[idx] = Fraction.from_float(float(edge_float[idx]))
    lam0 = np.empty(lambda_float.shape, dtype=object)
    for idx in np.ndindex(lambda_float.shape): lam0[idx] = Fraction.from_float(float(lambda_float[idx]))

    coeffs: list[list[list[Fraction]]] = []
    repaired: list[list[Fraction]] = []
    areas: list[Fraction] = []
    minres: Fraction | None = None
    maxshift = Fraction(0)
    for ti, tri in enumerate(triangles):
        a, b, c = [vf[int(i)] for i in tri]
        orient = (b[0]-a[0])*(c[1]-a[1]) - (b[1]-a[1])*(c[0]-a[0])
        if orient <= 0: raise RuntimeError("bad orientation")
        areas.append(orient / 2)
        inv = _invq(local_matrix_q(vf, st.tri_edges[ti]))
        tc = []
        for k in range(K):
            dofs: list[Fraction] = []
            for e in st.tri_edges[ti]:
                if e in st.index:
                    ei = st.index[e]; dofs.extend((edge[ei,0,k], edge[ei,1,k]))
                else: dofs.extend((Fraction(0), Fraction(0)))
            tc.append(_matvecq(inv, dofs))
        coeffs.append(tc)
        local_lam = [lam0[ti,r] for r in range(3)]
        residuals = []
        for k in range(K):
            coef = tc[k]; div = _dotq(_divq(), coef)
            for r, vid in enumerate(tri):
                x, y = vf[int(vid)]
                px = _dotq(_bxq(x,y), coef); py = _dotq(_byq(x,y), coef)
                for sx, sy in signs(metric_p):
                    residuals.append(cf[int(vid)][k] - (local_lam[r] + div + eps*(sx*px+sy*py)))
        shift = min(residuals)
        local_lam = [v + shift for v in local_lam]
        repaired.append(local_lam); maxshift = max(maxshift, abs(shift))
        rmin = min(v - shift for v in residuals)
        if rmin < 0: raise AssertionError("repair failed")
        minres = rmin if minres is None else min(minres, rmin)

    # Exact trace check at both endpoints of all interior edges.
    mismatch = Fraction(0)
    for e in st.interior:
        nx, ny = _normalq(vf, e); ta, tb = st.touches[e]
        for vid in e:
            x, y = vf[vid]
            for k in range(K):
                vals=[]
                for ti in (ta,tb):
                    co=coeffs[ti][k]
                    vals.append(nx*_dotq(_bxq(x,y),co)+ny*_dotq(_byq(x,y),co))
                mismatch=max(mismatch,abs(vals[0]-vals[1]))
    if mismatch: raise AssertionError("trace mismatch")
    lower = sum((areas[ti]*sum(repaired[ti],Fraction(0))/3 for ti in range(len(triangles))),Fraction(0))
    return {"schema":"cfem-r11-bdm1-lower-v1", "lower":lower,
            "edge_dofs":edge, "lambda":repaired, "area":areas,
            "interior_edges":st.interior, "boundary_edges":st.boundary,
            "minimum_exact_vertex_residual":minres or Fraction(0),
            "maximum_exact_lambda_shift":maxshift, "max_normal_trace_mismatch":mismatch}


def save_certificate(path: Path, *, city: str, level: int, epsilon: float, metric_p: int,
                     vertices: np.ndarray, triangles: np.ndarray, cost_nodal: np.ndarray,
                     result: dict[str, object]) -> None:
    c=result["certificate"]; edge=c["edge_dofs"]; lam=c["lambda"]
    np.savez_compressed(path,
        schema_version=np.array(c["schema"]), city=np.array(city), level=np.asarray(level,dtype=np.int64),
        epsilon_decimal=np.array(str(epsilon)), metric_p=np.asarray(metric_p,dtype=np.int64),
        vertices=np.asarray(vertices), triangles=np.asarray(triangles,dtype=np.int64), cost_nodal=np.asarray(cost_nodal),
        interior_edges=np.asarray(c["interior_edges"],dtype=np.int64),
        edge_dof_numerator=np.asarray([str(v.numerator) for v in edge.flat]),
        edge_dof_denominator=np.asarray([str(v.denominator) for v in edge.flat]), edge_dof_shape=np.asarray(edge.shape,dtype=np.int64),
        lambda_numerator=np.asarray([str(v.numerator) for row in lam for v in row]),
        lambda_denominator=np.asarray([str(v.denominator) for row in lam for v in row]), lambda_shape=np.asarray((len(lam),3),dtype=np.int64),
        lower_numerator=np.array(str(c["lower"].numerator)), lower_denominator=np.array(str(c["lower"].denominator)),
        minimum_residual_numerator=np.array(str(c["minimum_exact_vertex_residual"].numerator)),
        minimum_residual_denominator=np.array(str(c["minimum_exact_vertex_residual"].denominator)),
        max_trace_mismatch_numerator=np.array(str(c["max_normal_trace_mismatch"].numerator)),
        max_trace_mismatch_denominator=np.array(str(c["max_normal_trace_mismatch"].denominator)),
        floating_objective=np.asarray(result["floating_objective"]), solve_seconds=np.asarray(result["solve_seconds"]),
        repair_seconds=np.asarray(result["repair_seconds"]), solver_iterations=np.asarray(result["solver_iterations"]),
        floating_max_row_violation=np.asarray(result["floating_max_row_violation"]), repair_loss=np.asarray(result["repair_loss"]))
