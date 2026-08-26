#!/usr/bin/env python3
"""Exact RT1/Bernstein lower certificates for continuous finite-output mDP.

The local RT1 field is represented by eight physical-polynomial coefficients

    psi_x = a0 + a1*x + a2*y + b1*x^2 + b2*x*y
    psi_y = c0 + c1*x + c2*y + b1*x*y + b2*y^2.

Its normal trace is linear on every edge.  Global degrees of freedom store the
normal component at both endpoints of each interior edge, while two local
centroid values complete the eight RT1 degrees of freedom.  Boundary normal
values are fixed to zero, and shared edge values make H(div) conformity
algebraic rather than tolerance based.

A discontinuous P1 lambda field is used on each triangle.  For polyhedral
input norms p in {1, infinity}, every sign-specific dual residual is a
quadratic polynomial.  Requiring all six degree-2 Bernstein coefficients to
be nonnegative is an exact, independently replayable sufficient condition for
pointwise dual feasibility.  Floating solutions are converted to exact dyadic
DOFs; each triangle's three lambda coefficients are shifted uniformly by the
minimum exact Bernstein residual, yielding a rational lower certificate.
"""
from __future__ import annotations

import math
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


# Polynomial coefficient order:
# [a0, a1, a2, c0, c1, c2, b1, b2].
def _psi_x_basis(x: float, y: float) -> np.ndarray:
    return np.asarray([1.0, x, y, 0.0, 0.0, 0.0, x * x, x * y], dtype=float)


def _psi_y_basis(x: float, y: float) -> np.ndarray:
    return np.asarray([0.0, 0.0, 0.0, 1.0, x, y, x * y, y * y], dtype=float)


def _div_basis(x: float, y: float) -> np.ndarray:
    return np.asarray([0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 3.0 * x, 3.0 * y], dtype=float)


def _psi_x_basis_fraction(x: Fraction, y: Fraction) -> list[Fraction]:
    z = Fraction(0)
    return [Fraction(1), x, y, z, z, z, x * x, x * y]


def _psi_y_basis_fraction(x: Fraction, y: Fraction) -> list[Fraction]:
    z = Fraction(0)
    return [z, z, z, Fraction(1), x, y, x * y, y * y]


def _div_basis_fraction(x: Fraction, y: Fraction) -> list[Fraction]:
    z = Fraction(0)
    return [z, Fraction(1), z, z, z, Fraction(1), 3 * x, 3 * y]


def _dot_fraction(a: Iterable[Fraction], b: Iterable[Fraction]) -> Fraction:
    return sum((x * y for x, y in zip(a, b)), Fraction(0))


def _invert_fraction_matrix(matrix: list[list[Fraction]]) -> list[list[Fraction]]:
    """Gauss-Jordan inverse for a small exact matrix."""
    n = len(matrix)
    aug = [row[:] + [Fraction(int(i == j)) for j in range(n)] for i, row in enumerate(matrix)]
    for col in range(n):
        pivot = max(range(col, n), key=lambda r: abs(aug[r][col]))
        if aug[pivot][col] == 0:
            raise RuntimeError("singular RT1 degree-of-freedom matrix")
        if pivot != col:
            aug[col], aug[pivot] = aug[pivot], aug[col]
        scale = aug[col][col]
        aug[col] = [v / scale for v in aug[col]]
        for row in range(n):
            if row == col:
                continue
            factor = aug[row][col]
            if factor == 0:
                continue
            aug[row] = [a - factor * b for a, b in zip(aug[row], aug[col])]
    return [row[n:] for row in aug]


def _matvec_fraction(matrix: list[list[Fraction]], vector: list[Fraction]) -> list[Fraction]:
    return [_dot_fraction(row, vector) for row in matrix]


def _global_edge_normal_float(vertices: np.ndarray, edge: tuple[int, int]) -> np.ndarray:
    i, j = edge
    delta = vertices[j] - vertices[i]
    scale = float(abs(delta[0]) + abs(delta[1]))
    if not scale > 0:
        raise RuntimeError("zero-length edge")
    # Rational L1 normalization keeps the degree-of-freedom rows O(1) even
    # under refinement while preserving exact trace equality.
    return np.asarray([delta[1] / scale, -delta[0] / scale], dtype=float)


def _global_edge_normal_fraction(vertices: list[tuple[Fraction, Fraction]], edge: tuple[int, int]) -> tuple[Fraction, Fraction]:
    i, j = edge
    dx = vertices[j][0] - vertices[i][0]
    dy = vertices[j][1] - vertices[i][1]
    scale = abs(dx) + abs(dy)
    if scale == 0:
        raise RuntimeError("zero-length edge")
    return dy / scale, -dx / scale


@dataclass(frozen=True)
class EdgeStructure:
    edges: tuple[tuple[int, int], ...]
    interior: tuple[tuple[int, int], ...]
    boundary: tuple[tuple[int, int], ...]
    edge_index: dict[tuple[int, int], int]
    touches: dict[tuple[int, int], tuple[int, ...]]
    triangle_edges: tuple[tuple[tuple[int, int], tuple[int, int], tuple[int, int]], ...]


def edge_structure(triangles: np.ndarray) -> EdgeStructure:
    touched: dict[tuple[int, int], list[int]] = {}
    tri_edges: list[tuple[tuple[int, int], tuple[int, int], tuple[int, int]]] = []
    for ti, tri in enumerate(np.asarray(triangles, dtype=np.int64)):
        local = []
        for a, b in ((tri[1], tri[2]), (tri[2], tri[0]), (tri[0], tri[1])):
            edge = tuple(sorted((int(a), int(b))))
            local.append(edge)
            touched.setdefault(edge, []).append(ti)
        tri_edges.append(tuple(local))
    if any(len(v) not in (1, 2) for v in touched.values()):
        raise RuntimeError("nonmanifold mesh")
    edges = tuple(sorted(touched))
    interior = tuple(e for e in edges if len(touched[e]) == 2)
    boundary = tuple(e for e in edges if len(touched[e]) == 1)
    return EdgeStructure(
        edges=edges,
        interior=interior,
        boundary=boundary,
        edge_index={e: i for i, e in enumerate(interior)},
        touches={e: tuple(sorted(v)) for e, v in touched.items()},
        triangle_edges=tuple(tri_edges),
    )


def local_dof_matrix(vertices: np.ndarray, tri: np.ndarray, tri_edges: tuple[tuple[int, int], ...]) -> np.ndarray:
    rows: list[np.ndarray] = []
    for edge in tri_edges:
        normal = _global_edge_normal_float(vertices, edge)
        for vertex_id in edge:  # sorted endpoint order
            x, y = vertices[vertex_id]
            rows.append(normal[0] * _psi_x_basis(x, y) + normal[1] * _psi_y_basis(x, y))
    centroid = np.mean(vertices[np.asarray(tri, dtype=np.int64)], axis=0)
    rows.append(_psi_x_basis(float(centroid[0]), float(centroid[1])))
    rows.append(_psi_y_basis(float(centroid[0]), float(centroid[1])))
    matrix = np.asarray(rows, dtype=float)
    if matrix.shape != (8, 8):
        raise AssertionError(matrix.shape)
    return matrix


def local_dof_matrix_fraction(vertices: list[tuple[Fraction, Fraction]], tri: np.ndarray,
                              tri_edges: tuple[tuple[int, int], ...]) -> list[list[Fraction]]:
    rows: list[list[Fraction]] = []
    for edge in tri_edges:
        nx, ny = _global_edge_normal_fraction(vertices, edge)
        for vertex_id in edge:
            x, y = vertices[vertex_id]
            bx = _psi_x_basis_fraction(x, y)
            by = _psi_y_basis_fraction(x, y)
            rows.append([nx * a + ny * b for a, b in zip(bx, by)])
    ids = [int(v) for v in tri]
    cx = sum((vertices[i][0] for i in ids), Fraction(0)) / 3
    cy = sum((vertices[i][1] for i in ids), Fraction(0)) / 3
    rows.append(_psi_x_basis_fraction(cx, cy))
    rows.append(_psi_y_basis_fraction(cx, cy))
    return rows


def sign_vectors(metric_p: int) -> tuple[tuple[int, int], ...]:
    if metric_p == 1:
        return ((-1, -1), (-1, 1), (1, -1), (1, 1))
    if metric_p == -1:  # sentinel for infinity in serialized artifact
        return ((-1, 0), (1, 0), (0, -1), (0, 1))
    raise ValueError("RT1/Bernstein implementation supports p=1 and p=infinity")


def _bernstein_points(tri: np.ndarray) -> tuple[tuple[str, tuple[int, ...]], ...]:
    # Three vertex coefficients and three edge coefficients.
    return (
        ("v", (0,)), ("v", (1,)), ("v", (2,)),
        ("e", (0, 1)), ("e", (1, 2)), ("e", (2, 0)),
    )


def _combine_forms(*terms: tuple[float, dict[int, float]]) -> dict[int, float]:
    out: dict[int, float] = {}
    for scale, form in terms:
        for idx, value in form.items():
            new = out.get(idx, 0.0) + scale * value
            if abs(new) > 1e-15:
                out[idx] = new
            elif idx in out:
                del out[idx]
    return out


def _form_from_local(local_coeff: np.ndarray, local_vars: list[int | None]) -> dict[int, float]:
    form: dict[int, float] = {}
    for weight, idx in zip(local_coeff, local_vars):
        if idx is None or abs(weight) <= 1e-15:
            continue
        form[idx] = form.get(idx, 0.0) + float(weight)
    return form


def _cost_bernstein(cost_values: np.ndarray, kind: str, ids: tuple[int, ...]) -> float:
    if kind == "v":
        return float(cost_values[ids[0]])
    i, j = ids
    return 0.5 * float(cost_values[i] + cost_values[j])


def _eval_point(vertices: np.ndarray, tri: np.ndarray, kind: str, ids: tuple[int, ...]) -> np.ndarray:
    if kind == "v":
        return vertices[int(tri[ids[0]])]
    i, j = ids
    return 0.5 * (vertices[int(tri[i])] + vertices[int(tri[j])])


def _bernstein_form(vertex_forms: list[dict[int, float]], midpoint_form: dict[int, float],
                    kind: str, ids: tuple[int, ...]) -> dict[int, float]:
    if kind == "v":
        return dict(vertex_forms[ids[0]])
    i, j = ids
    return _combine_forms((2.0, midpoint_form), (-0.5, vertex_forms[i]), (-0.5, vertex_forms[j]))


def solve_rt1_bernstein_dual(vertices: np.ndarray, triangles: np.ndarray, cost_nodal: np.ndarray,
                             epsilon: float, metric_p: int = 1,
                             method: str = "highs") -> dict[str, object]:
    """Solve and exactly repair the RT1/Bernstein lower LP."""
    started = perf_counter()
    vertices = np.asarray(vertices, dtype=float)
    triangles = np.asarray(triangles, dtype=np.int64)
    cost_nodal = np.asarray(cost_nodal, dtype=float)
    t_count = len(triangles)
    outputs = cost_nodal.shape[1]
    structure = edge_structure(triangles)
    e_count = len(structure.interior)

    # Global variable blocks.
    edge_base = 0
    edge_vars = 2 * e_count * outputs
    internal_base = edge_vars
    internal_vars = 2 * t_count * outputs
    lambda_base = internal_base + internal_vars
    lambda_vars = 3 * t_count
    nvars = lambda_base + lambda_vars

    def edge_var(edge_i: int, endpoint_pos: int, k: int) -> int:
        return edge_base + (edge_i * 2 + endpoint_pos) * outputs + k

    def internal_var(ti: int, dim: int, k: int) -> int:
        return internal_base + (ti * 2 + dim) * outputs + k

    def lambda_var(ti: int, r: int) -> int:
        return lambda_base + ti * 3 + r

    areas = triangle_areas(vertices, triangles)
    objective = np.zeros(nvars, dtype=float)
    for ti, area in enumerate(areas):
        for r in range(3):
            objective[lambda_var(ti, r)] = -float(area) / 3.0

    rows: list[int] = []
    cols: list[int] = []
    data: list[float] = []
    rhs: list[float] = []

    def add_row(form: dict[int, float], bound: float) -> None:
        rid = len(rhs)
        for idx, value in form.items():
            if abs(value) > 1e-14:
                rows.append(rid); cols.append(idx); data.append(float(value))
        rhs.append(float(bound))

    signs = sign_vectors(metric_p)
    condition_numbers: list[float] = []

    for ti, tri in enumerate(triangles):
        matrix = local_dof_matrix(vertices, tri, structure.triangle_edges[ti])
        condition_numbers.append(float(np.linalg.cond(matrix)))
        inv_matrix = np.linalg.inv(matrix)

        for k in range(outputs):
            local_vars: list[int | None] = []
            for edge in structure.triangle_edges[ti]:
                if edge in structure.edge_index:
                    ei = structure.edge_index[edge]
                    local_vars.extend((edge_var(ei, 0, k), edge_var(ei, 1, k)))
                else:
                    local_vars.extend((None, None))
            local_vars.extend((internal_var(ti, 0, k), internal_var(ti, 1, k)))
            if len(local_vars) != 8:
                raise AssertionError

            # Cache evaluation forms at vertices and edge midpoints.
            psi_x_vertex: list[dict[int, float]] = []
            psi_y_vertex: list[dict[int, float]] = []
            div_vertex: list[dict[int, float]] = []
            for r in range(3):
                x, y = vertices[int(tri[r])]
                psi_x_vertex.append(_form_from_local(_psi_x_basis(x, y) @ inv_matrix, local_vars))
                psi_y_vertex.append(_form_from_local(_psi_y_basis(x, y) @ inv_matrix, local_vars))
                div_vertex.append(_form_from_local(_div_basis(x, y) @ inv_matrix, local_vars))

            for sx, sy in signs:
                lhs_vertex: list[dict[int, float]] = []
                for r in range(3):
                    lam = {lambda_var(ti, r): 1.0}
                    lhs_vertex.append(_combine_forms(
                        (1.0, lam), (1.0, div_vertex[r]),
                        (epsilon * sx, psi_x_vertex[r]),
                        (epsilon * sy, psi_y_vertex[r]),
                    ))

                for kind, ids in _bernstein_points(tri):
                    if kind == "v":
                        form = lhs_vertex[ids[0]]
                    else:
                        i, j = ids
                        point = 0.5 * (vertices[int(tri[i])] + vertices[int(tri[j])])
                        x, y = point
                        psi_x_mid = _form_from_local(_psi_x_basis(x, y) @ inv_matrix, local_vars)
                        psi_y_mid = _form_from_local(_psi_y_basis(x, y) @ inv_matrix, local_vars)
                        div_mid = _form_from_local(_div_basis(x, y) @ inv_matrix, local_vars)
                        lam_mid = {lambda_var(ti, i): 0.5, lambda_var(ti, j): 0.5}
                        lhs_mid = _combine_forms(
                            (1.0, lam_mid), (1.0, div_mid),
                            (epsilon * sx, psi_x_mid),
                            (epsilon * sy, psi_y_mid),
                        )
                        form = _bernstein_form(lhs_vertex, lhs_mid, kind, ids)
                    bound = _cost_bernstein(cost_nodal[tri, k], kind, ids)
                    add_row(form, bound)

    aub = sp.csr_matrix((data, (rows, cols)), shape=(len(rhs), nvars))
    solve_started = perf_counter()
    res = linprog(
        objective,
        A_ub=aub,
        b_ub=np.asarray(rhs, dtype=float),
        bounds=[(None, None)] * nvars,
        method=method,
        options={
            "primal_feasibility_tolerance": 1e-9,
            "dual_feasibility_tolerance": 1e-9,
            "ipm_optimality_tolerance": 1e-9,
            "presolve": True,
        },
    )
    solve_seconds = perf_counter() - solve_started
    if not res.success:
        raise RuntimeError(f"RT1/Bernstein LP failed: {res.message}")

    edge_dofs = np.asarray(res.x[edge_base:internal_base], dtype=float).reshape(e_count, 2, outputs)
    internal_dofs = np.asarray(res.x[internal_base:lambda_base], dtype=float).reshape(t_count, 2, outputs)
    lambda_float = np.asarray(res.x[lambda_base:], dtype=float).reshape(t_count, 3)
    repair_started = perf_counter()
    exact = exact_repair_rt1_bernstein(
        vertices, triangles, cost_nodal, epsilon, metric_p,
        edge_dofs, internal_dofs, lambda_float,
    )
    repair_seconds = perf_counter() - repair_started

    # HiGHS diagnostics are non-authoritative but useful for practical scaling.
    max_float_violation = float(np.max(aub @ np.asarray(res.x) - np.asarray(rhs)))
    return {
        "certificate": exact,
        "floating_objective": float(-res.fun),
        "exact_lower": float(exact["lower"]),
        "variables": nvars,
        "inequalities": aub.shape[0],
        "interior_edges": e_count,
        "boundary_edges": len(structure.boundary),
        "solve_seconds": solve_seconds,
        "repair_seconds": repair_seconds,
        "total_seconds": perf_counter() - started,
        "solver_status": int(res.status),
        "solver_message": str(res.message),
        "solver_iterations": int(getattr(res, "nit", -1)),
        "floating_max_row_violation": max_float_violation,
        "repair_loss": float(-res.fun) - float(exact["lower"]),
        "max_local_dof_condition": max(condition_numbers),
        "edge_dofs_float": edge_dofs,
        "internal_dofs_float": internal_dofs,
        "lambda_float": lambda_float,
    }


def _fraction_point(vertices: list[tuple[Fraction, Fraction]], tri: np.ndarray,
                    kind: str, ids: tuple[int, ...]) -> tuple[Fraction, Fraction]:
    if kind == "v":
        return vertices[int(tri[ids[0]])]
    i, j = ids
    a = vertices[int(tri[i])]
    b = vertices[int(tri[j])]
    return (a[0] + b[0]) / 2, (a[1] + b[1]) / 2


def _cost_bernstein_fraction(cost: list[list[Fraction]], tri: np.ndarray, k: int,
                             kind: str, ids: tuple[int, ...]) -> Fraction:
    if kind == "v":
        return cost[int(tri[ids[0]])][k]
    i, j = ids
    return (cost[int(tri[i])][k] + cost[int(tri[j])][k]) / 2


def _lambda_eval_fraction(lam: list[Fraction], kind: str, ids: tuple[int, ...]) -> Fraction:
    if kind == "v":
        return lam[ids[0]]
    i, j = ids
    return (lam[i] + lam[j]) / 2


def _quadratic_bernstein_from_evals(vertex_values: list[Fraction], midpoint: Fraction,
                                    kind: str, ids: tuple[int, ...]) -> Fraction:
    if kind == "v":
        return vertex_values[ids[0]]
    i, j = ids
    return 2 * midpoint - (vertex_values[i] + vertex_values[j]) / 2


def exact_repair_rt1_bernstein(vertices: np.ndarray, triangles: np.ndarray,
                               cost_nodal: np.ndarray, epsilon: float, metric_p: int,
                               edge_dofs_float: np.ndarray, internal_dofs_float: np.ndarray,
                               lambda_float: np.ndarray) -> dict[str, object]:
    vertices = np.asarray(vertices, dtype=float)
    triangles = np.asarray(triangles, dtype=np.int64)
    cost_nodal = np.asarray(cost_nodal, dtype=float)
    structure = edge_structure(triangles)
    vfrac = exact_vertices(vertices)
    cfrac = [[Fraction.from_float(float(v)) for v in row] for row in cost_nodal]
    eps = Fraction(str(epsilon))
    signs = sign_vectors(metric_p)
    outputs = cost_nodal.shape[1]

    edge_dofs = np.empty(edge_dofs_float.shape, dtype=object)
    for idx in np.ndindex(edge_dofs_float.shape):
        edge_dofs[idx] = Fraction.from_float(float(edge_dofs_float[idx]))
    internal_dofs = np.empty(internal_dofs_float.shape, dtype=object)
    for idx in np.ndindex(internal_dofs_float.shape):
        internal_dofs[idx] = Fraction.from_float(float(internal_dofs_float[idx]))
    lam = np.empty(lambda_float.shape, dtype=object)
    for idx in np.ndindex(lambda_float.shape):
        lam[idx] = Fraction.from_float(float(lambda_float[idx]))

    exact_coefficients: list[list[list[Fraction]]] = []
    area_fractions: list[Fraction] = []
    repaired_lambda: list[list[Fraction]] = []
    minimum_residual: Fraction | None = None
    max_shift = Fraction(0)

    for ti, tri in enumerate(triangles):
        a, b, c = [vfrac[int(i)] for i in tri]
        orient = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
        if orient <= 0:
            raise RuntimeError("nonpositive exact triangle orientation")
        area_fractions.append(orient / 2)
        matrix = local_dof_matrix_fraction(vfrac, tri, structure.triangle_edges[ti])
        inverse = _invert_fraction_matrix(matrix)
        tri_coeffs: list[list[Fraction]] = []
        for k in range(outputs):
            dofs: list[Fraction] = []
            for edge in structure.triangle_edges[ti]:
                if edge in structure.edge_index:
                    ei = structure.edge_index[edge]
                    dofs.extend((edge_dofs[ei, 0, k], edge_dofs[ei, 1, k]))
                else:
                    dofs.extend((Fraction(0), Fraction(0)))
            dofs.extend((internal_dofs[ti, 0, k], internal_dofs[ti, 1, k]))
            tri_coeffs.append(_matvec_fraction(inverse, dofs))
        exact_coefficients.append(tri_coeffs)

        local_lambda = [lam[ti, r] for r in range(3)]
        residuals: list[Fraction] = []
        for k in range(outputs):
            coeff = tri_coeffs[k]
            psi_x_vertices: list[Fraction] = []
            psi_y_vertices: list[Fraction] = []
            div_vertices: list[Fraction] = []
            for r in range(3):
                x, y = vfrac[int(tri[r])]
                psi_x_vertices.append(_dot_fraction(_psi_x_basis_fraction(x, y), coeff))
                psi_y_vertices.append(_dot_fraction(_psi_y_basis_fraction(x, y), coeff))
                div_vertices.append(_dot_fraction(_div_basis_fraction(x, y), coeff))
            for sx, sy in signs:
                left_vertices = [
                    local_lambda[r] + div_vertices[r] + eps * (sx * psi_x_vertices[r] + sy * psi_y_vertices[r])
                    for r in range(3)
                ]
                for kind, ids in _bernstein_points(tri):
                    if kind == "v":
                        left_coeff = left_vertices[ids[0]]
                    else:
                        x, y = _fraction_point(vfrac, tri, kind, ids)
                        psi_x_mid = _dot_fraction(_psi_x_basis_fraction(x, y), coeff)
                        psi_y_mid = _dot_fraction(_psi_y_basis_fraction(x, y), coeff)
                        div_mid = _dot_fraction(_div_basis_fraction(x, y), coeff)
                        lam_mid = _lambda_eval_fraction(local_lambda, kind, ids)
                        left_mid = lam_mid + div_mid + eps * (sx * psi_x_mid + sy * psi_y_mid)
                        left_coeff = _quadratic_bernstein_from_evals(left_vertices, left_mid, kind, ids)
                    residuals.append(_cost_bernstein_fraction(cfrac, tri, k, kind, ids) - left_coeff)

        shift = min(residuals)
        # A constant shift of all three lambda coefficients changes every
        # degree-2 Bernstein coefficient by the same amount.  Adding the exact
        # minimum residual makes at least one repaired residual zero.
        local_lambda = [value + shift for value in local_lambda]
        repaired_lambda.append(local_lambda)
        max_shift = max(max_shift, abs(shift))

        # Re-evaluate only the effect of the uniform shift: all residuals become
        # residual - shift and must be nonnegative exactly.
        repaired_min = min(value - shift for value in residuals)
        if repaired_min < 0:
            raise AssertionError("exact RT1 repair failed")
        minimum_residual = repaired_min if minimum_residual is None else min(minimum_residual, repaired_min)

    lower = sum(
        (area_fractions[ti] * sum(repaired_lambda[ti], Fraction(0)) / 3 for ti in range(len(triangles))),
        Fraction(0),
    )

    # Exact normal-trace replay at both endpoints of every edge.
    max_trace_mismatch = Fraction(0)
    for edge in structure.interior:
        touches = structure.touches[edge]
        nx, ny = _global_edge_normal_fraction(vfrac, edge)
        for endpoint in edge:
            x, y = vfrac[endpoint]
            values = []
            for ti in touches:
                for k in range(outputs):
                    coeff = exact_coefficients[ti][k]
                    px = _dot_fraction(_psi_x_basis_fraction(x, y), coeff)
                    py = _dot_fraction(_psi_y_basis_fraction(x, y), coeff)
                    values.append((k, nx * px + ny * py))
            for k in range(outputs):
                a_val = next(v for kk, v in values[:outputs] if kk == k)
                b_val = next(v for kk, v in values[outputs:] if kk == k)
                max_trace_mismatch = max(max_trace_mismatch, abs(a_val - b_val))
    if max_trace_mismatch != 0:
        raise AssertionError("RT1 normal trace is not exactly conforming")

    return {
        "lower": lower,
        "minimum_exact_bernstein_residual": minimum_residual or Fraction(0),
        "maximum_exact_lambda_shift": max_shift,
        "edge_dofs": edge_dofs,
        "internal_dofs": internal_dofs,
        "lambda": repaired_lambda,
        "area": area_fractions,
        "interior_edges": structure.interior,
        "boundary_edges": structure.boundary,
        "max_normal_trace_mismatch": max_trace_mismatch,
        "schema": "cfem-r11-rt1-bernstein-lower-v1",
    }


def save_rt1_certificate(path: Path, *, city: str, level: int, epsilon: float, metric_p: int,
                         vertices: np.ndarray, triangles: np.ndarray, cost_nodal: np.ndarray,
                         result: dict[str, object]) -> None:
    cert = result["certificate"]
    assert isinstance(cert, dict)
    edge = cert["edge_dofs"]
    internal = cert["internal_dofs"]
    lam = cert["lambda"]
    np.savez_compressed(
        path,
        schema_version=np.array(cert["schema"]),
        city=np.array(city), level=np.asarray(level, dtype=np.int64),
        epsilon_decimal=np.array(str(epsilon)), metric_p=np.asarray(metric_p, dtype=np.int64),
        vertices=np.asarray(vertices, dtype=float), triangles=np.asarray(triangles, dtype=np.int64),
        cost_nodal=np.asarray(cost_nodal, dtype=float),
        interior_edges=np.asarray(cert["interior_edges"], dtype=np.int64),
        edge_dof_numerator=np.asarray([str(v.numerator) for v in edge.flat]),
        edge_dof_denominator=np.asarray([str(v.denominator) for v in edge.flat]),
        edge_dof_shape=np.asarray(edge.shape, dtype=np.int64),
        internal_dof_numerator=np.asarray([str(v.numerator) for v in internal.flat]),
        internal_dof_denominator=np.asarray([str(v.denominator) for v in internal.flat]),
        internal_dof_shape=np.asarray(internal.shape, dtype=np.int64),
        lambda_numerator=np.asarray([str(v.numerator) for row in lam for v in row]),
        lambda_denominator=np.asarray([str(v.denominator) for row in lam for v in row]),
        lambda_shape=np.asarray((len(lam), 3), dtype=np.int64),
        lower_numerator=np.array(str(cert["lower"].numerator)),
        lower_denominator=np.array(str(cert["lower"].denominator)),
        minimum_residual_numerator=np.array(str(cert["minimum_exact_bernstein_residual"].numerator)),
        minimum_residual_denominator=np.array(str(cert["minimum_exact_bernstein_residual"].denominator)),
        max_trace_mismatch_numerator=np.array(str(cert["max_normal_trace_mismatch"].numerator)),
        max_trace_mismatch_denominator=np.array(str(cert["max_normal_trace_mismatch"].denominator)),
        floating_objective=np.asarray(result["floating_objective"], dtype=float),
        solve_seconds=np.asarray(result["solve_seconds"], dtype=float),
        repair_seconds=np.asarray(result["repair_seconds"], dtype=float),
        solver_iterations=np.asarray(result["solver_iterations"], dtype=np.int64),
        floating_max_row_violation=np.asarray(result["floating_max_row_violation"], dtype=float),
        repair_loss=np.asarray(result["repair_loss"], dtype=float),
    )
