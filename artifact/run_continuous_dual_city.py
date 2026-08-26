#!/usr/bin/env python3
"""Representation-independent continuous primal/dual certificates on city polygons.

The operational objective is a fully continuous, piecewise-affine cost field
c_k(x) on the public city polygon.  CFEM supplies an exact-private P1 upper
bound.  An H(div)-conforming RT0 flux dual supplies a lower bound for *every*
continuous finite-output epsilon-mDP mechanism, not merely for the P1 class.
Both bounds are repaired and evaluated in exact rational arithmetic after the
floating-point LPs finish.

Uniform red refinement preserves the represented cost field and nests both the
P1 primal and RT0 dual spaces, so the upper bounds are nonincreasing and the
lower bounds are nondecreasing without any buffered-contractibility assumption.
"""
from __future__ import annotations

import argparse
import json
import math
import os
from dataclasses import dataclass
from fractions import Fraction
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
from scipy.sparse.csgraph import dijkstra

from exact_release_runtime import audit_cones_exact, validate_mesh_exact
from export_signed_release import boundary_loop_from_triangles, exact_vertices, quantize_with_privacy_margin
from run_city_intrinsic_adaptive import (
    CITY_SPECS,
    DESIGN_MARGIN,
    CityBenchmark,
    cut_matrix,
    farthest_point_outputs,
    gradients,
    load_boundaries,
    orient_triangles,
    polygon_mesh,
    separate_p1,
    triangle_areas,
)
from shapely.geometry import Polygon

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
CERTS = HERE / "certificates" / "continuous_dual"
MECH = HERE / "mechanisms"
for directory in (RESULTS, CERTS, MECH):
    directory.mkdir(parents=True, exist_ok=True)

DEFAULT_EPSILON = 0.8
DEFAULT_OUTPUTS = 16
DEFAULT_LEVELS = 1
DENOMINATOR = 2**52


@dataclass
class ContinuousBenchmark:
    city: str
    vertices: np.ndarray
    triangles: np.ndarray
    cost_nodal: np.ndarray
    output_vertex_ids: np.ndarray
    prior_nodal: np.ndarray
    prior_mass: float


def _edge_graph(vertices: np.ndarray, triangles: np.ndarray) -> sp.csr_matrix:
    edges: dict[tuple[int, int], float] = {}
    for tri in triangles:
        for a, b in ((tri[0], tri[1]), (tri[1], tri[2]), (tri[2], tri[0])):
            i, j = sorted((int(a), int(b)))
            w = float(np.sum(np.abs(vertices[i] - vertices[j])))
            old = edges.get((i, j))
            if old is None or w < old:
                edges[(i, j)] = w
    rows: list[int] = []
    cols: list[int] = []
    data: list[float] = []
    for (i, j), w in edges.items():
        rows.extend((i, j)); cols.extend((j, i)); data.extend((w, w))
    return sp.csr_matrix((data, (rows, cols)), shape=(len(vertices), len(vertices)))


def _integral_p1(vertices: np.ndarray, triangles: np.ndarray, nodal: np.ndarray) -> float:
    areas = triangle_areas(vertices, triangles)
    return float(np.sum(areas * np.mean(nodal[triangles], axis=1)))


def build_continuous_benchmark(city: str, outputs: int) -> ContinuousBenchmark:
    payload = load_boundaries()
    coords = np.asarray(payload["cities"][city]["exterior_km"], dtype=float)
    polygon = Polygon(coords)
    vertices, triangles = polygon_mesh(polygon)
    if outputs > len(vertices):
        raise ValueError(f"{city}: outputs={outputs} exceeds base vertices={len(vertices)}")

    # Public, deterministic geometry-derived density.  The exact operational
    # object is its P1 interpolant, not an unrecorded continuous distribution.
    center = np.mean(vertices, axis=0)
    lo = np.quantile(vertices, 0.25, axis=0)
    hi = np.quantile(vertices, 0.75, axis=0)
    scale = max(float(np.linalg.norm(np.ptp(vertices, axis=0))), 1e-6)
    sigma = 0.18 * scale
    rho = np.full(len(vertices), 0.15, dtype=float)
    for weight, hotspot in ((1.0, center), (0.8, lo), (0.65, hi)):
        rho += weight * np.exp(-np.sum((vertices - hotspot) ** 2, axis=1) / (2.0 * sigma * sigma))
    mass = _integral_p1(vertices, triangles, rho)
    if not (mass > 0 and math.isfinite(mass)):
        raise RuntimeError("invalid continuous prior mass")
    rho /= mass

    output_ids = farthest_point_outputs(vertices, outputs)
    graph = _edge_graph(vertices, triangles)
    distance = dijkstra(graph, directed=False, indices=output_ids).T
    if not np.all(np.isfinite(distance)):
        raise RuntimeError("nonfinite city vertex-graph distance")

    # The operational continuous cost c_k is defined to be the P1 interpolant
    # of rho(v_i) * d_graph(v_i,y_k).  This makes the objective exact and public.
    cost = rho[:, None] * distance
    return ContinuousBenchmark(city, vertices, triangles, cost, output_ids, rho, mass)


def red_refine(vertices: np.ndarray, triangles: np.ndarray, *nodal_fields: np.ndarray):
    """Uniform conforming red refinement, prolongating every P1 nodal field."""
    verts = vertices.tolist()
    fields = [np.asarray(f).tolist() for f in nodal_fields]
    edge_mid: dict[tuple[int, int], int] = {}

    def midpoint(i: int, j: int) -> int:
        key = tuple(sorted((i, j)))
        if key in edge_mid:
            return edge_mid[key]
        idx = len(verts)
        verts.append(((vertices[i] + vertices[j]) / 2.0).tolist())
        for field_list, field in zip(fields, nodal_fields):
            field_list.append(((np.asarray(field[i]) + np.asarray(field[j])) / 2.0).tolist())
        edge_mid[key] = idx
        return idx

    new_triangles: list[tuple[int, int, int]] = []
    for tri in triangles:
        a, b, c = map(int, tri)
        ab, bc, ca = midpoint(a, b), midpoint(b, c), midpoint(c, a)
        new_triangles.extend(((a, ab, ca), (ab, b, bc), (ca, bc, c), (ab, bc, ca)))
    vv = np.asarray(verts, dtype=float)
    tt = orient_triangles(vv, np.asarray(new_triangles, dtype=np.int64))
    out_fields = [np.asarray(field, dtype=np.asarray(original).dtype) for field, original in zip(fields, nodal_fields)]
    return (vv, tt, *out_fields)


def continuous_objective_coefficients(vertices: np.ndarray, triangles: np.ndarray,
                                      cost_nodal: np.ndarray) -> np.ndarray:
    """Coefficients for integral of P1 cost times P1 probabilities in 2D."""
    v, k = cost_nodal.shape
    coeff = np.zeros((v, k), dtype=float)
    areas = triangle_areas(vertices, triangles)
    for area, tri in zip(areas, triangles):
        local = cost_nodal[tri]
        summed = np.sum(local, axis=0)
        for r, vertex in enumerate(tri):
            coeff[int(vertex)] += area * (summed + local[r]) / 12.0
    return coeff


def normalization_matrix(vertices: int, outputs: int) -> sp.csr_matrix:
    rows = np.repeat(np.arange(vertices, dtype=np.int64), outputs)
    cols = np.arange(vertices * outputs, dtype=np.int64)
    return sp.csr_matrix((np.ones(vertices * outputs), (rows, cols)), shape=(vertices, vertices * outputs))


def solve_primal(vertices: np.ndarray, triangles: np.ndarray, cost_nodal: np.ndarray,
                 epsilon: float):
    started = perf_counter()
    coeff = continuous_objective_coefficients(vertices, triangles, cost_nodal)
    v, k = coeff.shape
    grads = gradients(vertices, triangles)
    cuts = {
        (ti, out, dim, sign, r)
        for ti in range(len(triangles)) for out in range(k)
        for dim in range(2) for sign in (-1, 1) for r in range(3)
    }
    target = epsilon * (1.0 - DESIGN_MARGIN)
    aub = cut_matrix(v, k, triangles, grads, cuts, target)
    aeq = normalization_matrix(v, k)
    t0 = perf_counter()
    res = linprog(
        coeff.ravel(), A_ub=aub, b_ub=np.zeros(aub.shape[0]),
        A_eq=aeq, b_eq=np.ones(v), bounds=(0.0, None), method="highs",
        options={"primal_feasibility_tolerance": 1e-9,
                 "dual_feasibility_tolerance": 1e-9,
                 "ipm_optimality_tolerance": 1e-9,
                 "presolve": True},
    )
    solve_seconds = perf_counter() - t0
    if not res.success:
        raise RuntimeError(res.message)
    z = np.asarray(res.x).reshape(v, k)
    z[np.abs(z) < 1e-12] = 0.0
    if np.any(z < 0):
        raise RuntimeError("materially negative primal probability")
    z /= z.sum(axis=1, keepdims=True)
    _, violation, audit = separate_p1(z, triangles, grads, epsilon, math.inf)
    objective = float(np.sum(coeff * z))
    return {
        "z": z,
        "objective": objective,
        "audit": audit,
        "audit_ratio": audit / epsilon,
        "max_cone_violation": violation,
        "variables": v * k,
        "inequalities": aub.shape[0],
        "solve_seconds": solve_seconds,
        "total_seconds": perf_counter() - started,
        "solver_status": int(res.status),
        "solver_message": str(res.message),
    }


def mesh_edge_structure(triangles: np.ndarray):
    edge_to_local: dict[tuple[int, int], list[tuple[int, int]]] = {}
    # Local RT0 basis i corresponds to the edge opposite local vertex i.
    for ti, tri in enumerate(triangles):
        for local_vertex, (a, b) in enumerate(((tri[1], tri[2]), (tri[2], tri[0]), (tri[0], tri[1]))):
            edge_to_local.setdefault(tuple(sorted((int(a), int(b)))), []).append((ti, local_vertex))
    interior = sorted(edge for edge, touches in edge_to_local.items() if len(touches) == 2)
    boundary = sorted(edge for edge, touches in edge_to_local.items() if len(touches) == 1)
    if any(len(touches) not in (1, 2) for touches in edge_to_local.values()):
        raise RuntimeError("nonmanifold mesh edge")
    edge_index = {edge: i for i, edge in enumerate(interior)}
    local_flux: list[list[tuple[int, int]]] = [[(-1, 0)] * 3 for _ in range(len(triangles))]
    for edge, touches in edge_to_local.items():
        if len(touches) == 1:
            ti, lv = touches[0]
            local_flux[ti][lv] = (-1, 0)  # boundary no-flux
        else:
            ei = edge_index[edge]
            # The first triangle owns +F as outward integral; the second owns -F.
            for sign, (ti, lv) in zip((1, -1), sorted(touches)):
                local_flux[ti][lv] = (ei, sign)
    return interior, boundary, local_flux


def solve_rt0_dual(vertices: np.ndarray, triangles: np.ndarray, cost_nodal: np.ndarray,
                   epsilon: float):
    """Solve the finite RT0 weak dual and exactly repair its flux solution.

    For p=1, ||psi||_1=max_{s in {+-1}^2} s dot psi, so each vertex cone is
    represented by four linear inequalities.  This avoids auxiliary absolute-
    value variables and materially reduces the certificate LP.
    """
    started = perf_counter()
    t_count = len(triangles)
    outputs = cost_nodal.shape[1]
    interior, boundary, local_flux = mesh_edge_structure(triangles)
    e_count = len(interior)
    n_flux = e_count * outputs
    lambda_base = n_flux
    nvars = lambda_base + t_count

    def flux_var(edge_i: int, k: int) -> int:
        return edge_i * outputs + k

    def lambda_var(ti: int) -> int:
        return lambda_base + ti

    areas = triangle_areas(vertices, triangles)
    objective = np.zeros(nvars, dtype=float)
    objective[lambda_base:lambda_base + t_count] = -areas

    rows: list[int] = []
    cols: list[int] = []
    data: list[float] = []
    rhs: list[float] = []

    def add_row(entries: dict[int, float], bound: float):
        row = len(rhs)
        for col, value in entries.items():
            if abs(value) > 1e-15:
                rows.append(row); cols.append(col); data.append(float(value))
        rhs.append(float(bound))

    # RT0 basis phi_i(x)=(x-v_i)/(2A), with unit outward integral on the
    # edge opposite v_i. Shared edge variables enforce H(div) conformity by
    # construction; boundary fluxes are fixed to zero by omission.
    for ti, tri in enumerate(triangles):
        area = float(areas[ti])
        if not area > 0:
            raise RuntimeError("degenerate triangle")
        for k in range(outputs):
            div_entries: dict[int, float] = {}
            for lv in range(3):
                edge_i, sign = local_flux[ti][lv]
                if edge_i >= 0:
                    idx = flux_var(edge_i, k)
                    div_entries[idx] = div_entries.get(idx, 0.0) + sign / area
            for r in range(3):
                psi_entries = [{}, {}]
                x = vertices[int(tri[r])]
                for lv in range(3):
                    edge_i, sign = local_flux[ti][lv]
                    if edge_i < 0:
                        continue
                    idx = flux_var(edge_i, k)
                    vector = (x - vertices[int(tri[lv])]) / (2.0 * area)
                    for dim in (0, 1):
                        psi_entries[dim][idx] = psi_entries[dim].get(idx, 0.0) + sign * float(vector[dim])
                for sx, sy in ((-1, -1), (-1, 1), (1, -1), (1, 1)):
                    cone = dict(div_entries)
                    cone[lambda_var(ti)] = 1.0
                    for idx, value in psi_entries[0].items():
                        cone[idx] = cone.get(idx, 0.0) + epsilon * sx * value
                    for idx, value in psi_entries[1].items():
                        cone[idx] = cone.get(idx, 0.0) + epsilon * sy * value
                    add_row(cone, float(cost_nodal[int(tri[r]), k]))

    aub = sp.csr_matrix((data, (rows, cols)), shape=(len(rhs), nvars))
    bounds = [(None, None)] * nvars
    t0 = perf_counter()
    res = linprog(
        objective, A_ub=aub, b_ub=np.asarray(rhs), bounds=bounds, method=os.environ.get("R10_RT_METHOD", "highs"),
        options={"primal_feasibility_tolerance": 1e-9,
                 "dual_feasibility_tolerance": 1e-9,
                 "ipm_optimality_tolerance": 1e-9,
                 "presolve": True},
    )
    solve_seconds = perf_counter() - t0
    if not res.success:
        raise RuntimeError(f"RT0 dual failed: {res.message}")

    # Exact rational repair: retain only the global binary64 fluxes. Recompute
    # every RT0 field exactly and set lambda_T to the exact minimum slack over
    # outputs and vertices. This removes all floating cone/lambda errors;
    # H(div) continuity remains algebraic through shared flux variables.
    vfrac = exact_vertices(vertices)
    epsfrac = Fraction(str(epsilon))
    flux = [Fraction.from_float(float(x)) for x in np.asarray(res.x[:n_flux])]
    cfrac = [[Fraction.from_float(float(value)) for value in row] for row in cost_nodal]
    area_frac: list[Fraction] = []
    repaired_lambda: list[Fraction] = []
    minimum_slack = None

    for ti, tri in enumerate(triangles):
        a, b, c = [vfrac[int(i)] for i in tri]
        orient = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
        if orient <= 0:
            raise RuntimeError("exact triangle orientation invalid")
        area = orient / 2
        area_frac.append(area)
        candidates: list[Fraction] = []
        for k in range(outputs):
            local_f: list[Fraction] = []
            for lv in range(3):
                edge_i, sign = local_flux[ti][lv]
                local_f.append(Fraction(0) if edge_i < 0 else sign * flux[flux_var(edge_i, k)])
            divergence = sum(local_f, Fraction(0)) / area
            for r in range(3):
                x = vfrac[int(tri[r])]
                px = Fraction(0); py = Fraction(0)
                for lv in range(3):
                    vi = vfrac[int(tri[lv])]
                    scale = local_f[lv] / (2 * area)
                    px += scale * (x[0] - vi[0])
                    py += scale * (x[1] - vi[1])
                candidate = cfrac[int(tri[r])][k] - divergence - epsfrac * (abs(px) + abs(py))
                candidates.append(candidate)
        lam = min(candidates)
        repaired_lambda.append(lam)
        slack = min(candidate - lam for candidate in candidates)
        minimum_slack = slack if minimum_slack is None else min(minimum_slack, slack)

    lower = sum((area * lam for area, lam in zip(area_frac, repaired_lambda)), Fraction(0))
    cert = {
        "lower": lower,
        "minimum_exact_cone_slack": minimum_slack or Fraction(0),
        "flux": flux,
        "lambda": repaired_lambda,
        "area": area_frac,
        "interior_edges": interior,
        "boundary_edges": boundary,
    }
    return {
        "certificate": cert,
        "floating_objective": float(-res.fun),
        "exact_lower": float(lower),
        "variables": nvars,
        "inequalities": aub.shape[0],
        "interior_edges": e_count,
        "boundary_edges": len(boundary),
        "solve_seconds": solve_seconds,
        "total_seconds": perf_counter() - started,
        "solver_status": int(res.status),
        "solver_message": str(res.message),
    }

def exact_primal_upper(vertices: np.ndarray, triangles: np.ndarray, cost_nodal: np.ndarray,
                       z: np.ndarray, epsilon: float):
    counts, margin, audit = quantize_with_privacy_margin(
        z, vertices, triangles, Fraction(str(epsilon)), 1, DENOMINATOR
    )
    vfrac = exact_vertices(vertices)
    loop = boundary_loop_from_triangles(vertices, triangles)
    validate_mesh_exact(vfrac, triangles, loop)
    audit_cones_exact(vfrac, triangles, counts, DENOMINATOR, Fraction(str(epsilon)), 1)
    cfrac = [[Fraction.from_float(float(value)) for value in row] for row in cost_nodal]
    total = Fraction(0)
    for tri in triangles:
        a, b, c = [vfrac[int(i)] for i in tri]
        area = ((b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])) / 2
        for k in range(cost_nodal.shape[1]):
            local_c = [cfrac[int(i)][k] for i in tri]
            local_z = [Fraction(int(counts[int(i), k]), DENOMINATOR) for i in tri]
            # int_T c u = A/12 * sum_j z_j (sum_i c_i + c_j)
            total += area * sum(
                local_z[j] * (sum(local_c, Fraction(0)) + local_c[j]) for j in range(3)
            ) / 12
    return {
        "upper": total,
        "counts": counts,
        "margin": margin,
        "audit": audit,
    }


def save_certificate(path: Path, benchmark: ContinuousBenchmark, level: int, epsilon: float,
                     vertices: np.ndarray, triangles: np.ndarray, dual: dict, upper: dict):
    cert = dual["certificate"]
    np.savez_compressed(
        path,
        schema_version=np.array("cfem-continuous-rt0-certificate-v1"),
        city=np.array(benchmark.city), level=np.asarray(level, dtype=np.int64),
        epsilon_decimal=np.array(str(epsilon)), metric_p=np.asarray(1, dtype=np.int64),
        vertices=vertices, triangles=triangles, cost_nodal=benchmark.cost_nodal,
        output_vertex_ids=benchmark.output_vertex_ids,
        interior_edges=np.asarray(cert["interior_edges"], dtype=np.int64),
        flux_numerator=np.asarray([str(v.numerator) for v in cert["flux"]]),
        flux_denominator=np.asarray([str(v.denominator) for v in cert["flux"]]),
        lambda_numerator=np.asarray([str(v.numerator) for v in cert["lambda"]]),
        lambda_denominator=np.asarray([str(v.denominator) for v in cert["lambda"]]),
        lower_numerator=np.array(str(cert["lower"].numerator)),
        lower_denominator=np.array(str(cert["lower"].denominator)),
        upper_numerator=np.array(str(upper["upper"].numerator)),
        upper_denominator=np.array(str(upper["upper"].denominator)),
        probability_counts=upper["counts"],
        probability_denominator=np.asarray(DENOMINATOR, dtype=np.int64),
        quantization_margin=np.asarray(upper["margin"], dtype=np.float64),
    )


def run_city(city: str, outputs: int, epsilon: float, levels: int) -> list[dict[str, object]]:
    benchmark = build_continuous_benchmark(city, outputs)
    vertices, triangles = benchmark.vertices, benchmark.triangles
    cost, rho = benchmark.cost_nodal, benchmark.prior_nodal
    rows: list[dict[str, object]] = []
    previous_lower = -math.inf
    previous_upper = math.inf
    for level in range(levels + 1):
        print(f"[continuous-dual] {city} level={level} V={len(vertices)} T={len(triangles)} K={outputs}", flush=True)
        level_benchmark = ContinuousBenchmark(city, vertices, triangles, cost, benchmark.output_vertex_ids, rho, benchmark.prior_mass)
        primal = solve_primal(vertices, triangles, cost, epsilon)
        dual = solve_rt0_dual(vertices, triangles, cost, epsilon)
        upper = exact_primal_upper(vertices, triangles, cost, primal["z"], epsilon)
        lower_value = dual["certificate"]["lower"]
        upper_value = upper["upper"]
        if lower_value > upper_value:
            raise AssertionError("continuous dual lower exceeds exact primal upper")
        lower_float = float(lower_value)
        upper_float = float(upper_value)
        if lower_float + 1e-10 < previous_lower:
            raise AssertionError("dual lower bound decreased under red refinement")
        if upper_float - 1e-10 > previous_upper:
            raise AssertionError("primal upper bound increased under red refinement")
        previous_lower, previous_upper = lower_float, upper_float
        gap = upper_value - lower_value
        cert_path = CERTS / f"{city}_K{outputs}_eps{epsilon:.1f}_red{level}_rt0_v1.npz"
        save_certificate(cert_path, level_benchmark, level, epsilon, vertices, triangles, dual, upper)
        mech_path = MECH / f"continuous_{city}_red{level}_K{outputs}_eps{epsilon:.1f}_intrinsic_l1.npz"
        np.savez_compressed(
            mech_path, vertices=vertices, triangles=triangles, z=primal["z"],
            cost_nodal=cost, prior_nodal=rho,
            output_vertex_ids=benchmark.output_vertex_ids,
            epsilon=np.asarray(epsilon), metric=np.array("intrinsic-l1"), city=np.array(city),
        )
        constant = min(_integral_p1(vertices, triangles, cost[:, k]) for k in range(outputs))
        row = {
            "city": city, "mesh_family": "uniform-red", "level": level,
            "epsilon": epsilon, "metric_p": 1, "outputs": outputs,
            "vertices": len(vertices), "triangles": len(triangles),
            "continuous_prior_mass": _integral_p1(vertices, triangles, rho),
            "constant_report_objective": constant,
            "primal_floating_objective": primal["objective"],
            "exact_p1_upper": upper_float,
            "exact_rt0_lower": lower_float,
            "absolute_unrestricted_gap": float(gap),
            "relative_unrestricted_gap_pct_vs_lower": float(gap / lower_value * 100) if lower_value > 0 else math.inf,
            "upper_improvement_vs_constant_pct": (constant / upper_float - 1.0) * 100.0,
            "primal_audit_ratio": primal["audit_ratio"],
            "exact_quantized_audit_ratio": upper["audit"]["audit_ratio_float"],
            "quantization_margin": upper["margin"],
            "primal_variables": primal["variables"],
            "primal_inequalities": primal["inequalities"],
            "dual_variables": dual["variables"],
            "dual_inequalities": dual["inequalities"],
            "dual_interior_edges": dual["interior_edges"],
            "primal_solve_seconds": primal["solve_seconds"],
            "dual_solve_seconds": dual["solve_seconds"],
            "certificate_file": str(cert_path.relative_to(HERE)),
            "mechanism_file": str(mech_path.relative_to(HERE)),
            "certificate_statement": "exact RT0 weak-dual lower <= unrestricted continuous objective optimum <= exact rational P1 release upper",
        }
        rows.append(row)
        print(json.dumps(row, indent=2, sort_keys=True), flush=True)
        if level < levels:
            vertices, triangles, cost, rho = red_refine(vertices, triangles, cost, rho)
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--city", choices=tuple(CITY_SPECS) + ("all",), default="all")
    ap.add_argument("--outputs", type=int, default=DEFAULT_OUTPUTS)
    ap.add_argument("--epsilon", type=float, default=DEFAULT_EPSILON)
    ap.add_argument("--levels", type=int, default=DEFAULT_LEVELS, choices=(0, 1, 2))
    args = ap.parse_args()
    cities = tuple(CITY_SPECS) if args.city == "all" else (args.city,)
    rows: list[dict[str, object]] = []
    for city in cities:
        rows.extend(run_city(city, args.outputs, args.epsilon, args.levels))
    frame = pd.DataFrame(rows)
    out = RESULTS / "revision_continuous_dual_city.csv"
    if out.exists():
        prior = pd.read_csv(out)
        frame = pd.concat([prior, frame], ignore_index=True)
        frame = frame.drop_duplicates(
            subset=["city", "mesh_family", "level", "epsilon", "metric_p", "outputs"],
            keep="last",
        )
    frame = frame.sort_values(["epsilon", "city", "level"]).reset_index(drop=True)
    frame.to_csv(out, index=False)
    current = frame[(frame["epsilon"] == args.epsilon) & (frame["outputs"] == args.outputs)]
    print(current[["city", "level", "vertices", "triangles", "exact_rt0_lower", "exact_p1_upper", "relative_unrestricted_gap_pct_vs_lower"]].to_string(index=False))


if __name__ == "__main__":
    main()
