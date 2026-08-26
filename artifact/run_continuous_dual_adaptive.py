#!/usr/bin/env python3
"""Exact gap-driven conforming refinement for continuous CFEM brackets.

For an exact signed P1 upper certificate and an exact repaired RT0 lower
certificate, the global primal--dual gap decomposes into nonnegative rational
element contributions.  We compute those contributions exactly from the
archived dyadic geometry, P1 costs, integer probability counts, and RT0 fluxes.
The largest contributors mark deterministic longest edges; global edge closure
then produces a conforming nested subdivision without hanging nodes.  Both
certificates are recomputed and repaired exactly after every round.
"""
from __future__ import annotations

import argparse
import json
import math
from fractions import Fraction
from pathlib import Path

import numpy as np
import pandas as pd

from run_city_intrinsic_adaptive import CITY_SPECS, orient_triangles, triangle_areas
from run_city_longest_edge_adaptive import longest_edge
from run_continuous_dual_city import (
    ContinuousBenchmark,
    DENOMINATOR,
    _integral_p1,
    build_continuous_benchmark,
    exact_primal_upper,
    mesh_edge_structure,
    save_certificate,
    solve_primal,
    solve_rt0_dual,
)
from export_signed_release import exact_vertices

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
CERTS = HERE / "certificates" / "continuous_dual"
MECH = HERE / "mechanisms"
for directory in (RESULTS, CERTS, MECH):
    directory.mkdir(parents=True, exist_ok=True)


def _edge(a: int, b: int) -> tuple[int, int]:
    return (a, b) if a < b else (b, a)


def refine_longest_edge_closure_fields(
    vertices: np.ndarray,
    triangles: np.ndarray,
    selected: np.ndarray,
    *nodal_fields: np.ndarray,
):
    """Conforming 1/2/3-edge subdivision with exact P1 midpoint prolongation."""
    selected_set = set(map(int, np.asarray(selected).ravel()))
    marked = {longest_edge(vertices, triangles[ti]) for ti in selected_set}
    verts = vertices.tolist()
    field_lists = [np.asarray(field).tolist() for field in nodal_fields]
    midpoint: dict[tuple[int, int], int] = {}
    for e in sorted(marked):
        midpoint[e] = len(verts)
        verts.append(((vertices[e[0]] + vertices[e[1]]) / 2.0).tolist())
        for values, field in zip(field_lists, nodal_fields):
            values.append(((np.asarray(field[e[0]]) + np.asarray(field[e[1]])) / 2.0).tolist())

    out: list[tuple[int, int, int]] = []
    templates = {0: 0, 1: 0, 2: 0, 3: 0}
    for tri in triangles:
        a, b, c = map(int, tri)
        ab, bc, ca = _edge(a, b), _edge(b, c), _edge(c, a)
        flags = (ab in marked, bc in marked, ca in marked)
        n = sum(flags)
        templates[n] += 1
        if n == 0:
            out.append((a, b, c))
        elif n == 1:
            if flags[0]:
                m = midpoint[ab]; out += [(a, m, c), (m, b, c)]
            elif flags[1]:
                m = midpoint[bc]; out += [(b, m, a), (m, c, a)]
            else:
                m = midpoint[ca]; out += [(c, m, b), (m, a, b)]
        elif n == 2:
            if flags[0] and flags[1]:
                m1, m2 = midpoint[ab], midpoint[bc]
                out += [(b, m2, m1), (a, m1, m2), (a, m2, c)]
            elif flags[1] and flags[2]:
                m1, m2 = midpoint[bc], midpoint[ca]
                out += [(c, m2, m1), (b, m1, m2), (b, m2, a)]
            else:
                m1, m2 = midpoint[ca], midpoint[ab]
                out += [(a, m2, m1), (c, m1, m2), (c, m2, b)]
        else:
            mab, mbc, mca = midpoint[ab], midpoint[bc], midpoint[ca]
            out += [(a, mab, mca), (mab, b, mbc), (mca, mbc, c), (mab, mbc, mca)]

    vv = np.asarray(verts, dtype=float)
    tt = orient_triangles(vv, np.asarray(out, dtype=np.int64))
    # Combinatorial conformity and area conservation.
    incidence: dict[tuple[int, int], int] = {}
    for tri in tt:
        for x, y in ((tri[0], tri[1]), (tri[1], tri[2]), (tri[2], tri[0])):
            e = _edge(int(x), int(y))
            incidence[e] = incidence.get(e, 0) + 1
    if any(value not in (1, 2) for value in incidence.values()):
        raise RuntimeError("nonconforming refinement")
    coarse_area = float(np.sum(triangle_areas(vertices, triangles)))
    fine_area = float(np.sum(triangle_areas(vv, tt)))
    if abs(coarse_area - fine_area) > 1e-10 * max(1.0, coarse_area):
        raise RuntimeError("area changed under subdivision")
    fields = [np.asarray(values, dtype=np.asarray(original).dtype)
              for values, original in zip(field_lists, nodal_fields)]
    diagnostics = {
        "marked_triangles": len(selected_set),
        "marked_edges": len(marked),
        "new_vertices": len(midpoint),
        **{f"template_{key}": value for key, value in templates.items()},
    }
    return (vv, tt, *fields, diagnostics)


def _exact_p1_gradient(a, b, c, values):
    """Exact gradient of a scalar P1 field on an oriented triangle."""
    dx1, dy1 = b[0] - a[0], b[1] - a[1]
    dx2, dy2 = c[0] - a[0], c[1] - a[1]
    det = dx1 * dy2 - dy1 * dx2
    if det <= 0:
        raise RuntimeError("nonpositive exact orientation")
    du1 = values[1] - values[0]
    du2 = values[2] - values[0]
    return (
        (dy2 * du1 - dy1 * du2) / det,
        (-dx2 * du1 + dx1 * du2) / det,
    )


def local_gap_indicator(
    vertices: np.ndarray,
    triangles: np.ndarray,
    cost_nodal: np.ndarray,
    counts: np.ndarray,
    denominator: int,
    dual: dict,
):
    """Return the exact nonnegative element decomposition of UB-LB.

    The two nonnegative weak-duality remainders may be written without a norm
    after cancellation:

      eta_T = sum_k int_T [u_k(c_k-lambda_T-div psi_k)
                           - psi_k dot grad u_k].

    Each integrand is polynomial of degree at most two for P1/RT0, so the
    integral is rational and closed-form.  Nonnegativity follows from the
    original (uncancelled) dual-slack and Holder remainders.
    """
    cert = dual["certificate"]
    _, _, local_flux = mesh_edge_structure(triangles)
    outputs = counts.shape[1]
    vfrac = exact_vertices(vertices)
    cfrac = [[Fraction.from_float(float(value)) for value in row]
             for row in cost_nodal]
    ufrac = [[Fraction(int(value), int(denominator)) for value in row]
             for row in counts]
    flux = list(cert["flux"])
    lambdas = list(cert["lambda"])
    interior_count = len(cert["interior_edges"])
    if len(flux) != interior_count * outputs:
        raise RuntimeError("unexpected RT0 flux dimension")

    eta: list[Fraction] = []
    for ti, tri in enumerate(triangles):
        ids = [int(i) for i in tri]
        a, b, c = [vfrac[i] for i in ids]
        orient = ((b[0] - a[0]) * (c[1] - a[1])
                  - (b[1] - a[1]) * (c[0] - a[0]))
        if orient <= 0:
            raise RuntimeError("invalid exact triangle orientation")
        area = orient / 2
        centroid = ((a[0] + b[0] + c[0]) / 3,
                    (a[1] + b[1] + c[1]) / 3)
        local_total = Fraction(0)
        for k in range(outputs):
            local_u = [ufrac[i][k] for i in ids]
            local_c = [cfrac[i][k] for i in ids]
            grad_u = _exact_p1_gradient(a, b, c, local_u)

            local_f: list[Fraction] = []
            for lv in range(3):
                edge_i, sign = local_flux[ti][lv]
                value = (Fraction(0) if edge_i < 0
                         else Fraction(sign) * flux[edge_i * outputs + k])
                local_f.append(value)
            divergence = sum(local_f, Fraction(0)) / area

            int_uc = area * sum(
                local_u[j] * (sum(local_c, Fraction(0)) + local_c[j])
                for j in range(3)
            ) / 12
            int_u = area * sum(local_u, Fraction(0)) / 3
            int_psi_x = sum(
                local_f[lv] * (centroid[0] - (a, b, c)[lv][0]) / 2
                for lv in range(3)
            )
            int_psi_y = sum(
                local_f[lv] * (centroid[1] - (a, b, c)[lv][1]) / 2
                for lv in range(3)
            )
            int_psi_grad = int_psi_x * grad_u[0] + int_psi_y * grad_u[1]
            local_total += (int_uc
                            - (lambdas[ti] + divergence) * int_u
                            - int_psi_grad)
        if local_total < 0:
            raise RuntimeError(f"negative exact local gap at triangle {ti}: {local_total}")
        eta.append(local_total)

    exact_gap = sum(eta, Fraction(0))
    expected = cert["upper"] - cert["lower"] if "upper" in cert else None
    return eta, exact_gap, expected


def solve_level(city: str, outputs: int, epsilon: float, vertices: np.ndarray,
                triangles: np.ndarray, cost: np.ndarray, rho: np.ndarray,
                base_benchmark: ContinuousBenchmark, label: str):
    primal = solve_primal(vertices, triangles, cost, epsilon)
    dual = solve_rt0_dual(vertices, triangles, cost, epsilon)
    upper = exact_primal_upper(vertices, triangles, cost, primal["z"], epsilon)
    lower = dual["certificate"]["lower"]
    if lower > upper["upper"]:
        raise AssertionError("lower exceeds upper")
    level_benchmark = ContinuousBenchmark(
        city, vertices, triangles, cost, base_benchmark.output_vertex_ids, rho,
        base_benchmark.prior_mass,
    )
    cert_path = CERTS / f"{city}_K{outputs}_eps{epsilon:.1f}_{label}_rt0_v1.npz"
    save_certificate(cert_path, level_benchmark, 1 if label != "base" else 0,
                     epsilon, vertices, triangles, dual, upper)
    mech_path = MECH / f"continuous_{city}_{label}_K{outputs}_eps{epsilon:.1f}_intrinsic_l1.npz"
    np.savez_compressed(
        mech_path, vertices=vertices, triangles=triangles, z=primal["z"],
        cost_nodal=cost, prior_nodal=rho,
        output_vertex_ids=base_benchmark.output_vertex_ids,
        epsilon=np.asarray(epsilon), metric=np.array("intrinsic-l1"), city=np.array(city),
    )
    return primal, dual, upper, cert_path, mech_path


def run_city(city: str, outputs: int, epsilon: float, mark_fraction: float, rounds: int):
    bench = build_continuous_benchmark(city, outputs)
    vertices, triangles = bench.vertices, bench.triangles
    cost, rho = bench.cost_nodal, bench.prior_nodal
    primal, dual, upper, _, _ = solve_level(
        city, outputs, epsilon, vertices, triangles, cost, rho, bench, "base_gaprun"
    )
    base_lower = dual["certificate"]["lower"]
    base_upper = upper["upper"]
    base_gap = float(base_upper - base_lower)
    previous_lower, previous_upper = base_lower, base_upper
    rows = []

    for level in range(1, rounds + 1):
        eta_exact, exact_indicator_sum, _ = local_gap_indicator(
            vertices, triangles, cost, upper["counts"], DENOMINATOR, dual
        )
        exact_parent_gap = upper["upper"] - dual["certificate"]["lower"]
        if exact_indicator_sum != exact_parent_gap:
            raise AssertionError("exact element gaps do not sum to exact UB-LB")
        eta = np.asarray([float(value) for value in eta_exact], dtype=float)
        current_gap = float(exact_parent_gap)
        indicator_sum = float(exact_indicator_sum)
        nmark = max(1, int(math.ceil(mark_fraction * len(triangles))))
        selected = np.argsort(eta)[-nmark:]
        selected_exact = sum((eta_exact[int(i)] for i in selected), Fraction(0))
        top_gap_share = float(selected_exact / exact_indicator_sum) if exact_indicator_sum > 0 else 0.0
        old_vertices, old_triangles = len(vertices), len(triangles)
        vertices, triangles, cost, rho, diag = refine_longest_edge_closure_fields(
            vertices, triangles, selected, cost, rho
        )
        label = f"gap_adaptive{level}"
        primal, dual, upper, cert_path, mech_path = solve_level(
            city, outputs, epsilon, vertices, triangles, cost, rho, bench, label
        )
        lower = dual["certificate"]["lower"]
        if lower < previous_lower or upper["upper"] > previous_upper:
            raise AssertionError("nested adaptive bracket moved in wrong direction")
        new_gap = float(upper["upper"] - lower)
        constant = min(_integral_p1(vertices, triangles, cost[:, k]) for k in range(outputs))
        row = {
            "city": city,
            "mesh_family": "gap-longest-edge-closure",
            "level": level,
            "epsilon": epsilon,
            "metric_p": 1,
            "outputs": outputs,
            "base_vertices": len(bench.vertices),
            "base_triangles": len(bench.triangles),
            "parent_vertices": old_vertices,
            "parent_triangles": old_triangles,
            "vertices": len(vertices),
            "triangles": len(triangles),
            **diag,
            "mark_fraction": mark_fraction,
            "top_marked_indicator_share_pct": 100.0 * top_gap_share,
            "indicator_sum": indicator_sum,
            "parent_exact_gap": current_gap,
            "indicator_relative_error_pct": 0.0,
            "indicator_exact_numerator": str(exact_indicator_sum.numerator),
            "indicator_exact_denominator": str(exact_indicator_sum.denominator),
            "base_exact_rt0_lower": float(base_lower),
            "base_exact_p1_upper": float(base_upper),
            "parent_exact_rt0_lower": float(previous_lower),
            "parent_exact_p1_upper": float(previous_upper),
            "exact_rt0_lower": float(lower),
            "exact_p1_upper": float(upper["upper"]),
            "absolute_unrestricted_gap": new_gap,
            "round_gap_reduction_pct": 100.0 * (1.0 - new_gap / current_gap),
            "cumulative_gap_reduction_pct": 100.0 * (1.0 - new_gap / base_gap),
            "upper_improvement_vs_constant_pct": 100.0 * (constant / float(upper["upper"]) - 1.0),
            "exact_quantized_audit_ratio": upper["audit"]["audit_ratio_float"],
            "primal_solve_seconds": primal["solve_seconds"],
            "dual_solve_seconds": dual["solve_seconds"],
            "certificate_file": str(cert_path.relative_to(HERE)),
            "mechanism_file": str(mech_path.relative_to(HERE)),
            "marking_statement": "exact rational elementwise primal-dual gaps mark longest edges; post-refinement lower/upper certificates recomputed exactly",
        }
        np.savez_compressed(
            RESULTS / f"r9_gap_indicator_{city}_K{outputs}_eps{epsilon:.1f}_round{level}.npz",
            eta_float=eta,
            eta_numerator=np.asarray([str(value.numerator) for value in eta_exact]),
            eta_denominator=np.asarray([str(value.denominator) for value in eta_exact]),
            selected=np.asarray(selected, dtype=np.int64),
        )
        print(json.dumps(row, indent=2, sort_keys=True), flush=True)
        rows.append(row)
        previous_lower, previous_upper = lower, upper["upper"]
    return rows

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--city", choices=tuple(CITY_SPECS) + ("all",), default="all")
    ap.add_argument("--outputs", type=int, default=8)
    ap.add_argument("--epsilon", type=float, default=0.8)
    ap.add_argument("--mark-fraction", type=float, default=1 / 3)
    ap.add_argument("--rounds", type=int, default=2, choices=(1, 2, 3))
    args = ap.parse_args()
    if not 0 < args.mark_fraction <= 1:
        raise ValueError("mark fraction must lie in (0,1]")
    cities = tuple(CITY_SPECS) if args.city == "all" else (args.city,)
    rows = []
    for city in cities:
        rows.extend(run_city(city, args.outputs, args.epsilon, args.mark_fraction, args.rounds))
    frame = pd.DataFrame(rows).sort_values("city")
    out = RESULTS / "r9_continuous_dual_adaptive.csv"
    frame.to_csv(out, index=False)
    print(frame[["city", "level", "base_triangles", "triangles", "top_marked_indicator_share_pct",
                 "base_exact_rt0_lower", "exact_rt0_lower", "base_exact_p1_upper",
                 "exact_p1_upper", "cumulative_gap_reduction_pct"]].to_string(index=False))


if __name__ == "__main__":
    main()
