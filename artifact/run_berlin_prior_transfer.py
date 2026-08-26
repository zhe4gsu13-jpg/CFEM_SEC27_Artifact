#!/usr/bin/env python3
"""Public Berlin prior-transfer certificate with an explicit rational coupling.

The deployment prior mu is the exact decimal OD-origin marginal from the
archived TNTP file.  A synthesis prior nu is obtained by moving every zone's
mass to its nearest member of a deterministic 13-zone farthest-point coreset
under the same l1 metric used for privacy.  The archived coupling therefore
provides an exact, independently replayable upper bound rho on W1(mu,nu).

A CFEM mechanism is optimized for nu on the matched 8x8 Berlin rectangle,
quantized to exact integer counts, and paired with an exactly repaired dual
lower bound for the complete 26-node finite-site relaxation.  The script then
instantiates

  J_mu(u)-J_mu^* <= (U_nu-L_nu) + 2 (G+B epsilon) rho,

where G is the exact Lipschitz constant of the archived binary64 task-loss
matrix on the 26 public zone coordinates and B is its exact maximum.
"""
from __future__ import annotations

import json
import math
import re
from fractions import Fraction
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import scipy.sparse as sp

import run_global_witness_certificates as gw
from r13_berlin_source import load_berlin_source
from r13_exact_chain import (
    TAYLOR_ORDER,
    npz_metadata_arrays,
    rigorous_outward_alpha_l1,
    sha256_file,
    source_metadata,
)
from exact_release_runtime import audit_cones_exact
from export_signed_release import exact_vertices, quantize_with_privacy_margin
from run_berlin_aipo_matched import (
    CERTS,
    DENOMINATOR,
    DESIGN_MARGIN,
    MECH,
    Grid,
    basis,
    cfem_constraints,
    load_zone_coordinates,
    make_grid,
    normalization,
    od_conditioned_loss,
    parse_network,
    solve,
    zone_shortest_paths,
    NET_FILE,
    TRIPS_FILE,
)

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
OUT = RESULTS / "r9_berlin_prior_transfer.csv"
CERT = CERTS / "berlin_prior_transfer_coreset13_eps0.8_v1.npz"
MECHANISM = MECH / "berlin_prior_transfer_coreset13_8x8_eps0.8_exact_counts.npz"
EPSILON = Fraction(4, 5)
CORESET_SIZE = 13


def parse_trips_fraction(path: Path, zones: int = 26) -> list[list[Fraction]]:
    demand = [[Fraction(0) for _ in range(zones)] for _ in range(zones)]
    current: int | None = None
    declared: Fraction | None = None
    for raw in path.read_text().splitlines():
        line = raw.strip()
        if not line:
            continue
        m = re.match(r"<TOTAL OD FLOW>\s+([0-9.Ee+-]+)", line)
        if m:
            declared = Fraction(m.group(1))
            continue
        m = re.match(r"Origin\s+(\d+)", line)
        if m:
            current = int(m.group(1)) - 1
            continue
        if current is None:
            continue
        for dst, flow in re.findall(r"(\d+)\s*:\s*([0-9.Ee+-]+)", line):
            demand[current][int(dst) - 1] = Fraction(flow)
    total = sum((sum(row, Fraction(0)) for row in demand), Fraction(0))
    if declared is None or not math.isclose(float(total), float(declared), rel_tol=0.0, abs_tol=1e-9):
        raise RuntimeError(f"OD total mismatch: {total} != {declared}")
    return demand


def farthest_point_coreset(coords: np.ndarray, prior: list[Fraction], size: int) -> list[int]:
    if not 1 <= size <= len(coords):
        raise ValueError(size)
    # Start at the highest-mass zone; deterministic index tie-break.
    start = min(range(len(coords)), key=lambda i: (-prior[i], i))
    chosen = [start]
    while len(chosen) < size:
        best = None
        for i in range(len(coords)):
            if i in chosen:
                continue
            distance = min(float(np.sum(np.abs(coords[i] - coords[j]))) for j in chosen)
            key = (distance, float(prior[i]), -i)
            if best is None or key > best[0]:
                best = (key, i)
        assert best is not None
        chosen.append(best[1])
    return chosen


def assignment_coupling(coords: np.ndarray, mu: list[Fraction], selected: list[int]):
    n = len(coords)
    assignment: list[int] = []
    coupling = [[Fraction(0) for _ in range(n)] for _ in range(n)]
    nu = [Fraction(0) for _ in range(n)]
    rho = Fraction(0)
    for i in range(n):
        j = min(selected, key=lambda s: (float(np.sum(np.abs(coords[i] - coords[s]))), s))
        assignment.append(j)
        coupling[i][j] = mu[i]
        nu[j] += mu[i]
        dx = abs(Fraction.from_float(float(coords[i, 0])) - Fraction.from_float(float(coords[j, 0])))
        dy = abs(Fraction.from_float(float(coords[i, 1])) - Fraction.from_float(float(coords[j, 1])))
        rho += mu[i] * (dx + dy)
    if sum(mu, Fraction(0)) != 1 or sum(nu, Fraction(0)) != 1:
        raise AssertionError("priors are not normalized")
    if any(sum(row, Fraction(0)) != mu[i] for i, row in enumerate(coupling)):
        raise AssertionError("coupling row mismatch")
    if any(sum(coupling[i][j] for i in range(n)) != nu[j] for j in range(n)):
        raise AssertionError("coupling column mismatch")
    return assignment, coupling, nu, rho


def objective_matrix(site_cost: np.ndarray, ids: np.ndarray, weights: np.ndarray, vertices: int) -> np.ndarray:
    c = np.zeros((vertices, site_cost.shape[1]), dtype=float)
    for a in range(ids.shape[1]):
        np.add.at(c, ids[:, a], weights[:, a, None] * site_cost)
    return c


def exact_dual_repair(c_exact: list[Fraction], ordered, alpha: np.ndarray,
                      inequality_marginals: np.ndarray, equality_marginals: np.ndarray,
                      n: int, outputs: int):
    mu_float = np.minimum(np.asarray(inequality_marginals, dtype=np.float64), 0.0)
    mu = [Fraction.from_float(float(v)) for v in mu_float]
    nu_raw = [Fraction.from_float(float(v)) for v in np.asarray(equality_marginals, dtype=np.float64)]
    atmu = [Fraction(0) for _ in range(n * outputs)]
    for r, (i, j, k) in enumerate(ordered):
        m = mu[r]
        atmu[i * outputs + k] += m
        atmu[j * outputs + k] -= Fraction.from_float(float(alpha[i, j])) * m
    nu: list[Fraction] = []
    for i in range(n):
        minimum = min(c_exact[i * outputs + k] - atmu[i * outputs + k] - nu_raw[i]
                      for k in range(outputs))
        correction = max(Fraction(0), -minimum)
        nu.append(nu_raw[i] - correction)
    reduced = [c_exact[i * outputs + k] - atmu[i * outputs + k] - nu[i]
               for i in range(n) for k in range(outputs)]
    if any(m > 0 for m in mu) or min(reduced) < 0:
        raise AssertionError("exact dual repair failed")
    return mu_float, nu, sum(nu, Fraction(0)), min(reduced)


def node_lower(coords: np.ndarray, site_cost_exact: list[list[Fraction]], epsilon: Fraction):
    n = len(coords); outputs = len(site_cost_exact[0])
    c_exact = [v for row in site_cost_exact for v in row]
    c_float = np.asarray([float(v) for v in c_exact], dtype=float)
    alpha = rigorous_outward_alpha_l1(
        np.asarray(coords, dtype=np.float64), epsilon, TAYLOR_ORDER
    )
    ordered = [(i, j, k) for i in range(n) for j in range(n) if i != j for k in range(outputs)]
    m = len(ordered)
    rows = np.repeat(np.arange(m, dtype=np.int32), 2)
    cols = np.empty(2*m, dtype=np.int32)
    data = np.empty(2*m, dtype=float)
    for r, (i, j, k) in enumerate(ordered):
        cols[2*r:2*r+2] = (i*outputs+k, j*outputs+k)
        data[2*r:2*r+2] = (1.0, -alpha[i, j])
    aub = sp.csr_matrix((data, (rows, cols)), shape=(m, n*outputs))
    res, seconds = solve(c_float, aub, normalization(n, outputs))
    mu_float, nu, lower, min_reduced = exact_dual_repair(
        c_exact, ordered, alpha, res.ineqlin.marginals, res.eqlin.marginals, n, outputs
    )
    return lower, min_reduced, seconds, ordered, alpha, mu_float, nu, c_exact


def exact_locate(grid: Grid, point_float: np.ndarray):
    vf = exact_vertices(grid.vertices)
    point = tuple(Fraction.from_float(float(v)) for v in point_float)
    for tri in grid.triangles:
        v0, v1, v2 = [vf[int(q)] for q in tri]
        det = (v1[0]-v0[0])*(v2[1]-v0[1])-(v1[1]-v0[1])*(v2[0]-v0[0])
        l1 = ((point[0]-v0[0])*(v2[1]-v0[1])-(point[1]-v0[1])*(v2[0]-v0[0]))/det
        l2 = ((v1[0]-v0[0])*(point[1]-v0[1])-(v1[1]-v0[1])*(point[0]-v0[0]))/det
        w = (1-l1-l2, l1, l2)
        if all(q >= 0 for q in w):
            return tri, w
    raise RuntimeError("point outside matched Berlin rectangle")


def exact_objective(counts: np.ndarray, grid: Grid, coords: np.ndarray,
                    site_cost_exact: list[list[Fraction]]) -> Fraction:
    total = Fraction(0)
    for i, point in enumerate(coords):
        tri, w = exact_locate(grid, point)
        for k in range(counts.shape[1]):
            p = sum(w[r] * int(counts[int(tri[r]), k]) for r in range(3)) / DENOMINATOR
            total += site_cost_exact[i][k] * p
    return total


def loss_constants(coords: np.ndarray, loss: np.ndarray):
    lf = [[Fraction.from_float(float(x)) for x in row] for row in loss]
    B = max(v for row in lf for v in row)
    G = Fraction(0)
    for i in range(len(coords)):
        for j in range(i + 1, len(coords)):
            dx = abs(Fraction.from_float(float(coords[i, 0])) - Fraction.from_float(float(coords[j, 0])))
            dy = abs(Fraction.from_float(float(coords[i, 1])) - Fraction.from_float(float(coords[j, 1])))
            d = dx + dy
            if d == 0:
                continue
            for k in range(loss.shape[1]):
                G = max(G, abs(lf[i][k] - lf[j][k]) / d)
    return lf, B, G


def main() -> None:
    source = load_berlin_source()
    coords = load_zone_coordinates(Path(ROOT / "data" / "berlin-tiergarten_zone_nodes.csv"))
    adjacency, _ = parse_network(NET_FILE)
    shortest = zone_shortest_paths(adjacency)
    demand_float = np.asarray([[float(v) for v in row] for row in parse_trips_fraction(TRIPS_FILE)])
    loss = od_conditioned_loss(shortest, demand_float)
    if not np.array_equal(np.asarray(coords, dtype=np.float64), source.coords):
        raise AssertionError("Berlin coordinate source mismatch")
    if not np.array_equal(np.asarray(loss, dtype=np.float64), source.task_loss):
        raise AssertionError("Berlin task-loss source mismatch")

    demand_exact = parse_trips_fraction(TRIPS_FILE)
    origin = [sum(row, Fraction(0)) for row in demand_exact]
    total = sum(origin, Fraction(0))
    mu = [v / total for v in origin]
    if tuple(mu) != source.prior_exact:
        raise AssertionError("Berlin exact prior source mismatch")
    selected = farthest_point_coreset(coords, mu, CORESET_SIZE)
    assignment, coupling, nu, rho = assignment_coupling(coords, mu, selected)

    loss_exact, B, G = loss_constants(coords, loss)
    site_nu_exact = [[nu[i] * loss_exact[i][k] for k in range(len(coords))] for i in range(len(coords))]
    site_mu_exact = [[mu[i] * loss_exact[i][k] for k in range(len(coords))] for i in range(len(coords))]

    grid = make_grid(coords, 8, 8)
    ids, weights = basis(coords, grid, triangular=True)
    cmat = objective_matrix(np.asarray([[float(v) for v in row] for row in site_nu_exact]), ids, weights, len(grid.vertices))
    aub = cfem_constraints(grid, len(coords), float(EPSILON))
    res, solve_seconds = solve(cmat.ravel(), aub, normalization(len(grid.vertices), len(coords)))
    z = res.x.reshape(len(grid.vertices), len(coords))
    counts, margin, audit = quantize_with_privacy_margin(
        z, grid.vertices, grid.triangles, EPSILON, 1, DENOMINATOR
    )
    U_nu = exact_objective(counts, grid, coords, site_nu_exact)
    J_mu = exact_objective(counts, grid, coords, site_mu_exact)

    lower, min_reduced, dual_seconds, ordered, alpha, mu_dual, nu_dual, c_exact = node_lower(
        coords, site_nu_exact, EPSILON
    )
    C = G + B * EPSILON
    transfer = 2 * C * rho
    width = U_nu - lower
    bound = width + transfer

    # A separate full-prior node lower is not needed for the theorem, but it
    # provides a useful empirical sanity check that the certified bound covers
    # the observed finite-node excess.
    L_mu, _, _, *_ = node_lower(coords, site_mu_exact, EPSILON)
    observed_node_excess = J_mu - L_mu
    if observed_node_excess > bound:
        raise AssertionError("population-transfer bound failed")

    metadata = npz_metadata_arrays(source_metadata(
        zone_file=source.zone_file,
        network_file=source.network_file,
        trips_file=source.trips_file,
        coords=source.coords,
        prior=source.prior_exact,
        prior_float=source.prior_float,
        task_loss=source.task_loss,
    ))
    np.savez_compressed(
        MECHANISM,
        schema_version=np.array("cfem-berlin-prior-transfer-mechanism-v2"),
        vertices=grid.vertices,
        triangles=grid.triangles,
        probability_counts=counts,
        probability_denominator=np.asarray(DENOMINATOR, dtype=np.int64),
        epsilon_numerator=np.array(str(EPSILON.numerator)),
        epsilon_denominator=np.array(str(EPSILON.denominator)),
        metric_p=np.asarray(1, dtype=np.int64),
        quantization_margin=np.asarray(margin, dtype=np.float64),
        **metadata,
    )
    mechanism_sha256 = sha256_file(MECHANISM)
    np.savez_compressed(
        CERT,
        schema_version=np.array("cfem-berlin-prior-transfer-certificate-v2"),
        coords=coords,
        task_loss=loss,
        selected=np.asarray(selected, dtype=np.int64),
        assignment=np.asarray(assignment, dtype=np.int64),
        mu_numerator=np.asarray([str(v.numerator) for v in mu]),
        mu_denominator=np.asarray([str(v.denominator) for v in mu]),
        nu_numerator=np.asarray([str(v.numerator) for v in nu]),
        nu_denominator=np.asarray([str(v.denominator) for v in nu]),
        coupling_numerator=np.asarray([[str(v.numerator) for v in row] for row in coupling]),
        coupling_denominator=np.asarray([[str(v.denominator) for v in row] for row in coupling]),
        rho_numerator=np.array(str(rho.numerator)), rho_denominator=np.array(str(rho.denominator)),
        B_numerator=np.array(str(B.numerator)), B_denominator=np.array(str(B.denominator)),
        G_numerator=np.array(str(G.numerator)), G_denominator=np.array(str(G.denominator)),
        C_numerator=np.array(str(C.numerator)), C_denominator=np.array(str(C.denominator)),
        epsilon_numerator=np.array(str(EPSILON.numerator)), epsilon_denominator=np.array(str(EPSILON.denominator)),
        cuts=np.asarray(ordered, dtype=np.int32), alpha=alpha,
        c_numerator=np.asarray([str(v.numerator) for v in c_exact]),
        c_denominator=np.asarray([str(v.denominator) for v in c_exact]),
        dual_mu=np.asarray(mu_dual, dtype=np.float64),
        dual_nu_numerator=np.asarray([str(v.numerator) for v in nu_dual]),
        dual_nu_denominator=np.asarray([str(v.denominator) for v in nu_dual]),
        lower_numerator=np.array(str(lower.numerator)), lower_denominator=np.array(str(lower.denominator)),
        min_reduced_numerator=np.array(str(min_reduced.numerator)), min_reduced_denominator=np.array(str(min_reduced.denominator)),
        upper_nu_numerator=np.array(str(U_nu.numerator)), upper_nu_denominator=np.array(str(U_nu.denominator)),
        population_objective_numerator=np.array(str(J_mu.numerator)), population_objective_denominator=np.array(str(J_mu.denominator)),
        transfer_numerator=np.array(str(transfer.numerator)), transfer_denominator=np.array(str(transfer.denominator)),
        bound_numerator=np.array(str(bound.numerator)), bound_denominator=np.array(str(bound.denominator)),
        mechanism_file=np.array(str(MECHANISM.relative_to(ROOT))),
        mechanism_sha256=np.array(mechanism_sha256),
        **metadata,
    )

    row = {
        "epsilon": float(EPSILON),
        "zones": len(coords),
        "coreset_zones": CORESET_SIZE,
        "selected_zone_ids": " ".join(str(i+1) for i in selected),
        "rho_coupling_upper": float(rho),
        "loss_bound_B": float(B),
        "loss_lipschitz_G": float(G),
        "transfer_constant_C": float(C),
        "exact_dual_lower_nu": float(lower),
        "exact_release_upper_nu": float(U_nu),
        "finite_prior_width": float(width),
        "prior_transfer_term_2Crho": float(transfer),
        "certified_population_excess_bound": float(bound),
        "exact_release_population_objective": float(J_mu),
        "full_prior_node_lower": float(L_mu),
        "observed_finite_node_excess": float(observed_node_excess),
        "cfem_solve_seconds": solve_seconds,
        "dual_solve_seconds": dual_seconds,
        "exact_quantized_audit_ratio": float(audit["audit_ratio_float"]),
        "quantization_margin": margin,
        "minimum_exact_dual_reduced_cost": float(min_reduced),
        "certificate_file": str(CERT.relative_to(ROOT)),
        "mechanism_file": str(MECHANISM.relative_to(ROOT)),
    }
    pd.DataFrame([row]).to_csv(OUT, index=False)
    print(json.dumps(row, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
