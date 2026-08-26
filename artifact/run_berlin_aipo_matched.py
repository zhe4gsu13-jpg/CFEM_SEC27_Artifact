#!/usr/bin/env python3
"""Matched public Berlin comparison between CFEM and AIPO.

The workload uses the archived Berlin--Tiergarten TNTP graph, all OD flows,
and the 26 public zone coordinates.  CFEM and AIPO receive exactly the same
rectangular anchor grid, output alphabet, OD-conditioned task loss, empirical
prior, privacy metric, and epsilon.  Only the deployed interpolation differs:
P1 probability interpolation for CFEM and normalized multilinear geometric
interpolation for AIPO.

AIPO is an independent paper-faithful implementation of the published
Approx-APO construction for p=1: per-axis anchor budgets are epsilon/2, anchor
ratios are linearized into an LP, and utility is reported under the actual
normalized geometric deployed field rather than only the LP surrogate.
"""
from __future__ import annotations

import argparse
import json
import math
import os
from fractions import Fraction
from dataclasses import dataclass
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

import run_global_witness_certificates as gw
from r13_exact_chain import (
    TAYLOR_ORDER,
    npz_metadata_arrays,
    rigorous_outward_alpha_l1,
    source_metadata,
)
from exact_release_runtime import audit_cones_exact
from export_signed_release import exact_vertices, quantize_with_privacy_margin

from run_berlin_transport_workload import (
    NET_FILE,
    TRIPS_FILE,
    ZONE_FILE,
    load_zone_coordinates,
    parse_network,
    parse_trips,
    zone_shortest_paths,
)

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
RESULTS.mkdir(exist_ok=True)
OUT = RESULTS / "r9_berlin_aipo_matched.csv"
DETAIL = RESULTS / "r9_berlin_aipo_matched_diagnostics.json"
CERTS = ROOT / "certificates" / "berlin_matched"
MECH = ROOT / "mechanisms"
CERTS.mkdir(parents=True, exist_ok=True)
MECH.mkdir(parents=True, exist_ok=True)
DENOMINATOR = 26 * 2**48
DEFAULT_EPS = (0.2, 0.8, 1.6)
DESIGN_MARGIN = 1e-4
LP_METHOD = os.environ.get("R9_LP_METHOD", "highs")


@dataclass(frozen=True)
class Grid:
    vertices: np.ndarray
    triangles: np.ndarray
    gradients: np.ndarray
    nx: int
    ny: int
    bounds: tuple[float, float, float, float]


def make_grid(points: np.ndarray, nx: int, ny: int) -> Grid:
    xmin, ymin = points.min(axis=0)
    xmax, ymax = points.max(axis=0)
    # The public points lie exactly on the declared closed orthotope.
    xs = np.linspace(xmin, xmax, nx + 1)
    ys = np.linspace(ymin, ymax, ny + 1)
    vertices = np.asarray([(x, y) for y in ys for x in xs], dtype=float)
    idx = lambda ix, iy: iy * (nx + 1) + ix
    triangles: list[tuple[int, int, int]] = []
    for iy in range(ny):
        for ix in range(nx):
            bl, br = idx(ix, iy), idx(ix + 1, iy)
            tl, tr = idx(ix, iy + 1), idx(ix + 1, iy + 1)
            triangles.extend(((bl, br, tr), (bl, tr, tl)))
    tri = np.asarray(triangles, dtype=np.int32)
    gradients = np.empty((len(tri), 2, 3), dtype=float)
    for ti, t in enumerate(tri):
        vv = vertices[t]
        b = np.column_stack((vv[1] - vv[0], vv[2] - vv[0]))
        gradients[ti] = np.linalg.inv(b).T @ np.column_stack((-np.ones(2), np.eye(2)))
    return Grid(vertices, tri, gradients, nx, ny, (xmin, xmax, ymin, ymax))


def basis(points: np.ndarray, grid: Grid, triangular: bool):
    xmin, xmax, ymin, ymax = grid.bounds
    hx = (xmax - xmin) / grid.nx
    hy = (ymax - ymin) / grid.ny
    ux = np.clip((points[:, 0] - xmin) / hx, 0.0, float(grid.nx))
    uy = np.clip((points[:, 1] - ymin) / hy, 0.0, float(grid.ny))
    ix = np.minimum(np.floor(ux).astype(int), grid.nx - 1)
    iy = np.minimum(np.floor(uy).astype(int), grid.ny - 1)
    tx, ty = ux - ix, uy - iy
    idx = lambda xx, yy: yy * (grid.nx + 1) + xx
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


def normalization(v: int, k: int) -> sp.csr_matrix:
    rows = np.repeat(np.arange(v, dtype=np.int32), k)
    cols = np.arange(v * k, dtype=np.int32)
    return sp.csr_matrix((np.ones(v * k), (rows, cols)), shape=(v, v * k))


def objective(prior: np.ndarray, loss: np.ndarray, ids: np.ndarray, weights: np.ndarray, v: int):
    c = np.zeros((v, loss.shape[1]), dtype=float)
    for a in range(ids.shape[1]):
        np.add.at(c, ids[:, a], prior[:, None] * weights[:, a, None] * loss)
    return c


def solve(c, aub, aeq, *, time_limit=300.0, bounds=(0.0, None)):
    t0 = perf_counter()
    res = linprog(
        c,
        A_ub=aub,
        b_ub=np.zeros(aub.shape[0]),
        A_eq=aeq,
        b_eq=np.ones(aeq.shape[0]),
        bounds=bounds,
        method=LP_METHOD,
        options={
            "presolve": True,
            "time_limit": time_limit,
            "primal_feasibility_tolerance": 1e-9,
            "dual_feasibility_tolerance": 1e-9,
            "ipm_optimality_tolerance": 1e-9,
        },
    )
    elapsed = perf_counter() - t0
    if not res.success:
        raise RuntimeError(res.message)
    return res, elapsed


def cfem_constraints(grid: Grid, outputs: int, epsilon: float) -> sp.csr_matrix:
    factor = epsilon * (1.0 - DESIGN_MARGIN)
    rows: list[int] = []
    cols: list[int] = []
    data: list[float] = []
    row = 0
    for ti, tri in enumerate(grid.triangles):
        grad = grid.gradients[ti]
        for k in range(outputs):
            for axis in range(2):
                coeff = grad[axis]
                for sign in (-1.0, 1.0):
                    for minimum in range(3):
                        for a, vi in enumerate(tri):
                            value = sign * coeff[a] - (factor if a == minimum else 0.0)
                            if abs(value) > 1e-15:
                                rows.append(row)
                                cols.append(int(vi) * outputs + k)
                                data.append(float(value))
                        row += 1
    return sp.csr_matrix((data, (rows, cols)), shape=(row, len(grid.vertices) * outputs))


def audit_cfem(z: np.ndarray, grid: Grid) -> float:
    best = 0.0
    for tri, grad in zip(grid.triangles, grid.gradients):
        for k in range(z.shape[1]):
            local = z[tri, k]
            if np.all(local == 0):
                continue
            m = float(np.min(local))
            if m <= 0:
                return math.inf
            g = grad @ local
            best = max(best, float(np.max(np.abs(g))) / m)
    return best


def grid_edges(grid: Grid):
    idx = lambda ix, iy: iy * (grid.nx + 1) + ix
    for iy in range(grid.ny + 1):
        for ix in range(grid.nx):
            yield idx(ix, iy), idx(ix + 1, iy), 0
    for iy in range(grid.ny):
        for ix in range(grid.nx + 1):
            yield idx(ix, iy), idx(ix, iy + 1), 1


def aipo_constraints(grid: Grid, outputs: int, epsilon: float) -> sp.csr_matrix:
    xmin, xmax, ymin, ymax = grid.bounds
    steps = ((xmax - xmin) / grid.nx, (ymax - ymin) / grid.ny)
    beta = epsilon * (1.0 - DESIGN_MARGIN) / 2.0
    edges = list(grid_edges(grid))
    nrows = 2 * len(edges) * outputs
    rows = np.repeat(np.arange(nrows, dtype=np.int32), 2)
    cols = np.empty(2 * nrows, dtype=np.int32)
    data = np.empty(2 * nrows, dtype=float)
    ptr = row = 0
    for i, j, axis in edges:
        alpha = math.exp(beta * steps[axis])
        for k in range(outputs):
            cols[ptr:ptr+2] = (i * outputs + k, j * outputs + k)
            data[ptr:ptr+2] = (1.0, -alpha)
            ptr += 2; row += 1
            cols[ptr:ptr+2] = (j * outputs + k, i * outputs + k)
            data[ptr:ptr+2] = (1.0, -alpha)
            ptr += 2; row += 1
    assert row == nrows and ptr == 2 * nrows
    return sp.csr_matrix((data, (rows, cols)), shape=(nrows, len(grid.vertices) * outputs))


def deploy_cfem(z: np.ndarray, ids: np.ndarray, weights: np.ndarray) -> np.ndarray:
    return np.sum(z[ids] * weights[:, :, None], axis=1)


def deploy_aipo(z: np.ndarray, ids: np.ndarray, weights: np.ndarray) -> np.ndarray:
    active = np.max(z, axis=0) > 1e-12
    logs = np.full((len(ids), z.shape[1]), -np.inf, dtype=float)
    if np.any(active):
        local = z[ids][:, :, active]
        if np.any(local <= 0):
            raise RuntimeError("AIPO connected-support invariant failed")
        logs[:, active] = np.sum(weights[:, :, None] * np.log(local), axis=1)
    shift = np.max(logs, axis=1, keepdims=True)
    scores = np.exp(logs - shift)
    scores[~np.isfinite(scores)] = 0.0
    return scores / scores.sum(axis=1, keepdims=True)


def audit_aipo_anchor_budget(z: np.ndarray, grid: Grid, epsilon: float) -> dict[str, float]:
    xmin, xmax, ymin, ymax = grid.bounds
    steps = ((xmax - xmin) / grid.nx, (ymax - ymin) / grid.ny)
    maxima = [0.0, 0.0]
    for i, j, axis in grid_edges(grid):
        for k in range(z.shape[1]):
            if z[i, k] == 0 and z[j, k] == 0:
                continue
            if z[i, k] <= 0 or z[j, k] <= 0:
                return {"beta_x": math.inf, "beta_y": math.inf, "normalized_epsilon_bound": math.inf}
            maxima[axis] = max(maxima[axis], abs(math.log(z[i, k]) - math.log(z[j, k])) / steps[axis])
    return {"beta_x": maxima[0], "beta_y": maxima[1], "normalized_epsilon_bound": 2.0 * max(maxima)}


def od_conditioned_loss(shortest: np.ndarray, demand: np.ndarray) -> np.ndarray:
    """Expected service-distance distortion conditional on each true origin."""
    origin = demand.sum(axis=1)
    cond = demand / origin[:, None]
    # true origin i, report j, requested destination d
    return np.einsum("id,ijd->ij", cond, np.abs(shortest[:, None, :] - shortest[None, :, :]))


def em_baselines(coords: np.ndarray, prior: np.ndarray, loss: np.ndarray, epsilon: float):
    dist = np.sum(np.abs(coords[:, None] - coords[None, :]), axis=2)
    scores = -0.5 * epsilon * dist
    scores -= scores.max(axis=1, keepdims=True)
    p = np.exp(scores); p /= p.sum(axis=1, keepdims=True)
    em = float(np.sum(prior[:, None] * loss * p))
    conditional = np.einsum("i,ik,ij->kj", prior, p, loss)
    mapping = np.argmin(conditional, axis=1)
    remap = np.zeros_like(p)
    for raw, final in enumerate(mapping):
        remap[:, final] += p[:, raw]
    rmp = float(np.sum(prior[:, None] * loss * remap))
    return em, rmp, int(np.sum(remap.max(axis=0) > 1e-12))


def finite_node_lower(coords: np.ndarray, prior: np.ndarray, loss: np.ndarray, epsilon: float, *, cert_stem: str | None = None):
    """Exact rational dual lower for a complete finite-node privacy LP.

    The mathematical coefficients ``exp(epsilon*d_1)`` are not represented
    directly.  Instead, each is replaced by a rigorously proved outward
    binary64 upper endpoint.  Enlarging these coefficients relaxes the
    minimization feasible set, so the repaired dual remains a valid lower
    bound for the mathematical finite-node problem.  R13 stores enough source
    semantics to reject dimension- or workload-substituted certificates.
    """
    coords = np.asarray(coords, dtype=np.float64)
    prior = np.asarray(prior, dtype=np.float64)
    loss = np.asarray(loss, dtype=np.float64)
    n, k = loss.shape
    if coords.shape != (n, 2) or prior.shape != (n,):
        raise ValueError("inconsistent finite-node workload dimensions")
    eps_exact = Fraction(str(epsilon))
    c = (prior[:, None] * loss).ravel()
    alpha = rigorous_outward_alpha_l1(coords, eps_exact, TAYLOR_ORDER)
    ordered = [(i, j, out) for i in range(n) for j in range(n) if i != j for out in range(k)]
    row_count = len(ordered)
    rows = np.repeat(np.arange(row_count, dtype=np.int32), 2)
    cols = np.empty(2 * row_count, dtype=np.int32)
    data = np.empty(2 * row_count, dtype=float)
    row_scale = np.empty(row_count, dtype=float)
    for row, (i, j, out) in enumerate(ordered):
        # Divide each row by alpha to improve conditioning; this is exactly
        # equivalent to p_i - alpha p_j <= 0.
        scale = 1.0 / alpha[i, j]
        row_scale[row] = scale
        cols[2*row:2*row+2] = (i*k+out, j*k+out)
        data[2*row:2*row+2] = (scale, -1.0)
    aub = sp.csr_matrix((data, (rows, cols)), shape=(row_count, n*k))
    res, seconds = solve(c, aub, normalization(n, k))
    original_marginals = np.asarray(res.ineqlin.marginals) * row_scale
    repair = gw.exact_dual_repair(
        c, ordered, alpha, original_marginals, res.eqlin.marginals, n, k
    )
    stem = cert_stem or f"berlin_{n}node_l1"
    cert = CERTS / f"{stem}_eps{epsilon:.1f}_exact_dual_v1.npz"

    extras: dict[str, np.ndarray] = {}
    # Bind the canonical public Berlin source when this is the matched Berlin
    # workload.  Other retained city instances keep the same generic schema.
    try:
        from r13_berlin_source import load_berlin_source
        source = load_berlin_source()
        if (
            np.array_equal(coords, source.coords)
            and np.array_equal(prior, source.prior_float)
            and np.array_equal(loss, source.task_loss)
        ):
            extras.update(npz_metadata_arrays(source_metadata(
                zone_file=source.zone_file,
                network_file=source.network_file,
                trips_file=source.trips_file,
                coords=source.coords,
                prior=source.prior_exact,
                prior_float=source.prior_float,
                task_loss=source.task_loss,
            )))
            extras.update({
                "workload_id": np.array("berlin-tiergarten-tntp-26"),
                "n_nodes": np.asarray(n, dtype=np.int64),
                "n_reports": np.asarray(k, dtype=np.int64),
                "coords": coords,
                "prior_float": prior,
                "task_loss": loss,
                "objective_convention": np.array("exact-dyadic-of-binary64-prior-times-loss"),
            })
    except Exception:
        # Generic city generation remains available even if the Berlin source
        # files are intentionally absent from a reduced artifact.
        pass

    np.savez_compressed(
        cert,
        schema_version=np.array("cfem-finite-node-outward-dual-v2"),
        epsilon_decimal=np.array(str(eps_exact)),
        epsilon_numerator=np.array(str(eps_exact.numerator)),
        epsilon_denominator=np.array(str(eps_exact.denominator)),
        metric_p=np.asarray(1, dtype=np.int64),
        cuts=np.asarray(ordered, dtype=np.int32), alpha=alpha, c=np.asarray(c, dtype=np.float64),
        mu=np.asarray(repair["mu_float"], dtype=np.float64),
        nu_numerator=np.asarray([str(v.numerator) for v in repair["nu"]]),
        nu_denominator=np.asarray([str(v.denominator) for v in repair["nu"]]),
        lower_numerator=np.array(str(repair["lower"].numerator)),
        lower_denominator=np.array(str(repair["lower"].denominator)),
        min_reduced_numerator=np.array(str(repair["min_reduced"].numerator)),
        min_reduced_denominator=np.array(str(repair["min_reduced"].denominator)),
        **extras,
    )
    return float(repair["lower"]), seconds, row_count, float(repair["min_reduced"]), cert


def exact_cfem_node_upper(z: np.ndarray, grid: Grid, coords: np.ndarray,
                          prior: np.ndarray, loss: np.ndarray, epsilon: float, *, mech_stem: str | None = None):
    counts, margin, audit = quantize_with_privacy_margin(
        z, grid.vertices, grid.triangles, Fraction(str(epsilon)), 1, DENOMINATOR
    )
    vf = exact_vertices(grid.vertices)
    total = Fraction(0)
    for i, point_float in enumerate(coords):
        point = tuple(Fraction.from_float(float(v)) for v in point_float)
        located = None
        for ti, tri in enumerate(grid.triangles):
            v0, v1, v2 = [vf[int(q)] for q in tri]
            det = (v1[0]-v0[0])*(v2[1]-v0[1])-(v1[1]-v0[1])*(v2[0]-v0[0])
            l1 = ((point[0]-v0[0])*(v2[1]-v0[1])-(point[1]-v0[1])*(v2[0]-v0[0]))/det
            l2 = ((v1[0]-v0[0])*(point[1]-v0[1])-(v1[1]-v0[1])*(point[0]-v0[0]))/det
            w = (1-l1-l2, l1, l2)
            if all(q >= 0 for q in w):
                located = (tri, w); break
        if located is None:
            raise RuntimeError("Berlin node outside exact matched rectangle")
        tri, w = located
        for k in range(loss.shape[1]):
            probability = sum(w[r] * int(counts[int(tri[r]), k]) for r in range(3)) / DENOMINATOR
            coefficient = Fraction.from_float(float(prior[i] * loss[i, k]))
            total += coefficient * probability
    stem = mech_stem or "berlin_matched_cfem"
    mech = MECH / f"{stem}_{grid.nx}x{grid.ny}_eps{epsilon:.1f}_exact_counts.npz"
    np.savez_compressed(
        mech, vertices=grid.vertices, triangles=grid.triangles,
        probability_counts=counts, probability_denominator=np.asarray(DENOMINATOR, dtype=np.int64),
        epsilon_decimal=np.array(str(epsilon)), metric_p=np.asarray(1, dtype=np.int64),
        quantization_margin=np.asarray(margin, dtype=np.float64),
    )
    return float(total), margin, audit, mech


def run(nx: int, ny: int, epsilons: tuple[float, ...]) -> pd.DataFrame:
    coords = load_zone_coordinates(ZONE_FILE)
    adjacency, metadata = parse_network(NET_FILE)
    shortest = zone_shortest_paths(adjacency)
    demand, total = parse_trips(TRIPS_FILE)
    prior = demand.sum(axis=1) / total
    loss = od_conditioned_loss(shortest, demand)
    grid = make_grid(coords, nx, ny)
    tri_ids, tri_w = basis(coords, grid, triangular=True)
    box_ids, box_w = basis(coords, grid, triangular=False)
    v, k = len(grid.vertices), len(coords)
    aeq = normalization(v, k)
    c_cfem = objective(prior, loss, tri_ids, tri_w, v).ravel()
    c_aipo = objective(prior, loss, box_ids, box_w, v).ravel()
    rows = []
    diagnostics = {
        "network_metadata": metadata,
        "od_total": total,
        "anchor_grid": {"nx": nx, "ny": ny, "vertices": v, "triangles": len(grid.triangles), "bounds": grid.bounds},
        "loss_semantics": "OD-conditioned expected absolute service-distance distortion",
        "privacy_metric": "ambient/intrinsic l1 on the common rectangular domain",
        "aipo_semantics": "published p=1 sufficient allocation beta_x=beta_y=epsilon/2; LP surrogate optimized, normalized geometric field evaluated",
        "design_margin": DESIGN_MARGIN,
    }
    for epsilon in epsilons:
        cfem_aub = cfem_constraints(grid, k, epsilon)
        cfem_res, cfem_time = solve(c_cfem, cfem_aub, aeq)
        zc = cfem_res.x.reshape(v, k)
        pc = deploy_cfem(zc, tri_ids, tri_w)
        cfem_utility = float(np.sum(prior[:, None] * loss * pc))
        cfem_audit = audit_cfem(zc, grid)

        aipo_aub = aipo_constraints(grid, k, epsilon)
        aipo_res, aipo_time = solve(c_aipo, aipo_aub, aeq)
        za = aipo_res.x.reshape(v, k)
        pa = deploy_aipo(za, box_ids, box_w)
        aipo_utility = float(np.sum(prior[:, None] * loss * pa))
        aipo_surrogate = float(aipo_res.fun)
        aipo_audit = audit_aipo_anchor_budget(za, grid, epsilon)
        aipo_mech = MECH / f"berlin_matched_aipo_{grid.nx}x{grid.ny}_eps{epsilon:.1f}_anchors_v1.npz"
        np.savez_compressed(
            aipo_mech,
            schema_version=np.array("cfem-aipo-matched-anchor-release-v1"),
            vertices=grid.vertices,
            nx=np.asarray(grid.nx, dtype=np.int64),
            ny=np.asarray(grid.ny, dtype=np.int64),
            bounds=np.asarray(grid.bounds, dtype=np.float64),
            anchor_probabilities=za,
            objective_coords=coords,
            objective_prior=prior,
            task_loss=loss,
            epsilon_decimal=np.array(str(epsilon)),
            design_margin=np.asarray(DESIGN_MARGIN, dtype=np.float64),
            deployed_utility=np.asarray(aipo_utility, dtype=np.float64),
            lp_surrogate=np.asarray(aipo_surrogate, dtype=np.float64),
        )

        em, rmp, rmp_active = em_baselines(coords, prior, loss, epsilon)
        node_lb, node_time, node_rows, node_min_reduced, node_cert = finite_node_lower(coords, prior, loss, epsilon)
        exact_cfem_upper, cfem_qmargin, cfem_exact_audit, cfem_exact_mech = exact_cfem_node_upper(
            zc, grid, coords, prior, loss, epsilon
        )
        rows.append({
            "epsilon": epsilon,
            "anchor_nx": nx,
            "anchor_ny": ny,
            "anchors": v,
            "outputs": k,
            "objective_points": len(coords),
            "cfem_deployed_utility": cfem_utility,
            "cfem_solve_seconds": cfem_time,
            "cfem_variables": v*k,
            "cfem_inequalities": cfem_aub.shape[0],
            "cfem_epsilon_audit": cfem_audit,
            "cfem_audit_ratio": cfem_audit/epsilon,
            "cfem_active_outputs": int(np.sum(zc.max(axis=0)>1e-10)),
            "aipo_deployed_utility": aipo_utility,
            "aipo_lp_surrogate": aipo_surrogate,
            "aipo_surrogate_gap_pct": (aipo_utility/aipo_surrogate-1)*100,
            "aipo_solve_seconds": aipo_time,
            "aipo_variables": v*k,
            "aipo_inequalities": aipo_aub.shape[0],
            "aipo_beta_x_audit": aipo_audit["beta_x"],
            "aipo_beta_y_audit": aipo_audit["beta_y"],
            "aipo_normalized_epsilon_bound": aipo_audit["normalized_epsilon_bound"],
            "aipo_audit_ratio": aipo_audit["normalized_epsilon_bound"]/epsilon,
            "aipo_active_outputs": int(np.sum(za.max(axis=0)>1e-10)),
            "aipo_mechanism_file": str(aipo_mech.relative_to(ROOT)),
            "cfem_reduction_vs_aipo_pct": (1-cfem_utility/aipo_utility)*100,
            "em_utility": em,
            "remapped_em_utility": rmp,
            "remapped_em_active_outputs": rmp_active,
            "finite_node_exact_dual_lower": node_lb,
            "cfem_exact_node_upper": exact_cfem_upper,
            "cfem_exact_gap_vs_node_lower_pct": (exact_cfem_upper/node_lb-1)*100,
            "cfem_quantization_margin": cfem_qmargin,
            "cfem_exact_quantized_audit_ratio": cfem_exact_audit["audit_ratio_float"],
            "finite_node_exact_dual_reduced_cost_min": node_min_reduced,
            "finite_node_lower_solve_seconds": node_time,
            "finite_node_lower_rows": node_rows,
            "finite_node_certificate_file": str(node_cert.relative_to(ROOT)),
            "cfem_exact_mechanism_file": str(cfem_exact_mech.relative_to(ROOT)),
        })
        print(json.dumps(rows[-1], sort_keys=True), flush=True)
    frame = pd.DataFrame(rows)
    if OUT.exists():
        prior_frame = pd.read_csv(OUT)
        frame = pd.concat([prior_frame, frame], ignore_index=True)
        frame = frame.drop_duplicates(subset=["epsilon", "anchor_nx", "anchor_ny"], keep="last")
    frame = frame.sort_values(["anchor_nx", "anchor_ny", "epsilon"]).reset_index(drop=True)
    frame.to_csv(OUT, index=False)
    DETAIL.write_text(json.dumps(diagnostics, indent=2, sort_keys=True))
    return frame[(frame["anchor_nx"] == nx) & (frame["anchor_ny"] == ny)]


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nx", type=int, default=8)
    ap.add_argument("--ny", type=int, default=8)
    ap.add_argument("--epsilon", type=float, action="append")
    return ap.parse_args()


def main():
    args = parse_args()
    eps = tuple(args.epsilon) if args.epsilon else DEFAULT_EPS
    frame = run(args.nx, args.ny, eps)
    print(frame.to_string(index=False))


if __name__ == "__main__":
    main()
