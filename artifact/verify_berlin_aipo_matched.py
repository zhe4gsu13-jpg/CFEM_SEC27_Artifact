#!/usr/bin/env python3
"""Independent source-to-objective replay of matched Berlin CFEM/AIPO evidence.

No optimizer or transcendental floating-point routine is trusted.  The checker
reconstructs the public Berlin workload from the archived raw files, verifies
semantic dimensions and source hashes, proves every finite-node exponential
coefficient is an outward rational enclosure, replays the exact repaired dual,
and recomputes both deployed mechanisms' reported objectives.  The R13 binding
map rejects filename-preserving certificate or mechanism substitution.
"""
from __future__ import annotations

import csv
import json
import math
from fractions import Fraction
from pathlib import Path

import numpy as np
import pandas as pd

from exact_release_runtime import audit_cones_exact
from export_signed_release import exact_vertices
from r13_berlin_source import BerlinSource, load_berlin_source
from r13_exact_chain import (
    TAYLOR_ORDER,
    sha256_file,
    source_metadata,
    verify_outward_alpha_l1,
    verify_source_metadata,
)

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
BINDINGS = RESULTS / "r13_semantic_bindings.json"


def ffloat(x: float) -> Fraction:
    return Fraction.from_float(float(x))


def fscalar(data: np.lib.npyio.NpzFile, prefix: str) -> Fraction:
    return Fraction(
        int(str(np.asarray(data[prefix + "_numerator"]).item())),
        int(str(np.asarray(data[prefix + "_denominator"]).item())),
    )


def file_binding(entry: dict[str, str], path: Path) -> None:
    relative = str(path.relative_to(ROOT))
    if entry.get("path") != relative:
        raise AssertionError(f"binding path mismatch: {relative} != {entry.get('path')}")
    digest = sha256_file(path)
    if entry.get("sha256") != digest:
        raise AssertionError(f"binding hash mismatch for {relative}")


def row_binding(bindings: dict[str, object], nx: int, ny: int, epsilon: float) -> dict[str, object]:
    wanted = f"berlin:{nx}x{ny}:eps={epsilon:.1f}"
    rows = bindings["matched_berlin_rows"]
    matches = [entry for entry in rows if entry["row_id"] == wanted]
    if len(matches) != 1:
        raise AssertionError(f"missing or duplicate semantic binding {wanted}")
    return matches[0]


def grid_basis(points: np.ndarray, bounds: np.ndarray, nx: int, ny: int):
    xmin, xmax, ymin, ymax = [float(x) for x in bounds]
    hx = (xmax - xmin) / nx
    hy = (ymax - ymin) / ny
    ux = np.clip((points[:, 0] - xmin) / hx, 0.0, float(nx))
    uy = np.clip((points[:, 1] - ymin) / hy, 0.0, float(ny))
    ix = np.minimum(np.floor(ux).astype(int), nx - 1)
    iy = np.minimum(np.floor(uy).astype(int), ny - 1)
    tx, ty = ux - ix, uy - iy
    idx = lambda xx, yy: yy * (nx + 1) + xx
    bl, br = idx(ix, iy), idx(ix + 1, iy)
    tl, tr = idx(ix, iy + 1), idx(ix + 1, iy + 1)
    ids = np.column_stack((bl, br, tl, tr)).astype(np.int64)
    weights = np.column_stack(((1-tx)*(1-ty), tx*(1-ty), (1-tx)*ty, tx*ty))
    return ids, weights


def aipo_anchor_audit(z: np.ndarray, nx: int, ny: int, bounds: np.ndarray):
    xmin, xmax, ymin, ymax = [float(x) for x in bounds]
    steps = ((xmax-xmin)/nx, (ymax-ymin)/ny)
    idx = lambda i, j: j * (nx + 1) + i
    maxima = [0.0, 0.0]
    for axis in (0, 1):
        if axis == 0:
            edges = ((idx(i,j), idx(i+1,j)) for j in range(ny+1) for i in range(nx))
        else:
            edges = ((idx(i,j), idx(i,j+1)) for j in range(ny) for i in range(nx+1))
        for a, b in edges:
            for k in range(z.shape[1]):
                za, zb = float(z[a,k]), float(z[b,k])
                if za == 0.0 and zb == 0.0:
                    continue
                if za <= 0.0 or zb <= 0.0:
                    raise AssertionError("AIPO connected-support invariant failed")
                maxima[axis] = max(maxima[axis], abs(math.log(za)-math.log(zb))/steps[axis])
    return maxima[0], maxima[1], 2.0*max(maxima)


def exact_locate(vertices: np.ndarray, triangles: np.ndarray, point: np.ndarray):
    vf = exact_vertices(vertices)
    p = tuple(ffloat(v) for v in point)
    for tri in triangles:
        v0, v1, v2 = [vf[int(i)] for i in tri]
        det = (v1[0]-v0[0])*(v2[1]-v0[1])-(v1[1]-v0[1])*(v2[0]-v0[0])
        l1 = ((p[0]-v0[0])*(v2[1]-v0[1])-(p[1]-v0[1])*(v2[0]-v0[0]))/det
        l2 = ((v1[0]-v0[0])*(p[1]-v0[1])-(v1[1]-v0[1])*(p[0]-v0[0]))/det
        w = (1-l1-l2, l1, l2)
        if all(q >= 0 for q in w):
            return tri, w
    raise AssertionError("objective point outside CFEM mesh")


def expected_source_metadata(source: BerlinSource) -> dict[str, str]:
    return source_metadata(
        zone_file=source.zone_file,
        network_file=source.network_file,
        trips_file=source.trips_file,
        coords=source.coords,
        prior=source.prior_exact,
        prior_float=source.prior_float,
        task_loss=source.task_loss,
    )


def verify_dual(path: Path, source: BerlinSource, expected_epsilon: Fraction):
    with np.load(path, allow_pickle=False) as z:
        if str(z["schema_version"].item()) != "cfem-finite-node-outward-dual-v2":
            raise AssertionError("unexpected finite-node certificate schema")
        verify_source_metadata(z, expected_source_metadata(source))
        if str(z["workload_id"].item()) != "berlin-tiergarten-tntp-26":
            raise AssertionError("wrong workload identifier")
        if int(z["n_nodes"]) != 26 or int(z["n_reports"]) != 26:
            raise AssertionError("certificate semantic dimensions are not 26 x 26")
        if int(z["metric_p"]) != 1:
            raise AssertionError("wrong privacy metric")
        epsilon = Fraction(
            int(str(z["epsilon_numerator"].item())),
            int(str(z["epsilon_denominator"].item())),
        )
        if epsilon != expected_epsilon or Fraction(str(z["epsilon_decimal"].item())) != epsilon:
            raise AssertionError("epsilon mismatch")

        coords = np.asarray(z["coords"])
        prior = np.asarray(z["prior_float"])
        loss = np.asarray(z["task_loss"])
        if not np.array_equal(coords, source.coords):
            raise AssertionError("certificate coordinates do not match raw source")
        if not np.array_equal(prior, source.prior_float):
            raise AssertionError("certificate prior does not match raw source")
        if not np.array_equal(loss, source.task_loss):
            raise AssertionError("certificate task loss does not match raw source")

        alpha = np.asarray(z["alpha"])
        enclosure = verify_outward_alpha_l1(
            source.coords, epsilon, alpha, TAYLOR_ORDER, require_minimal=True
        )
        c_float = np.asarray(z["c"])
        expected_c = (source.prior_float[:, None] * source.task_loss).ravel()
        if c_float.dtype != np.dtype("float64") or not np.array_equal(c_float, expected_c):
            raise AssertionError("objective coefficients do not reconstruct from raw source")
        c = [ffloat(x) for x in c_float]

        cuts = np.asarray(z["cuts"], dtype=np.int64)
        expected_cuts = np.asarray(
            [(i, j, k) for i in range(26) for j in range(26) if i != j for k in range(26)],
            dtype=np.int64,
        )
        if not np.array_equal(cuts, expected_cuts):
            raise AssertionError("ordered privacy-cut set is incomplete or permuted")
        mu_float = np.asarray(z["mu"])
        if mu_float.shape != (len(cuts),):
            raise AssertionError("dual multiplier dimension mismatch")
        mu = [ffloat(x) for x in mu_float]
        nu = [
            Fraction(int(str(a)), int(str(b)))
            for a, b in zip(z["nu_numerator"], z["nu_denominator"])
        ]
        if len(nu) != 26:
            raise AssertionError("normalization-dual dimension mismatch")

        atmu = [Fraction(0) for _ in c]
        for multiplier, (i, j, output) in zip(mu, cuts):
            if multiplier > 0:
                raise AssertionError("privacy dual multiplier has wrong sign")
            atmu[int(i)*26+int(output)] += multiplier
            atmu[int(j)*26+int(output)] -= ffloat(alpha[int(i), int(j)]) * multiplier
        reduced = [c[q] - atmu[q] - nu[q//26] for q in range(len(c))]
        minimum = min(reduced)
        stored_min = fscalar(z, "min_reduced")
        lower = sum(nu, Fraction(0))
        stored_lower = fscalar(z, "lower")
        if minimum != stored_min or minimum < 0:
            raise AssertionError("repaired dual is not exactly feasible")
        if lower != stored_lower:
            raise AssertionError("stored dual objective mismatch")
    return lower, minimum, enclosure


def verify_row(
    row: pd.Series,
    source: BerlinSource,
    bindings: dict[str, object],
) -> dict[str, object]:
    epsilon = float(row.epsilon)
    eps_fraction = Fraction(str(epsilon))
    nx, ny = int(row.anchor_nx), int(row.anchor_ny)
    bound_entry = row_binding(bindings, nx, ny, epsilon)
    if int(bound_entry["nodes"]) != 26 or int(bound_entry["reports"]) != 26:
        raise AssertionError("binding semantic dimensions are wrong")

    aipo_path = ROOT / str(row.aipo_mechanism_file)
    file_binding(bound_entry["aipo_selected_mechanism"], aipo_path)
    with np.load(aipo_path, allow_pickle=False) as az:
        if str(az["schema_version"].item()) != "cfem-aipo-matched-anchor-release-v1":
            raise AssertionError("unexpected AIPO archive schema")
        vertices = np.asarray(az["vertices"], dtype=np.float64)
        file_nx, file_ny = int(az["nx"]), int(az["ny"])
        bounds = np.asarray(az["bounds"], dtype=np.float64)
        anchors = np.asarray(az["anchor_probabilities"], dtype=np.float64)
        coords = np.asarray(az["objective_coords"], dtype=np.float64)
        prior = np.asarray(az["objective_prior"], dtype=np.float64)
        loss = np.asarray(az["task_loss"], dtype=np.float64)
        archived_epsilon = Fraction(str(az["epsilon_decimal"].item()))
        margin = float(az["design_margin"])
    if file_nx != nx or file_ny != ny or archived_epsilon != eps_fraction:
        raise AssertionError("AIPO row identity mismatch")
    if not np.array_equal(coords, source.coords):
        raise AssertionError("AIPO coordinates do not match raw source")
    if not np.array_equal(prior, source.prior_float):
        raise AssertionError("AIPO prior does not match raw source")
    if not np.array_equal(loss, source.task_loss):
        raise AssertionError("AIPO task loss does not match raw source")
    if anchors.shape != (len(vertices), 26):
        raise AssertionError("AIPO mechanism dimensions are wrong")
    if np.min(anchors) < -1e-12 or np.max(np.abs(anchors.sum(axis=1)-1.0)) > 2e-8:
        raise AssertionError("AIPO anchors are not probability vectors")

    ids, weights = grid_basis(source.coords, bounds, nx, ny)
    local = anchors[ids]
    arithmetic = np.sum(local * weights[:, :, None], axis=1)
    surrogate = float(np.sum(source.prior_float[:, None] * source.task_loss * arithmetic))
    active = np.max(anchors, axis=0) > 1e-12
    logs = np.full((26, 26), -np.inf)
    if np.any(active):
        alocal = local[:, :, active]
        if not np.all(alocal > 0):
            raise AssertionError("AIPO connected support is violated")
        logs[:, active] = np.sum(weights[:, :, None] * np.log(alocal), axis=1)
    shift = np.max(logs, axis=1, keepdims=True)
    scores = np.exp(logs-shift)
    scores[~np.isfinite(scores)] = 0.0
    deployed = scores/scores.sum(axis=1, keepdims=True)
    utility = float(np.sum(source.prior_float[:, None] * source.task_loss * deployed))
    bx, by, epsilon_bound = aipo_anchor_audit(anchors, nx, ny, bounds)
    if epsilon_bound > epsilon*(1.0-margin) + 2e-10:
        raise AssertionError("AIPO deployed privacy audit fails")
    if abs(surrogate-float(row.aipo_lp_surrogate)) > 2e-8:
        raise AssertionError("AIPO surrogate mismatch")
    if abs(utility-float(row.aipo_deployed_utility)) > 2e-8:
        raise AssertionError("AIPO deployed objective mismatch")
    if abs(bx-float(row.aipo_beta_x_audit)) > 2e-8 or abs(by-float(row.aipo_beta_y_audit)) > 2e-8:
        raise AssertionError("AIPO privacy-slope mismatch")

    cfem_path = ROOT / str(row.cfem_exact_mechanism_file)
    file_binding(bound_entry["cfem_exact_mechanism"], cfem_path)
    with np.load(cfem_path, allow_pickle=False) as cz:
        cv = np.asarray(cz["vertices"], dtype=np.float64)
        ct = np.asarray(cz["triangles"], dtype=np.int64)
        counts = np.asarray(cz["probability_counts"], dtype=np.int64)
        denominator = int(cz["probability_denominator"])
        mechanism_epsilon = Fraction(str(cz["epsilon_decimal"].item()))
        metric_p = int(cz["metric_p"])
    if counts.shape[1] != 26 or mechanism_epsilon != eps_fraction or metric_p != 1:
        raise AssertionError("CFEM mechanism semantic identity mismatch")
    audit = audit_cones_exact(
        exact_vertices(cv), ct, counts, denominator, mechanism_epsilon, metric_p
    )
    exact_upper = Fraction(0)
    for i, point in enumerate(source.coords):
        tri, barycentric = exact_locate(cv, ct, point)
        for output in range(26):
            probability = sum(
                barycentric[a]*int(counts[int(tri[a]), output]) for a in range(3)
            )/denominator
            coefficient = ffloat(source.prior_float[i]*source.task_loss[i, output])
            exact_upper += coefficient*probability
    if abs(float(exact_upper)-float(row.cfem_exact_node_upper)) > 2e-10:
        raise AssertionError("CFEM deployed objective mismatch")
    if abs(audit["audit_ratio_float"]-float(row.cfem_exact_quantized_audit_ratio)) > 2e-10:
        raise AssertionError("CFEM exact privacy audit mismatch")

    certificate_path = ROOT / str(row.finite_node_certificate_file)
    file_binding(bound_entry["finite_node_certificate"], certificate_path)
    lower, min_reduced, enclosure = verify_dual(certificate_path, source, eps_fraction)
    if abs(float(lower)-float(row.finite_node_exact_dual_lower)) > 2e-10:
        raise AssertionError("displayed finite-node lower mismatch")
    if lower > exact_upper:
        raise AssertionError("certified lower exceeds deployed upper")
    if float(exact_upper) > utility + 1e-9:
        raise AssertionError("CFEM comparison ordering mismatch")
    gain = (1-float(exact_upper)/utility)*100.0
    if abs(gain-float(row.cfem_reduction_vs_aipo_pct)) > 2e-8:
        raise AssertionError("displayed reduction mismatch")
    return {
        "epsilon": epsilon,
        "grid": f"{nx}x{ny}",
        "anchors": len(vertices),
        "aipo_surrogate": surrogate,
        "aipo_deployed": utility,
        "aipo_normalized_epsilon_bound": epsilon_bound,
        "cfem_exact_upper": float(exact_upper),
        "common_outward_relaxed_exact_lower": float(lower),
        "minimum_exact_dual_reduced_cost": float(min_reduced),
        "outward_coefficients_checked": int(enclosure["pairs_checked"]),
        "cfem_reduction_vs_aipo_pct": gain,
        "cfem_exact_audit_ratio": audit["audit_ratio_float"],
        "status": "PASS",
    }


def main() -> None:
    source = load_berlin_source()
    bindings = json.loads(BINDINGS.read_text())
    if bindings.get("schema_version") != "cfem-r13-semantic-bindings-v1":
        raise AssertionError("unexpected semantic-binding schema")
    expected_meta = expected_source_metadata(source)
    if bindings.get("source") != expected_meta:
        raise AssertionError("binding source metadata does not match raw workload")

    frame = pd.read_csv(RESULTS / "r9_berlin_aipo_matched.csv")
    rows = [
        verify_row(row, source, bindings)
        for _, row in frame.sort_values(["anchor_nx", "epsilon"]).iterrows()
    ]
    out = RESULTS / "r9_berlin_aipo_matched_verification.csv"
    with out.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summary = {
        "rows": len(rows),
        "all_passed": all(row["status"] == "PASS" for row in rows),
        "source_chain": "raw TNTP/CSV -> dyadic objective/alpha -> exact dual/mechanism -> displayed row",
        "minimum_gain_pct": min(float(row["cfem_reduction_vs_aipo_pct"]) for row in rows),
        "maximum_gain_pct": max(float(row["cfem_reduction_vs_aipo_pct"]) for row in rows),
    }
    (RESULTS / "r9_berlin_aipo_matched_verification.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True)+"\n"
    )
    for row in rows:
        print(json.dumps(row, sort_keys=True))
    print(json.dumps(summary, sort_keys=True))


if __name__ == "__main__":
    main()
