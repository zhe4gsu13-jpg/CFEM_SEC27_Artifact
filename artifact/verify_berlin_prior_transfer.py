#!/usr/bin/env python3
"""Source-bound exact replay of the Berlin public-prior transfer certificate."""
from __future__ import annotations

import json
from fractions import Fraction
from pathlib import Path

import numpy as np

from exact_release_runtime import audit_cones_exact
from export_signed_release import exact_vertices
from r13_berlin_source import load_berlin_source
from r13_exact_chain import (
    TAYLOR_ORDER,
    sha256_file,
    source_metadata,
    verify_outward_alpha_l1,
    verify_source_metadata,
)

ROOT = Path(__file__).resolve().parent
CERT = ROOT / "certificates" / "berlin_matched" / "berlin_prior_transfer_coreset13_eps0.8_v1.npz"
BINDINGS = ROOT / "results" / "r13_semantic_bindings.json"


def fvec(data, prefix: str) -> list[Fraction]:
    nums = np.asarray(data[prefix + "_numerator"]).ravel()
    dens = np.asarray(data[prefix + "_denominator"]).ravel()
    return [Fraction(int(str(a)), int(str(b))) for a, b in zip(nums, dens)]


def fscalar(data, prefix: str) -> Fraction:
    return Fraction(
        int(str(np.asarray(data[prefix + "_numerator"]).item())),
        int(str(np.asarray(data[prefix + "_denominator"]).item())),
    )


def locate(vertices, triangles, point):
    for tri in triangles:
        v0, v1, v2 = [vertices[int(i)] for i in tri]
        det = (v1[0]-v0[0])*(v2[1]-v0[1])-(v1[1]-v0[1])*(v2[0]-v0[0])
        l1 = ((point[0]-v0[0])*(v2[1]-v0[1])-(point[1]-v0[1])*(v2[0]-v0[0]))/det
        l2 = ((v1[0]-v0[0])*(point[1]-v0[1])-(v1[1]-v0[1])*(point[0]-v0[0]))/det
        weights = (1-l1-l2, l1, l2)
        if all(value >= 0 for value in weights):
            return tri, weights
    raise AssertionError("point outside mechanism mesh")


def check_binding(entry: dict[str, str], path: Path) -> None:
    relative = str(path.relative_to(ROOT))
    if entry["path"] != relative or entry["sha256"] != sha256_file(path):
        raise AssertionError(f"semantic binding mismatch for {relative}")


def main() -> None:
    source = load_berlin_source()
    expected_metadata = source_metadata(
        zone_file=source.zone_file,
        network_file=source.network_file,
        trips_file=source.trips_file,
        coords=source.coords,
        prior=source.prior_exact,
        prior_float=source.prior_float,
        task_loss=source.task_loss,
    )
    bindings = json.loads(BINDINGS.read_text())
    if bindings["source"] != expected_metadata:
        raise AssertionError("binding workload does not match raw Berlin source")
    check_binding(bindings["prior_transfer"]["certificate"], CERT)

    with np.load(CERT, allow_pickle=False) as data:
        if str(data["schema_version"].item()) != "cfem-berlin-prior-transfer-certificate-v2":
            raise AssertionError("unexpected prior-transfer certificate schema")
        verify_source_metadata(data, expected_metadata)
        if int(data["n_nodes"]) != 26 or int(data["n_reports"]) != 26:
            raise AssertionError("prior-transfer semantic dimensions are wrong")
        coords = np.asarray(data["coords"], dtype=np.float64)
        loss = np.asarray(data["task_loss"], dtype=np.float64)
        if not np.array_equal(coords, source.coords) or not np.array_equal(loss, source.task_loss):
            raise AssertionError("certificate workload arrays do not reconstruct from raw source")
        selected = np.asarray(data["selected"], dtype=int)
        assignment = np.asarray(data["assignment"], dtype=int)
        mu = fvec(data, "mu")
        nu = fvec(data, "nu")
        if tuple(mu) != source.prior_exact:
            raise AssertionError("exact deployment prior does not match raw trips")
        shape = (26, 26)
        cnums = np.asarray(data["coupling_numerator"]).reshape(shape)
        cdens = np.asarray(data["coupling_denominator"]).reshape(shape)
        coupling = [
            [Fraction(int(str(cnums[i, j])), int(str(cdens[i, j]))) for j in range(26)]
            for i in range(26)
        ]
        rho = fscalar(data, "rho")
        B = fscalar(data, "B")
        G = fscalar(data, "G")
        C = fscalar(data, "C")
        epsilon = fscalar(data, "epsilon")
        cuts = np.asarray(data["cuts"], dtype=np.int64)
        alpha = np.asarray(data["alpha"])
        c = fvec(data, "c")
        dual_mu = np.asarray(data["dual_mu"], dtype=np.float64)
        dual_nu = fvec(data, "dual_nu")
        lower = fscalar(data, "lower")
        minimum_reduced = fscalar(data, "min_reduced")
        upper = fscalar(data, "upper_nu")
        population = fscalar(data, "population_objective")
        transfer = fscalar(data, "transfer")
        bound = fscalar(data, "bound")
        mechanism = ROOT / str(data["mechanism_file"].item())
        stored_mechanism_hash = str(data["mechanism_sha256"].item())

    check_binding(bindings["prior_transfer"]["mechanism"], mechanism)
    if sha256_file(mechanism) != stored_mechanism_hash:
        raise AssertionError("certificate-to-mechanism hash binding fails")
    if epsilon != Fraction(4, 5):
        raise AssertionError("unexpected epsilon")
    enclosure = verify_outward_alpha_l1(
        source.coords, epsilon, alpha, TAYLOR_ORDER, require_minimal=True
    )

    if sum(mu, Fraction(0)) != 1 or sum(nu, Fraction(0)) != 1:
        raise AssertionError("prior is not normalized")
    for i, row in enumerate(coupling):
        if sum(row, Fraction(0)) != mu[i]:
            raise AssertionError("coupling row mismatch")
        nonzero = [j for j, value in enumerate(row) if value]
        if nonzero != [int(assignment[i])] or nonzero[0] not in set(selected.tolist()):
            raise AssertionError("coupling assignment mismatch")
    for j in range(26):
        if sum(coupling[i][j] for i in range(26)) != nu[j]:
            raise AssertionError("coupling column mismatch")
    rho_recomputed = Fraction(0)
    for i, row in enumerate(coupling):
        for j, mass in enumerate(row):
            if not mass:
                continue
            dx = abs(Fraction.from_float(float(coords[i, 0]))-Fraction.from_float(float(coords[j, 0])))
            dy = abs(Fraction.from_float(float(coords[i, 1]))-Fraction.from_float(float(coords[j, 1])))
            rho_recomputed += mass*(dx+dy)
    if rho_recomputed != rho:
        raise AssertionError("coupling radius mismatch")

    loss_fraction = [[Fraction.from_float(float(value)) for value in row] for row in loss]
    B_recomputed = max(value for row in loss_fraction for value in row)
    G_recomputed = Fraction(0)
    for i in range(26):
        for j in range(i+1, 26):
            distance = (
                abs(Fraction.from_float(float(coords[i, 0]))-Fraction.from_float(float(coords[j, 0])))
                + abs(Fraction.from_float(float(coords[i, 1]))-Fraction.from_float(float(coords[j, 1])))
            )
            for k in range(26):
                G_recomputed = max(G_recomputed, abs(loss_fraction[i][k]-loss_fraction[j][k])/distance)
    if B_recomputed != B or G_recomputed != G or C != G+B*epsilon:
        raise AssertionError("transfer constants do not reconstruct")

    expected_cuts = np.asarray(
        [(i, j, k) for i in range(26) for j in range(26) if i != j for k in range(26)],
        dtype=np.int64,
    )
    if not np.array_equal(cuts, expected_cuts):
        raise AssertionError("privacy cut set mismatch")
    expected_c = [nu[i]*loss_fraction[i][k] for i in range(26) for k in range(26)]
    if c != expected_c:
        raise AssertionError("dual objective does not reconstruct")
    multipliers = [Fraction.from_float(float(min(value, 0.0))) for value in dual_mu]
    if len(multipliers) != len(cuts) or any(value > 0 for value in multipliers):
        raise AssertionError("privacy dual multiplier sign/dimension failure")
    atmu = [Fraction(0) for _ in range(26*26)]
    for r, (i, j, k) in enumerate(cuts):
        atmu[i*26+k] += multipliers[r]
        atmu[j*26+k] -= Fraction.from_float(float(alpha[i, j]))*multipliers[r]
    reduced = [c[i*26+k]-atmu[i*26+k]-dual_nu[i] for i in range(26) for k in range(26)]
    if min(reduced) != minimum_reduced or minimum_reduced < 0:
        raise AssertionError("exact dual repair fails")
    if sum(dual_nu, Fraction(0)) != lower:
        raise AssertionError("dual objective mismatch")

    with np.load(mechanism, allow_pickle=False) as mech:
        if str(mech["schema_version"].item()) != "cfem-berlin-prior-transfer-mechanism-v2":
            raise AssertionError("unexpected mechanism schema")
        verify_source_metadata(mech, expected_metadata)
        vertices_float = np.asarray(mech["vertices"], dtype=np.float64)
        triangles = np.asarray(mech["triangles"], dtype=np.int64)
        counts = np.asarray(mech["probability_counts"], dtype=np.int64)
        denominator = int(mech["probability_denominator"])
        mech_epsilon = Fraction(int(mech["epsilon_numerator"]), int(mech["epsilon_denominator"]))
        metric_p = int(mech["metric_p"])
    if counts.shape[1] != 26 or mech_epsilon != epsilon or metric_p != 1:
        raise AssertionError("mechanism semantic identity mismatch")
    vertices = exact_vertices(vertices_float)
    audit = audit_cones_exact(vertices, triangles, counts, denominator, epsilon, 1)
    if audit["audit_ratio_float"] > 1:
        raise AssertionError("mechanism privacy audit fails")

    upper_recomputed = Fraction(0)
    population_recomputed = Fraction(0)
    for i, xy in enumerate(coords):
        point = tuple(Fraction.from_float(float(value)) for value in xy)
        tri, weights = locate(vertices, triangles, point)
        for k in range(26):
            probability = sum(
                weights[r]*int(counts[int(tri[r]), k]) for r in range(3)
            )/denominator
            upper_recomputed += nu[i]*loss_fraction[i][k]*probability
            population_recomputed += mu[i]*loss_fraction[i][k]*probability
    if upper_recomputed != upper or population_recomputed != population:
        raise AssertionError("deployed objective replay fails")
    if transfer != 2*C*rho or bound != (upper-lower)+transfer or lower > upper:
        raise AssertionError("population-bound composition fails")

    report = {
        "status": "PASS",
        "zones": 26,
        "selected": len(selected),
        "rho": float(rho),
        "finite_width": float(upper-lower),
        "transfer": float(transfer),
        "bound": float(bound),
        "population_objective": float(population),
        "audit_ratio": audit["audit_ratio_float"],
        "outward_coefficients_checked": int(enclosure["pairs_checked"]),
        "certificate_sha256": sha256_file(CERT),
        "mechanism_sha256": sha256_file(mechanism),
    }
    (ROOT / "results" / "r13_prior_transfer_verification.json").write_text(
        json.dumps(report, indent=2, sort_keys=True)+"\n"
    )
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
