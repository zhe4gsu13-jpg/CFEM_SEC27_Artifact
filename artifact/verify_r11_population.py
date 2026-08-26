#!/usr/bin/env python3
"""Source-bound exact replay of the R11 direct deployment-prior certificate.

The verifier reconstructs the Berlin workload from the archived TNTP/CSV
sources, proves every exp(epsilon d_1) coefficient is the minimal certified
binary64 outward enclosure, checks the repaired rational dual, binds the two
source certificates and deployed mechanism by SHA-256, independently audits
the mechanism, and recomputes the displayed deployment objective.
"""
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

HERE = Path(__file__).resolve().parent
CERT = HERE / "certificates" / "r11_population" / "berlin_full_prior_node_lower_eps0.8_v1.npz"
BINDINGS = HERE / "results" / "r13_semantic_bindings.json"
OUT = HERE / "results" / "r13_population_verification.json"


def fvec(data: np.lib.npyio.NpzFile, prefix: str) -> list[Fraction]:
    numerators = np.asarray(data[prefix + "_numerator"]).ravel()
    denominators = np.asarray(data[prefix + "_denominator"]).ravel()
    return [
        Fraction(int(str(numerator)), int(str(denominator)))
        for numerator, denominator in zip(numerators, denominators)
    ]


def fscalar(data: np.lib.npyio.NpzFile, prefix: str) -> Fraction:
    return Fraction(
        int(str(np.asarray(data[prefix + "_numerator"]).item())),
        int(str(np.asarray(data[prefix + "_denominator"]).item())),
    )


def check_binding(entry: dict[str, str], path: Path) -> None:
    relative = str(path.relative_to(HERE))
    if entry.get("path") != relative or entry.get("sha256") != sha256_file(path):
        raise AssertionError(f"semantic binding mismatch for {relative}")


def exact_locate(
    vertices: list[tuple[Fraction, Fraction]],
    triangles: np.ndarray,
    point: tuple[Fraction, Fraction],
) -> tuple[np.ndarray, tuple[Fraction, Fraction, Fraction]]:
    for triangle in triangles:
        v0, v1, v2 = [vertices[int(index)] for index in triangle]
        determinant = (
            (v1[0] - v0[0]) * (v2[1] - v0[1])
            - (v1[1] - v0[1]) * (v2[0] - v0[0])
        )
        if determinant == 0:
            raise AssertionError("degenerate mechanism triangle")
        lambda1 = (
            (point[0] - v0[0]) * (v2[1] - v0[1])
            - (point[1] - v0[1]) * (v2[0] - v0[0])
        ) / determinant
        lambda2 = (
            (v1[0] - v0[0]) * (point[1] - v0[1])
            - (v1[1] - v0[1]) * (point[0] - v0[0])
        ) / determinant
        weights = (1 - lambda1 - lambda2, lambda1, lambda2)
        if all(weight >= 0 for weight in weights):
            return triangle, weights
    raise AssertionError("Berlin node lies outside deployed mechanism mesh")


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
    if bindings.get("schema_version") != "cfem-r13-semantic-bindings-v1":
        raise AssertionError("unexpected semantic-binding schema")
    if bindings.get("source") != expected_metadata:
        raise AssertionError("binding workload does not match raw Berlin source")
    check_binding(bindings["r11_population"]["certificate"], CERT)

    with np.load(CERT, allow_pickle=False) as data:
        if str(data["schema_version"].item()) != "cfem-r11-direct-population-node-lower-v2":
            raise AssertionError("unexpected R11 population-certificate schema")
        verify_source_metadata(data, expected_metadata)
        if int(data["n_nodes"]) != 26 or int(data["n_reports"]) != 26:
            raise AssertionError("population certificate semantic dimensions are wrong")

        coords = np.asarray(data["coords"], dtype=np.float64)
        loss = np.asarray(data["task_loss"], dtype=np.float64)
        if not np.array_equal(coords, source.coords) or not np.array_equal(loss, source.task_loss):
            raise AssertionError("population workload arrays do not reconstruct from raw source")

        epsilon = fscalar(data, "epsilon")
        prior = fvec(data, "prior")
        cuts = np.asarray(data["cuts"], dtype=np.int64)
        alpha = np.asarray(data["alpha"])
        c = fvec(data, "c")
        dual_mu = np.asarray(data["dual_mu"], dtype=np.float64)
        dual_nu = fvec(data, "dual_nu")
        lower = fscalar(data, "lower")
        minimum_reduced = fscalar(data, "min_reduced")
        deployed = fscalar(data, "deployed")
        excess = fscalar(data, "excess")
        r10_bound = fscalar(data, "source_transfer_bound")
        old_bound = fscalar(data, "old_transfer_bound")

        source_prior_path = HERE / str(data["source_certificate"].item())
        source_prior_hash = str(data["source_certificate_sha256"].item())
        source_global_path = HERE / str(data["source_global_certificate"].item())
        source_global_hash = str(data["source_global_certificate_sha256"].item())
        mechanism_path = HERE / str(data["deployed_mechanism"].item())
        mechanism_hash = str(data["deployed_mechanism_sha256"].item())

    if epsilon != Fraction(4, 5):
        raise AssertionError("unexpected epsilon")
    if tuple(prior) != source.prior_exact or sum(prior, Fraction(0)) != 1:
        raise AssertionError("exact deployment prior does not reconstruct from raw trips")

    check_binding(bindings["r11_population"]["source_prior_transfer_certificate"], source_prior_path)
    check_binding(bindings["r11_population"]["source_global_transfer_certificate"], source_global_path)
    check_binding(bindings["prior_transfer"]["mechanism"], mechanism_path)
    if sha256_file(source_prior_path) != source_prior_hash:
        raise AssertionError("R11-to-prior-transfer certificate hash binding fails")
    if sha256_file(source_global_path) != source_global_hash:
        raise AssertionError("R11-to-global-transfer certificate hash binding fails")
    if sha256_file(mechanism_path) != mechanism_hash:
        raise AssertionError("R11-to-deployed-mechanism hash binding fails")

    with np.load(source_prior_path, allow_pickle=False) as prior_source:
        if str(prior_source["schema_version"].item()) != "cfem-berlin-prior-transfer-certificate-v2":
            raise AssertionError("unexpected source prior-transfer schema")
        verify_source_metadata(prior_source, expected_metadata)
        expected_deployed = fscalar(prior_source, "population_objective")
        expected_old_bound = fscalar(prior_source, "bound")
        if str(prior_source["mechanism_file"].item()) != str(mechanism_path.relative_to(HERE)):
            raise AssertionError("source prior-transfer mechanism path mismatch")
        if str(prior_source["mechanism_sha256"].item()) != mechanism_hash:
            raise AssertionError("source prior-transfer mechanism hash mismatch")
    with np.load(source_global_path, allow_pickle=False) as global_source:
        if str(global_source["schema_version"].item()) != "cfem-r10-global-transfer-modulus-v2":
            raise AssertionError("unexpected source global-transfer schema")
        verify_source_metadata(global_source, expected_metadata)
        expected_r10_bound = fscalar(global_source, "new_bound")
    if deployed != expected_deployed or old_bound != expected_old_bound or r10_bound != expected_r10_bound:
        raise AssertionError("R11 displayed comparison values do not match source certificates")

    enclosure = verify_outward_alpha_l1(
        source.coords, epsilon, alpha, TAYLOR_ORDER, require_minimal=True
    )
    expected_cuts = np.asarray(
        [(i, j, k) for i in range(26) for j in range(26) if i != j for k in range(26)],
        dtype=np.int64,
    )
    if not np.array_equal(cuts, expected_cuts):
        raise AssertionError("population privacy-cut set mismatch")
    loss_fraction = [
        [Fraction.from_float(float(value)) for value in row]
        for row in source.task_loss
    ]
    expected_c = [prior[i] * loss_fraction[i][k] for i in range(26) for k in range(26)]
    if c != expected_c:
        raise AssertionError("population dual objective does not reconstruct")

    multipliers = [Fraction.from_float(float(min(value, 0.0))) for value in dual_mu]
    if len(multipliers) != len(cuts) or any(value > 0 for value in multipliers):
        raise AssertionError("population privacy dual multiplier sign/dimension failure")
    atmu = [Fraction(0) for _ in range(26 * 26)]
    for row, (i, j, k) in enumerate(cuts):
        atmu[int(i) * 26 + int(k)] += multipliers[row]
        atmu[int(j) * 26 + int(k)] -= Fraction.from_float(float(alpha[int(i), int(j)])) * multipliers[row]
    reduced = [
        c[i * 26 + k] - atmu[i * 26 + k] - dual_nu[i]
        for i in range(26)
        for k in range(26)
    ]
    if min(reduced) != minimum_reduced or minimum_reduced < 0:
        raise AssertionError("population exact dual repair fails")
    if sum(dual_nu, Fraction(0)) != lower:
        raise AssertionError("population exact dual objective mismatch")

    with np.load(mechanism_path, allow_pickle=False) as mechanism:
        if str(mechanism["schema_version"].item()) != "cfem-berlin-prior-transfer-mechanism-v2":
            raise AssertionError("unexpected deployed mechanism schema")
        verify_source_metadata(mechanism, expected_metadata)
        vertices_float = np.asarray(mechanism["vertices"], dtype=np.float64)
        triangles = np.asarray(mechanism["triangles"], dtype=np.int64)
        counts = np.asarray(mechanism["probability_counts"], dtype=np.int64)
        denominator = int(mechanism["probability_denominator"])
        mechanism_epsilon = Fraction(
            int(mechanism["epsilon_numerator"]), int(mechanism["epsilon_denominator"])
        )
        metric_p = int(mechanism["metric_p"])
    if counts.shape[1] != 26 or mechanism_epsilon != epsilon or metric_p != 1:
        raise AssertionError("deployed mechanism semantic identity mismatch")
    vertices = exact_vertices(vertices_float)
    audit = audit_cones_exact(vertices, triangles, counts, denominator, epsilon, 1)
    if audit["audit_ratio_float"] > 1:
        raise AssertionError("deployed mechanism exact privacy audit fails")

    deployed_recomputed = Fraction(0)
    for i, xy in enumerate(source.coords):
        point = tuple(Fraction.from_float(float(value)) for value in xy)
        triangle, weights = exact_locate(vertices, triangles, point)
        for k in range(26):
            probability = sum(
                weights[corner] * int(counts[int(triangle[corner]), k])
                for corner in range(3)
            ) / denominator
            deployed_recomputed += prior[i] * loss_fraction[i][k] * probability
    if deployed_recomputed != deployed:
        raise AssertionError("population deployed objective does not replay from raw source and mechanism")
    if deployed - lower != excess or excess < 0 or excess > r10_bound or r10_bound > old_bound:
        raise AssertionError("population certificate comparison chain fails")

    report = {
        "status": "PASS",
        "certificate": str(CERT.relative_to(HERE)),
        "certificate_sha256": sha256_file(CERT),
        "source_chain": "raw TNTP/CSV -> exact prior/loss -> outward dyadic LP -> rational dual -> signed mechanism -> displayed excess",
        "nodes": 26,
        "reports": 26,
        "exact_lower": float(lower),
        "deployed_objective": float(deployed),
        "direct_certified_excess": float(excess),
        "r10_transfer_bound": float(r10_bound),
        "r9_transfer_bound": float(old_bound),
        "minimum_exact_reduced_cost": float(minimum_reduced),
        "outward_coefficients_checked": int(enclosure["pairs_checked"]),
        "mechanism_audit_ratio": audit["audit_ratio_float"],
        "mechanism_sha256": sha256_file(mechanism_path),
    }
    OUT.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(json.dumps(report, indent=2, sort_keys=True))
    print("PASS: source-bound exact direct population certificate")


if __name__ == "__main__":
    main()
