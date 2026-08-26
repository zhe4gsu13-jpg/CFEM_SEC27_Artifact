#!/usr/bin/env python3
"""Independent source-bound replay of R10 pairwise/global transfer certificates."""
from __future__ import annotations

import json
from fractions import Fraction
from pathlib import Path

import numpy as np
import pandas as pd

from r13_berlin_source import load_berlin_source
from r13_exact_chain import (
    TAYLOR_ORDER,
    rigorous_outward_alpha_l1,
    sha256_file,
    source_metadata,
    verify_outward_alpha_l1,
    verify_source_metadata,
)
from run_berlin_prior_transfer import (
    CORESET_SIZE,
    EPSILON,
    ROOT,
    RESULTS,
    assignment_coupling,
    farthest_point_coreset,
)

CERTDIR = ROOT / "certificates" / "berlin_matched"
BINDINGS = RESULTS / "r13_semantic_bindings.json"


def frac(n, d):
    return Fraction(int(str(n)), int(str(d)))


def arr(n, d):
    return [frac(a, b) for a, b in zip(np.asarray(n).ravel(), np.asarray(d).ravel())]


def scalar(data, name):
    return frac(data[name + "_numerator"].item(), data[name + "_denominator"].item())


def check_binding(entry, path):
    relative = str(path.relative_to(ROOT))
    if entry["path"] != relative or entry["sha256"] != sha256_file(path):
        raise AssertionError(f"binding mismatch for {relative}")


def workload():
    source = load_berlin_source()
    loss_fraction = [
        [Fraction.from_float(float(value)) for value in row]
        for row in source.task_loss
    ]
    mu = list(source.prior_exact)
    selected = farthest_point_coreset(source.coords, mu, CORESET_SIZE)
    assignment, coupling, nu, _ = assignment_coupling(source.coords, mu, selected)
    metadata = source_metadata(
        zone_file=source.zone_file,
        network_file=source.network_file,
        trips_file=source.trips_file,
        coords=source.coords,
        prior=source.prior_exact,
        prior_float=source.prior_float,
        task_loss=source.task_loss,
    )
    return source, loss_fraction, mu, nu, coupling, metadata


def verify_pair(source, loss_fraction, coupling, metadata, binding):
    path = CERTDIR / "berlin_pairwise_transfer_coreset13_eps0.8_v1.npz"
    check_binding(binding, path)
    expected_pairs = []
    expected_weights = []
    for i in range(26):
        for j in range(26):
            if coupling[i][j]:
                expected_pairs.append((i, j))
                expected_weights.append(coupling[i][j])
    with np.load(path, allow_pickle=False) as data:
        if str(data["schema_version"].item()) != "cfem-r10-pairwise-transfer-v2":
            raise AssertionError("unexpected pairwise schema")
        verify_source_metadata(data, metadata)
        epsilon = scalar(data, "epsilon")
        pairs = np.asarray(data["pairs"], dtype=np.int64)
        weights = arr(data["weight_numerator"], data["weight_denominator"])
        alpha = np.asarray(data["alpha_outward"], dtype=np.float64)
        uppers = arr(data["pair_upper_numerator"], data["pair_upper_denominator"])
        nu_p = arr(data["nu_p_numerator"], data["nu_p_denominator"])
        nu_q = arr(data["nu_q_numerator"], data["nu_q_denominator"])
        y_num = np.asarray(data["dual_y_numerator"])
        y_den = np.asarray(data["dual_y_denominator"])
        stored = scalar(data, "total_upper")
        new = scalar(data, "new_bound")
        deployment = scalar(data, "deployment_delta")
    if epsilon != EPSILON:
        raise AssertionError("pairwise epsilon mismatch")
    if not np.array_equal(pairs, np.asarray(expected_pairs, dtype=np.int64)) or weights != expected_weights:
        raise AssertionError("pairwise coupling support/weights do not reconstruct")
    if len(alpha) != len(pairs):
        raise AssertionError("pairwise alpha dimension mismatch")

    total = Fraction(0)
    minimum_reduced = None
    for row, (i, j) in enumerate(pairs):
        expected_alpha = rigorous_outward_alpha_l1(
            source.coords[[int(i), int(j)]], EPSILON, TAYLOR_ORDER
        )[0, 1]
        if alpha[row] != expected_alpha:
            raise AssertionError(f"pairwise alpha[{row}] is not the certified enclosure")
        dual_y = [frac(a, b) for a, b in zip(y_num[row], y_den[row])]
        if any(value > 0 for value in dual_y):
            raise AssertionError("pairwise multiplier sign")
        af = Fraction.from_float(float(alpha[row]))
        ci, cj = loss_fraction[int(i)], loss_fraction[int(j)]
        objective = ci + [-value for value in cj]
        reduced = []
        for output in range(26):
            y1, y2 = dual_y[2*output], dual_y[2*output+1]
            reduced.append(objective[output] - (y1-af*y2) - nu_p[row])
            reduced.append(objective[26+output] - (-af*y1+y2) - nu_q[row])
        if min(reduced) < 0 or uppers[row] != -(nu_p[row]+nu_q[row]):
            raise AssertionError("pairwise dual infeasible/objective mismatch")
        minimum_reduced = min(reduced) if minimum_reduced is None else min(minimum_reduced, min(reduced))
        total += weights[row]*uppers[row]
    if total != stored:
        raise AssertionError("pairwise weighted sum mismatch")
    old = pd.read_csv(RESULTS / "r9_berlin_prior_transfer.csv").iloc[0]
    width = Fraction.from_float(float(old["finite_prior_width"]))
    if new != width+deployment+stored:
        raise AssertionError("pairwise bound composition")
    return {
        "certificate": str(path.relative_to(ROOT)),
        "sha256": sha256_file(path),
        "pairs": len(pairs),
        "exact_pairwise_transfer": float(stored),
        "new_excess_bound": float(new),
        "minimum_exact_reduced_cost": float(minimum_reduced or 0),
    }


def verify_global(source, loss_fraction, mu_expected, nu_expected, metadata, binding):
    path = CERTDIR / "berlin_global_transfer_modulus_eps0.8_v1.npz"
    check_binding(binding, path)
    with np.load(path, allow_pickle=False) as data:
        if str(data["schema_version"].item()) != "cfem-r10-global-transfer-modulus-v2":
            raise AssertionError("unexpected global schema")
        verify_source_metadata(data, metadata)
        coords = np.asarray(data["coords"], dtype=np.float64)
        loss = np.asarray(data["task_loss"], dtype=np.float64)
        mu = arr(data["mu_numerator"], data["mu_denominator"])
        nu = arr(data["nu_numerator"], data["nu_denominator"])
        cuts = np.asarray(data["cuts"], dtype=np.int64)
        alpha = np.asarray(data["alpha"])
        y = arr(data["dual_y_numerator"], data["dual_y_denominator"])
        dual_nu = arr(data["dual_nu_numerator"], data["dual_nu_denominator"])
        stored = scalar(data, "modulus")
        stored_min = scalar(data, "min_reduced")
        new = scalar(data, "new_bound")
    if not np.array_equal(coords, source.coords) or not np.array_equal(loss, source.task_loss):
        raise AssertionError("global workload arrays do not reconstruct")
    if mu != mu_expected or nu != nu_expected:
        raise AssertionError("global priors do not reconstruct")
    verify_outward_alpha_l1(
        source.coords, EPSILON, alpha, TAYLOR_ORDER, require_minimal=True
    )
    expected_cuts = np.asarray(
        [(i, j, output) for i in range(26) for j in range(26) if i != j for output in range(26)],
        dtype=np.int64,
    )
    if not np.array_equal(cuts, expected_cuts):
        raise AssertionError("global privacy cuts mismatch")
    objective = [
        -(nu[i]-mu[i])*loss_fraction[i][output]
        for i in range(26) for output in range(26)
    ]
    if any(value > 0 for value in y):
        raise AssertionError("global multiplier sign")
    at = [Fraction(0) for _ in objective]
    for row, (i, j, output) in enumerate(cuts):
        at[int(i)*26+int(output)] += y[row]
        at[int(j)*26+int(output)] -= Fraction.from_float(float(alpha[int(i), int(j)]))*y[row]
    reduced = [
        objective[i*26+output]-at[i*26+output]-dual_nu[i]
        for i in range(26) for output in range(26)
    ]
    if min(reduced) < 0 or min(reduced) != stored_min or stored != -sum(dual_nu, Fraction(0)):
        raise AssertionError("global dual replay")
    old = pd.read_csv(RESULTS / "r9_berlin_prior_transfer.csv").iloc[0]
    deployment = Fraction.from_float(float(old["exact_release_population_objective"])) - Fraction.from_float(float(old["exact_release_upper_nu"]))
    width = Fraction.from_float(float(old["finite_prior_width"]))
    if new != width+deployment+stored:
        raise AssertionError("global bound composition")
    return {
        "certificate": str(path.relative_to(ROOT)),
        "sha256": sha256_file(path),
        "cuts": len(cuts),
        "global_mdp_transfer_modulus": float(stored),
        "new_excess_bound": float(new),
        "minimum_exact_reduced_cost": float(stored_min),
    }


def main():
    source, loss_fraction, mu, nu, coupling, metadata = workload()
    bindings = json.loads(BINDINGS.read_text())
    if bindings["source"] != metadata:
        raise AssertionError("binding workload mismatch")
    pair = verify_pair(
        source, loss_fraction, coupling, metadata,
        bindings["r10_transfer"]["pairwise_certificate"],
    )
    global_result = verify_global(
        source, loss_fraction, mu, nu, metadata,
        bindings["r10_transfer"]["global_certificate"],
    )
    if global_result["global_mdp_transfer_modulus"] > pair["exact_pairwise_transfer"]+1e-10:
        raise AssertionError("global relaxation should tighten pairwise")
    output = {"pairwise": pair, "global": global_result, "status": "PASS: exact source-bound transfer certificates replayed"}
    (RESULTS / "r10_transfer_verification.json").write_text(json.dumps(output, indent=2, sort_keys=True)+"\n")
    print(json.dumps(output, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
