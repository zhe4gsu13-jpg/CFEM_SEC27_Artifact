#!/usr/bin/env python3
"""Independent exact checker for archived global-witness certificates."""
from __future__ import annotations

import argparse
import hashlib
import math
import sys
from fractions import Fraction
from pathlib import Path

import mpmath as mp
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import exact_release_runtime as runtime  # noqa: E402
import run_evaluation as base  # noqa: E402

CERTS = HERE / "certificates" / "global_witness"
RELEASES = HERE / "signed_releases"
RESULTS = HERE / "results"


def mp_binary64(value: float) -> mp.mpf:
    value_fraction = Fraction.from_float(float(value))
    return mp.mpf(value_fraction.numerator) / value_fraction.denominator


def scalar_str(d, key: str) -> str:
    a = np.asarray(d[key])
    if a.ndim != 0:
        raise RuntimeError(f"{key} is not scalar")
    return str(a.item())


def fraction_fields(d, prefix: str) -> Fraction:
    return Fraction(int(scalar_str(d, prefix + "_numerator")), int(scalar_str(d, prefix + "_denominator")))


def verify(path: Path) -> dict[str, object]:
    with np.load(path, allow_pickle=False) as d:
        if scalar_str(d, "schema_version") != "cfem-global-witness-certificate-v1":
            raise RuntimeError("wrong certificate schema")
        benchmark_name = scalar_str(d, "benchmark")
        p = int(np.asarray(d["metric_p"]).item())
        epsilon_s = scalar_str(d, "epsilon_decimal")
        epsilon = float(epsilon_s)
        cuts = np.asarray(d["cuts"], dtype=np.int64)
        alpha = np.asarray(d["alpha"], dtype=np.float64)
        c = np.asarray(d["c"], dtype=np.float64)
        mu_f = np.asarray(d["mu"], dtype=np.float64)
        nu = [Fraction(int(a), int(b)) for a, b in zip(d["nu_numerator"], d["nu_denominator"])]
        lower = fraction_fields(d, "lower")
        upper = fraction_fields(d, "upper")
        release_file = scalar_str(d, "upper_release_file")
        release_sha = scalar_str(d, "upper_release_sha256")

    bench = base.build_benchmark(benchmark_name)
    n, outputs = len(bench.points), bench.loss.shape[1]
    if alpha.shape != (n, n) or c.shape != (n * outputs,) or len(nu) != n:
        raise RuntimeError("certificate dimensions mismatch")
    if cuts.shape != (len(mu_f), 3):
        raise RuntimeError("cut/multiplier mismatch")

    # Exact dual feasibility for the serialized LP.
    mu = [min(Fraction.from_float(float(v)), Fraction(0)) for v in mu_f]
    if any(Fraction.from_float(float(v)) > 0 for v in mu_f):
        raise RuntimeError("positive inequality dual")
    atmu = [Fraction(0) for _ in range(n * outputs)]
    for r, (i, j, k) in enumerate(cuts.tolist()):
        if not (0 <= i < n and 0 <= j < n and i != j and 0 <= k < outputs):
            raise RuntimeError("invalid cut index")
        m = mu[r]
        atmu[i * outputs + k] += m
        atmu[j * outputs + k] -= Fraction.from_float(float(alpha[i, j])) * m
    cfrac = [Fraction.from_float(float(v)) for v in c]
    minimum_reduced = min(
        cfrac[i * outputs + k] - atmu[i * outputs + k] - nu[i]
        for i in range(n) for k in range(outputs)
    )
    if minimum_reduced < 0 or sum(nu, Fraction(0)) != lower:
        raise RuntimeError("exact dual feasibility/objective failed")

    # Check that every serialized alpha is an outward relaxation of the
    # mathematical decimal-epsilon coefficient at 100 decimal digits.
    mp.mp.dps = 100
    eps_mp = mp.mpf(epsilon_s)
    min_alpha_slack = mp.inf
    for i in range(n):
        for j in range(i + 1, n):
            dx = mp_binary64(bench.points[i, 0]) - mp_binary64(bench.points[j, 0])
            dy = mp_binary64(bench.points[i, 1]) - mp_binary64(bench.points[j, 1])
            dist = abs(dx) + abs(dy) if p == 1 else mp.sqrt(dx * dx + dy * dy)
            true_alpha = mp.exp(eps_mp * dist)
            slack = mp_binary64(alpha[i, j]) - true_alpha
            min_alpha_slack = min(min_alpha_slack, slack)
            if slack < 0:
                raise RuntimeError("pair coefficient rounded inward")

    # Authenticate and exactly audit the upper mechanism, then recompute its
    # empirical utility using the same exact binary64 objective coefficients.
    release_path = RELEASES / release_file
    payload = release_path.read_bytes()
    if hashlib.sha256(payload).hexdigest() != release_sha:
        raise RuntimeError("upper release hash mismatch")
    release = runtime.load_release(
        release_path, release_path.with_suffix(release_path.suffix + ".sig"),
        RELEASES / "trusted_test_public_key.raw",
        (RELEASES / "trusted_test_public_key.sha256").read_text().strip(),
    )
    exact_upper = Fraction(0)
    cmat = (bench.prior[:, None] * bench.loss)
    for i, (x, y) in enumerate(bench.points):
        for k, prob in enumerate(release.probabilities(float(x), float(y))):
            exact_upper += Fraction.from_float(float(cmat[i, k])) * prob
    if exact_upper != upper or lower > upper:
        raise RuntimeError("upper objective/bracket mismatch")

    return {
        "certificate": path.name,
        "benchmark": benchmark_name,
        "metric_p": p,
        "epsilon": epsilon,
        "cuts": len(cuts),
        "dual_lower": float(lower),
        "exact_upper": float(upper),
        "gap": float(upper - lower),
        "minimum_exact_reduced_cost": float(minimum_reduced),
        "minimum_alpha_outward_slack": float(min_alpha_slack),
        "upper_release_sha256": release_sha,
        "status": "PASS",
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("paths", nargs="*", type=Path)
    args = ap.parse_args()
    paths = args.paths or sorted(CERTS.glob("*_global_witness_v1.npz"))
    rows = []
    for path in paths:
        row = verify(path)
        rows.append(row)
        print(f"PASS {path.name}: [{row['dual_lower']:.9f}, {row['exact_upper']:.9f}]")
    pd.DataFrame(rows).to_csv(RESULTS / "revision_global_witness_verification.csv", index=False)


if __name__ == "__main__":
    main()
