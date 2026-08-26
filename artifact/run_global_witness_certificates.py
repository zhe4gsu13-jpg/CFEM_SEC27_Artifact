#!/usr/bin/env python3
"""Two-sided certificates against the unrestricted continuous empirical optimum.

For a finite witness set containing the empirical objective support, every
continuous epsilon-metric-DP mechanism obeys all pairwise witness inequalities.
Any subset of outward-rounded pairwise inequalities is therefore a relaxation
and its exact rational dual objective is a lower bound on the unrestricted
continuous optimum. A signed rational CFEM release supplies the upper bound.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
from fractions import Fraction
from pathlib import Path
from time import perf_counter

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import mpmath as mp
import numpy as np
import pandas as pd
import scipy.sparse as sp

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import exact_release_runtime as exact_runtime  # noqa: E402
import run_evaluation as base  # noqa: E402

RESULTS = HERE / "results"
CERTS = HERE / "certificates" / "global_witness"
RELEASES = HERE / "signed_releases"
RESULTS.mkdir(exist_ok=True)
CERTS.mkdir(parents=True, exist_ok=True)
SEPARATION_TOL = 2e-9
MAX_ITERATIONS = 30


def mp_binary64(value: float) -> mp.mpf:
    """Interpret a Python/binary64 value as its exact dyadic rational."""
    value_fraction = Fraction.from_float(float(value))
    return mp.mpf(value_fraction.numerator) / value_fraction.denominator


def outward_alpha(points: np.ndarray, p: int, epsilon: float) -> np.ndarray:
    """Binary64 coefficients above a 100-digit exact-dyadic evaluation."""
    mp.mp.dps = 100
    eps_mp = mp.mpf(str(epsilon))
    cache: dict[tuple[Fraction, Fraction], float] = {}
    n = len(points)
    out = np.ones((n, n), dtype=np.float64)
    for i in range(n):
        for j in range(i + 1, n):
            dx_fraction = abs(
                Fraction.from_float(float(points[i, 0]))
                - Fraction.from_float(float(points[j, 0]))
            )
            dy_fraction = abs(
                Fraction.from_float(float(points[i, 1]))
                - Fraction.from_float(float(points[j, 1]))
            )
            key = (dx_fraction, dy_fraction)
            a = cache.get(key)
            if a is None:
                dx = mp.mpf(dx_fraction.numerator) / dx_fraction.denominator
                dy = mp.mpf(dy_fraction.numerator) / dy_fraction.denominator
                d = dx + dy if p == 1 else mp.sqrt(dx * dx + dy * dy)
                true_a = mp.exp(eps_mp * d)
                a = float(true_a)
                while mp_binary64(a) < true_a:
                    a = float(np.nextafter(a, math.inf))
                a = float(np.nextafter(a, math.inf))  # guard ulp
                cache[key] = a
            out[i, j] = out[j, i] = a
    return out


def normalization_matrix(n: int, k: int) -> sp.csr_matrix:
    rows = np.repeat(np.arange(n, dtype=np.int32), k)
    cols = np.arange(n * k, dtype=np.int32)
    return sp.csr_matrix((np.ones(n * k), (rows, cols)), shape=(n, n * k))


def initial_cuts(p: int, outputs: int) -> set[tuple[int, int, int]]:
    cuts: set[tuple[int, int, int]] = set()
    for i, j, _ in base.fine_neighbor_edges(p):
        for k in range(outputs):
            cuts.add((int(i), int(j), k))
            cuts.add((int(j), int(i), k))
    return cuts


def assemble(cuts: set[tuple[int, int, int]], alpha: np.ndarray, n: int, k: int):
    ordered = sorted(cuts)
    m = len(ordered)
    rows = np.repeat(np.arange(m, dtype=np.int32), 2)
    cols = np.empty(2 * m, dtype=np.int32)
    data = np.empty(2 * m, dtype=np.float64)
    for r, (i, j, output) in enumerate(ordered):
        cols[2 * r:2 * r + 2] = (i * k + output, j * k + output)
        data[2 * r:2 * r + 2] = (1.0, -alpha[i, j])
    return sp.csr_matrix((data, (rows, cols)), shape=(m, n * k)), ordered


def separate(z: np.ndarray, alpha: np.ndarray, cuts: set[tuple[int, int, int]], tol: float):
    new: list[tuple[float, tuple[int, int, int]]] = []
    max_violation = -math.inf
    for k in range(z.shape[1]):
        violation = z[:, k, None] - alpha * z[None, :, k]
        np.fill_diagonal(violation, -math.inf)
        max_violation = max(max_violation, float(np.max(violation)))
        ii, jj = np.where(violation > tol)
        for i, j in zip(ii.tolist(), jj.tolist()):
            key = (i, j, k)
            if key not in cuts:
                new.append((float(violation[i, j]), key))
    new.sort(key=lambda x: x[0], reverse=True)
    return new, max_violation


def exact_dual_repair(c: np.ndarray, ordered: list[tuple[int, int, int]], alpha: np.ndarray,
                      inequality_marginals: np.ndarray, equality_marginals: np.ndarray,
                      n: int, outputs: int):
    """Convert the solver dual to an exactly feasible Fraction dual."""
    mu_float = np.minimum(np.asarray(inequality_marginals, dtype=np.float64), 0.0)
    mu = [Fraction.from_float(float(v)) for v in mu_float]
    nu_raw = [Fraction.from_float(float(v)) for v in np.asarray(equality_marginals, dtype=np.float64)]
    cfrac = [Fraction.from_float(float(v)) for v in c]
    atmu = [Fraction(0) for _ in range(n * outputs)]
    for r, (i, j, k) in enumerate(ordered):
        m = mu[r]
        atmu[i * outputs + k] += m
        atmu[j * outputs + k] -= Fraction.from_float(float(alpha[i, j])) * m
    corrections: list[Fraction] = []
    nu: list[Fraction] = []
    for i in range(n):
        rmin = min(cfrac[i * outputs + k] - atmu[i * outputs + k] - nu_raw[i]
                   for k in range(outputs))
        correction = max(Fraction(0), -rmin)
        corrections.append(correction)
        nu.append(nu_raw[i] - correction)
    min_reduced = min(
        cfrac[i * outputs + k] - atmu[i * outputs + k] - nu[i]
        for i in range(n) for k in range(outputs)
    )
    if any(v > 0 for v in mu) or min_reduced < 0:
        raise AssertionError("exact dual repair failed")
    return {
        "mu_float": mu_float,
        "nu": nu,
        "corrections": corrections,
        "lower": sum(nu, Fraction(0)),
        "min_reduced": min_reduced,
    }


def release_path(benchmark: str, epsilon: float) -> Path:
    return RELEASES / f"{benchmark}_p2_eps{epsilon:.1f}_CFEM-ExactRelease_n6.npz"


def exact_upper(benchmark: base.Benchmark, epsilon: float) -> tuple[Fraction, Path, str]:
    path = release_path(benchmark.name, epsilon)
    release = exact_runtime.load_release(
        path, path.with_suffix(path.suffix + ".sig"),
        RELEASES / "trusted_test_public_key.raw",
        (RELEASES / "trusted_test_public_key.sha256").read_text().strip(),
    )
    if release.metric_p != 2 or release.epsilon != Fraction(str(epsilon)):
        raise RuntimeError("upper release privacy parameters do not match")
    c = benchmark.prior[:, None] * benchmark.loss
    total = Fraction(0)
    for i, (x, y) in enumerate(benchmark.points):
        for k, prob in enumerate(release.probabilities(float(x), float(y))):
            total += Fraction.from_float(float(c[i, k])) * prob
    return total, path, release.sha256


def save_certificate(path: Path, *, ordered, alpha, repair, epsilon, benchmark, upper,
                     upper_path, upper_sha, c):
    np.savez_compressed(
        path,
        schema_version=np.array("cfem-global-witness-certificate-v1"),
        benchmark=np.array(benchmark), metric_p=np.asarray(2, dtype=np.int64),
        epsilon_decimal=np.array(str(epsilon)),
        cuts=np.asarray(ordered, dtype=np.int32), alpha=alpha,
        c=np.asarray(c, dtype=np.float64), mu=repair["mu_float"],
        nu_numerator=np.asarray([str(v.numerator) for v in repair["nu"]]),
        nu_denominator=np.asarray([str(v.denominator) for v in repair["nu"]]),
        lower_numerator=np.array(str(repair["lower"].numerator)),
        lower_denominator=np.array(str(repair["lower"].denominator)),
        min_reduced_numerator=np.array(str(repair["min_reduced"].numerator)),
        min_reduced_denominator=np.array(str(repair["min_reduced"].denominator)),
        upper_numerator=np.array(str(upper.numerator)),
        upper_denominator=np.array(str(upper.denominator)),
        upper_release_file=np.array(upper_path.name),
        upper_release_sha256=np.array(upper_sha),
    )


def solve_one(benchmark: base.Benchmark, p: int, epsilon: float) -> dict[str, object]:
    if p != 2:
        raise ValueError("the paper suite pairs exact rational p=2 releases")
    start = perf_counter()
    points = np.asarray(benchmark.points, dtype=float)
    n, outputs = len(points), benchmark.loss.shape[1]
    c = (benchmark.prior[:, None] * benchmark.loss).ravel()
    alpha = outward_alpha(points, p, epsilon)
    aeq, beq = normalization_matrix(n, outputs), np.ones(n)
    cuts = initial_cuts(p, outputs)
    initial = len(cuts)
    histories: list[dict[str, object]] = []
    total_assembly = total_solve = 0.0
    res = aub = ordered = None
    for iteration in range(MAX_ITERATIONS):
        t0 = perf_counter()
        aub, ordered = assemble(cuts, alpha, n, outputs)
        total_assembly += perf_counter() - t0
        res, seconds = base.solve_lp(c, aub, np.zeros(aub.shape[0]), aeq, beq, time_limit=240)
        total_solve += seconds
        if not res.success:
            raise RuntimeError(f"witness master failed: {res.message}")
        z = np.asarray(res.x).reshape(n, outputs)
        new, max_violation = separate(z, alpha, cuts, SEPARATION_TOL)
        before = len(cuts)
        for _, key in new:
            cuts.add(key)
        added = len(cuts) - before
        row = {
            "iteration": iteration, "constraints": before,
            "new_constraints": added, "primal_objective": float(res.fun),
            "max_full_pair_violation": max_violation, "solve_seconds": seconds,
        }
        histories.append(row)
        print(json.dumps({"benchmark": benchmark.name, "epsilon": epsilon, **row}), flush=True)
        if added == 0:
            break
    if res is None or aub is None or ordered is None:
        raise RuntimeError("no witness iterate")
    if len(ordered) != len(cuts):
        aub, ordered = assemble(cuts, alpha, n, outputs)
        res, seconds = base.solve_lp(c, aub, np.zeros(aub.shape[0]), aeq, beq, time_limit=240)
        total_solve += seconds
        if not res.success:
            raise RuntimeError(res.message)
    z = np.asarray(res.x).reshape(n, outputs)
    _, final_violation = separate(z, alpha, cuts, math.inf)
    repair = exact_dual_repair(
        c, ordered, alpha, res.ineqlin.marginals, res.eqlin.marginals, n, outputs
    )
    upper, upper_path, upper_sha = exact_upper(benchmark, epsilon)
    lower = repair["lower"]
    if upper < lower:
        raise AssertionError("certified upper below lower")
    gap = upper - lower
    cert = CERTS / f"{benchmark.name}_p2_eps{epsilon:.1f}_global_witness_v1.npz"
    save_certificate(cert, ordered=ordered, alpha=alpha, repair=repair, epsilon=epsilon,
                     benchmark=benchmark.name, upper=upper, upper_path=upper_path,
                     upper_sha=upper_sha, c=c)
    hist_path = RESULTS / f"global_witness_history_{benchmark.name}_p2_eps{epsilon:.1f}.csv"
    pd.DataFrame(histories).to_csv(hist_path, index=False)
    full = n * (n - 1) * outputs
    return {
        "benchmark": benchmark.name, "metric_p": p, "epsilon": epsilon,
        "witness_points": n, "objective_support_points": n, "outputs": outputs,
        "variables": n * outputs, "initial_inequalities": initial,
        "final_inequalities": len(ordered), "full_pair_inequalities": full,
        "constraint_fraction": len(ordered) / full, "iterations": len(histories),
        "primal_relaxation_objective": float(res.fun),
        "exact_dual_lower_bound": float(lower), "exact_upper_bound": float(upper),
        "absolute_global_gap": float(gap),
        "relative_global_gap_pct_vs_lower": float(gap / lower * 100),
        "final_full_pair_violation": final_violation,
        "exact_dual_reduced_cost_min": float(repair["min_reduced"]),
        "exact_dual_feasible": True, "outward_rounded_pair_coefficients": True,
        "upper_exact_privacy_and_normalization": True,
        "assembly_seconds": total_assembly, "solve_seconds": total_solve,
        "total_seconds": perf_counter() - start, "solver_status": int(res.status),
        "solver_message": str(res.message),
        "certificate_file": str(cert.relative_to(HERE)),
        "history_file": str(hist_path.relative_to(HERE)),
        "upper_release_file": str(upper_path.relative_to(HERE)),
        "upper_release_sha256": upper_sha,
        "certificate_statement": "exact rational dual lower <= unrestricted continuous empirical optimum <= signed exact-private release upper",
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--network", choices=base.NETWORKS + ("all",), default="all")
    ap.add_argument("--metric", type=int, choices=(2,), default=2)
    ap.add_argument("--epsilon", type=float)
    ap.add_argument("--paper-suite", action="store_true")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    networks = base.NETWORKS if args.network == "all" else (args.network,)
    epsilons = (0.2, 0.8, 1.6) if args.paper_suite or args.epsilon is None else (args.epsilon,)
    out = RESULTS / "revision_global_witness_certificates.csv"
    rows = pd.read_csv(out).to_dict("records") if out.exists() else []
    selected = {(n, args.metric, round(float(e), 8)) for n in networks for e in epsilons}
    if args.force:
        rows = [r for r in rows if (str(r["benchmark"]), int(r["metric_p"]), round(float(r["epsilon"]), 8)) not in selected]
    done = {(str(r["benchmark"]), int(r["metric_p"]), round(float(r["epsilon"]), 8)) for r in rows}
    for name in networks:
        bench = base.build_benchmark(name)
        for epsilon in epsilons:
            key = (name, args.metric, round(float(epsilon), 8))
            if key in done:
                continue
            print(f"[global-witness] {name} p={args.metric} eps={epsilon}", flush=True)
            rec = solve_one(bench, args.metric, float(epsilon))
            rows.append(rec)
            pd.DataFrame(rows).sort_values(["benchmark", "metric_p", "epsilon"]).to_csv(out, index=False)
            print(json.dumps(rec, indent=2), flush=True)


if __name__ == "__main__":
    main()
