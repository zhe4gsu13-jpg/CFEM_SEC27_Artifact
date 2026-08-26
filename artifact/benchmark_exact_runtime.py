#!/usr/bin/env python3
"""Repeated benchmark for the authenticated exact reference runtime.

The benchmark reports medians and interquartile ranges over five complete
runs.  It uses a fixed query set containing random interior points, every mesh
vertex, and every unique edge midpoint.  Timing records are descriptive Python
reference measurements, not a production-throughput claim.
"""
from __future__ import annotations

import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from exact_release_runtime import load_release

ROOT = Path(__file__).resolve().parent
REL = ROOT / "signed_releases" / "corridor_p2_eps0.8_CFEM-ExactRelease_n6.npz"
SIG = REL.with_suffix(REL.suffix + ".sig")
PUB = ROOT / "signed_releases" / "trusted_test_public_key.raw"
FP = (ROOT / "signed_releases" / "trusted_test_public_key.sha256").read_text().strip()
REPETITIONS = 5
SAMPLES_PER_REPEAT = 250


def timed(fn):
    t0 = perf_counter()
    value = fn()
    return perf_counter() - t0, value


def stats(values: list[float], prefix: str) -> dict[str, float]:
    a = np.asarray(values, dtype=float)
    return {
        prefix + "_median": float(np.median(a)),
        prefix + "_q1": float(np.quantile(a, 0.25)),
        prefix + "_q3": float(np.quantile(a, 0.75)),
        prefix + "_min": float(np.min(a)),
        prefix + "_max": float(np.max(a)),
    }


def main() -> None:
    # One initial authenticated load defines the fixed query set and warms code
    # paths before timed repetitions.
    release = load_release(REL, SIG, PUB, FP)
    rng = np.random.default_rng(270805)
    random_points = rng.uniform(0.0, 6.0, size=(2000, 2))
    vertices = release.vertices_float
    edges = sorted({
        tuple(sorted((int(i), int(j))))
        for tri in release.triangles
        for i, j in ((tri[0], tri[1]), (tri[1], tri[2]), (tri[2], tri[0]))
    })
    edge_mid = np.asarray([
        [(vertices[i, 0] + vertices[j, 0]) / 2,
         (vertices[i, 1] + vertices[j, 1]) / 2]
        for i, j in edges
    ])
    points = np.vstack((random_points, vertices, edge_mid))

    # Warm both evaluators and the sampler once.
    release.probabilities(*map(float, points[0]))
    release.probabilities_float(*map(float, points[0]))
    release.sample(*map(float, points[0]))

    load_times: list[float] = []
    exact_times: list[float] = []
    float_times: list[float] = []
    sample_times: list[float] = []
    first_exact = None
    first_float = None

    for rep in range(REPETITIONS):
        load_s, r = timed(lambda: load_release(REL, SIG, PUB, FP))
        load_times.append(load_s)

        exact_s, exact_values = timed(
            lambda: [r.probabilities(float(x), float(y)) for x, y in points]
        )
        fast_s, fast_values = timed(
            lambda: [r.probabilities_float(float(x), float(y)) for x, y in points]
        )
        sample_s, _ = timed(
            lambda: [r.sample(float(x), float(y)) for x, y in random_points[:SAMPLES_PER_REPEAT]]
        )
        exact_times.append(exact_s)
        float_times.append(fast_s)
        sample_times.append(sample_s)
        if rep == 0:
            first_exact = exact_values
            first_float = fast_values

    assert first_exact is not None and first_float is not None
    max_diff = max(
        float(np.max(np.abs(np.asarray([float(p) for p in e]) - f)))
        for e, f in zip(first_exact, first_float)
    )
    exact_med = float(np.median(exact_times))
    float_med = float(np.median(float_times))
    sample_med = float(np.median(sample_times))
    row: dict[str, object] = {
        "release": REL.name,
        "repetitions": REPETITIONS,
        "queries": len(points),
        "random_queries": len(random_points),
        "vertex_queries": len(vertices),
        "edge_midpoint_queries": len(edge_mid),
        "exact_sample_count_per_repeat": SAMPLES_PER_REPEAT,
        "exact_queries_per_second_median": len(points) / exact_med,
        "float_queries_per_second_median": len(points) / float_med,
        "exact_samples_per_second_median": SAMPLES_PER_REPEAT / sample_med,
        "float_speedup_median": exact_med / float_med,
        "max_probability_difference": max_diff,
    }
    row.update(stats(load_times, "authenticated_load_and_exact_audit_seconds"))
    row.update(stats(exact_times, "exact_probability_seconds"))
    row.update(stats(float_times, "float_reference_seconds"))
    row.update(stats(sample_times, "exact_sampling_seconds"))
    pd.DataFrame([row]).to_csv(ROOT / "results" / "revision_exact_runtime_benchmark.csv", index=False)
    print(json.dumps(row, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
