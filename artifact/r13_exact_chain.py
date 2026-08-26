#!/usr/bin/env python3
"""Exact source-chain and outward-enclosure helpers for the Berlin certificates.

The privacy coefficient for an ordered node pair is the smallest binary64
number proved to be at least exp(epsilon * d_1).  Coordinates are interpreted
as the exact dyadic rationals obtained by parsing the archived CSV into
binary64; epsilon is an exact rational.  The proof uses an exact-rational
Taylor lower sum plus a geometric upper bound on the remaining positive tail.
No floating-point transcendental evaluation is trusted by a verifier.
"""
from __future__ import annotations

import hashlib
import json
import math
from fractions import Fraction
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np

TAYLOR_ORDER = 96
SOURCE_SCHEMA = "cfem-berlin-source-chain-v1"
ALPHA_METHOD = "minimal-binary64-rational-taylor-upper-v1"


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_file_sha256(path: Path, expected: str, label: str = "file") -> str:
    """Verify a byte-level file binding and return the observed digest."""
    observed = sha256_file(path)
    if observed != expected:
        raise AssertionError(f"{label} SHA-256 mismatch: {observed} != {expected}")
    return observed


def verify_semantic_binding(
    entry: dict[str, str],
    path: Path,
    root: Path,
    label: str = "semantic binding",
) -> str:
    """Verify both the declared relative path and SHA-256 of an evidence object."""
    relative = str(path.relative_to(root))
    if entry.get("path") != relative:
        raise AssertionError(f"{label} path mismatch: {relative} != {entry.get('path')}")
    return verify_file_sha256(path, str(entry.get("sha256", "")), label)


def canonical_array_sha256(array: np.ndarray) -> str:
    """Hash dtype, shape, and C-order bytes; reject object/non-native arrays."""
    arr = np.asarray(array)
    if arr.dtype.hasobject:
        raise TypeError("object arrays are not canonical")
    carr = np.ascontiguousarray(arr)
    header = json.dumps(
        {"dtype": carr.dtype.str, "shape": list(carr.shape)},
        sort_keys=True,
        separators=(",", ":"),
    ).encode("ascii")
    return hashlib.sha256(header + b"\0" + carr.tobytes(order="C")).hexdigest()


def canonical_fraction_sha256(values: Iterable[Fraction]) -> str:
    payload = [f"{value.numerator}/{value.denominator}" for value in values]
    encoded = json.dumps(payload, separators=(",", ":"), ensure_ascii=True).encode("ascii")
    return hashlib.sha256(encoded).hexdigest()


def exact_dyadic(value: float) -> Fraction:
    if not math.isfinite(float(value)):
        raise ValueError("non-finite binary64 value")
    return Fraction.from_float(float(value))


def l1_distance_exact(a: Sequence[float], b: Sequence[float]) -> Fraction:
    if len(a) != len(b):
        raise ValueError("dimension mismatch")
    return sum((abs(exact_dyadic(x) - exact_dyadic(y)) for x, y in zip(a, b)), Fraction(0))


def exp_rational_bounds(x: Fraction, order: int = TAYLOR_ORDER) -> tuple[Fraction, Fraction]:
    """Return exact lower/upper rational bounds for exp(x), x >= 0.

    The lower bound is the order-N Taylor sum.  For the positive tail, the
    ratio between successive terms from term N+1 onward is at most x/(N+2).
    Therefore the tail is bounded by a geometric series.  N=96 is sufficient
    for every archived Berlin exponent (maximum below 8) by many orders of
    magnitude relative to one binary64 ulp.
    """
    if x < 0:
        raise ValueError("x must be nonnegative")
    if order < 1:
        raise ValueError("order must be positive")
    term = Fraction(1)
    lower = Fraction(1)
    for k in range(1, order + 1):
        term = term * x / k
        lower += term
    next_term = term * x / (order + 1)
    ratio = x / (order + 2)
    if ratio >= 1:
        raise ValueError("Taylor order too small for geometric tail bound")
    upper = lower + next_term / (1 - ratio)
    return lower, upper


def minimal_outward_binary64_exp(x: Fraction, order: int = TAYLOR_ORDER) -> float:
    """Smallest binary64 certified above exp(x) by the rational upper bound."""
    if x == 0:
        return 1.0
    _, upper = exp_rational_bounds(x, order)
    candidate = float(math.exp(float(x)))
    if not math.isfinite(candidate):
        raise OverflowError("exponent exceeds binary64 range")
    while exact_dyadic(candidate) < upper:
        candidate = float(np.nextafter(candidate, math.inf))
    while True:
        previous = float(np.nextafter(candidate, -math.inf))
        if exact_dyadic(previous) >= upper:
            candidate = previous
        else:
            break
    return candidate


def rigorous_outward_alpha_l1(
    points: np.ndarray,
    epsilon: Fraction,
    order: int = TAYLOR_ORDER,
) -> np.ndarray:
    pts = np.asarray(points, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] != 2 or not np.all(np.isfinite(pts)):
        raise ValueError("points must be a finite n x 2 float64 array")
    n = len(pts)
    out = np.ones((n, n), dtype=np.float64)
    cache: dict[Fraction, float] = {}
    for i in range(n):
        for j in range(i + 1, n):
            exponent = epsilon * l1_distance_exact(pts[i], pts[j])
            alpha = cache.get(exponent)
            if alpha is None:
                alpha = minimal_outward_binary64_exp(exponent, order)
                cache[exponent] = alpha
            out[i, j] = out[j, i] = alpha
    return out


def verify_outward_alpha_l1(
    points: np.ndarray,
    epsilon: Fraction,
    alpha: np.ndarray,
    order: int = TAYLOR_ORDER,
    *,
    require_minimal: bool = True,
) -> dict[str, object]:
    """Verify exact outwardness for every coefficient.

    When ``require_minimal`` is true, also prove that lowering any stored
    coefficient by one binary64 ulp would no longer be certified outward.
    Older retained certificates can be checked for outwardness alone while
    regenerated R13 certificates use the stronger minimal representation.
    """
    pts = np.asarray(points, dtype=np.float64)
    observed = np.asarray(alpha)
    if observed.dtype != np.dtype("float64") or observed.shape != (len(pts), len(pts)):
        raise AssertionError("alpha must be an n x n float64 matrix")
    if not np.array_equal(np.diag(observed), np.ones(len(pts), dtype=np.float64)):
        raise AssertionError("alpha diagonal must equal one")
    if not np.array_equal(observed, observed.T):
        raise AssertionError("alpha must be symmetric")
    minimum_margin: Fraction | None = None
    maximum_tail: Fraction = Fraction(0)
    checked = 0
    for i in range(len(pts)):
        for j in range(i + 1, len(pts)):
            exponent = epsilon * l1_distance_exact(pts[i], pts[j])
            lower, upper = exp_rational_bounds(exponent, order)
            value = exact_dyadic(float(observed[i, j]))
            if value < upper:
                raise AssertionError(f"alpha[{i},{j}] is not rigorously outward")
            previous = exact_dyadic(float(np.nextafter(observed[i, j], -math.inf)))
            if require_minimal and previous >= upper:
                raise AssertionError(f"alpha[{i},{j}] is not the minimal certified binary64 enclosure")
            margin = value - upper
            minimum_margin = margin if minimum_margin is None else min(minimum_margin, margin)
            maximum_tail = max(maximum_tail, upper - lower)
            checked += 1
    return {
        "method": ALPHA_METHOD,
        "taylor_order": order,
        "pairs_checked": checked,
        "minimality_checked": require_minimal,
        "minimum_outward_margin": str(minimum_margin or Fraction(0)),
        "maximum_taylor_interval_width": str(maximum_tail),
    }


def source_metadata(
    *,
    zone_file: Path,
    network_file: Path,
    trips_file: Path,
    coords: np.ndarray,
    prior: Sequence[Fraction],
    task_loss: np.ndarray,
    prior_float: np.ndarray | None = None,
) -> dict[str, str]:
    metadata = {
        "source_schema_version": SOURCE_SCHEMA,
        "workload_id": "berlin-tiergarten-tntp-26",
        "n_nodes": str(len(coords)),
        "n_reports": str(np.asarray(task_loss).shape[1]),
        "source_zone_sha256": sha256_file(zone_file),
        "source_network_sha256": sha256_file(network_file),
        "source_trips_sha256": sha256_file(trips_file),
        "coords_sha256": canonical_array_sha256(np.asarray(coords, dtype=np.float64)),
        "prior_exact_sha256": canonical_fraction_sha256(prior),
        "task_loss_sha256": canonical_array_sha256(np.asarray(task_loss, dtype=np.float64)),
        "alpha_method": ALPHA_METHOD,
        "alpha_taylor_order": str(TAYLOR_ORDER),
    }
    if prior_float is not None:
        metadata["prior_float_sha256"] = canonical_array_sha256(
            np.asarray(prior_float, dtype=np.float64)
        )
    return metadata


def npz_metadata_arrays(metadata: dict[str, str]) -> dict[str, np.ndarray]:
    return {key: np.array(value) for key, value in metadata.items()}


def verify_source_metadata(
    data: np.lib.npyio.NpzFile,
    expected: dict[str, str],
) -> None:
    for key, value in expected.items():
        if key not in data.files:
            raise AssertionError(f"certificate is missing source metadata field {key}")
        actual = str(np.asarray(data[key]).item())
        if actual != value:
            raise AssertionError(f"source metadata mismatch for {key}: {actual} != {value}")
