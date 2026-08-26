#!/usr/bin/env python3
"""Export v2 CFEM mechanisms as signed exact-rational v3 releases.

The archived signatures use a deterministic TEST-ONLY Ed25519 seed so artifact
reviewers can reproduce them. Real deployments must supply an independently
protected 32-byte private key with ``--private-key`` and provision the matching
public key out of band.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from collections import Counter, defaultdict
from fractions import Fraction
from pathlib import Path

import numpy as np
import pandas as pd
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from exact_release_runtime import audit_cones_exact, validate_mesh_exact  # noqa: E402

MECH = HERE / "mechanisms"
RESULTS = HERE / "results"
RELEASES = HERE / "signed_releases"
KEYS = HERE / "test_keys"
RELEASES.mkdir(exist_ok=True)
KEYS.mkdir(exist_ok=True)
EXPORTER_VERSION = "1.0.0"
TEST_SEED = hashlib.sha256(b"CFEM USENIX Security 2027 artifact TEST ONLY Ed25519 seed v1").digest()
DEFAULT_DENOMINATOR = 1 << 52


def boundary_loop_from_triangles(vertices: np.ndarray, triangles: np.ndarray) -> np.ndarray:
    counts = Counter()
    for tri in triangles:
        for i, j in ((tri[0], tri[1]), (tri[1], tri[2]), (tri[2], tri[0])):
            counts[tuple(sorted((int(i), int(j))))] += 1
    boundary = [e for e, c in counts.items() if c == 1]
    adj: dict[int, list[int]] = defaultdict(list)
    for i, j in boundary:
        adj[i].append(j)
        adj[j].append(i)
    if any(len(v) != 2 for v in adj.values()):
        raise RuntimeError("mesh boundary is not one simple cycle")
    start = min(adj, key=lambda i: (vertices[i, 1], vertices[i, 0], i))
    loop = [start]
    prev = None
    cur = start
    while True:
        candidates = [x for x in adj[cur] if x != prev]
        if not candidates:
            raise RuntimeError("broken boundary cycle")
        nxt = candidates[0]
        if nxt == start:
            break
        if nxt in loop:
            raise RuntimeError("boundary cycle repeats before closure")
        loop.append(nxt)
        prev, cur = cur, nxt
    # Orient counter-clockwise in exact binary64 arithmetic.
    vv = [(Fraction.from_float(float(x)), Fraction.from_float(float(y))) for x, y in vertices]
    area2 = sum(vv[i][0] * vv[j][1] - vv[i][1] * vv[j][0]
                for i, j in zip(loop, loop[1:] + loop[:1]))
    if area2 < 0:
        loop = [loop[0]] + list(reversed(loop[1:]))
    return np.asarray(loop, dtype=np.int64)


def largest_remainder_rows(probabilities: np.ndarray, denominator: int) -> np.ndarray:
    raw = probabilities * float(denominator)
    floors = np.floor(raw).astype(np.int64)
    frac = raw - floors
    counts = floors.copy()
    for i in range(len(counts)):
        residual = int(denominator - int(np.sum(counts[i], dtype=np.int64)))
        if residual > 0:
            order = np.lexsort((np.arange(counts.shape[1]), -frac[i]))
            counts[i, order[:residual]] += 1
        elif residual < 0:
            order = np.lexsort((np.arange(counts.shape[1]), frac[i]))
            for k in order[: -residual]:
                if counts[i, k] <= 0:
                    raise RuntimeError("cannot correct quantization residual")
                counts[i, k] -= 1
    if np.any(counts < 0) or not np.all(np.sum(counts, axis=1, dtype=object) == denominator):
        raise RuntimeError("integer quantization failed exact normalization")
    return counts


def exact_vertices(vertices: np.ndarray):
    return tuple((Fraction.from_float(float(x)), Fraction.from_float(float(y))) for x, y in vertices)


def quantize_with_privacy_margin(z: np.ndarray, vertices: np.ndarray, triangles: np.ndarray,
                                 epsilon: Fraction, metric_p: int, denominator: int,
                                 initial_margin: float = 1e-12):
    k = z.shape[1]
    if denominator % k:
        raise ValueError("denominator must be divisible by output count")
    margin = initial_margin
    while margin <= 0.1:
        p = (1.0 - margin) * z + margin / k
        p = p / np.sum(p, axis=1, keepdims=True)
        counts = largest_remainder_rows(p, denominator)
        try:
            report = audit_cones_exact(exact_vertices(vertices), triangles, counts, denominator, epsilon, metric_p)
            return counts, margin, report
        except Exception:
            margin *= 10.0
    raise RuntimeError("could not obtain an exact private rational release after uniform mixing")


def load_private(args) -> Ed25519PrivateKey:
    if args.test_key:
        return Ed25519PrivateKey.from_private_bytes(TEST_SEED)
    if args.private_key is None:
        raise SystemExit("provide --private-key or explicitly select --test-key")
    raw = args.private_key.read_bytes()
    if len(raw) != 32:
        raise SystemExit("private key must contain exactly 32 raw Ed25519 seed bytes")
    return Ed25519PrivateKey.from_private_bytes(raw)


def exact_expected_utility(benchmark: str, counts: np.ndarray, denominator: int,
                           vertices: np.ndarray, triangles: np.ndarray) -> float:
    # Import only in the exporter; the runtime remains optimizer-independent.
    import run_evaluation as base
    bench = base.build_benchmark(benchmark)
    ids, weights = base.point_basis(bench.points, base.PRIMARY_N, triangular=True)
    probs = np.sum(weights[:, :, None] * (counts[ids].astype(float) / denominator), axis=1)
    return base.utility(bench.prior, bench.loss, probs)


def city_expected_utility(city_name: str, output_count: int, probabilities: np.ndarray,
                          vertices: np.ndarray, triangles: np.ndarray,
                          output_coords: np.ndarray) -> float:
    """Recompute the archived city objective on the fixed task graph."""
    import run_city_intrinsic_adaptive as city
    bench = city.build_benchmark(city_name, output_count)
    if not np.array_equal(np.asarray(output_coords, dtype=np.float64),
                          np.asarray(bench.output_points, dtype=np.float64)):
        raise RuntimeError("city output coordinates do not match the deterministic benchmark")
    cmat, _, _, _ = city.objective_coefficients(bench, vertices, triangles)
    return float(np.sum(cmat * probabilities))


def export_one(source: Path, private: Ed25519PrivateKey, denominator: int) -> dict[str, object]:
    source_bytes = source.read_bytes()
    with np.load(source, allow_pickle=False) as d:
        if str(np.asarray(d["schema_version"]).item()) != "cfem-mechanism-v2":
            raise RuntimeError("source is not a v2 mechanism")
        z = np.asarray(d["z"], dtype=np.float64)
        vertices = np.asarray(d["vertices"], dtype=np.float64)
        triangles = np.asarray(d["triangles"], dtype=np.int64)
        benchmark = str(np.asarray(d["benchmark"]).item())
        method = str(np.asarray(d["method"]).item())
        metric_p = int(float(np.asarray(d["metric_p"]).item()))
        epsilon_float = float(np.asarray(d["epsilon"]).item())
        epsilon = Fraction(str(epsilon_float))
        output_ids = np.asarray(d["output_ids"])
        output_coords = np.asarray(d["output_coords"], dtype=np.float64)
        mapping = np.asarray(d["column_to_sampler"], dtype=np.int64)
    loop = boundary_loop_from_triangles(vertices, triangles)
    counts, margin, audit = quantize_with_privacy_margin(
        z, vertices, triangles, epsilon, metric_p, denominator
    )
    mesh_report = validate_mesh_exact(exact_vertices(vertices), triangles, loop)
    release_stem = source.stem.replace("CFEM-ExactCone-CP", "CFEM-ExactRelease")
    if release_stem == source.stem:
        release_stem = release_stem.replace("_CFEM_", "_CFEM-ExactRelease_")
    release_name = release_stem + ".npz"
    release_path = RELEASES / release_name
    payload = {
        "schema_version": np.array("cfem-release-v3"),
        "representation": np.array("p1-rational-counts-v1"),
        "benchmark": np.array(benchmark),
        "method": np.array(method + "+RationalRelease"),
        "metric_p": np.asarray(metric_p, dtype=np.int64),
        "epsilon_numerator": np.array(str(epsilon.numerator)),
        "epsilon_denominator": np.array(str(epsilon.denominator)),
        "vertices": vertices,
        "triangles": triangles,
        "boundary_loop": loop,
        "probability_counts": counts,
        "probability_denominator": np.asarray(denominator, dtype=np.int64),
        "output_ids": output_ids,
        "output_coords": output_coords,
        "column_to_sampler": mapping,
        "coordinate_semantics": np.array("binary64-as-exact-rational-v1"),
        "locator_semantics": np.array("exact-barycentric-lowest-simplex-v1"),
        "sampler_semantics": np.array("exact-common-denominator-randbelow-v1"),
        "source_sha256": np.array(hashlib.sha256(source_bytes).hexdigest()),
        "release_margin": np.asarray(margin, dtype=np.float64),
        "exporter_version": np.array(EXPORTER_VERSION),
    }
    tmp = release_path.with_name(release_path.name + ".tmp.npz")
    np.savez_compressed(tmp, **payload)
    tmp.replace(release_path)
    release_bytes = release_path.read_bytes()
    signature = private.sign(release_bytes)
    public = private.public_key().public_bytes(serialization.Encoding.Raw, serialization.PublicFormat.Raw)
    sig_path = release_path.with_suffix(release_path.suffix + ".sig")
    pub_path = RELEASES / "trusted_test_public_key.raw"
    sig_path.write_bytes(signature)
    pub_path.write_bytes(public)
    (RELEASES / "trusted_test_public_key.sha256").write_text(hashlib.sha256(public).hexdigest() + "\n")
    z_normalized = z / np.sum(z, axis=1, keepdims=True)
    source_utility = exact_expected_utility(benchmark, largest_remainder_rows(z_normalized, denominator), denominator, vertices, triangles)
    release_utility = exact_expected_utility(benchmark, counts, denominator, vertices, triangles)
    return {
        "source_file": source.name,
        "release_file": release_path.name,
        "signature_file": sig_path.name,
        "public_key_file": pub_path.name,
        "release_sha256": hashlib.sha256(release_bytes).hexdigest(),
        "public_key_fingerprint": hashlib.sha256(public).hexdigest(),
        "benchmark": benchmark,
        "metric_p": metric_p,
        "epsilon": epsilon_float,
        "vertices": len(vertices),
        "triangles": len(triangles),
        "outputs": z.shape[1],
        "denominator": denominator,
        "release_margin": margin,
        "source_quantized_utility": source_utility,
        "release_utility": release_utility,
        "absolute_utility_change": release_utility - source_utility,
        "relative_utility_change": (release_utility - source_utility) / source_utility,
        "exact_audit_ratio_float": audit["audit_ratio_float"],
        "exact_privacy_status": audit["status"],
        "exact_mesh_status": mesh_report["status"],
    }


def export_city_one(source: Path, private: Ed25519PrivateKey, denominator: int) -> dict[str, object]:
    """Export a real-boundary city mechanism through the same signed exact path."""
    source_bytes = source.read_bytes()
    with np.load(source, allow_pickle=False) as d:
        required = {"vertices", "triangles", "z", "output_points", "epsilon", "metric", "city"}
        if set(d.files) != required:
            raise RuntimeError(f"unexpected city mechanism fields: {sorted(set(d.files)^required)}")
        z = np.asarray(d["z"], dtype=np.float64)
        vertices = np.asarray(d["vertices"], dtype=np.float64)
        triangles = np.asarray(d["triangles"], dtype=np.int64)
        output_coords = np.asarray(d["output_points"], dtype=np.float64)
        epsilon_float = float(np.asarray(d["epsilon"]).item())
        metric = str(np.asarray(d["metric"]).item())
        city_name = str(np.asarray(d["city"]).item())
    if metric != "intrinsic-l1":
        raise RuntimeError(f"unsupported city metric: {metric}")
    epsilon = Fraction(str(epsilon_float))
    metric_p = 1
    output_ids = np.asarray([f"report_{i:03d}" for i in range(z.shape[1])], dtype="U")
    mapping = np.arange(z.shape[1], dtype=np.int64)
    loop = boundary_loop_from_triangles(vertices, triangles)
    counts, margin, audit = quantize_with_privacy_margin(
        z, vertices, triangles, epsilon, metric_p, denominator
    )
    mesh_report = validate_mesh_exact(exact_vertices(vertices), triangles, loop)
    if "fixed_adaptive2mesh" in source.stem:
        release_name = source.stem.replace("_intrinsic_l1", "_CFEM-ExactRelease") + ".npz"
        method_label = "CFEM-City-FixedAdaptiveMesh+RationalRelease"
    else:
        release_name = f"city_{city_name}_adaptive2_K{z.shape[1]}_CFEM-ExactRelease.npz"
        method_label = "CFEM-City-Adaptive2+RationalRelease"
    release_path = RELEASES / release_name
    payload = {
        "schema_version": np.array("cfem-release-v3"),
        "representation": np.array("p1-rational-counts-v1"),
        "benchmark": np.array(f"city_{city_name}"),
        "method": np.array(method_label),
        "metric_p": np.asarray(metric_p, dtype=np.int64),
        "epsilon_numerator": np.array(str(epsilon.numerator)),
        "epsilon_denominator": np.array(str(epsilon.denominator)),
        "vertices": vertices,
        "triangles": triangles,
        "boundary_loop": loop,
        "probability_counts": counts,
        "probability_denominator": np.asarray(denominator, dtype=np.int64),
        "output_ids": output_ids,
        "output_coords": output_coords,
        "column_to_sampler": mapping,
        "coordinate_semantics": np.array("binary64-as-exact-rational-v1"),
        "locator_semantics": np.array("exact-barycentric-lowest-simplex-v1"),
        "sampler_semantics": np.array("exact-common-denominator-randbelow-v1"),
        "source_sha256": np.array(hashlib.sha256(source_bytes).hexdigest()),
        "release_margin": np.asarray(margin, dtype=np.float64),
        "exporter_version": np.array(EXPORTER_VERSION),
    }
    tmp = release_path.with_name(release_path.name + ".tmp.npz")
    np.savez_compressed(tmp, **payload)
    tmp.replace(release_path)
    release_bytes = release_path.read_bytes()
    signature = private.sign(release_bytes)
    public = private.public_key().public_bytes(serialization.Encoding.Raw, serialization.PublicFormat.Raw)
    sig_path = release_path.with_suffix(release_path.suffix + ".sig")
    pub_path = RELEASES / "trusted_test_public_key.raw"
    sig_path.write_bytes(signature)
    pub_path.write_bytes(public)
    fingerprint = hashlib.sha256(public).hexdigest()
    (RELEASES / "trusted_test_public_key.sha256").write_text(fingerprint + "\n")
    z_normalized = z / np.sum(z, axis=1, keepdims=True)
    source_utility = city_expected_utility(city_name, z.shape[1], z_normalized, vertices, triangles, output_coords)
    release_utility = city_expected_utility(
        city_name, z.shape[1], counts.astype(float) / denominator, vertices, triangles, output_coords
    )
    return {
        "source_file": source.name,
        "release_file": release_path.name,
        "signature_file": sig_path.name,
        "public_key_file": pub_path.name,
        "release_sha256": hashlib.sha256(release_bytes).hexdigest(),
        "public_key_fingerprint": fingerprint,
        "benchmark": f"city_{city_name}",
        "metric_p": metric_p,
        "epsilon": epsilon_float,
        "vertices": len(vertices),
        "triangles": len(triangles),
        "outputs": z.shape[1],
        "denominator": denominator,
        "release_margin": margin,
        "source_quantized_utility": source_utility,
        "release_utility": release_utility,
        "absolute_utility_change": release_utility - source_utility,
        "relative_utility_change": (release_utility - source_utility) / source_utility,
        "exact_audit_ratio_float": audit["audit_ratio_float"],
        "exact_privacy_status": audit["status"],
        "exact_mesh_status": mesh_report["status"],
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", type=Path)
    ap.add_argument("--all-paper", action="store_true")
    ap.add_argument("--include-city", action="store_true",
                    help="also export the Manhattan adaptive K=64 mechanism")
    ap.add_argument("--private-key", type=Path)
    ap.add_argument("--test-key", action="store_true")
    ap.add_argument("--denominator", type=int, default=DEFAULT_DENOMINATOR)
    args = ap.parse_args()
    private = load_private(args)
    if args.source:
        with np.load(args.source, allow_pickle=False) as d:
            kind = "city" if "city" in d.files else "controlled"
        sources = [(kind, args.source)]
    elif args.all_paper:
        sources = [("controlled", p) for p in sorted(MECH.glob("*_p2_eps*_CFEM-ExactCone-CP_n6.npz"))]
        p1_rep = MECH / "grid_p1_eps0.8_CFEM_n6_m8.npz"
        if p1_rep.exists():
            sources.append(("controlled", p1_rep))
        if args.include_city:
            city_rep = MECH / "city_manhattan_adaptive2_K64_intrinsic_l1.npz"
            if not city_rep.exists():
                raise RuntimeError(f"missing city mechanism: {city_rep}")
            sources.append(("city", city_rep))
    else:
        raise SystemExit("select --source or --all-paper")
    rows = []
    for kind, source in sources:
        print(f"[release] {source.name}", flush=True)
        rec = export_city_one(source, private, args.denominator) if kind == "city" else export_one(source, private, args.denominator)
        rows.append(rec)
        print(json.dumps(rec, indent=2), flush=True)
    out = RESULTS / "revision_exact_release.csv"
    pd.DataFrame(rows).sort_values(["benchmark", "epsilon"]).to_csv(out, index=False)
    readme = KEYS / "README.md"
    readme.write_text(
        "# Test-only signing material\n\n"
        "The archived release signatures are generated from a deterministic test seed embedded in "
        "`export_signed_release.py` solely so reviewers can reproduce the bytes. This seed is public and "
        "must never be used in production. A deployment supplies an external 32-byte Ed25519 private key, "
        "keeps it outside the artifact, and provisions the corresponding public-key fingerprint as its trust anchor.\n"
    )


if __name__ == "__main__":
    main()
