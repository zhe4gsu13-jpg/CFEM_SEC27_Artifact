#!/usr/bin/env python3
"""Structured adversarial validation for the authenticated exact-release path."""
from __future__ import annotations

import hashlib
import json
import tempfile
import warnings
import zipfile
from fractions import Fraction
from pathlib import Path

import numpy as np
import pandas as pd
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

import exact_release_runtime as runtime
from export_signed_release import TEST_SEED

ROOT = Path(__file__).resolve().parent
RELEASES = ROOT / "signed_releases"
RESULTS = ROOT / "results"
PUB = RELEASES / "trusted_test_public_key.raw"
FP = (RELEASES / "trusted_test_public_key.sha256").read_text().strip()
REP = RELEASES / "corridor_p2_eps0.8_CFEM-ExactRelease_n6.npz"
CITY = RELEASES / "city_manhattan_adaptive2_K64_CFEM-ExactRelease.npz"


def load(path: Path) -> runtime.ExactRelease:
    return runtime.load_release(path, path.with_suffix(path.suffix + ".sig"), PUB, FP)


def resign_mutation(source: Path, mutator):
    with np.load(source, allow_pickle=False) as d:
        payload = {k: np.asarray(d[k]).copy() for k in d.files}
    mutator(payload)
    td = tempfile.TemporaryDirectory()
    path = Path(td.name) / "mutated.npz"
    tmp = path.with_name(path.name + ".tmp.npz")
    np.savez_compressed(tmp, **payload)
    tmp.replace(path)
    sig = path.with_suffix(path.suffix + ".sig")
    priv = Ed25519PrivateKey.from_private_bytes(TEST_SEED)
    sig.write_bytes(priv.sign(path.read_bytes()))
    return td, path, sig


def main() -> None:
    records = pd.read_csv(RESULTS / "revision_exact_release.csv")
    release_rows = []
    for row in records.itertuples():
        path = RELEASES / row.release_file
        if hashlib.sha256(path.read_bytes()).hexdigest() != row.release_sha256:
            raise RuntimeError(f"release hash drift: {path.name}")
        rel = load(path)
        release_rows.append({
            "release": path.name,
            "benchmark": rel.benchmark,
            "metric_p": rel.metric_p,
            "outputs": len(rel.output_ids),
            "mesh": rel.mesh_report["status"],
            "privacy": rel.privacy_report["status"],
            "audit_ratio": rel.privacy_report["audit_ratio_float"],
        })

    rep = load(REP)
    city = load(CITY)
    cases: list[dict[str, str]] = []

    # A byte change is rejected by Ed25519 before np.load is reached.
    with tempfile.TemporaryDirectory() as td:
        path = Path(td) / "tampered.npz"
        payload = bytearray(REP.read_bytes())
        payload[len(payload) // 2] ^= 1
        path.write_bytes(payload)
        try:
            runtime.load_release(path, REP.with_suffix(REP.suffix + ".sig"), PUB, FP)
        except runtime.ReleaseError as exc:
            if "signature" not in str(exc):
                raise
            cases.append({"case": "tampered_release_bytes", "result": "rejected before parse"})
        else:
            raise RuntimeError("tampered release accepted")

    # A different key is rejected by the out-of-band pinned fingerprint.
    with tempfile.TemporaryDirectory() as td:
        wrong = Path(td) / "wrong.raw"
        wrong.write_bytes(Ed25519PrivateKey.generate().public_key().public_bytes_raw())
        try:
            runtime.load_release(REP, REP.with_suffix(REP.suffix + ".sig"), wrong, FP)
        except runtime.ReleaseError as exc:
            if "fingerprint" not in str(exc):
                raise
            cases.append({"case": "wrong_trust_anchor", "result": "rejected"})
        else:
            raise RuntimeError("wrong trust anchor accepted")


    # A correctly signed ZIP with duplicate member names is ambiguous to many
    # archive readers and must fail before NumPy array parsing.
    with tempfile.TemporaryDirectory() as td:
        path = Path(td) / "duplicate-member.npz"
        with zipfile.ZipFile(REP, "r") as source, zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as target:
            for info in source.infolist():
                target.writestr(info.filename, source.read(info.filename))
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", UserWarning)
                target.writestr("schema_version.npy", source.read("schema_version.npy"))
        sig = path.with_suffix(path.suffix + ".sig")
        priv = Ed25519PrivateKey.from_private_bytes(TEST_SEED)
        sig.write_bytes(priv.sign(path.read_bytes()))
        try:
            runtime.load_release(path, sig, PUB, FP)
        except runtime.ReleaseError as exc:
            if "duplicate archive members" not in str(exc):
                raise
            cases.append({"case": "resigned_duplicate_archive_member", "result": "rejected before array parse"})
        else:
            raise RuntimeError("re-signed duplicate-member archive accepted")

    # Even correctly signed content must pass exact mesh and privacy semantics.
    def bad_mesh(payload):
        payload["triangles"][0] = payload["triangles"][1]

    td, path, sig = resign_mutation(REP, bad_mesh)
    try:
        try:
            runtime.load_release(path, sig, PUB, FP)
        except runtime.ReleaseError:
            cases.append({"case": "resigned_malformed_mesh", "result": "rejected by exact mesh audit"})
        else:
            raise RuntimeError("resigned malformed mesh accepted")
    finally:
        td.cleanup()

    def bad_privacy(payload):
        counts = payload["probability_counts"]
        amount = int(counts[0, 1])
        counts[0, 0] += amount
        counts[0, 1] = 0

    td, path, sig = resign_mutation(REP, bad_privacy)
    try:
        try:
            runtime.load_release(path, sig, PUB, FP)
        except runtime.ReleaseError:
            cases.append({"case": "resigned_privacy_invalid", "result": "rejected by exact cone/support audit"})
        else:
            raise RuntimeError("resigned privacy-invalid release accepted")
    finally:
        td.cleanup()

    # Signed-but-ambiguous geometry is also rejected: unused vertices and
    # duplicate exact coordinates cannot hide outside the represented complex.
    def unused_vertex(payload):
        payload["vertices"] = np.vstack((payload["vertices"], [[7.0, 7.0]]))
        payload["probability_counts"] = np.vstack(
            (payload["probability_counts"], payload["probability_counts"][0])
        )

    td, path, sig = resign_mutation(REP, unused_vertex)
    try:
        try:
            runtime.load_release(path, sig, PUB, FP)
        except runtime.ReleaseError as exc:
            if "unused" not in str(exc):
                raise
            cases.append({"case": "resigned_unused_vertex", "result": "rejected by exact mesh audit"})
        else:
            raise RuntimeError("resigned unused-vertex release accepted")
    finally:
        td.cleanup()

    def duplicate_vertex(payload):
        payload["vertices"] = np.vstack((payload["vertices"], payload["vertices"][0]))
        payload["probability_counts"] = np.vstack(
            (payload["probability_counts"], payload["probability_counts"][0])
        )

    td, path, sig = resign_mutation(REP, duplicate_vertex)
    try:
        try:
            runtime.load_release(path, sig, PUB, FP)
        except runtime.ReleaseError as exc:
            if "duplicate" not in str(exc):
                raise
            cases.append({"case": "resigned_duplicate_vertex", "result": "rejected by exact mesh audit"})
        else:
            raise RuntimeError("resigned duplicate-vertex release accepted")
    finally:
        td.cleanup()

    def exact_query_fixture(rel: runtime.ExactRelease) -> tuple[int, int]:
        points = [tuple(map(float, p)) for p in rel.vertices_float]
        edges = sorted({
            tuple(sorted((int(i), int(j))))
            for tri in rel.triangles
            for i, j in ((tri[0], tri[1]), (tri[1], tri[2]), (tri[2], tri[0]))
        })
        points += [
            (float((rel.vertices[i][0] + rel.vertices[j][0]) / 2),
             float((rel.vertices[i][1] + rel.vertices[j][1]) / 2))
            for i, j in edges
        ]
        for x, y in points:
            p = rel.probabilities(x, y)
            if any(v < 0 for v in p) or sum(p, Fraction(0)) != 1:
                raise RuntimeError("exact query fixture failed")
        return len(points), len(edges)

    rep_queries, rep_edges = exact_query_fixture(rep)
    city_queries, city_edges = exact_query_fixture(city)
    cases.append({"case": "exact_vertex_edge_queries", "result": f"{rep_queries + city_queries} normalized"})

    # Exercise the release sampler's exact threshold intervals directly.
    x, y = 2.25, 3.75
    nums, total = rep.exact_sampling_counts(x, y)
    start = 0
    observed = []
    for col, n in enumerate(nums):
        if n:
            observed.append(rep.sample(x, y, randbelow=lambda _total, r=start: r))
        start += n
    if start != total:
        raise RuntimeError("sampler intervals do not partition the exact denominator")
    cases.append({"case": "exact_sampler_intervals", "result": f"{len(observed)} nonempty intervals"})

    rng = np.random.default_rng(20270805)
    worst = 0.0
    for x, y in rng.uniform(0.0, 6.0, size=(1000, 2)):
        exact = np.asarray([float(p) for p in rep.probabilities(float(x), float(y))])
        fast = rep.probabilities_float(float(x), float(y))
        worst = max(worst, float(np.max(np.abs(exact - fast))))
    if worst > 3e-16:
        raise RuntimeError("floating differential regression exceeded threshold")
    cases.append({"case": "independent_float_differential_1000", "result": f"max abs {worst:.3e}"})

    bench = pd.read_csv(RESULTS / "revision_exact_runtime_benchmark.csv").iloc[0].to_dict()
    summary = {
        "schema": "cfem-release-v3-validation-v1",
        "release_count": len(release_rows),
        "p1_release_count": sum(r["metric_p"] == 1 for r in release_rows),
        "p2_release_count": sum(r["metric_p"] == 2 for r in release_rows),
        "maximum_exact_audit_ratio": max(float(r["audit_ratio"]) for r in release_rows),
        "manhattan_k64_release_sha256": city.sha256,
        "manhattan_k64_outputs": len(city.output_ids),
        "manhattan_k64_triangles": len(city.triangles),
        "representative_exact_vertex_edge_queries": rep_queries,
        "manhattan_exact_vertex_edge_queries": city_queries,
        "cases": cases,
        "benchmark": bench,
        "release_audits": release_rows,
        "status": "PASS",
    }
    path = RESULTS / "revision_exact_runtime_validation.json"
    path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
