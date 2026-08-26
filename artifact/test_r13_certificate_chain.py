#!/usr/bin/env python3
"""Negative regression tests for the R13 source-to-certificate evidence chain."""
from __future__ import annotations

import tempfile
from fractions import Fraction
from pathlib import Path

import numpy as np

from r13_berlin_source import load_berlin_source
from r13_exact_chain import (
    sha256_file,
    verify_file_sha256,
    verify_outward_alpha_l1,
    verify_semantic_binding,
)
from verify_berlin_aipo_matched import verify_dual

HERE = Path(__file__).resolve().parent
VALID_CERT = HERE / "certificates" / "berlin_matched" / "berlin_26node_l1_eps0.8_exact_dual_v1.npz"
VALID_MECHANISM = HERE / "mechanisms" / "berlin_matched_cfem_8x8_eps0.8_exact_counts.npz"


def expect_rejection(label: str, action) -> None:
    try:
        action()
    except (AssertionError, ValueError) as error:
        print(f"PASS (negative): {label}: {error}")
        return
    raise AssertionError(f"negative test did not reject: {label}")


def cloned_npz(path: Path, **updates: np.ndarray) -> Path:
    temporary = Path(tempfile.mkdtemp(prefix="cfem-r13-negative-")) / path.name
    with np.load(path, allow_pickle=False) as source:
        payload = {key: np.array(source[key], copy=True) for key in source.files}
    payload.update(updates)
    np.savez_compressed(temporary, **payload)
    return temporary


def test_wrong_semantic_dimensions() -> None:
    # This models the original defect: a differently shaped workload hidden
    # under a Berlin 26-node filename.  The verifier must stop before objective
    # or dual replay.
    path = cloned_npz(
        VALID_CERT,
        n_nodes=np.array("59"),
        n_reports=np.array("8"),
    )
    source = load_berlin_source()
    expect_rejection(
        "filename-preserving 59-node/8-report substitution",
        lambda: verify_dual(path, source, Fraction(4, 5)),
    )


def test_substituted_workload_hash() -> None:
    path = cloned_npz(VALID_CERT, source_trips_sha256=np.array("0" * 64))
    source = load_berlin_source()
    expect_rejection(
        "substituted raw-workload hash",
        lambda: verify_dual(path, source, Fraction(4, 5)),
    )


def test_one_ulp_inward_alpha() -> None:
    source = load_berlin_source()
    with np.load(VALID_CERT, allow_pickle=False) as data:
        alpha = np.asarray(data["alpha"], dtype=np.float64).copy()
    alpha[0, 1] = np.nextafter(alpha[0, 1], -np.inf)
    alpha[1, 0] = alpha[0, 1]
    expect_rejection(
        "one-ULP inward privacy coefficient",
        lambda: verify_outward_alpha_l1(source.coords, Fraction(4, 5), alpha),
    )


def test_modified_mechanism_bytes() -> None:
    original_hash = sha256_file(VALID_MECHANISM)
    temporary = Path(tempfile.mkdtemp(prefix="cfem-r13-negative-")) / VALID_MECHANISM.name
    temporary.write_bytes(VALID_MECHANISM.read_bytes() + b"modified")
    expect_rejection(
        "modified mechanism under unchanged expected hash",
        lambda: verify_file_sha256(temporary, original_hash, "deployed mechanism"),
    )


def test_filename_preserving_binding_substitution() -> None:
    entry = {
        "path": str(VALID_MECHANISM.relative_to(HERE)),
        "sha256": sha256_file(VALID_MECHANISM),
    }
    temporary_root = Path(tempfile.mkdtemp(prefix="cfem-r13-negative-"))
    path = temporary_root / entry["path"]
    path.parent.mkdir(parents=True)
    path.write_bytes(VALID_MECHANISM.read_bytes() + b"substitution")
    expect_rejection(
        "filename-preserving semantic-binding substitution",
        lambda: verify_semantic_binding(entry, path, temporary_root, "CFEM mechanism"),
    )


def main() -> None:
    test_wrong_semantic_dimensions()
    test_substituted_workload_hash()
    test_one_ulp_inward_alpha()
    test_modified_mechanism_bytes()
    test_filename_preserving_binding_substitution()
    print("PASS: all R13 certificate-chain negative tests")


if __name__ == "__main__":
    main()
