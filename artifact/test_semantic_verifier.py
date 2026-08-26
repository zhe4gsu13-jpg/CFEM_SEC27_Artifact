#!/usr/bin/env python3
"""Adversarial regression tests for the standalone v2 semantic verifier.

The suite exercises both represented-field privacy and the fail-closed parser /
deployment contract.  Every rejection is checked through ``verify_many`` so a
malformed file is reported as an invalid result rather than crashing a batch.
"""
from __future__ import annotations

import argparse
import json
import math
import tempfile
from pathlib import Path
from typing import Callable

import numpy as np

from mechanism_format import build_payload, save_payload
import semantic_verifier as verifier


def regular_mesh(n: int = 6, length: float = 6.0) -> tuple[np.ndarray, np.ndarray]:
    xs = np.linspace(0.0, length, n + 1)
    ys = np.linspace(0.0, length, n + 1)
    vertices = np.array([(x, y) for y in ys for x in xs], dtype=np.float64)
    idx = lambda ix, iy: iy * (n + 1) + ix
    triangles: list[tuple[int, int, int]] = []
    for iy in range(n):
        for ix in range(n):
            bl, br = idx(ix, iy), idx(ix + 1, iy)
            tl, tr = idx(ix, iy + 1), idx(ix + 1, iy + 1)
            triangles.extend(((bl, br, tr), (bl, tr, tl)))
    return vertices, np.asarray(triangles, dtype=np.int64)


def two_active(q: np.ndarray) -> np.ndarray:
    z = np.zeros((len(q), 16), dtype=np.float64)
    z[:, 0] = q
    z[:, 1] = 1.0 - q
    return z


def payload_for(
    z: np.ndarray,
    vertices: np.ndarray,
    triangles: np.ndarray,
    *,
    epsilon: float = 0.8,
    method: str = "Verifier-Test",
) -> dict[str, np.ndarray]:
    return build_payload(
        z,
        representation="p1-simplicial",
        benchmark="grid",
        method=method,
        metric_p=2.0,
        epsilon=epsilon,
        vertices=vertices,
        triangles=triangles,
        locator_triangles=triangles.copy(),
    )


def update_metadata(payload: dict[str, np.ndarray], **updates: object) -> None:
    metadata = json.loads(str(np.asarray(payload["metadata"]).item()))
    metadata.update(updates)
    payload["metadata"] = np.array(
        json.dumps(metadata, sort_keys=True, separators=(",", ":"))
    )


def write(path: Path, payload: dict[str, np.ndarray]) -> None:
    save_payload(path, payload)


def verify(path: Path) -> verifier.VerificationResult:
    return verifier.verify_many(
        [path], recompute_headline_utility=False
    )[0]


def expect_rejected(
    path: Path,
    *,
    status: str | None = None,
    detail_contains: str | None = None,
) -> verifier.VerificationResult:
    result = verify(path)
    assert not result.valid, f"{path.name} unexpectedly passed"
    if status is not None:
        assert result.status == status, (result.status, result.witness)
    if detail_contains is not None:
        assert detail_contains.lower() in str(result.witness.get("detail", "")).lower(), result.witness
    return result


def run_tests(verbose: bool = True) -> dict[str, str]:
    vertices, triangles = regular_mesh()
    q = 0.1 + 0.08 * vertices[:, 0]
    control = two_active(q)
    outcomes: dict[str, str] = {}

    with tempfile.TemporaryDirectory(prefix="cfem-v2-verifier-tests-") as tmp:
        root = Path(tmp)

        # 1. Sound control: exact represented epsilon is 0.8.
        path = root / "valid-control.npz"
        write(path, payload_for(control, vertices, triangles))
        result = verify(path)
        assert result.valid and result.status == "pass"
        assert math.isclose(result.epsilon_audit, 0.8, rel_tol=2e-12, abs_tol=2e-12)
        assert result.locator_probe_count > 289 and result.locator_failures == 0
        outcomes["valid-control"] = "pass"

        # 2. Exactly zero columns are valid inactive outputs.
        result = verify(path)
        assert result.valid and result.active_outputs == 2 and result.outputs == 16
        outcomes["exact-zero-inactive"] = "pass"

        # 3. Tiny positive support is distinct from zero.  It fails at the
        # declared floor and, with a declared zero floor, has epsilon 166.5.
        tiny = 1e-16 + ((1e-13 - 1e-16) / 6.0) * vertices[:, 0]
        tiny_payload = payload_for(two_active(tiny), vertices, triangles)
        path_floor = root / "tiny-positive-floor.npz"
        write(path_floor, tiny_payload)
        floor_result = expect_rejected(path_floor, status="below-numerical-floor")
        assert math.isinf(floor_result.epsilon_audit)

        exact_payload = payload_for(two_active(tiny), vertices, triangles)
        exact_payload["numerical_floor"] = np.asarray(0.0, dtype=np.float64)
        update_metadata(exact_payload, numerical_floor=0.0)
        path_exact = root / "tiny-positive-exact.npz"
        write(path_exact, exact_payload)
        exact_result = expect_rejected(path_exact, status="privacy")
        assert math.isclose(exact_result.epsilon_audit, 166.5, rel_tol=2e-12, abs_tol=2e-12)
        outcomes["tiny-positive-high-gradient"] = "rejected"

        # 4. Partial support is an infinite privacy witness.
        partial = q.copy()
        partial[0] = 0.0
        path = root / "partial-support.npz"
        write(path, payload_for(two_active(partial), vertices, triangles))
        result = expect_rejected(path, status="support-mismatch")
        assert math.isinf(result.epsilon_audit)
        outcomes["partial-support"] = "rejected"

        # 5. Gradients are reconstructed from serialized geometry, not an
        # assumed regular grid.
        warped = vertices.copy()
        warped[:, 0] = 6.0 * np.power(warped[:, 0] / 6.0, 1.02)
        path = root / "warped-geometry.npz"
        write(path, payload_for(control, warped, triangles))
        result = expect_rejected(path, status="privacy")
        assert result.epsilon_audit > 0.829
        outcomes["serialized-geometry-warp"] = "rejected"

        # 6. A constant positive value below the floor is not inactive.
        constant_tiny = np.full(len(vertices), 0.5e-15)
        path = root / "constant-below-floor.npz"
        write(path, payload_for(two_active(constant_tiny), vertices, triangles))
        expect_rejected(path, status="below-numerical-floor")
        outcomes["constant-below-floor"] = "rejected"

        # 7. Complex arrays are rejected before any real-valued conversion.
        payload = payload_for(control, vertices, triangles)
        payload["z"] = payload["z"].astype(np.complex128) + 1e-6j
        path = root / "complex-z.npz"
        write(path, payload)
        expect_rejected(path, status="exception", detail_contains="complex dtype")
        outcomes["complex-dtype"] = "rejected"

        # 8. A filename cannot supply a missing benchmark or any other field.
        payload = payload_for(control, vertices, triangles)
        del payload["benchmark"]
        path = root / "grid_p2_eps0.8_filename-cannot-repair.npz"
        write(path, payload)
        expect_rejected(path, status="exception", detail_contains="missing")
        outcomes["missing-required-field"] = "rejected"

        # 9. Unknown fields are fail-closed rather than ignored.
        payload = payload_for(control, vertices, triangles)
        payload["optimizer_state"] = np.arange(4, dtype=np.float64)
        path = root / "unknown-field.npz"
        write(path, payload)
        expect_rejected(path, status="exception", detail_contains="unknown")
        outcomes["unknown-field"] = "rejected"

        # 10. Duplicate metadata must agree with the typed top-level values.
        payload = payload_for(control, vertices, triangles)
        update_metadata(payload, epsilon=0.7)
        path = root / "conflicting-metadata.npz"
        write(path, payload)
        expect_rejected(path, status="exception", detail_contains="conflicting duplicate metadata")
        outcomes["conflicting-metadata"] = "rejected"

        # 11. A file cannot relax verifier policy by declaring a huge tolerance.
        payload = payload_for(control, vertices, triangles)
        payload["row_tolerance"] = np.asarray(1e-4, dtype=np.float64)
        update_metadata(payload, row_tolerance=1e-4)
        path = root / "oversized-tolerance.npz"
        write(path, payload)
        expect_rejected(path, status="exception", detail_contains="row_tolerance")
        outcomes["oversized-tolerance"] = "rejected"

        # 12. Sampler identifiers are explicit and unique.
        payload = payload_for(control, vertices, triangles)
        ids = payload["output_ids"].copy()
        ids[1] = ids[0]
        payload["output_ids"] = ids
        path = root / "duplicate-output-id.npz"
        write(path, payload)
        expect_rejected(path, status="exception", detail_contains="duplicates")
        outcomes["duplicate-output-id"] = "rejected"

        # 13. The probability-column to sampler mapping must be a permutation.
        payload = payload_for(control, vertices, triangles)
        mapping = payload["column_to_sampler"].copy()
        mapping[1] = mapping[0]
        payload["column_to_sampler"] = mapping
        path = root / "invalid-column-map.npz"
        write(path, payload)
        expect_rejected(path, status="exception", detail_contains="permutation")
        outcomes["invalid-column-map"] = "rejected"

        # 14. The declared active mask is checked against exact support.
        payload = payload_for(control, vertices, triangles)
        mask = payload["active_mask"].copy()
        mask[0] = False
        payload["active_mask"] = mask
        path = root / "active-mask-mismatch.npz"
        write(path, payload)
        expect_rejected(path, status="active-mask-mismatch")
        outcomes["active-mask-mismatch"] = "rejected"

        # 15. Certified and deployment triangulations may each be valid yet
        # implement different P1 fields; probability probes must detect this.
        bilinear_q = 0.45 + 0.005 * vertices[:, 0] * vertices[:, 1]
        payload = payload_for(two_active(bilinear_q), vertices, triangles)
        locator = triangles.copy()
        # Flip the diagonal in the lower-left unit cell while preserving a
        # valid conforming rectangular triangulation.
        locator[0] = np.array([0, 1, 7], dtype=np.int64)
        locator[1] = np.array([1, 8, 7], dtype=np.int64)
        payload["locator_triangles"] = locator
        path = root / "locator-triangulation-mismatch.npz"
        write(path, payload)
        result = expect_rejected(path, status="locator-mismatch")
        assert result.locator_failures > 0
        outcomes["deployment-locator-mismatch"] = "rejected"

        # 16. Non-finite numeric values are rejected during typed parsing.
        payload = payload_for(control, vertices, triangles)
        bad_z = payload["z"].copy()
        bad_z[0, 0] = np.nan
        payload["z"] = bad_z
        path = root / "nonfinite-z.npz"
        write(path, payload)
        expect_rejected(path, status="exception", detail_contains="non-finite")
        outcomes["nonfinite-array"] = "rejected"

        # 17. Unsupported floating-point widths are rejected before widening.
        payload = payload_for(control, vertices, triangles)
        payload["z"] = payload["z"].astype(np.float16)
        path = root / "float16-z.npz"
        write(path, payload)
        expect_rejected(path, status="exception", detail_contains="float32 or float64")
        outcomes["unsupported-float16"] = "rejected"

        # 18. Version dispatch is explicit; v1 is not accepted as v2.
        payload = payload_for(control, vertices, triangles)
        payload["schema_version"] = np.array("cfem-mechanism-v1")
        path = root / "wrong-schema.npz"
        write(path, payload)
        expect_rejected(path, status="exception", detail_contains="unsupported schema_version")
        outcomes["wrong-schema-version"] = "rejected"

    if verbose:
        for name, outcome in outcomes.items():
            print(f"PASS {name}: {outcome}")
        print(f"SUMMARY: {len(outcomes)} semantic verifier regression cases passed")
    return outcomes


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args(argv)
    run_tests(verbose=not args.quiet)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
