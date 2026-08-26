#!/usr/bin/env python3
"""Measured mesh-trust-boundary and deployment-locator fault tests."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

import run_evaluation as base
from mesh_verifier import validate_mesh

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
RESULTS.mkdir(exist_ok=True)


def regular_locator(points: np.ndarray):
    return base.point_basis(points, base.PRIMARY_N, triangular=True)


def shifted_locator(points: np.ndarray):
    q = points.copy()
    q[:, 0] = np.clip(q[:, 0] + 0.03, 0.0, base.L)
    return base.point_basis(q, base.PRIMARY_N, triangular=True)


def disconnected_interface(vertices: np.ndarray, triangles: np.ndarray):
    """Duplicate the x=L/2 interface only for triangles to its right."""
    verts = vertices.tolist()
    tri2 = triangles.copy()
    interface = np.where(np.isclose(vertices[:, 0], base.L / 2.0))[0]
    duplicate: dict[int, int] = {}
    for vi in interface:
        duplicate[int(vi)] = len(verts)
        verts.append(vertices[vi].tolist())
    for ti, tri in enumerate(tri2):
        centroid_x = float(vertices[tri, 0].mean())
        if centroid_x > base.L / 2.0:
            tri2[ti] = [duplicate.get(int(v), int(v)) for v in tri]
    return np.asarray(verts, float), tri2


def build_cases(vertices: np.ndarray, triangles: np.ndarray):
    cases: list[tuple[str, np.ndarray, np.ndarray, object, bool]] = []
    cases.append(("valid-regular", vertices.copy(), triangles.copy(), regular_locator, True))

    v = np.vstack([vertices, vertices[0]])
    cases.append(("duplicate-vertex", v, triangles.copy(), None, False))

    t = triangles.copy()
    t[0, 2] = t[0, 1]
    cases.append(("repeated-index-degenerate", vertices.copy(), t, regular_locator, False))

    cases.append(("missing-triangle-gap", vertices.copy(), triangles[1:].copy(), regular_locator, False))
    cases.append(("duplicate-triangle-overlap", vertices.copy(), np.vstack([triangles, triangles[0]]), regular_locator, False))

    vdisc, tdisc = disconnected_interface(vertices, triangles)
    cases.append(("duplicated-interface-disconnected", vdisc, tdisc, None, False))

    cases.append(("deployment-locator-shift", vertices.copy(), triangles.copy(), shifted_locator, False))

    v_nonfinite = np.vstack([vertices, [np.nan, 0.0]])
    cases.append(("nonfinite-unused-vertex", v_nonfinite, triangles.copy(), None, False))

    v_outside = np.vstack([vertices, [100.0, 100.0]])
    cases.append(("unused-outside-domain-vertex", v_outside, triangles.copy(), None, False))

    # The pair is closer than the declared duplicate radius but intentionally
    # straddles the old rounded-bin boundary that previously missed it.
    radius = 1e-9 * max(1.0, base.L)
    a = np.array([2.0 + 0.49 * radius, 2.0])
    b = np.array([2.0 + 0.51 * radius, 2.0])
    v_near = np.vstack([vertices, a, b])
    cases.append(("near-duplicate-cross-bin", v_near, triangles.copy(), None, False))
    return cases


def run(force: bool = False, output: Path | None = None):
    path = output or (RESULTS / "revision_mesh_validation.csv")
    if path.exists() and not force:
        return pd.read_csv(path)
    vertices, triangles, _ = base.regular_mesh(base.PRIMARY_N)
    z = np.load(base.mechanism_path("grid", 2, 0.8, "CFEM"), allow_pickle=False)["z"]

    rows = []
    for label, vv, tt, locator, expected in build_cases(vertices, triangles):
        report = validate_mesh(
            vv,
            tt,
            (0.0, base.L, 0.0, base.L),
            deployment_locator=locator,
            mechanism=z if len(vv) == len(z) else None,
        )
        row = report.to_dict()
        row.update({
            "case": label,
            "expected_valid": expected,
            "detected_as_expected": bool(report.valid == expected),
        })
        rows.append(row)
        print(label, report.valid, report.message)
    df = pd.DataFrame(rows)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    if not bool(df.detected_as_expected.all()):
        raise AssertionError(df.loc[~df.detected_as_expected, ["case", "valid", "expected_valid", "message"]])
    near = df[df["case"] == "near-duplicate-cross-bin"].iloc[0]
    if int(near["duplicate_vertex_pairs"]) < 1:
        raise AssertionError("radius-based duplicate test did not detect the cross-bin pair")
    return df


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--force", action="store_true", help="overwrite the archived CSV")
    parser.add_argument("--output", type=Path, default=None, help="optional output CSV")
    args = parser.parse_args(argv)
    run(force=args.force, output=args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
