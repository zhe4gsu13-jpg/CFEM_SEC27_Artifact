#!/usr/bin/env python3
"""Serializer for the strict CFEM mechanism-v2 deployment contract.

This module is used only by mechanism-generation and migration code.  The
standalone semantic verifier intentionally duplicates and independently checks
the contract rather than importing this serializer.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

SCHEMA_VERSION = "cfem-mechanism-v2"
NUMERICAL_FLOOR = 1e-15
ROW_TOLERANCE = 1e-10
PRIVACY_ATOL = 1e-10
PRIVACY_RTOL = 2e-9
MESH_TOLERANCE = 1e-9
LOCATOR_TOLERANCE = 1e-10

P1_COEFFICIENT_SEMANTICS = "p1-vertex-probabilities-v1"
P1_LOCATOR_SEMANTICS = "barycentric-p1-triangle-list-v1"
PROJECTIVE_COEFFICIENT_SEMANTICS = "orthotope-anchor-probabilities-v1"
PROJECTIVE_LOCATOR_SEMANTICS = "normalized-log-bilinear-grid-v1"


def controlled_output_spec() -> tuple[np.ndarray, np.ndarray]:
    """Return the 16 sampler output IDs and coordinates used by the artifact."""
    coords = np.array(
        [(float(x), float(y)) for y in (0, 2, 4, 6) for x in (0, 2, 4, 6)],
        dtype=np.float64,
    )
    ids = np.array([f"report-{i:02d}" for i in range(len(coords))], dtype="U16")
    return ids, coords


def _metadata(
    *,
    representation: str,
    benchmark: str,
    method: str,
    metric_p: float,
    epsilon: float,
    coefficient_semantics: str,
    locator_semantics: str,
    output_count: int,
) -> dict[str, Any]:
    return {
        "schema_version": SCHEMA_VERSION,
        "representation": representation,
        "benchmark": benchmark,
        "method": method,
        "metric_p": float(metric_p),
        "epsilon": float(epsilon),
        "coefficient_semantics": coefficient_semantics,
        "locator_semantics": locator_semantics,
        "output_count": int(output_count),
        "numerical_floor": NUMERICAL_FLOOR,
        "row_tolerance": ROW_TOLERANCE,
        "privacy_atol": PRIVACY_ATOL,
        "privacy_rtol": PRIVACY_RTOL,
        "mesh_tolerance": MESH_TOLERANCE,
        "locator_tolerance": LOCATOR_TOLERANCE,
    }


def build_payload(
    z: np.ndarray,
    *,
    representation: str,
    benchmark: str,
    method: str,
    metric_p: float,
    epsilon: float,
    vertices: np.ndarray,
    triangles: np.ndarray | None = None,
    locator_triangles: np.ndarray | None = None,
    active_mask: np.ndarray | None = None,
    domain: tuple[float, float, float, float] = (0.0, 6.0, 0.0, 6.0),
) -> dict[str, np.ndarray]:
    """Build a canonical v2 payload for a controlled-evaluation mechanism."""
    z = np.asarray(z, dtype=np.float64)
    vertices = np.asarray(vertices, dtype=np.float64)
    if z.ndim != 2:
        raise ValueError("z must be rank 2")
    if vertices.ndim != 2 or vertices.shape[1] != 2 or len(vertices) != len(z):
        raise ValueError("vertices must have shape (z_rows, 2)")

    output_ids, output_coords = controlled_output_spec()
    if z.shape[1] != len(output_ids):
        raise ValueError(
            f"controlled serializer expects {len(output_ids)} outputs, got {z.shape[1]}"
        )

    if active_mask is None:
        active_mask = np.any(z != 0.0, axis=0)
    active_mask = np.asarray(active_mask, dtype=np.bool_)
    if active_mask.shape != (z.shape[1],):
        raise ValueError("active_mask has the wrong shape")

    if representation == "p1-simplicial":
        if triangles is None:
            raise ValueError("p1-simplicial requires triangles")
        triangles = np.asarray(triangles, dtype=np.int64)
        if locator_triangles is None:
            locator_triangles = triangles
        locator_triangles = np.asarray(locator_triangles, dtype=np.int64)
        coefficient_semantics = P1_COEFFICIENT_SEMANTICS
        locator_semantics = P1_LOCATOR_SEMANTICS
    elif representation == "projective-orthotope":
        if triangles is not None or locator_triangles is not None:
            raise ValueError("projective-orthotope does not serialize triangles")
        coefficient_semantics = PROJECTIVE_COEFFICIENT_SEMANTICS
        locator_semantics = PROJECTIVE_LOCATOR_SEMANTICS
    else:
        raise ValueError(f"unsupported representation: {representation}")

    metadata = _metadata(
        representation=representation,
        benchmark=benchmark,
        method=method,
        metric_p=float(metric_p),
        epsilon=float(epsilon),
        coefficient_semantics=coefficient_semantics,
        locator_semantics=locator_semantics,
        output_count=z.shape[1],
    )

    payload: dict[str, np.ndarray] = {
        "schema_version": np.array(SCHEMA_VERSION),
        "representation": np.array(representation),
        "benchmark": np.array(str(benchmark)),
        "method": np.array(str(method)),
        "metric_p": np.asarray(float(metric_p), dtype=np.float64),
        "epsilon": np.asarray(float(epsilon), dtype=np.float64),
        "domain": np.asarray(domain, dtype=np.float64),
        "z": z,
        "vertices": vertices,
        "output_ids": output_ids,
        "output_coords": output_coords,
        "column_to_sampler": np.arange(z.shape[1], dtype=np.int64),
        "active_mask": active_mask,
        "numerical_floor": np.asarray(NUMERICAL_FLOOR, dtype=np.float64),
        "row_tolerance": np.asarray(ROW_TOLERANCE, dtype=np.float64),
        "privacy_atol": np.asarray(PRIVACY_ATOL, dtype=np.float64),
        "privacy_rtol": np.asarray(PRIVACY_RTOL, dtype=np.float64),
        "mesh_tolerance": np.asarray(MESH_TOLERANCE, dtype=np.float64),
        "locator_tolerance": np.asarray(LOCATOR_TOLERANCE, dtype=np.float64),
        "coefficient_semantics": np.array(coefficient_semantics),
        "locator_semantics": np.array(locator_semantics),
        "metadata": np.array(json.dumps(metadata, sort_keys=True, separators=(",", ":"))),
    }

    if representation == "p1-simplicial":
        payload["triangles"] = triangles
        payload["locator_triangles"] = locator_triangles
    else:
        xs = np.unique(vertices[:, 0])
        ys = np.unique(vertices[:, 1])
        if len(xs) * len(ys) != len(vertices):
            raise ValueError("projective vertices must form a complete tensor grid")
        payload["grid_shape"] = np.asarray([len(xs), len(ys)], dtype=np.int64)
    return payload


def save_payload(path: Path, payload: dict[str, np.ndarray]) -> None:
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp.npz")
    np.savez_compressed(tmp, **payload)
    tmp.replace(path)
