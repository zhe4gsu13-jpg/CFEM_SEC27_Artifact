#!/usr/bin/env python3
"""Strict semantic verifier for serialized CFEM mechanisms.

The verifier does not import optimization, experiment-generation, migration, or
serializer modules.  Certification accepts only ``cfem-mechanism-v2`` files,
requires every security-relevant field to be present in the file, rejects
unknown fields and unsupported dtypes before conversion, and never infers
semantics from filenames or defaults.
"""
from __future__ import annotations

import argparse
import hashlib
import heapq
import json
import math
import time
from dataclasses import asdict, dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Callable, Iterable

import numpy as np

from mesh_verifier import independent_locator, validate_mesh

VERIFIER_VERSION = "2.0.0"
SCHEMA_VERSION = "cfem-mechanism-v2"

P1_COEFFICIENT_SEMANTICS = "p1-vertex-probabilities-v1"
P1_LOCATOR_SEMANTICS = "barycentric-p1-triangle-list-v1"
PROJECTIVE_COEFFICIENT_SEMANTICS = "orthotope-anchor-probabilities-v1"
PROJECTIVE_LOCATOR_SEMANTICS = "normalized-log-bilinear-grid-v1"

FLOAT_DTYPES = {np.dtype("float32"), np.dtype("float64")}
INT_DTYPES = {np.dtype("int32"), np.dtype("int64")}

MAX_NUMERICAL_FLOOR = 1e-12
MAX_ROW_TOLERANCE = 1e-8
MAX_PRIVACY_ATOL = 1e-8
MAX_PRIVACY_RTOL = 1e-7
MAX_MESH_TOLERANCE = 1e-8
MAX_LOCATOR_TOLERANCE = 1e-8

ROOT = Path(__file__).resolve().parent
MECHANISMS = ROOT / "mechanisms"
_LOCATION_CACHE: dict[str, tuple[np.ndarray, np.ndarray]] = {}

COMMON_FIELDS = {
    "schema_version",
    "representation",
    "benchmark",
    "method",
    "metric_p",
    "epsilon",
    "domain",
    "z",
    "vertices",
    "output_ids",
    "output_coords",
    "column_to_sampler",
    "active_mask",
    "numerical_floor",
    "row_tolerance",
    "privacy_atol",
    "privacy_rtol",
    "mesh_tolerance",
    "locator_tolerance",
    "coefficient_semantics",
    "locator_semantics",
    "metadata",
}
P1_FIELDS = COMMON_FIELDS | {"triangles", "locator_triangles"}
PROJECTIVE_FIELDS = COMMON_FIELDS | {"grid_shape"}
METADATA_FIELDS = {
    "schema_version",
    "representation",
    "benchmark",
    "method",
    "metric_p",
    "epsilon",
    "coefficient_semantics",
    "locator_semantics",
    "output_count",
    "numerical_floor",
    "row_tolerance",
    "privacy_atol",
    "privacy_rtol",
    "mesh_tolerance",
    "locator_tolerance",
}


class VerificationError(RuntimeError):
    """Raised when a serialized mechanism violates the v2 contract."""


@dataclass
class Witness:
    kind: str
    output: int | None = None
    triangle: int | None = None
    vertex: int | None = None
    edge: tuple[int, int] | None = None
    axis: int | None = None
    gradient_norm: float | None = None
    minimum_probability: float | None = None
    ratio: float | None = None
    detail: str = ""


@dataclass
class VerificationResult:
    path: str
    sha256: str
    verifier_version: str
    schema_version: str
    representation: str
    benchmark: str
    method: str
    metric_p: float
    epsilon: float
    valid: bool
    status: str
    epsilon_audit: float
    audit_ratio: float
    utility_audit: float
    active_outputs: int
    outputs: int
    vertices: int
    cells: int
    serialized_bytes: int
    row_sum_error: float
    minimum_entry: float
    minimum_positive_entry: float
    numerical_floor: float
    row_tolerance: float
    privacy_atol: float
    privacy_rtol: float
    mesh_tolerance: float
    locator_tolerance: float
    mesh_valid: bool
    locator_probe_count: int
    locator_failures: int
    verification_seconds: float
    witness: dict[str, Any]


@dataclass(frozen=True)
class BenchmarkData:
    points: np.ndarray
    prior: np.ndarray
    distance_to_tasks: np.ndarray
    task_prior: np.ndarray


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _raw(data: np.lib.npyio.NpzFile, key: str) -> np.ndarray:
    if key not in data.files:
        raise VerificationError(f"missing required field: {key}")
    arr = np.asarray(data[key])
    if arr.dtype.hasobject:
        raise VerificationError(f"{key} has an unsupported object dtype")
    if np.issubdtype(arr.dtype, np.complexfloating):
        raise VerificationError(f"{key} has an unsupported complex dtype")
    return arr


def _string_scalar(data: np.lib.npyio.NpzFile, key: str) -> str:
    arr = _raw(data, key)
    if arr.ndim != 0 or arr.dtype.kind != "U":
        raise VerificationError(f"{key} must be a Unicode scalar")
    value = str(arr.item())
    if not value:
        raise VerificationError(f"{key} must not be empty")
    return value


def _float_scalar(data: np.lib.npyio.NpzFile, key: str) -> float:
    arr = _raw(data, key)
    if arr.ndim != 0 or arr.dtype not in FLOAT_DTYPES:
        raise VerificationError(f"{key} must be a float32 or float64 scalar")
    value = float(arr.item())
    if not math.isfinite(value):
        raise VerificationError(f"{key} must be finite")
    return value


def _float_array(
    data: np.lib.npyio.NpzFile,
    key: str,
    *,
    ndim: int,
    shape_tail: tuple[int, ...] | None = None,
) -> np.ndarray:
    arr = _raw(data, key)
    if arr.ndim != ndim or arr.dtype not in FLOAT_DTYPES:
        raise VerificationError(f"{key} must be a rank-{ndim} float32 or float64 array")
    if shape_tail is not None and tuple(arr.shape[-len(shape_tail):]) != shape_tail:
        raise VerificationError(f"{key} has invalid shape {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise VerificationError(f"{key} contains non-finite values")
    return arr.astype(np.float64, copy=False)


def _int_array(
    data: np.lib.npyio.NpzFile,
    key: str,
    *,
    ndim: int,
    shape: tuple[int, ...] | None = None,
    shape_tail: tuple[int, ...] | None = None,
) -> np.ndarray:
    arr = _raw(data, key)
    if arr.ndim != ndim or arr.dtype not in INT_DTYPES:
        raise VerificationError(f"{key} must be a rank-{ndim} int32 or int64 array")
    if shape is not None and tuple(arr.shape) != shape:
        raise VerificationError(f"{key} has invalid shape {arr.shape}; expected {shape}")
    if shape_tail is not None and tuple(arr.shape[-len(shape_tail):]) != shape_tail:
        raise VerificationError(f"{key} has invalid shape {arr.shape}")
    return arr.astype(np.int64, copy=False)


def _bool_array(
    data: np.lib.npyio.NpzFile,
    key: str,
    *,
    shape: tuple[int, ...],
) -> np.ndarray:
    arr = _raw(data, key)
    if arr.dtype != np.dtype("bool") or tuple(arr.shape) != shape:
        raise VerificationError(f"{key} must be a bool array with shape {shape}")
    return arr.astype(np.bool_, copy=False)


def _string_array(
    data: np.lib.npyio.NpzFile,
    key: str,
    *,
    shape: tuple[int, ...],
) -> np.ndarray:
    arr = _raw(data, key)
    if arr.dtype.kind != "U" or tuple(arr.shape) != shape:
        raise VerificationError(f"{key} must be a Unicode array with shape {shape}")
    values = arr.astype(str, copy=False)
    if any((not value) or len(value) > 128 or any(ord(ch) < 32 for ch in value) for value in values):
        raise VerificationError(f"{key} contains an invalid identifier")
    return values


def _metadata(data: np.lib.npyio.NpzFile) -> dict[str, Any]:
    raw = _string_scalar(data, "metadata")
    try:
        obj = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise VerificationError(f"invalid metadata JSON: {exc}") from exc
    if not isinstance(obj, dict):
        raise VerificationError("metadata JSON must be an object")
    unknown = set(obj) - METADATA_FIELDS
    missing = METADATA_FIELDS - set(obj)
    if missing or unknown:
        raise VerificationError(
            f"metadata field mismatch: missing={sorted(missing)}, unknown={sorted(unknown)}"
        )
    return obj


def _check_duplicate_metadata(metadata: dict[str, Any], expected: dict[str, Any]) -> None:
    for key, value in expected.items():
        if key not in metadata:
            raise VerificationError(f"metadata is missing duplicate field {key}")
        other = metadata[key]
        if isinstance(value, float):
            if isinstance(other, bool) or not isinstance(other, (int, float)) or float(other) != value:
                raise VerificationError(f"conflicting duplicate metadata for {key}")
        elif other != value:
            raise VerificationError(f"conflicting duplicate metadata for {key}")


def _validate_tolerances(
    numerical_floor: float,
    row_tolerance: float,
    privacy_atol: float,
    privacy_rtol: float,
    mesh_tolerance: float,
    locator_tolerance: float,
) -> None:
    bounds = (
        ("numerical_floor", numerical_floor, 0.0, MAX_NUMERICAL_FLOOR, True),
        ("row_tolerance", row_tolerance, 0.0, MAX_ROW_TOLERANCE, False),
        ("privacy_atol", privacy_atol, 0.0, MAX_PRIVACY_ATOL, True),
        ("privacy_rtol", privacy_rtol, 0.0, MAX_PRIVACY_RTOL, True),
        ("mesh_tolerance", mesh_tolerance, 0.0, MAX_MESH_TOLERANCE, False),
        ("locator_tolerance", locator_tolerance, 0.0, MAX_LOCATOR_TOLERANCE, False),
    )
    for name, value, lower, upper, lower_inclusive in bounds:
        low_ok = value >= lower if lower_inclusive else value > lower
        if not low_ok or value > upper:
            relation = "[" if lower_inclusive else "("
            raise VerificationError(f"{name} must lie in {relation}{lower:g},{upper:g}]")


def reconstruct_barycentric_gradients(vertices: np.ndarray, triangles: np.ndarray) -> np.ndarray:
    """Return shape (T, dimension, dimension+1) from serialized geometry."""
    if vertices.ndim != 2:
        raise VerificationError("vertices must be rank 2")
    dim = vertices.shape[1]
    if triangles.ndim != 2 or triangles.shape[1] != dim + 1:
        raise VerificationError("triangles do not match the vertex dimension")
    gradients = np.empty((len(triangles), dim, dim + 1), dtype=float)
    basis_gradients = np.column_stack((-np.ones(dim), np.eye(dim)))
    for ti, tri in enumerate(triangles):
        if np.any((tri < 0) | (tri >= len(vertices))):
            raise VerificationError(f"triangle {ti} has an invalid vertex index")
        vv = vertices[tri]
        dmat = np.column_stack(tuple(vv[i] - vv[0] for i in range(1, dim + 1)))
        try:
            gradients[ti] = np.linalg.inv(dmat).T @ basis_gradients
        except np.linalg.LinAlgError as exc:
            raise VerificationError(f"triangle {ti} is singular") from exc
    if not np.all(np.isfinite(gradients)):
        raise VerificationError("reconstructed gradients are non-finite")
    return gradients


def _norm(vec: np.ndarray, metric_p: float) -> float:
    """Dual norm of a gradient when the input metric uses exponent p."""
    if metric_p == 1:
        return float(np.max(np.abs(vec)))
    if metric_p == 2:
        return float(np.linalg.norm(vec, ord=2))
    raise VerificationError(f"unsupported metric exponent {metric_p}")


def _support_witness(
    z: np.ndarray,
    active_mask: np.ndarray,
    numerical_floor: float,
) -> Witness | None:
    observed = np.any(z != 0.0, axis=0)
    if not np.array_equal(observed, active_mask):
        k = int(np.flatnonzero(observed != active_mask)[0])
        return Witness(
            kind="active-mask-mismatch",
            output=k,
            ratio=math.inf,
            detail="declared active_mask conflicts with exact serialized support",
        )
    for k in range(z.shape[1]):
        col = z[:, k]
        if not active_mask[k]:
            if np.any(col != 0.0):
                return Witness(kind="active-mask-mismatch", output=k, ratio=math.inf)
            continue
        zeros = col == 0.0
        if np.any(zeros):
            vi = int(np.flatnonzero(zeros)[0])
            return Witness(
                kind="support-mismatch",
                output=k,
                vertex=vi,
                minimum_probability=0.0,
                ratio=math.inf,
                detail="active output contains an exact zero",
            )
        tiny = (col > 0.0) & (col <= numerical_floor)
        if np.any(tiny):
            vi = int(np.flatnonzero(tiny)[0])
            return Witness(
                kind="below-numerical-floor",
                output=k,
                vertex=vi,
                minimum_probability=float(col[vi]),
                ratio=math.inf,
                detail=f"positive probability is at or below {numerical_floor:.3e}",
            )
    return None


def audit_p1(
    z: np.ndarray,
    vertices: np.ndarray,
    triangles: np.ndarray,
    active_mask: np.ndarray,
    metric_p: float,
    numerical_floor: float,
) -> tuple[float, Witness]:
    support_witness = _support_witness(z, active_mask, numerical_floor)
    if support_witness is not None:
        return math.inf, support_witness

    gradients = reconstruct_barycentric_gradients(vertices, triangles)
    best = 0.0
    witness = Witness(kind="privacy", ratio=0.0, detail="all active local cones checked")
    for k in np.flatnonzero(active_mask):
        for ti, tri in enumerate(triangles):
            values = z[tri, k]
            minimum_index = int(np.argmin(values))
            minimum = float(values[minimum_index])
            if minimum <= numerical_floor:
                return math.inf, Witness(
                    kind="below-numerical-floor",
                    output=int(k),
                    triangle=int(ti),
                    vertex=int(tri[minimum_index]),
                    minimum_probability=minimum,
                    ratio=math.inf,
                )
            grad = gradients[ti] @ values
            grad_norm = _norm(grad, metric_p)
            ratio = grad_norm / minimum
            if not math.isfinite(ratio):
                return math.inf, Witness(
                    kind="non-finite-audit",
                    output=int(k),
                    triangle=int(ti),
                    ratio=math.inf,
                )
            if ratio > best:
                best = ratio
                witness = Witness(
                    kind="privacy",
                    output=int(k),
                    triangle=int(ti),
                    vertex=int(tri[minimum_index]),
                    gradient_norm=grad_norm,
                    minimum_probability=minimum,
                    ratio=ratio,
                )
    return best, witness


def _grid_edges_from_vertices(
    vertices: np.ndarray,
    domain: tuple[float, float, float, float],
    tolerance: float,
) -> tuple[list[tuple[int, int]], list[tuple[int, int]], np.ndarray, np.ndarray]:
    if vertices.ndim != 2 or vertices.shape[1] != 2:
        raise VerificationError("projective vertices must have shape (V,2)")
    xs = np.unique(vertices[:, 0])
    ys = np.unique(vertices[:, 1])
    if len(xs) * len(ys) != len(vertices):
        raise VerificationError("projective vertices are not a complete tensor grid")
    xmin, xmax, ymin, ymax = domain
    if not (
        math.isclose(float(xs[0]), xmin, abs_tol=tolerance)
        and math.isclose(float(xs[-1]), xmax, abs_tol=tolerance)
        and math.isclose(float(ys[0]), ymin, abs_tol=tolerance)
        and math.isclose(float(ys[-1]), ymax, abs_tol=tolerance)
    ):
        raise VerificationError("projective coordinates do not span the declared domain")
    if np.any(np.diff(xs) <= 0.0) or np.any(np.diff(ys) <= 0.0):
        raise VerificationError("projective grid axes are not strictly increasing")
    lookup: dict[tuple[float, float], int] = {}
    for i, (x, y) in enumerate(vertices):
        key = (float(x), float(y))
        if key in lookup:
            raise VerificationError("duplicate projective vertex")
        lookup[key] = i
    horizontal: list[tuple[int, int]] = []
    vertical: list[tuple[int, int]] = []
    for y in ys:
        for j in range(len(xs) - 1):
            horizontal.append((lookup[(float(xs[j]), float(y))], lookup[(float(xs[j + 1]), float(y))]))
    for x in xs:
        for j in range(len(ys) - 1):
            vertical.append((lookup[(float(x), float(ys[j]))], lookup[(float(x), float(ys[j + 1]))]))
    return horizontal, vertical, xs, ys


def audit_projective(
    z: np.ndarray,
    vertices: np.ndarray,
    active_mask: np.ndarray,
    metric_p: float,
    domain: tuple[float, float, float, float],
    numerical_floor: float,
    mesh_tolerance: float,
) -> tuple[float, Witness, np.ndarray, np.ndarray]:
    support_witness = _support_witness(z, active_mask, numerical_floor)
    if support_witness is not None:
        return math.inf, support_witness, np.array([]), np.array([])
    if not np.any(active_mask):
        raise VerificationError("projective mechanism has no active output")

    horizontal, vertical, xs, ys = _grid_edges_from_vertices(vertices, domain, mesh_tolerance)
    logz = np.log(z[:, active_mask])
    beta = np.zeros(2, dtype=float)
    best_witness = Witness(kind="projective-privacy", ratio=0.0)
    for axis, edges in enumerate((horizontal, vertical)):
        for i, j in edges:
            length = float(abs(vertices[j, axis] - vertices[i, axis]))
            if length <= 0.0:
                raise VerificationError("projective edge has nonpositive length")
            slopes = (logz[j] - logz[i]) / length
            osc = float(np.max(slopes) - np.min(slopes))
            if osc > beta[axis]:
                beta[axis] = osc
                best_witness = Witness(
                    kind="projective-privacy",
                    edge=(int(i), int(j)),
                    axis=axis,
                    ratio=osc,
                    detail="edge-slope projective oscillation",
                )
    epsilon_audit = _norm(beta, metric_p)
    best_witness.ratio = epsilon_audit
    best_witness.gradient_norm = float(np.max(beta))
    best_witness.detail = f"axis projective bounds={beta.tolist()}"
    return epsilon_audit, best_witness, xs, ys


def _make_bbox_locator(
    vertices: np.ndarray,
    triangles: np.ndarray,
    tolerance: float,
) -> Callable[[np.ndarray], tuple[np.ndarray, np.ndarray]]:
    """Deployment-style bounding-box locator, independent of brute-force reference."""
    triangles = np.asarray(triangles, dtype=np.int64)
    vv = vertices[triangles]
    lower = np.min(vv, axis=1) - tolerance
    upper = np.max(vv, axis=1) + tolerance
    inv = np.empty((len(triangles), 2, 2), dtype=float)
    for ti, tri_v in enumerate(vv):
        dmat = np.column_stack((tri_v[1] - tri_v[0], tri_v[2] - tri_v[0]))
        try:
            inv[ti] = np.linalg.inv(dmat)
        except np.linalg.LinAlgError as exc:
            raise VerificationError(f"deployment triangle {ti} is singular") from exc

    def locate(points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        points = np.asarray(points, dtype=float)
        ids = np.empty((len(points), 3), dtype=np.int64)
        weights = np.empty((len(points), 3), dtype=float)
        for pi, point in enumerate(points):
            candidate_ids = np.flatnonzero(np.all(point >= lower, axis=1) & np.all(point <= upper, axis=1))
            best: tuple[float, int, np.ndarray] | None = None
            for ti in candidate_ids:
                uv = inv[ti] @ (point - vv[ti, 0])
                w = np.array([1.0 - uv[0] - uv[1], uv[0], uv[1]], dtype=float)
                score = float(np.min(w))
                if score >= -tolerance:
                    candidate = (score, -int(ti), w)
                    if best is None or candidate[:2] > best[:2]:
                        best = candidate
            if best is None:
                raise VerificationError(f"deployment locator did not cover point {point.tolist()}")
            ti = -best[1]
            ids[pi] = triangles[ti]
            weights[pi] = best[2]
        return ids, weights

    return locate


def _rectangular_probes(
    domain: tuple[float, float, float, float],
    vertices: np.ndarray,
    tolerance: float,
) -> np.ndarray:
    xmin, xmax, ymin, ymax = domain
    gx = np.linspace(xmin, xmax, 17)
    gy = np.linspace(ymin, ymax, 17)
    probes = [(float(x), float(y)) for y in gy for x in gx]
    probes.extend((float(x), float(y)) for x, y in vertices)
    delta = max(100.0 * tolerance, 1e-8 * max(xmax - xmin, ymax - ymin, 1.0))
    for t in np.linspace(0.0, 1.0, 17):
        x = xmin + t * (xmax - xmin)
        y = ymin + t * (ymax - ymin)
        probes.extend(
            [
                (x, ymin + delta),
                (x, ymax - delta),
                (xmin + delta, y),
                (xmax - delta, y),
            ]
        )
    arr = np.asarray(probes, dtype=float)
    # Deterministic exact-byte deduplication after clipping to the domain.
    arr[:, 0] = np.clip(arr[:, 0], xmin, xmax)
    arr[:, 1] = np.clip(arr[:, 1], ymin, ymax)
    _, idx = np.unique(arr, axis=0, return_index=True)
    return arr[np.sort(idx)]


def _projective_probabilities_deployment(
    z: np.ndarray,
    vertices: np.ndarray,
    active_mask: np.ndarray,
    points: np.ndarray,
) -> np.ndarray:
    xs = np.unique(vertices[:, 0])
    ys = np.unique(vertices[:, 1])
    lookup = {(float(x), float(y)): i for i, (x, y) in enumerate(vertices)}
    active_indices = np.flatnonzero(active_mask)
    logz = np.log(z[:, active_mask])
    out = np.zeros((len(points), z.shape[1]), dtype=float)
    for pi, point in enumerate(points):
        x, y = map(float, point)
        ix = min(max(int(np.searchsorted(xs, x, side="right") - 1), 0), len(xs) - 2)
        iy = min(max(int(np.searchsorted(ys, y, side="right") - 1), 0), len(ys) - 2)
        x0, x1 = float(xs[ix]), float(xs[ix + 1])
        y0, y1 = float(ys[iy]), float(ys[iy + 1])
        tx = (x - x0) / (x1 - x0)
        ty = (y - y0) / (y1 - y0)
        corners = np.array(
            [lookup[(x0, y0)], lookup[(x1, y0)], lookup[(x0, y1)], lookup[(x1, y1)]],
            dtype=np.int64,
        )
        weights = np.array([(1 - tx) * (1 - ty), tx * (1 - ty), (1 - tx) * ty, tx * ty])
        scores = weights @ logz[corners]
        scores -= float(np.max(scores))
        scores = np.exp(scores)
        scores /= scores.sum()
        out[pi, active_indices] = scores
    return out


def _projective_probabilities_reference(
    z: np.ndarray,
    vertices: np.ndarray,
    active_mask: np.ndarray,
    points: np.ndarray,
    tolerance: float,
) -> np.ndarray:
    xs = np.unique(vertices[:, 0])
    ys = np.unique(vertices[:, 1])
    lookup = {(float(x), float(y)): i for i, (x, y) in enumerate(vertices)}
    active_indices = np.flatnonzero(active_mask)
    logz = np.log(z[:, active_mask])
    out = np.zeros((len(points), z.shape[1]), dtype=float)
    for pi, point in enumerate(points):
        x, y = map(float, point)
        chosen: tuple[int, int] | None = None
        for iy in range(len(ys) - 1):
            for ix in range(len(xs) - 1):
                if (
                    float(xs[ix]) - tolerance <= x <= float(xs[ix + 1]) + tolerance
                    and float(ys[iy]) - tolerance <= y <= float(ys[iy + 1]) + tolerance
                ):
                    chosen = (ix, iy)
                    break
            if chosen is not None:
                break
        if chosen is None:
            raise VerificationError(f"independent projective locator missed {point.tolist()}")
        ix, iy = chosen
        x0, x1 = float(xs[ix]), float(xs[ix + 1])
        y0, y1 = float(ys[iy]), float(ys[iy + 1])
        tx = min(max((x - x0) / (x1 - x0), 0.0), 1.0)
        ty = min(max((y - y0) / (y1 - y0), 0.0), 1.0)
        corners = np.array(
            [lookup[(x0, y0)], lookup[(x1, y0)], lookup[(x0, y1)], lookup[(x1, y1)]],
            dtype=np.int64,
        )
        weights = np.array([(1 - tx) * (1 - ty), tx * (1 - ty), (1 - tx) * ty, tx * ty])
        scores = weights @ logz[corners]
        scores -= float(np.max(scores))
        scores = np.exp(scores)
        scores /= scores.sum()
        out[pi, active_indices] = scores
    return out


# ---------------------------------------------------------------------------
# Independent utility reconstruction for the archived controlled benchmarks.
# ---------------------------------------------------------------------------

def _dijkstra(adjacency: list[list[tuple[int, float]]], source: int) -> np.ndarray:
    dist = np.full(len(adjacency), math.inf, dtype=float)
    dist[source] = 0.0
    heap: list[tuple[float, int]] = [(0.0, source)]
    while heap:
        d, u = heapq.heappop(heap)
        if d != dist[u]:
            continue
        for v, weight in adjacency[u]:
            nd = d + weight
            if nd < dist[v]:
                dist[v] = nd
                heapq.heappush(heap, (nd, v))
    return dist


@lru_cache(maxsize=3)
def _build_benchmark(kind: str) -> BenchmarkData:
    if kind not in {"grid", "corridor", "bridges"}:
        raise VerificationError(f"unsupported benchmark {kind!r}")
    n = 12
    m = n + 1
    length = 6.0
    h = length / n
    points = np.array([(i * h, j * h) for j in range(m) for i in range(m)], dtype=float)
    adjacency: list[list[tuple[int, float]]] = [[] for _ in range(m * m)]
    bridge_rows = {2, m // 2, m - 3}
    river_col = m // 2 - 1

    def add_edge(u: int, v: int, weight: float) -> None:
        adjacency[u].append((v, float(weight)))
        adjacency[v].append((u, float(weight)))

    for j in range(m):
        for i in range(m):
            u = j * m + i
            if i + 1 < m:
                include = not (kind == "bridges" and i == river_col and j not in bridge_rows)
                if include:
                    weight = h
                    if kind == "corridor":
                        weight = h * (0.45 if j in {3, m - 4} else 1.30)
                    if kind == "bridges" and i == river_col:
                        weight = 0.80 * h
                    add_edge(u, u + 1, weight)
            if j + 1 < m:
                weight = h
                if kind == "corridor":
                    weight = h * (0.55 if i in {3, m - 4} else 1.45)
                if kind == "bridges" and i in {river_col, river_col + 1}:
                    weight = 1.15 * h
                add_edge(u, u + m, weight)

    task_pos = (0, 4, 8, 12)
    tasks = np.array([j * m + i for j in task_pos for i in task_pos], dtype=np.int64)
    task_prior = np.ones(len(tasks), dtype=float)
    for q, node in enumerate(tasks):
        x, y = points[node]
        if kind == "corridor":
            task_prior[q] = 1.0 + 3.0 * np.exp(-((y - 1.5) ** 2) / 0.30) + 2.0 * np.exp(-((y - 4.5) ** 2) / 0.30)
        elif kind == "bridges":
            task_prior[q] = 1.0 + 2.0 * (x < 2.0) + 2.0 * (x > 4.0) + 2.0 * np.exp(-((y - 3.0) ** 2) / 0.80)
    task_prior /= task_prior.sum()

    distance_to_tasks = np.empty((len(points), len(tasks)), dtype=float)
    for q_index, q in enumerate(tasks):
        distance_to_tasks[:, q_index] = _dijkstra(adjacency, int(q))

    if kind == "grid":
        centers = ((1.5, 1.5, 1.0), (4.5, 4.5, 1.0), (1.5, 4.5, 0.6))
    elif kind == "corridor":
        centers = ((1.5, 1.5, 1.0), (4.5, 1.5, 1.0), (3.0, 4.5, 0.8))
    else:
        centers = ((1.2, 3.0, 1.0), (4.8, 3.0, 1.0), (3.0, 1.0, 0.5), (3.0, 5.0, 0.5))
    prior = np.full(len(points), 0.15, dtype=float)
    for cx, cy, amp in centers:
        prior += amp * np.exp(-((points[:, 0] - cx) ** 2 + (points[:, 1] - cy) ** 2) / (2 * 0.8**2))
    prior /= prior.sum()
    return BenchmarkData(
        points=points,
        prior=prior,
        distance_to_tasks=distance_to_tasks,
        task_prior=task_prior,
    )


def _p1_probabilities(
    z: np.ndarray,
    vertices: np.ndarray,
    locator_triangles: np.ndarray,
    points: np.ndarray,
    locator_tolerance: float,
) -> np.ndarray:
    h = hashlib.sha256()
    h.update(np.ascontiguousarray(vertices).view(np.uint8))
    h.update(np.ascontiguousarray(locator_triangles).view(np.uint8))
    h.update(np.ascontiguousarray(points).view(np.uint8))
    h.update(np.asarray(locator_tolerance, dtype=np.float64).tobytes())
    key = h.hexdigest()
    if key not in _LOCATION_CACHE:
        locator = _make_bbox_locator(vertices, locator_triangles, locator_tolerance)
        _LOCATION_CACHE[key] = locator(points)
    ids, weights = _LOCATION_CACHE[key]
    return np.sum(z[ids] * weights[:, :, None], axis=1)


def _output_node_indices(points: np.ndarray, output_coords: np.ndarray, tolerance: float) -> np.ndarray:
    indices = np.empty(len(output_coords), dtype=np.int64)
    for i, coord in enumerate(output_coords):
        distance = np.max(np.abs(points - coord), axis=1)
        matches = np.flatnonzero(distance <= tolerance)
        if len(matches) != 1:
            raise VerificationError(
                f"output coordinate {coord.tolist()} matches {len(matches)} controlled graph nodes"
            )
        indices[i] = matches[0]
    return indices


def recompute_utility(
    benchmark: str,
    representation: str,
    z: np.ndarray,
    vertices: np.ndarray,
    locator_triangles: np.ndarray | None,
    active_mask: np.ndarray,
    output_coords: np.ndarray,
    column_to_sampler: np.ndarray,
    locator_tolerance: float,
) -> float:
    data = _build_benchmark(benchmark)
    if representation == "p1-simplicial":
        if locator_triangles is None:
            raise VerificationError("P1 utility audit requires locator_triangles")
        probabilities = _p1_probabilities(
            z, vertices, locator_triangles, data.points, locator_tolerance
        )
    elif representation == "projective-orthotope":
        probabilities = _projective_probabilities_deployment(
            z, vertices, active_mask, data.points
        )
    else:
        raise VerificationError(f"unsupported representation {representation!r}")

    row_error = float(np.max(np.abs(probabilities.sum(axis=1) - 1.0)))
    if row_error > 5e-10 or np.any(probabilities < -1e-12) or not np.all(np.isfinite(probabilities)):
        raise VerificationError(f"deployed probability evaluation failed: row error {row_error:.3e}")

    output_nodes = _output_node_indices(data.points, output_coords, max(locator_tolerance, 1e-12))
    output_distances = data.distance_to_tasks[output_nodes]
    loss_sampler = np.sum(
        data.task_prior[None, None, :]
        * np.abs(data.distance_to_tasks[:, None, :] - output_distances[None, :, :]),
        axis=2,
    )
    loss_columns = loss_sampler[:, column_to_sampler]
    return float(np.sum(data.prior[:, None] * loss_columns * probabilities))


def verify_file(
    path: Path,
    *,
    recompute_headline_utility: bool = True,
) -> VerificationResult:
    start = time.perf_counter()
    path = Path(path)
    if not path.is_file():
        raise VerificationError(f"missing mechanism file: {path}")

    with np.load(path, allow_pickle=False) as data:
        schema_version = _string_scalar(data, "schema_version")
        if schema_version != SCHEMA_VERSION:
            raise VerificationError(
                f"unsupported schema_version {schema_version!r}; expected {SCHEMA_VERSION!r}"
            )
        representation = _string_scalar(data, "representation")
        expected_fields = P1_FIELDS if representation == "p1-simplicial" else PROJECTIVE_FIELDS if representation == "projective-orthotope" else None
        if expected_fields is None:
            raise VerificationError(f"unsupported representation {representation!r}")
        actual_fields = set(data.files)
        missing = expected_fields - actual_fields
        unknown = actual_fields - expected_fields
        if missing or unknown:
            raise VerificationError(
                f"schema field mismatch: missing={sorted(missing)}, unknown={sorted(unknown)}"
            )

        benchmark = _string_scalar(data, "benchmark")
        if benchmark not in {"grid", "corridor", "bridges"}:
            raise VerificationError(f"unsupported benchmark {benchmark!r}")
        method = _string_scalar(data, "method")
        metric_p = _float_scalar(data, "metric_p")
        if metric_p not in {1.0, 2.0}:
            raise VerificationError("metric_p must be 1.0 or 2.0")
        epsilon = _float_scalar(data, "epsilon")
        if epsilon < 0.0:
            raise VerificationError("epsilon must be nonnegative")
        domain_arr = _float_array(data, "domain", ndim=1)
        if domain_arr.shape != (4,):
            raise VerificationError("domain must have shape (4,)")
        domain = tuple(float(v) for v in domain_arr)
        if not (domain[0] < domain[1] and domain[2] < domain[3]):
            raise VerificationError("declared domain is empty")

        numerical_floor = _float_scalar(data, "numerical_floor")
        row_tolerance = _float_scalar(data, "row_tolerance")
        privacy_atol = _float_scalar(data, "privacy_atol")
        privacy_rtol = _float_scalar(data, "privacy_rtol")
        mesh_tolerance = _float_scalar(data, "mesh_tolerance")
        locator_tolerance = _float_scalar(data, "locator_tolerance")
        _validate_tolerances(
            numerical_floor,
            row_tolerance,
            privacy_atol,
            privacy_rtol,
            mesh_tolerance,
            locator_tolerance,
        )

        coefficient_semantics = _string_scalar(data, "coefficient_semantics")
        locator_semantics = _string_scalar(data, "locator_semantics")
        if representation == "p1-simplicial":
            if coefficient_semantics != P1_COEFFICIENT_SEMANTICS:
                raise VerificationError("unsupported P1 coefficient semantics")
            if locator_semantics != P1_LOCATOR_SEMANTICS:
                raise VerificationError("unsupported P1 locator semantics")
        else:
            if coefficient_semantics != PROJECTIVE_COEFFICIENT_SEMANTICS:
                raise VerificationError("unsupported projective coefficient semantics")
            if locator_semantics != PROJECTIVE_LOCATOR_SEMANTICS:
                raise VerificationError("unsupported projective locator semantics")

        z = _float_array(data, "z", ndim=2)
        if z.shape[0] < 3 or z.shape[1] < 1:
            raise VerificationError(f"z has invalid shape {z.shape}")
        vertices = _float_array(data, "vertices", ndim=2, shape_tail=(2,))
        if len(vertices) != z.shape[0]:
            raise VerificationError("z row count does not match serialized vertices")
        output_ids = _string_array(data, "output_ids", shape=(z.shape[1],))
        if len(set(map(str, output_ids))) != len(output_ids):
            raise VerificationError("output_ids contains duplicates")
        output_coords = _float_array(data, "output_coords", ndim=2, shape_tail=(2,))
        if output_coords.shape != (z.shape[1], 2):
            raise VerificationError("output_coords has the wrong shape")
        if np.any(output_coords[:, 0] < domain[0] - mesh_tolerance) or np.any(output_coords[:, 0] > domain[1] + mesh_tolerance) or np.any(output_coords[:, 1] < domain[2] - mesh_tolerance) or np.any(output_coords[:, 1] > domain[3] + mesh_tolerance):
            raise VerificationError("output coordinate lies outside the declared domain")
        if len(np.unique(output_coords, axis=0)) != len(output_coords):
            raise VerificationError("output_coords contains duplicates")
        column_to_sampler = _int_array(
            data, "column_to_sampler", ndim=1, shape=(z.shape[1],)
        )
        if not np.array_equal(np.sort(column_to_sampler), np.arange(z.shape[1], dtype=np.int64)):
            raise VerificationError("column_to_sampler must be a permutation of output indices")
        active_mask = _bool_array(data, "active_mask", shape=(z.shape[1],))

        metadata = _metadata(data)
        _check_duplicate_metadata(
            metadata,
            {
                "schema_version": schema_version,
                "representation": representation,
                "benchmark": benchmark,
                "method": method,
                "metric_p": metric_p,
                "epsilon": epsilon,
                "coefficient_semantics": coefficient_semantics,
                "locator_semantics": locator_semantics,
                "output_count": int(z.shape[1]),
                "numerical_floor": numerical_floor,
                "row_tolerance": row_tolerance,
                "privacy_atol": privacy_atol,
                "privacy_rtol": privacy_rtol,
                "mesh_tolerance": mesh_tolerance,
                "locator_tolerance": locator_tolerance,
            },
        )

        row_error = float(np.max(np.abs(np.sum(z, axis=1) - 1.0)))
        minimum_entry = float(np.min(z))
        positive_entries = z[z > 0.0]
        minimum_positive_entry = float(np.min(positive_entries)) if len(positive_entries) else math.inf

        locator_triangles: np.ndarray | None = None
        locator_probe_count = 0
        locator_failures = 0
        cells = 0
        mesh_valid = False

        if minimum_entry < 0.0:
            witness = Witness(kind="negative-probability", minimum_probability=minimum_entry)
            valid = False
            epsilon_audit = math.inf
            status = "negative-probability"
        elif row_error > row_tolerance:
            witness = Witness(
                kind="normalization",
                ratio=row_error,
                detail=f"row-sum error exceeds declared tolerance {row_tolerance:.3e}",
            )
            valid = False
            epsilon_audit = math.inf
            status = "normalization-failure"
        elif representation == "p1-simplicial":
            triangles = _int_array(data, "triangles", ndim=2, shape_tail=(3,))
            locator_triangles = _int_array(
                data, "locator_triangles", ndim=2, shape_tail=(3,)
            )
            cells = len(triangles)
            deployment_locator = _make_bbox_locator(
                vertices, locator_triangles, locator_tolerance
            )
            locator_mesh_report = validate_mesh(
                vertices,
                locator_triangles,
                domain,
                atol=mesh_tolerance,
                locator_atol=locator_tolerance,
            )
            if not locator_mesh_report.valid:
                witness = Witness(kind="locator-mesh", detail=locator_mesh_report.message)
                valid = False
                epsilon_audit = math.inf
                status = "locator-mesh-failure"
            else:
                mesh_report = validate_mesh(
                    vertices,
                    triangles,
                    domain,
                    deployment_locator=deployment_locator,
                    mechanism=z,
                    atol=mesh_tolerance,
                    locator_atol=locator_tolerance,
                )
                mesh_valid = bool(mesh_report.valid)
                locator_probe_count = int(mesh_report.locator_probe_count)
                locator_failures = int(mesh_report.locator_failures)
                if not mesh_valid:
                    kind = "locator-mismatch" if locator_failures else "mesh"
                    witness = Witness(kind=kind, detail=mesh_report.message)
                    valid = False
                    epsilon_audit = math.inf
                    status = kind
                else:
                    epsilon_audit, witness = audit_p1(
                        z,
                        vertices,
                        triangles,
                        active_mask,
                        metric_p,
                        numerical_floor,
                    )
                    valid = math.isfinite(epsilon_audit) and epsilon_audit <= epsilon * (1.0 + privacy_rtol) + privacy_atol
                    status = "pass" if valid else witness.kind
        else:
            grid_shape = _int_array(data, "grid_shape", ndim=1, shape=(2,))
            epsilon_audit, witness, xs, ys = audit_projective(
                z,
                vertices,
                active_mask,
                metric_p,
                domain,
                numerical_floor,
                mesh_tolerance,
            )
            if tuple(grid_shape.tolist()) != (len(xs), len(ys)):
                raise VerificationError(
                    f"grid_shape {grid_shape.tolist()} conflicts with serialized vertices"
                )
            cells = (len(xs) - 1) * (len(ys) - 1)
            probes = _rectangular_probes(domain, vertices, locator_tolerance)
            deployed = _projective_probabilities_deployment(z, vertices, active_mask, probes)
            reference = _projective_probabilities_reference(
                z, vertices, active_mask, probes, locator_tolerance
            )
            locator_probe_count = len(probes)
            per_probe = np.max(np.abs(deployed - reference), axis=1)
            locator_failures = int(np.sum(per_probe > 100.0 * locator_tolerance))
            mesh_valid = locator_failures == 0
            if locator_failures:
                witness = Witness(
                    kind="locator-mismatch",
                    ratio=float(np.max(per_probe)),
                    detail=f"{locator_failures}/{locator_probe_count} projective locator probes disagree",
                )
                valid = False
                status = "locator-mismatch"
            else:
                valid = math.isfinite(epsilon_audit) and epsilon_audit <= epsilon * (1.0 + privacy_rtol) + privacy_atol
                status = "pass" if valid else witness.kind

        utility_audit = math.nan
        if recompute_headline_utility and valid:
            utility_audit = recompute_utility(
                benchmark,
                representation,
                z,
                vertices,
                locator_triangles,
                active_mask,
                output_coords,
                column_to_sampler,
                locator_tolerance,
            )

    audit_ratio = epsilon_audit / epsilon if epsilon > 0.0 else (0.0 if epsilon_audit == 0.0 else math.inf)
    return VerificationResult(
        path=str(path.relative_to(ROOT) if path.is_relative_to(ROOT) else path),
        sha256=_sha256(path),
        verifier_version=VERIFIER_VERSION,
        schema_version=schema_version,
        representation=representation,
        benchmark=benchmark,
        method=method,
        metric_p=metric_p,
        epsilon=epsilon,
        valid=bool(valid),
        status=status,
        epsilon_audit=float(epsilon_audit),
        audit_ratio=float(audit_ratio),
        utility_audit=float(utility_audit),
        active_outputs=int(np.sum(active_mask)),
        outputs=int(z.shape[1]),
        vertices=int(z.shape[0]),
        cells=int(cells),
        serialized_bytes=int(path.stat().st_size),
        row_sum_error=row_error,
        minimum_entry=minimum_entry,
        minimum_positive_entry=minimum_positive_entry,
        numerical_floor=numerical_floor,
        row_tolerance=row_tolerance,
        privacy_atol=privacy_atol,
        privacy_rtol=privacy_rtol,
        mesh_tolerance=mesh_tolerance,
        locator_tolerance=locator_tolerance,
        mesh_valid=bool(mesh_valid),
        locator_probe_count=locator_probe_count,
        locator_failures=locator_failures,
        verification_seconds=float(time.perf_counter() - start),
        witness=asdict(witness),
    )


def discover_headline_mechanisms() -> list[Path]:
    primary = sorted(MECHANISMS.glob("*_p[12]_eps*_CFEM_n6_m8.npz"))
    exact = sorted(MECHANISMS.glob("*_CFEM-ExactCone-CP_n6.npz"))
    projective = sorted(MECHANISMS.glob("revision_*_p2_eps0.8_AIPO-Projective-Local_n6.npz"))
    if len(primary) != 48:
        raise VerificationError(f"expected 48 primary CFEM files, found {len(primary)}")
    if len(exact) != 13:
        raise VerificationError(f"expected 13 exact-cone files, found {len(exact)}")
    if len(projective) != 3:
        raise VerificationError(f"expected 3 selected projective files, found {len(projective)}")
    return primary + exact + projective


def _exception_result(path: Path, exc: Exception) -> VerificationResult:
    return VerificationResult(
        path=str(path),
        sha256=_sha256(path) if path.is_file() else "",
        verifier_version=VERIFIER_VERSION,
        schema_version="",
        representation="",
        benchmark="",
        method="",
        metric_p=math.nan,
        epsilon=math.nan,
        valid=False,
        status="exception",
        epsilon_audit=math.inf,
        audit_ratio=math.inf,
        utility_audit=math.nan,
        active_outputs=0,
        outputs=0,
        vertices=0,
        cells=0,
        serialized_bytes=int(path.stat().st_size) if path.is_file() else 0,
        row_sum_error=math.inf,
        minimum_entry=math.nan,
        minimum_positive_entry=math.nan,
        numerical_floor=math.nan,
        row_tolerance=math.nan,
        privacy_atol=math.nan,
        privacy_rtol=math.nan,
        mesh_tolerance=math.nan,
        locator_tolerance=math.nan,
        mesh_valid=False,
        locator_probe_count=0,
        locator_failures=0,
        verification_seconds=0.0,
        witness=asdict(Witness(kind="exception", detail=f"{type(exc).__name__}: {exc}")),
    )


def verify_many(paths: Iterable[Path], **kwargs: Any) -> list[VerificationResult]:
    results: list[VerificationResult] = []
    for path in paths:
        path = Path(path)
        try:
            result = verify_file(path, **kwargs)
        except Exception as exc:
            result = _exception_result(path, exc)
        results.append(result)
    return results


def _json_safe(obj: Any) -> Any:
    if isinstance(obj, float) and not math.isfinite(obj):
        if math.isnan(obj):
            return "NaN"
        return "Infinity" if obj > 0 else "-Infinity"
    if isinstance(obj, dict):
        return {k: _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_json_safe(v) for v in obj]
    return obj


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--file", action="append", type=Path, help="verify one file; repeat for multiple files")
    group.add_argument("--all", action="store_true", help="verify all 64 headline mechanisms (default)")
    parser.add_argument("--report", type=Path, default=ROOT / "results" / "semantic_verifier_report.json")
    parser.add_argument("--skip-utility", action="store_true", help="skip controlled-benchmark utility reconstruction")
    args = parser.parse_args(argv)

    paths = args.file if args.file else discover_headline_mechanisms()
    start = time.perf_counter()
    results = verify_many(paths, recompute_headline_utility=not args.skip_utility)
    elapsed = time.perf_counter() - start
    passed = sum(r.valid for r in results)
    valid_results = [r for r in results if r.valid]
    floors = sorted({r.numerical_floor for r in valid_results})
    row_tolerances = sorted({r.row_tolerance for r in valid_results})
    payload = {
        "verifier_version": VERIFIER_VERSION,
        "schema_version": SCHEMA_VERSION,
        "declared_numerical_floors": floors,
        "declared_row_tolerances": row_tolerances,
        "utility_recomputed": not args.skip_utility,
        "files_checked": len(results),
        "files_passed": passed,
        "files_failed": len(results) - passed,
        "total_serialized_bytes": int(sum(r.serialized_bytes for r in results)),
        "elapsed_seconds": float(elapsed),
        "maximum_audit_ratio": float(max((r.audit_ratio for r in valid_results if math.isfinite(r.audit_ratio)), default=math.nan)),
        "minimum_positive_probability": float(min((r.minimum_positive_entry for r in valid_results if math.isfinite(r.minimum_positive_entry)), default=math.nan)),
        "total_locator_probes": int(sum(r.locator_probe_count for r in valid_results)),
        "maximum_locator_failures": int(max((r.locator_failures for r in results), default=0)),
        "results": [asdict(r) for r in results],
    }
    # Compatibility keys consumed by the asset generator.
    if len(floors) == 1:
        payload["numerical_floor"] = floors[0]
    if len(row_tolerances) == 1:
        payload["row_tolerance"] = row_tolerances[0]

    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(_json_safe(payload), indent=2, sort_keys=True) + "\n", encoding="utf-8")

    for result in results:
        ratio = "inf" if not math.isfinite(result.audit_ratio) else f"{result.audit_ratio:.12g}"
        utility = "n/a" if not math.isfinite(result.utility_audit) else f"; utility={result.utility_audit:.12g}"
        print(f"{'PASS' if result.valid else 'FAIL'} {result.path}: {result.status}; ratio={ratio}{utility}")
    print(
        f"SUMMARY: {passed}/{len(results)} files passed; "
        f"elapsed={elapsed:.3f}s; report={args.report}"
    )
    return 0 if passed == len(results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
