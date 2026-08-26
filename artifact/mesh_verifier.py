#!/usr/bin/env python3
"""Fail-closed validation of a serialized 2-D conforming triangular mesh.

The checker is deliberately separate from the optimization pipeline.  It
validates every serialized vertex (including unused vertices), exact index
connectivity, rectangular-domain coverage, positive-area overlap, and optional
agreement with a deployment locator.  Geometric tolerances are used only to
reject or mark ambiguity; they never turn malformed geometry into a pass.
"""
from __future__ import annotations

from collections import Counter, defaultdict, deque
from dataclasses import asdict, dataclass
from typing import Callable
import math

import numpy as np
from shapely.geometry import Polygon
from shapely.ops import unary_union
from shapely.strtree import STRtree


@dataclass
class MeshValidationReport:
    valid: bool
    vertices: int
    triangles: int
    nonfinite_vertices: int
    unused_vertices: int
    outside_domain_vertices: int
    duplicate_vertex_pairs: int
    invalid_index_triangles: int
    repeated_index_triangles: int
    degenerate_triangles: int
    inverted_triangles: int
    nonmanifold_edges: int
    interior_boundary_edges: int
    connected_components: int
    total_triangle_area: float
    domain_area: float
    area_error: float
    union_area_error: float
    overlap_area: float
    outside_area: float
    locator_probe_count: int
    locator_failures: int
    minimum_angle_deg: float
    maximum_edge_ratio: float
    maximum_affine_condition: float
    message: str

    def to_dict(self):
        return asdict(self)


def _signed_area(vv: np.ndarray) -> float:
    # Explicit determinant avoids np.cross's changing 2-D scalar behavior.
    a = vv[1] - vv[0]
    b = vv[2] - vv[0]
    return 0.5 * float(a[0] * b[1] - a[1] * b[0])


def _triangle_quality(vv: np.ndarray) -> tuple[float, float, float]:
    edges = np.array([
        np.linalg.norm(vv[1] - vv[0]),
        np.linalg.norm(vv[2] - vv[1]),
        np.linalg.norm(vv[0] - vv[2]),
    ], dtype=float)
    if not np.all(np.isfinite(edges)) or np.min(edges) <= 0:
        return 0.0, math.inf, math.inf
    a, b, c = edges
    angles = [
        math.acos(float(np.clip((a*a + c*c - b*b) / (2*a*c), -1.0, 1.0))),
        math.acos(float(np.clip((a*a + b*b - c*c) / (2*a*b), -1.0, 1.0))),
        math.acos(float(np.clip((b*b + c*c - a*a) / (2*b*c), -1.0, 1.0))),
    ]
    dmat = np.column_stack((vv[1] - vv[0], vv[2] - vv[0]))
    return (
        math.degrees(min(angles)),
        float(np.max(edges) / np.min(edges)),
        float(np.linalg.cond(dmat)),
    )


def barycentric_coordinates(point: np.ndarray, vv: np.ndarray) -> np.ndarray:
    dmat = np.column_stack((vv[1] - vv[0], vv[2] - vv[0]))
    uv = np.linalg.solve(dmat, point - vv[0])
    return np.array([1.0 - uv[0] - uv[1], uv[0], uv[1]], dtype=float)


def independent_locator(
    points: np.ndarray,
    vertices: np.ndarray,
    triangles: np.ndarray,
    tol: float = 2e-10,
):
    """Independent point location used only by validation and utility audit.

    The implementation scans every serialized triangle, but vectorizes across
    probes.  This retains deterministic first-triangle tie breaking while
    avoiding a slow Python point-by-triangle loop.
    """
    points = np.asarray(points, dtype=float)
    vertices = np.asarray(vertices, dtype=float)
    triangles = np.asarray(triangles, dtype=np.int64)
    if points.ndim != 2 or points.shape[1] != 2:
        raise ValueError("points must have shape (N,2)")

    best_score = np.full(len(points), -math.inf, dtype=float)
    best_tri = np.full(len(points), -1, dtype=np.int64)
    best_weights = np.empty((len(points), 3), dtype=float)

    for ti, tri in enumerate(triangles):
        if np.any((tri < 0) | (tri >= len(vertices))) or len(set(map(int, tri))) < 3:
            continue
        vv = vertices[tri]
        if not np.all(np.isfinite(vv)):
            continue
        dmat = np.column_stack((vv[1] - vv[0], vv[2] - vv[0]))
        try:
            inv = np.linalg.inv(dmat)
        except np.linalg.LinAlgError:
            continue
        uv = (points - vv[0]) @ inv.T
        w = np.column_stack((1.0 - uv[:, 0] - uv[:, 1], uv[:, 0], uv[:, 1]))
        score = np.min(w, axis=1)
        improve = (score >= -tol) & (score > best_score)
        if np.any(improve):
            best_score[improve] = score[improve]
            best_tri[improve] = ti
            best_weights[improve] = w[improve]

    missing = np.flatnonzero(best_tri < 0)
    if len(missing):
        raise ValueError(
            f"point {points[int(missing[0])].tolist()} is not covered by any triangle"
        )
    return triangles[best_tri].copy(), best_weights


def _distribution_from_locator(z: np.ndarray, ids: np.ndarray, weights: np.ndarray) -> np.ndarray:
    return np.sum(z[ids] * weights[:, :, None], axis=1)


def _count_duplicate_pairs(vertices: np.ndarray, radius: float) -> int:
    """Count all vertex pairs within radius without tolerance-bin artifacts."""
    if len(vertices) < 2 or not np.all(np.isfinite(vertices)):
        return 0
    radius2 = float(radius * radius)
    count = 0
    # O(V^2), but deterministic and small for the artifact meshes (<= 289 V).
    for i in range(len(vertices) - 1):
        delta = vertices[i + 1:] - vertices[i]
        count += int(np.sum(np.einsum("ij,ij->i", delta, delta) <= radius2))
    return count


def _locator_probes(
    vertices: np.ndarray,
    triangles: np.ndarray,
    domain: tuple[float, float, float, float],
    locator_grid: int,
    locator_atol: float,
) -> np.ndarray:
    """Deterministic interior, boundary, and near-boundary locator probes."""
    xmin, xmax, ymin, ymax = domain
    scale = max(1.0, xmax - xmin, ymax - ymin)
    delta = max(100.0 * locator_atol * scale, 1e-8 * scale)
    raw: list[np.ndarray] = []

    gx = np.linspace(xmin, xmax, locator_grid)
    gy = np.linspace(ymin, ymax, locator_grid)
    raw.extend(np.array((x, y), dtype=float) for y in gy for x in gx)

    finite = np.all(np.isfinite(vertices), axis=1)
    raw.extend(v.copy() for v in vertices[finite])

    edge_count: Counter[tuple[int, int]] = Counter()
    for tri in np.asarray(triangles, dtype=np.int64):
        if np.any((tri < 0) | (tri >= len(vertices))) or len(set(map(int, tri))) < 3:
            continue
        vv = vertices[tri]
        if not np.all(np.isfinite(vv)):
            continue
        raw.append(np.mean(vv, axis=0))
        for a, b in ((tri[0], tri[1]), (tri[1], tri[2]), (tri[2], tri[0])):
            edge_count[tuple(sorted((int(a), int(b))))] += 1

    for (a, b), count in edge_count.items():
        va, vb = vertices[a], vertices[b]
        if not (np.all(np.isfinite(va)) and np.all(np.isfinite(vb))):
            continue
        midpoint = 0.5 * (va + vb)
        raw.append(midpoint)
        if count == 2:
            tangent = vb - va
            length = float(np.linalg.norm(tangent))
            if length > 0.0:
                normal = np.array((-tangent[1], tangent[0]), dtype=float) / length
                for sign in (-1.0, 1.0):
                    point = midpoint + sign * delta * normal
                    if xmin <= point[0] <= xmax and ymin <= point[1] <= ymax:
                        raw.append(point)

    # Explicit near-domain-boundary probes exercise clamping and search logic.
    for x in gx:
        raw.append(np.array((x, min(ymax, ymin + delta)), dtype=float))
        raw.append(np.array((x, max(ymin, ymax - delta)), dtype=float))
    for y in gy:
        raw.append(np.array((min(xmax, xmin + delta), y), dtype=float))
        raw.append(np.array((max(xmin, xmax - delta), y), dtype=float))

    probes: list[np.ndarray] = []
    seen: set[tuple[int, int]] = set()
    quantum = max(locator_atol * scale, np.finfo(float).eps * scale * 16.0)
    for point in raw:
        if not np.all(np.isfinite(point)):
            continue
        if point[0] < xmin or point[0] > xmax or point[1] < ymin or point[1] > ymax:
            continue
        key = tuple(np.rint((point - np.array((xmin, ymin))) / quantum).astype(np.int64))
        if key not in seen:
            seen.add(key)
            probes.append(point)
    return np.asarray(probes, dtype=float)


def validate_mesh(
    vertices: np.ndarray,
    triangles: np.ndarray,
    domain: tuple[float, float, float, float],
    *,
    deployment_locator: Callable[[np.ndarray], tuple[np.ndarray, np.ndarray]] | None = None,
    mechanism: np.ndarray | None = None,
    atol: float = 1e-9,
    locator_atol: float | None = None,
    locator_grid: int = 17,
) -> MeshValidationReport:
    vertices = np.asarray(vertices, dtype=float)
    triangles = np.asarray(triangles)
    if vertices.ndim != 2 or vertices.shape[1] != 2:
        raise ValueError("vertices must have shape (V,2)")
    if triangles.ndim != 2 or triangles.shape[1] != 3:
        raise ValueError("triangles must have shape (T,3)")
    if not np.issubdtype(triangles.dtype, np.integer):
        raise ValueError("triangles must have an integer dtype")
    triangles = triangles.astype(np.int64, copy=False)

    xmin, xmax, ymin, ymax = map(float, domain)
    if not all(map(math.isfinite, (xmin, xmax, ymin, ymax))) or not (xmin < xmax and ymin < ymax):
        raise ValueError("domain must be a finite nonempty rectangle")
    if atol <= 0 or not math.isfinite(atol):
        raise ValueError("atol must be finite and positive")
    if locator_atol is None:
        locator_atol = atol
    if locator_atol <= 0 or not math.isfinite(locator_atol):
        raise ValueError("locator_atol must be finite and positive")
    if locator_grid < 3:
        raise ValueError("locator_grid must be at least 3")

    domain_poly = Polygon([(xmin, ymin), (xmax, ymin), (xmax, ymax), (xmin, ymax)])
    domain_area = float(domain_poly.area)
    scale = max(1.0, xmax - xmin, ymax - ymin)
    geom_tol = atol * scale
    messages: list[str] = []

    finite_vertex_mask = np.all(np.isfinite(vertices), axis=1)
    nonfinite_vertices = int(np.sum(~finite_vertex_mask))
    if nonfinite_vertices:
        messages.append(f"{nonfinite_vertices} non-finite vertex coordinate(s)")

    outside_mask = np.zeros(len(vertices), dtype=bool)
    if np.any(finite_vertex_mask):
        vv = vertices[finite_vertex_mask]
        outside_finite = (
            (vv[:, 0] < xmin - geom_tol) | (vv[:, 0] > xmax + geom_tol) |
            (vv[:, 1] < ymin - geom_tol) | (vv[:, 1] > ymax + geom_tol)
        )
        outside_mask[np.flatnonzero(finite_vertex_mask)] = outside_finite
    outside_domain_vertices = int(np.sum(outside_mask))
    if outside_domain_vertices:
        messages.append(f"{outside_domain_vertices} serialized vertex/vertices lie outside the declared domain")

    duplicate_pairs = _count_duplicate_pairs(vertices, geom_tol)
    if duplicate_pairs:
        messages.append(f"{duplicate_pairs} vertex pair(s) fall within the duplicate tolerance")

    invalid_triangle_mask = np.any((triangles < 0) | (triangles >= len(vertices)), axis=1)
    invalid_idx = int(np.sum(invalid_triangle_mask))
    repeated_triangle_mask = np.array([len(set(map(int, tri))) < 3 for tri in triangles], dtype=bool)
    repeated_idx = int(np.sum(repeated_triangle_mask))

    referenced = np.zeros(len(vertices), dtype=bool)
    for tri in triangles[~invalid_triangle_mask]:
        referenced[tri] = True
    unused_vertices = int(np.sum(~referenced))
    if unused_vertices:
        messages.append(f"{unused_vertices} serialized vertex/vertices are not referenced by any triangle")

    areas: list[float] = []
    polygons: list[Polygon] = []
    degenerate = inverted = 0
    min_angle = math.inf
    max_ratio = 0.0
    max_cond = 0.0
    valid_tri_indices: list[int] = []
    for ti, tri in enumerate(triangles):
        if invalid_triangle_mask[ti] or repeated_triangle_mask[ti]:
            continue
        vv = vertices[tri]
        if not np.all(np.isfinite(vv)):
            degenerate += 1
            continue
        sa = _signed_area(vv)
        if not math.isfinite(sa) or abs(sa) <= atol * scale * scale:
            degenerate += 1
            continue
        if sa < 0:
            inverted += 1
        area = abs(sa)
        poly = Polygon(vv)
        if not poly.is_valid or poly.area <= atol * scale * scale:
            degenerate += 1
            continue
        areas.append(area)
        polygons.append(poly)
        valid_tri_indices.append(ti)
        q_angle, q_ratio, q_cond = _triangle_quality(vv)
        min_angle = min(min_angle, q_angle)
        max_ratio = max(max_ratio, q_ratio)
        max_cond = max(max_cond, q_cond)

    edge_count: Counter[tuple[int, int]] = Counter()
    edge_tris: defaultdict[tuple[int, int], list[int]] = defaultdict(list)
    valid_tri_set = set(valid_tri_indices)
    for ti in valid_tri_indices:
        tri = triangles[ti]
        for a, b in ((tri[0], tri[1]), (tri[1], tri[2]), (tri[2], tri[0])):
            edge = tuple(sorted((int(a), int(b))))
            edge_count[edge] += 1
            edge_tris[edge].append(ti)
    nonmanifold = sum(1 for c in edge_count.values() if c > 2)
    boundary_edges = [e for e, c in edge_count.items() if c == 1]
    interior_boundary = 0
    for a, b in boundary_edges:
        va, vb = vertices[a], vertices[b]
        if not (np.all(np.isfinite(va)) and np.all(np.isfinite(vb))):
            interior_boundary += 1
            continue
        on_side = (
            (abs(va[0] - xmin) <= geom_tol and abs(vb[0] - xmin) <= geom_tol) or
            (abs(va[0] - xmax) <= geom_tol and abs(vb[0] - xmax) <= geom_tol) or
            (abs(va[1] - ymin) <= geom_tol and abs(vb[1] - ymin) <= geom_tol) or
            (abs(va[1] - ymax) <= geom_tol and abs(vb[1] - ymax) <= geom_tol)
        )
        if not on_side:
            interior_boundary += 1

    adjacency: defaultdict[int, set[int]] = defaultdict(set)
    for ts in edge_tris.values():
        if len(ts) == 2:
            a, b = ts
            if a in valid_tri_set and b in valid_tri_set:
                adjacency[a].add(b)
                adjacency[b].add(a)
    components = 0
    unseen = set(valid_tri_indices)
    while unseen:
        components += 1
        root = unseen.pop()
        queue = deque([root])
        while queue:
            u = queue.popleft()
            for v in adjacency[u]:
                if v in unseen:
                    unseen.remove(v)
                    queue.append(v)

    total_area = float(sum(areas))
    area_error = abs(total_area - domain_area)
    if polygons:
        try:
            union = unary_union(polygons)
            union_area = float(union.area)
            union_area_error = abs(union_area - domain_area)
            overlap_area = max(0.0, total_area - union_area)
            outside_area = float(union.difference(domain_poly).area)
        except Exception as exc:  # GEOS must not turn malformed input into a crash/pass.
            union_area_error = math.inf
            overlap_area = math.inf
            outside_area = math.inf
            messages.append(f"geometry-union exception: {exc}")
    else:
        union_area_error = domain_area
        overlap_area = 0.0
        outside_area = 0.0

    if polygons and math.isfinite(overlap_area):
        try:
            tree = STRtree(polygons)
            pair_overlap = 0.0
            for i, poly in enumerate(polygons):
                for j in tree.query(poly):
                    j = int(j)
                    if j <= i:
                        continue
                    inter = poly.intersection(polygons[j])
                    if inter.area > atol * scale * scale:
                        pair_overlap += float(inter.area)
            overlap_area = max(overlap_area, pair_overlap)
        except Exception as exc:
            overlap_area = math.inf
            messages.append(f"overlap-query exception: {exc}")

    locator_failures = 0
    probe_count = 0
    if deployment_locator is not None:
        probes = _locator_probes(
            vertices, triangles, (xmin, xmax, ymin, ymax), locator_grid, locator_atol
        )
        probe_count = len(probes)
        locator_geom_tol = locator_atol * scale
        try:
            ids_ref, w_ref = independent_locator(
                probes, vertices, triangles, tol=max(2.0 * locator_atol, 1e-14)
            )
            ids_dep, w_dep = deployment_locator(probes)
            ids_dep = np.asarray(ids_dep)
            w_dep = np.asarray(w_dep)
            if w_dep.dtype.hasobject or np.issubdtype(w_dep.dtype, np.complexfloating):
                locator_failures = probe_count
            elif not np.issubdtype(ids_dep.dtype, np.integer):
                locator_failures = probe_count
            else:
                ids_dep = ids_dep.astype(np.int64, copy=False)
                w_dep = w_dep.astype(float, copy=False)
                if ids_dep.shape != ids_ref.shape or w_dep.shape != w_ref.shape:
                    locator_failures = probe_count
                elif np.any((ids_dep < 0) | (ids_dep >= len(vertices))) or not np.all(np.isfinite(w_dep)):
                    locator_failures = probe_count
                else:
                    x_ref = np.sum(vertices[ids_ref] * w_ref[:, :, None], axis=1)
                    x_dep = np.sum(vertices[ids_dep] * w_dep[:, :, None], axis=1)
                    bad = np.linalg.norm(x_ref - probes, axis=1) > 20 * locator_geom_tol
                    bad |= np.linalg.norm(x_dep - probes, axis=1) > 20 * locator_geom_tol
                    bad |= np.abs(w_dep.sum(axis=1) - 1.0) > 20 * locator_atol
                    bad |= np.min(w_dep, axis=1) < -20 * locator_atol
                    if mechanism is not None:
                        mechanism = np.asarray(mechanism, dtype=float)
                        pref = _distribution_from_locator(mechanism, ids_ref, w_ref)
                        pdep = _distribution_from_locator(mechanism, ids_dep, w_dep)
                        bad |= np.max(np.abs(pref - pdep), axis=1) > 100 * locator_atol
                    locator_failures = int(np.sum(bad))
        except Exception as exc:
            locator_failures = probe_count
            messages.append(f"locator exception: {exc}")

    thresholds = {
        "area": max(100 * atol * domain_area, 1e-10),
        "overlap": max(100 * atol * domain_area, 1e-10),
    }
    valid = all([
        nonfinite_vertices == 0,
        unused_vertices == 0,
        outside_domain_vertices == 0,
        duplicate_pairs == 0,
        invalid_idx == 0,
        repeated_idx == 0,
        degenerate == 0,
        inverted == 0,
        nonmanifold == 0,
        interior_boundary == 0,
        components == 1,
        area_error <= thresholds["area"],
        union_area_error <= thresholds["area"],
        overlap_area <= thresholds["overlap"],
        outside_area <= thresholds["area"],
        locator_failures == 0,
    ])
    if not valid and not messages:
        messages.append("one or more mesh invariants failed")
    if valid:
        messages.append("all serialized-vertex, geometry, topology, coverage, and locator checks passed")

    return MeshValidationReport(
        valid=bool(valid),
        vertices=len(vertices),
        triangles=len(triangles),
        nonfinite_vertices=nonfinite_vertices,
        unused_vertices=unused_vertices,
        outside_domain_vertices=outside_domain_vertices,
        duplicate_vertex_pairs=int(duplicate_pairs),
        invalid_index_triangles=invalid_idx,
        repeated_index_triangles=repeated_idx,
        degenerate_triangles=degenerate,
        inverted_triangles=inverted,
        nonmanifold_edges=int(nonmanifold),
        interior_boundary_edges=int(interior_boundary),
        connected_components=int(components),
        total_triangle_area=total_area,
        domain_area=domain_area,
        area_error=area_error,
        union_area_error=float(union_area_error),
        overlap_area=float(overlap_area),
        outside_area=float(outside_area),
        locator_probe_count=probe_count,
        locator_failures=locator_failures,
        minimum_angle_deg=float(min_angle if math.isfinite(min_angle) else 0.0),
        maximum_edge_ratio=float(max_ratio),
        maximum_affine_condition=float(max_cond),
        message="; ".join(messages),
    )
