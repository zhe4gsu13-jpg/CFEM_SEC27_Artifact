#!/usr/bin/env python3
"""Independent reconstruction of the archived real-boundary CFEM study."""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.sparse.csgraph import dijkstra
from shapely import constrained_delaunay_triangles
from shapely.geometry import Polygon

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
RESULTS = ROOT / "results"
MECH = ROOT / "mechanisms"
OUT = RESULTS / "revision_city_intrinsic_verification.json"
CITIES = ("manhattan", "san_francisco", "washington_dc")


def require(ok: bool, message: str) -> None:
    if not ok:
        raise AssertionError(message)


def areas(v: np.ndarray, t: np.ndarray) -> np.ndarray:
    a = v[t[:, 1]] - v[t[:, 0]]
    b = v[t[:, 2]] - v[t[:, 0]]
    return 0.5 * np.abs(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0])


def orient(v: np.ndarray, t: np.ndarray) -> np.ndarray:
    t = np.asarray(t, dtype=np.int64).copy()
    for i, tri in enumerate(t):
        a, b = v[tri[1]] - v[tri[0]], v[tri[2]] - v[tri[0]]
        if a[0] * b[1] - a[1] * b[0] < 0:
            t[i, 1], t[i, 2] = t[i, 2], t[i, 1]
    return t


def polygon_mesh(poly: Polygon) -> tuple[np.ndarray, np.ndarray]:
    index: dict[tuple[float, float], int] = {}
    vertices: list[tuple[float, float]] = []
    triangles: list[tuple[int, int, int]] = []
    for tri in constrained_delaunay_triangles(poly).geoms:
        ids = []
        for x, y in list(tri.exterior.coords)[:3]:
            key = (round(float(x), 12), round(float(y), 12))
            if key not in index:
                index[key] = len(vertices)
                vertices.append((float(x), float(y)))
            ids.append(index[key])
        triangles.append(tuple(ids))
    v = np.asarray(vertices, dtype=float)
    return v, orient(v, np.asarray(triangles, dtype=np.int64))


def refine_all(v: np.ndarray, t: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    vertices = v.tolist()
    triangles: list[tuple[int, int, int]] = []
    for a, b, c in t:
        m = len(vertices)
        vertices.append(np.mean(v[[a, b, c]], axis=0).tolist())
        triangles.extend(((int(a), int(b), m), (int(b), int(c), m), (int(c), int(a), m)))
    vv = np.asarray(vertices, dtype=float)
    return vv, orient(vv, np.asarray(triangles, dtype=np.int64))


def centroids(v: np.ndarray, t: np.ndarray) -> np.ndarray:
    return np.mean(v[t], axis=1)


def dual_graph(v: np.ndarray, t: np.ndarray) -> sp.csr_matrix:
    c = centroids(v, t)
    edge_map: dict[tuple[int, int], list[int]] = {}
    for ti, tri in enumerate(t):
        for a, b in ((tri[0], tri[1]), (tri[1], tri[2]), (tri[2], tri[0])):
            edge_map.setdefault(tuple(sorted((int(a), int(b)))), []).append(ti)
    rows: list[int] = []
    cols: list[int] = []
    data: list[float] = []
    for touching in edge_map.values():
        if len(touching) == 2:
            i, j = touching
            w = float(np.linalg.norm(c[i] - c[j]))
            rows += [i, j]; cols += [j, i]; data += [w, w]
    graph = sp.csr_matrix((data, (rows, cols)), shape=(len(t), len(t)))
    require(sp.csgraph.connected_components(graph, directed=False, return_labels=False) == 1, "task graph disconnected")
    return graph


def farthest(points: np.ndarray, k: int) -> np.ndarray:
    first = int(np.argmin(np.sum((points - points.mean(axis=0)) ** 2, axis=1)))
    selected = [first]
    nearest = np.linalg.norm(points - points[first], axis=1)
    for _ in range(1, k):
        nxt = int(np.argmax(nearest))
        selected.append(nxt)
        nearest = np.minimum(nearest, np.linalg.norm(points - points[nxt], axis=1))
    return np.asarray(selected, dtype=np.int64)


def benchmark(poly: Polygon, outputs: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    v, t = polygon_mesh(poly)
    v, t = refine_all(v, t)
    v, t = refine_all(v, t)
    points = centroids(v, t)
    a = areas(v, t)
    graph = dual_graph(v, t)
    ids = farthest(points, outputs)
    loss = dijkstra(graph, directed=False, indices=ids).T
    require(bool(np.isfinite(loss).all()), "nonfinite task distance")
    lo = np.quantile(points, 0.20, axis=0)
    hi = np.quantile(points, 0.80, axis=0)
    scale = max(0.8, math.sqrt(poly.area) / 5.0)
    density = 0.25 + 1.6 * np.exp(-np.sum((points - lo) ** 2, axis=1) / (2 * scale**2))
    density += 1.2 * np.exp(-np.sum((points - hi) ** 2, axis=1) / (2 * scale**2))
    prior = a * density
    prior /= prior.sum()
    return points, prior, np.asarray(loss, dtype=float)


def locate(points: np.ndarray, v: np.ndarray, t: np.ndarray, tol: float = 2e-9):
    best = np.full(len(points), -np.inf)
    ids = np.full((len(points), 3), -1, dtype=np.int64)
    weights = np.zeros((len(points), 3), dtype=float)
    for tri in t:
        vv = v[tri]
        inv = np.linalg.inv(np.column_stack((vv[1] - vv[0], vv[2] - vv[0])))
        uv = (points - vv[0]) @ inv.T
        w = np.column_stack((1.0 - uv[:, 0] - uv[:, 1], uv[:, 0], uv[:, 1]))
        score = np.min(w, axis=1)
        mask = (score >= -tol) & (score > best)
        best[mask] = score[mask]
        ids[mask] = tri
        weights[mask] = w[mask]
    require(bool((ids[:, 0] >= 0).all()), "unlocated task point")
    return ids, weights


def gradients(v: np.ndarray, t: np.ndarray) -> np.ndarray:
    g = np.empty((len(t), 2, 3), dtype=float)
    for i, tri in enumerate(t):
        vv = v[tri]
        matrix = np.column_stack((vv[1] - vv[0], vv[2] - vv[0]))
        require(np.linalg.det(matrix) > 0, "non-CCW triangle")
        g[i] = np.linalg.inv(matrix).T @ np.column_stack((-np.ones(2), np.eye(2)))
    return g


def label(strategy: str, level: int) -> str:
    return "base" if strategy == "base" else ("uniform1" if strategy == "uniform" else f"adaptive{level}")


def main() -> None:
    payload = json.loads((DATA / "city_boundaries_projected.json").read_text())
    frame = pd.read_csv(RESULTS / "revision_city_intrinsic_adaptive.csv")
    selected = frame[frame.city.isin(CITIES)].copy()
    require(len(selected) == 20, f"expected 20 city rows, found {len(selected)}")
    cache: dict[tuple[str, int], tuple[Polygon, np.ndarray, np.ndarray, np.ndarray]] = {}
    audits = []
    max_utility_error = max_audit_error = max_area_error = max_row_error = 0.0

    for row in selected.itertuples(index=False):
        key = (str(row.city), int(row.outputs))
        if key not in cache:
            poly = Polygon(np.asarray(payload["cities"][row.city]["exterior_km"], dtype=float))
            require(poly.is_valid and poly.is_simple, f"invalid polygon {row.city}")
            points, prior, loss = benchmark(poly, int(row.outputs))
            cache[key] = (poly, points, prior, loss)
        poly, points, prior, loss = cache[key]
        path = MECH / f"city_{row.city}_{label(row.mesh_strategy, int(row.level))}_K{int(row.outputs)}_intrinsic_l1.npz"
        with np.load(path, allow_pickle=False) as data:
            v = np.asarray(data["vertices"], dtype=float)
            t = np.asarray(data["triangles"], dtype=np.int64)
            z = np.asarray(data["z"], dtype=float)
            epsilon = float(np.asarray(data["epsilon"]).item())
        require(z.shape == (len(v), int(row.outputs)), f"shape {path.name}")
        require(len(v) == int(row.vertices) and len(t) == int(row.triangles), f"size {path.name}")
        require(float(np.min(z)) >= -1e-12, f"negative probability {path.name}")
        row_error = float(np.max(np.abs(z.sum(axis=1) - 1.0)))
        max_row_error = max(max_row_error, row_error)
        require(row_error < 1e-11, f"normalization {path.name}")

        local = z[t]
        local_g = np.einsum("tdr,trk->tdk", gradients(v, t), local)
        mins = np.min(local, axis=1)
        audit = float(np.max(np.max(np.abs(local_g), axis=1) / np.maximum(mins, 1e-300)))
        max_audit_error = max(max_audit_error, abs(audit - float(row.epsilon_audit)))
        require(audit <= epsilon + 2e-10, f"privacy {path.name}")
        require(abs(audit - float(row.epsilon_audit)) < 3e-10, f"audit drift {path.name}")

        ids, w = locate(points, v, t)
        probs = np.sum(z[ids] * w[:, :, None], axis=1)
        utility = float(np.sum(prior[:, None] * loss * probs))
        utility_error = abs(utility - float(row.utility_km))
        max_utility_error = max(max_utility_error, utility_error)
        require(utility_error < 2e-8, f"utility {path.name}")

        area_error = abs(float(np.sum(areas(v, t))) - poly.area)
        max_area_error = max(max_area_error, area_error)
        require(area_error <= 2e-7 * max(1.0, poly.area), f"area {path.name}")
        audits.append({"mechanism": path.name, "audit_ratio": audit / epsilon, "utility_error": utility_error})

    for name in CITIES:
        sub = selected[(selected.city == name) & (selected.outputs == 32)]
        base = float(sub[sub.mesh_strategy == "base"].iloc[0].utility_km)
        adaptive = float(sub[(sub.mesh_strategy == "adaptive") & (sub.level == 2)].iloc[0].utility_km)
        uniform = float(sub[sub.mesh_strategy == "uniform"].iloc[0].utility_km)
        require(adaptive < base and adaptive < uniform, f"adaptive ordering {name}")
    m64 = selected[(selected.city == "manhattan") & (selected.outputs == 64)]
    require(float(m64[(m64.mesh_strategy == "adaptive") & (m64.level == 2)].iloc[0].utility_km)
            < float(m64[m64.mesh_strategy == "uniform"].iloc[0].utility_km), "K64 ordering")

    summary = {
        "schema": "cfem-city-intrinsic-independent-verification-v1",
        "status": "PASS",
        "mechanism_count": len(audits),
        "maximum_utility_error": max_utility_error,
        "maximum_audit_error": max_audit_error,
        "maximum_area_error_km2": max_area_error,
        "maximum_normalization_residual": max_row_error,
        "mechanism_audits": audits,
    }
    OUT.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
