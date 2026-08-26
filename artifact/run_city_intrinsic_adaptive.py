#!/usr/bin/env python3
"""Real-geometry, intrinsic-metric CFEM with adaptive refinement and lazy cuts.

The privacy domain is a connected polygon and the privacy metric is the
intrinsic path metric induced by l1 length inside that polygon.  The local
P1 constraints are therefore exact LP constraints.  The experiment uses
public-domain U.S. Census county boundaries distributed with Basemap, but
serializes the three transformed/simplified polygons so regeneration does not
require Basemap.

Task loss is shortest-path distance on a fixed fine triangle-adjacency graph.
It is deliberately independent of the privacy mesh, making adaptive and
uniform refinements directly comparable.
"""
from __future__ import annotations

import argparse
import json
import math
import os
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.optimize import linprog
from scipy.sparse.csgraph import dijkstra
from shapely import constrained_delaunay_triangles
from shapely.geometry import Polygon

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
RESULTS = HERE / "results"
MECH = HERE / "mechanisms"
FIGURES = HERE / "figures"
for d in (DATA, RESULTS, MECH, FIGURES):
    d.mkdir(parents=True, exist_ok=True)

BOUNDARY_FILE = DATA / "city_boundaries_projected.json"
CITY_SPECS = {
    "manhattan": ("NY", "New York", 50.0),
    "san_francisco": ("CA", "San Francisco", 50.0),
    "washington_dc": ("DC", "District of Columbia", 50.0),
}
EPSILON = 0.8
OUTPUTS = 64
DESIGN_MARGIN = 1e-4
SEPARATION_TOL = 2e-9


@dataclass
class CityBenchmark:
    name: str
    polygon: Polygon
    points: np.ndarray
    point_area: np.ndarray
    prior: np.ndarray
    loss: np.ndarray
    output_points: np.ndarray
    reference_vertices: np.ndarray
    reference_triangles: np.ndarray


def _extract_boundaries() -> dict:
    """Extract, project, simplify, and serialize three public county polygons."""
    import geopandas as gpd

    shp = Path("/opt/pyvenv/lib/python3.13/site-packages/mpl_toolkits/basemap_data/UScounties.shp")
    if not shp.exists():
        raise FileNotFoundError(
            f"{BOUNDARY_FILE} is absent and Basemap county data were not found at {shp}"
        )
    counties = gpd.read_file(shp)
    payload = {
        "source": "Basemap UScounties shapefile; U.S. Census-derived county geometry",
        "coordinate_units": "kilometres in a local UTM projection, translated to a local origin",
        "cities": {},
    }
    for key, (state, county, simplify_m) in CITY_SPECS.items():
        matches = counties[(counties["STATE"] == state) & (counties["NAME"] == county)]
        if len(matches) != 1:
            raise RuntimeError(f"expected one county record for {key}, found {len(matches)}")
        row = matches.iloc[[0]]
        utm = row.estimate_utm_crs()
        geom = row.to_crs(utm).geometry.iloc[0]
        if geom.geom_type == "MultiPolygon":
            geom = max(geom.geoms, key=lambda p: p.area)
        # The reference runtime accepts one boundary component.  Retain only
        # the selected component's exterior; smaller components and interior
        # rings are intentionally outside this experimental domain.
        geom = geom.simplify(simplify_m, preserve_topology=True)
        coords = np.asarray(geom.exterior.coords[:-1], dtype=float) / 1000.0
        origin = coords.min(axis=0)
        coords -= origin
        poly = Polygon(coords)
        if not poly.is_valid or not poly.is_simple:
            raise RuntimeError(f"invalid extracted polygon for {key}")
        payload["cities"][key] = {
            "state": state,
            "county": county,
            "fips": str(row.iloc[0]["FIPS"]),
            "projected_crs": str(utm),
            "simplification_metres": simplify_m,
            "origin_projected_km": origin.tolist(),
            "exterior_km": coords.tolist(),
            "area_km2": float(poly.area),
        }
    BOUNDARY_FILE.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    return payload


def load_boundaries() -> dict:
    return json.loads(BOUNDARY_FILE.read_text()) if BOUNDARY_FILE.exists() else _extract_boundaries()


def orient_triangles(vertices: np.ndarray, triangles: np.ndarray) -> np.ndarray:
    triangles = np.asarray(triangles, dtype=np.int64).copy()
    for i, tri in enumerate(triangles):
        vv = vertices[tri]
        cross = np.cross(vv[1] - vv[0], vv[2] - vv[0])
        if cross < 0:
            triangles[i, 1], triangles[i, 2] = triangles[i, 2], triangles[i, 1]
    return triangles


def polygon_mesh(poly: Polygon) -> tuple[np.ndarray, np.ndarray]:
    tris = list(constrained_delaunay_triangles(poly).geoms)
    vertex_map: dict[tuple[float, float], int] = {}
    vertices: list[tuple[float, float]] = []
    triangles: list[tuple[int, int, int]] = []
    for t in tris:
        coords = list(t.exterior.coords)[:3]
        inds = []
        for x, y in coords:
            key = (round(float(x), 12), round(float(y), 12))
            if key not in vertex_map:
                vertex_map[key] = len(vertices)
                vertices.append((float(x), float(y)))
            inds.append(vertex_map[key])
        triangles.append(tuple(inds))
    vv = np.asarray(vertices, dtype=float)
    tt = orient_triangles(vv, np.asarray(triangles, dtype=np.int64))
    area = sum(triangle_areas(vv, tt))
    if abs(area - poly.area) > 1e-7 * max(1.0, poly.area):
        raise RuntimeError((area, poly.area))
    return vv, tt


def triangle_areas(vertices: np.ndarray, triangles: np.ndarray) -> np.ndarray:
    vv = vertices[triangles]
    a = vv[:, 1] - vv[:, 0]
    b = vv[:, 2] - vv[:, 0]
    return 0.5 * np.abs(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0])


def gradients(vertices: np.ndarray, triangles: np.ndarray) -> np.ndarray:
    out = np.empty((len(triangles), 2, 3), dtype=float)
    for ti, tri in enumerate(triangles):
        vv = vertices[tri]
        dmat = np.column_stack((vv[1] - vv[0], vv[2] - vv[0]))
        out[ti] = np.linalg.inv(dmat).T @ np.column_stack((-np.ones(2), np.eye(2)))
    return out


def refine_centroids(
    vertices: np.ndarray, triangles: np.ndarray, selected: np.ndarray | list[int] | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """Split each selected triangle into three around a new centroid.

    Shared edges are unchanged, so the refinement is conforming and every
    coarse P1 field embeds exactly by assigning the centroid the average of its
    three old vertex values.
    """
    if selected is None:
        selected_set = set(range(len(triangles)))
    else:
        selected_set = set(map(int, np.asarray(selected).ravel()))
    verts = vertices.tolist()
    out: list[tuple[int, int, int]] = []
    for ti, tri in enumerate(triangles):
        a, b, c = map(int, tri)
        if ti not in selected_set:
            out.append((a, b, c))
            continue
        center = np.mean(vertices[tri], axis=0)
        m = len(verts)
        verts.append(center.tolist())
        out.extend(((a, b, m), (b, c, m), (c, a, m)))
    vv = np.asarray(verts, dtype=float)
    return vv, orient_triangles(vv, np.asarray(out, dtype=np.int64))


def triangle_centroids(vertices: np.ndarray, triangles: np.ndarray) -> np.ndarray:
    return np.mean(vertices[triangles], axis=1)


def triangle_dual_graph(vertices: np.ndarray, triangles: np.ndarray) -> sp.csr_matrix:
    centers = triangle_centroids(vertices, triangles)
    edge_to_tri: dict[tuple[int, int], list[int]] = {}
    for ti, tri in enumerate(triangles):
        for a, b in ((tri[0], tri[1]), (tri[1], tri[2]), (tri[2], tri[0])):
            key = tuple(sorted((int(a), int(b))))
            edge_to_tri.setdefault(key, []).append(ti)
    rows: list[int] = []
    cols: list[int] = []
    data: list[float] = []
    for touching in edge_to_tri.values():
        if len(touching) == 2:
            i, j = touching
            w = float(np.linalg.norm(centers[i] - centers[j]))
            rows.extend((i, j)); cols.extend((j, i)); data.extend((w, w))
    graph = sp.csr_matrix((data, (rows, cols)), shape=(len(triangles), len(triangles)))
    ncomp = sp.csgraph.connected_components(graph, directed=False, return_labels=False)
    if ncomp != 1:
        raise RuntimeError(f"reference dual graph has {ncomp} components")
    return graph


def farthest_point_outputs(points: np.ndarray, k: int) -> np.ndarray:
    if k > len(points):
        raise ValueError((k, len(points)))
    center = points.mean(axis=0)
    first = int(np.argmin(np.sum((points - center) ** 2, axis=1)))
    selected = [first]
    nearest = np.linalg.norm(points - points[first], axis=1)
    for _ in range(1, k):
        # deterministic tie break through argmax's first occurrence
        nxt = int(np.argmax(nearest))
        selected.append(nxt)
        nearest = np.minimum(nearest, np.linalg.norm(points - points[nxt], axis=1))
    return np.asarray(selected, dtype=np.int64)


def build_benchmark(name: str, output_count: int = OUTPUTS) -> CityBenchmark:
    payload = load_boundaries()
    coords = np.asarray(payload["cities"][name]["exterior_km"], dtype=float)
    poly = Polygon(coords)
    base_v, base_t = polygon_mesh(poly)
    # Fixed fine task graph: two all-triangle centroid refinements.
    ref_v, ref_t = refine_centroids(base_v, base_t)
    ref_v, ref_t = refine_centroids(ref_v, ref_t)
    points = triangle_centroids(ref_v, ref_t)
    areas = triangle_areas(ref_v, ref_t)
    graph = triangle_dual_graph(ref_v, ref_t)
    output_ids = farthest_point_outputs(points, output_count)
    distances = dijkstra(graph, directed=False, indices=output_ids).T
    if not np.all(np.isfinite(distances)):
        raise RuntimeError("nonfinite intrinsic task distance")

    # Geometry-real, demand-synthetic deterministic prior.  Hotspots are fixed
    # quantiles rather than fitted to private mobility traces.
    lo = np.quantile(points, 0.20, axis=0)
    hi = np.quantile(points, 0.80, axis=0)
    scale = max(0.8, math.sqrt(poly.area) / 5.0)
    density = 0.25 + 1.6 * np.exp(-np.sum((points - lo) ** 2, axis=1) / (2 * scale**2))
    density += 1.2 * np.exp(-np.sum((points - hi) ** 2, axis=1) / (2 * scale**2))
    prior = areas * density
    prior /= prior.sum()
    return CityBenchmark(
        name=name,
        polygon=poly,
        points=points,
        point_area=areas,
        prior=prior,
        loss=np.asarray(distances, dtype=float),
        output_points=points[output_ids],
        reference_vertices=ref_v,
        reference_triangles=ref_t,
    )


def locate(points: np.ndarray, vertices: np.ndarray, triangles: np.ndarray, tol: float = 2e-9):
    """Deterministic vectorized first-triangle barycentric locator."""
    best = np.full(len(points), -np.inf)
    tri_index = np.full(len(points), -1, dtype=np.int64)
    weights = np.zeros((len(points), 3), dtype=float)
    for ti, tri in enumerate(triangles):
        vv = vertices[tri]
        dmat = np.column_stack((vv[1] - vv[0], vv[2] - vv[0]))
        inv = np.linalg.inv(dmat)
        uv = (points - vv[0]) @ inv.T
        w = np.column_stack((1 - uv[:, 0] - uv[:, 1], uv[:, 0], uv[:, 1]))
        score = np.min(w, axis=1)
        mask = (score >= -tol) & (score > best)
        if np.any(mask):
            best[mask] = score[mask]
            tri_index[mask] = ti
            weights[mask] = w[mask]
    if np.any(tri_index < 0):
        i = int(np.flatnonzero(tri_index < 0)[0])
        raise RuntimeError(f"unlocated point {i}: {points[i]}")
    return triangles[tri_index], weights, tri_index


def objective_coefficients(bench: CityBenchmark, vertices: np.ndarray, triangles: np.ndarray):
    ids, weights, point_tri = locate(bench.points, vertices, triangles)
    c = np.zeros((len(vertices), bench.loss.shape[1]), dtype=float)
    for a in range(3):
        np.add.at(c, ids[:, a], bench.prior[:, None] * weights[:, a, None] * bench.loss)
    return c, ids, weights, point_tri


def normalization_matrix(v: int, k: int) -> sp.csr_matrix:
    rows = np.repeat(np.arange(v, dtype=np.int64), k)
    cols = np.arange(v * k, dtype=np.int64)
    return sp.csr_matrix((np.ones(v * k), (rows, cols)), shape=(v, v * k))


def cut_matrix(
    vertices_count: int,
    outputs: int,
    triangles: np.ndarray,
    grads: np.ndarray,
    cuts: set[tuple[int, int, int, int, int]],
    epsilon: float,
) -> sp.csr_matrix:
    rows: list[int] = []
    cols: list[int] = []
    data: list[float] = []
    for row, (ti, k, dim, sign, r) in enumerate(sorted(cuts)):
        tri = triangles[ti]
        coeff = sign * grads[ti, dim]
        for a, vi in enumerate(tri):
            val = float(coeff[a]) - (epsilon if a == r else 0.0)
            if abs(val) > 1e-15:
                rows.append(row); cols.append(int(vi) * outputs + k); data.append(val)
    return sp.csr_matrix((data, (rows, cols)), shape=(len(cuts), vertices_count * outputs))


def separate_p1(
    z: np.ndarray,
    triangles: np.ndarray,
    grads: np.ndarray,
    epsilon: float,
    tol: float,
):
    added: list[tuple[int, int, int, int, int]] = []
    max_violation = -math.inf
    max_ratio = 0.0
    for ti, tri in enumerate(triangles):
        local = z[tri]
        g = grads[ti] @ local  # (2,K)
        mins = np.min(local, axis=0)
        ratios = np.max(np.abs(g), axis=0) / np.maximum(mins, 1e-300)
        max_ratio = max(max_ratio, float(np.max(ratios)))
        for k in range(z.shape[1]):
            r = int(np.argmin(local[:, k]))
            for dim in range(2):
                for sign in (-1, 1):
                    violation = float(sign * g[dim, k] - epsilon * local[r, k])
                    max_violation = max(max_violation, violation)
                    if violation > tol:
                        added.append((ti, k, dim, sign, r))
    return added, max_violation, max_ratio


def solve_lazy(
    bench: CityBenchmark,
    vertices: np.ndarray,
    triangles: np.ndarray,
    epsilon: float = EPSILON,
    max_iterations: int = 40,
    solver_mode_override: str | None = None,
):
    start = perf_counter()
    grads = gradients(vertices, triangles)
    cmat, ids, weights, point_tri = objective_coefficients(bench, vertices, triangles)
    c = cmat.ravel()
    v, k = cmat.shape
    aeq = normalization_matrix(v, k)
    beq = np.ones(v)
    cuts: set[tuple[int, int, int, int, int]] = set()
    histories = []
    total_assembly = total_solve = 0.0
    res = None
    z = None
    target_eps = epsilon * (1.0 - DESIGN_MARGIN)
    # Repeated master solves are best for moderate K; above that threshold a
    # one-shot sparse exact LP is faster despite retaining all rows.  This
    # crossover is measured rather than hidden, and both paths receive the
    # same independent exact-cone audit below.
    solver_mode = solver_mode_override or ("full" if k >= 48 else "lazy")
    if solver_mode not in {"full", "lazy"}:
        raise ValueError(f"unknown solver mode: {solver_mode}")
    if solver_mode == "full":
        cuts = {
            (ti, out, dim, sign, r)
            for ti in range(len(triangles)) for out in range(k)
            for dim in range(2) for sign in (-1, 1) for r in range(3)
        }
        iteration_range = range(1)
    else:
        iteration_range = range(max_iterations)
    for iteration in iteration_range:
        ta = perf_counter()
        aub = cut_matrix(v, k, triangles, grads, cuts, target_eps)
        total_assembly += perf_counter() - ta
        ts = perf_counter()
        res = linprog(
            c, A_ub=aub, b_ub=np.zeros(aub.shape[0]), A_eq=aeq, b_eq=beq,
            bounds=(0.0, None), method="highs",
            options={"primal_feasibility_tolerance": 1e-9,
                     "dual_feasibility_tolerance": 1e-9,
                     "ipm_optimality_tolerance": 1e-9,
                     "presolve": True},
        )
        total_solve += perf_counter() - ts
        if not res.success:
            raise RuntimeError(res.message)
        z = res.x.reshape(v, k).copy()
        # HiGHS may return signed zeros or sub-tolerance negatives.  Remove only
        # values far below the design slack and renormalize each vertex before
        # the independent target-epsilon audit.
        z[np.abs(z) < 1e-12] = 0.0
        if np.any(z < 0.0):
            raise RuntimeError(f"solver returned material negative probability: {float(np.min(z))}")
        row_sums = z.sum(axis=1)
        if np.any(row_sums <= 0.0):
            raise RuntimeError("solver returned an empty probability row")
        z /= row_sums[:, None]
        violated, max_violation, max_ratio = separate_p1(z, triangles, grads, target_eps, SEPARATION_TOL)
        if solver_mode == "full":
            new = 0
        else:
            before = len(cuts)
            cuts.update(violated)
            new = len(cuts) - before
        histories.append({
            "iteration": iteration,
            "cuts": len(cuts),
            "new_cuts": new,
            "objective": float(res.fun),
            "max_violation": max_violation,
            "epsilon_audit": max_ratio,
            "solver_mode": solver_mode,
        })
        if solver_mode == "full" or new == 0:
            break
    if res is None or z is None:
        raise RuntimeError("no LP iterate")
    _, final_violation, audit = separate_p1(z, triangles, grads, epsilon, math.inf)
    probabilities = np.sum(z[ids] * weights[:, :, None], axis=1)
    utility = float(np.sum(bench.prior[:, None] * bench.loss * probabilities))
    if abs(utility - float(res.fun)) > 1e-7:
        raise AssertionError((utility, res.fun))
    full_constraints = len(triangles) * k * 2 * 2 * 3
    record = {
        "city": bench.name,
        "epsilon": epsilon,
        "metric": "intrinsic-l1",
        "outputs": k,
        "vertices": v,
        "triangles": len(triangles),
        "variables": v * k,
        "lazy_constraints": len(cuts),
        "full_constraints": full_constraints,
        "constraint_fraction": len(cuts) / full_constraints,
        "solver_mode": solver_mode,
        "iterations": len(histories),
        "utility_km": utility,
        "epsilon_audit": audit,
        "audit_ratio": audit / epsilon,
        "max_exact_cone_violation": final_violation,
        "assembly_seconds": total_assembly,
        "solve_seconds": total_solve,
        "total_seconds": perf_counter() - start,
        "minimum_probability": float(np.min(z)),
        "normalization_residual": float(np.max(np.abs(z.sum(axis=1) - 1.0))),
        "solver_status": int(res.status),
        "solver_message": str(res.message),
    }
    return record, z, cmat, point_tri, histories


def adaptive_indicator(
    bench: CityBenchmark,
    vertices: np.ndarray,
    triangles: np.ndarray,
    z: np.ndarray,
    point_tri: np.ndarray,
) -> np.ndarray:
    grads = gradients(vertices, triangles)
    area = triangle_areas(vertices, triangles)
    mass = np.bincount(point_tri, weights=bench.prior, minlength=len(triangles))
    variation = np.max(np.abs(np.einsum("tdr,trk->tdk", grads, z[triangles])), axis=(1, 2))
    diam = np.max(
        np.stack([
            np.linalg.norm(vertices[triangles[:, 0]] - vertices[triangles[:, 1]], axis=1),
            np.linalg.norm(vertices[triangles[:, 1]] - vertices[triangles[:, 2]], axis=1),
            np.linalg.norm(vertices[triangles[:, 2]] - vertices[triangles[:, 0]], axis=1),
        ]), axis=0,
    )
    # Mass targets utility-relevant regions; variation*diam targets unresolved
    # mechanism structure.  A small area term prevents starvation elsewhere.
    return mass * (1.0 + variation * diam) + 1e-6 * area / max(area.sum(), 1e-12)


def run_city(name: str, output_count: int = OUTPUTS):
    bench = build_benchmark(name, output_count)
    base_v, base_t = polygon_mesh(bench.polygon)
    rows = []
    mechanisms = []

    # Base solve.
    rec0, z0, _, pt0, hist0 = solve_lazy(bench, base_v, base_t)
    rec0.update({"mesh_strategy": "base", "level": 0})
    rows.append(rec0); mechanisms.append(("base", base_v, base_t, z0, hist0))

    # Two adaptive rounds, marking the top third each time.
    av, at, az, apt = base_v, base_t, z0, pt0
    for level in (1, 2):
        indicator = adaptive_indicator(bench, av, at, az, apt)
        count = max(1, int(math.ceil(len(at) / 3)))
        selected = np.argsort(indicator)[-count:]
        av, at = refine_centroids(av, at, selected)
        rec, az, _, apt, hist = solve_lazy(bench, av, at)
        rec.update({"mesh_strategy": "adaptive", "level": level})
        rows.append(rec); mechanisms.append((f"adaptive{level}", av, at, az, hist))

    # One all-triangle refinement; count is close to adaptive level 2.
    uv, ut = refine_centroids(base_v, base_t)
    recu, zu, _, _, histu = solve_lazy(bench, uv, ut)
    recu.update({"mesh_strategy": "uniform", "level": 1})
    rows.append(recu); mechanisms.append(("uniform1", uv, ut, zu, histu))

    # Relative utility and compact archives.
    best = min(r["utility_km"] for r in rows)
    for r in rows:
        r["utility_excess_vs_best_pct"] = (r["utility_km"] / best - 1.0) * 100.0
        r["domain_area_km2"] = bench.polygon.area
        r["task_points"] = len(bench.points)
        r["boundary_vertices"] = len(np.asarray(bench.polygon.exterior.coords)) - 1
    for label, vv, tt, zz, hist in mechanisms:
        np.savez_compressed(
            MECH / f"city_{name}_{label}_K{output_count}_intrinsic_l1.npz",
            vertices=vv, triangles=tt, z=zz,
            output_points=bench.output_points,
            epsilon=np.asarray(EPSILON), metric=np.array("intrinsic-l1"),
            city=np.array(name),
        )
        pd.DataFrame(hist).to_csv(RESULTS / f"city_{name}_{label}_lazy_history.csv", index=False)
    return rows


def make_figure(df: pd.DataFrame):
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6.4, 2.8))
    labels = []
    vals = []
    for city in CITY_SPECS:
        sub = df[df.city == city]
        for strat in ("base", "adaptive", "uniform"):
            ss = sub[sub.mesh_strategy == strat]
            if strat == "adaptive":
                ss = ss[ss.level == ss.level.max()]
            if len(ss):
                r = ss.iloc[0]
                labels.append(f"{city.replace('_',' ')}\n{strat}")
                vals.append(float(r.utility_km))
    ax.bar(np.arange(len(vals)), vals)
    ax.set_xticks(np.arange(len(vals)), labels, rotation=25, ha="right")
    ax.set_ylabel("Expected routing loss (km)")
    ax.set_title("Real-boundary intrinsic-domain evaluation (K=64)")
    fig.tight_layout()
    fig.savefig(FIGURES / "city_intrinsic_adaptive.pdf")
    fig.savefig(FIGURES / "city_intrinsic_adaptive.png", dpi=180)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--city", choices=tuple(CITY_SPECS) + ("all",), default="all")
    ap.add_argument("--outputs", type=int, default=OUTPUTS)
    ap.add_argument("--force-boundary-extract", action="store_true")
    args = ap.parse_args()
    if args.force_boundary_extract and BOUNDARY_FILE.exists():
        BOUNDARY_FILE.unlink()
    load_boundaries()
    cities = CITY_SPECS if args.city == "all" else (args.city,)
    rows = []
    for city in cities:
        print(f"[city] {city} K={args.outputs}", flush=True)
        city_rows = run_city(city, args.outputs)
        rows.extend(city_rows)
        for r in city_rows:
            print(json.dumps(r, sort_keys=True), flush=True)
    out = RESULTS / "revision_city_intrinsic_adaptive.csv"
    if out.exists() and args.city != "all":
        old = pd.read_csv(out)
        old = old[(old.city != args.city) | (old.outputs != args.outputs)]
        df = pd.concat([old, pd.DataFrame(rows)], ignore_index=True)
    else:
        df = pd.DataFrame(rows)
    df.sort_values(["city", "outputs", "mesh_strategy", "level"]).to_csv(out, index=False)
    if args.outputs == OUTPUTS and set(df.city) >= set(CITY_SPECS):
        make_figure(df[df.outputs == OUTPUTS])


if __name__ == "__main__":
    main()
