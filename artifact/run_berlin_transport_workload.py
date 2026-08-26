#!/usr/bin/env python3
"""Run CFEM on the public Berlin-Tiergarten transportation network.

Unlike the controlled synthetic suite, this workload uses the published TNTP
road topology, free-flow travel times, OD demand matrix, and zone coordinates.
The continuous privacy domain is the convex hull of the 26 traffic-analysis
zone centroids, triangulated with all zone centroids retained as P1 vertices.
The source prior is the observed OD origin marginal; utility is expected
free-flow network travel time from the true zone to the reported zone.

The TNTP convention FIRST THRU NODE=27 is enforced: zone nodes 1--26 may be
sources or destinations but are never expanded as intermediate vertices.
"""
from __future__ import annotations

import argparse
import heapq
import json
import math
import re
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from scipy.spatial import Delaunay
from shapely.geometry import MultiPoint, Polygon

from run_city_intrinsic_adaptive import (
    CityBenchmark,
    orient_triangles,
    refine_centroids,
    solve_lazy,
    triangle_areas,
)

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
RESULTS = HERE / "results"
MECHANISMS = HERE / "mechanisms"
for directory in (RESULTS, MECHANISMS):
    directory.mkdir(parents=True, exist_ok=True)

NET_FILE = DATA / "berlin-tiergarten_net.tntp"
TRIPS_FILE = DATA / "berlin-tiergarten_trips.tntp"
ZONE_FILE = DATA / "berlin-tiergarten_zone_nodes.csv"
RESULT_FILE = RESULTS / "revision_berlin_transport.csv"
DIAGNOSTICS_FILE = RESULTS / "revision_berlin_transport_diagnostics.json"
DEFAULT_EPSILONS = (0.2, 0.8, 1.6)
ZONE_COUNT = 26
NODE_COUNT = 361
FIRST_THRU_NODE = 27


def parse_network(path: Path) -> tuple[list[list[tuple[int, float]]], dict[str, int]]:
    metadata: dict[str, int] = {}
    edges: list[tuple[int, int, float]] = []
    in_data = False
    for raw in path.read_text().splitlines():
        line = raw.strip()
        if not line:
            continue
        if line.startswith("<"):
            match = re.match(r"<([^>]+)>\s+([0-9]+)", line)
            if match:
                metadata[match.group(1).strip()] = int(match.group(2))
            if line.startswith("<END OF METADATA>"):
                in_data = True
            continue
        if not in_data or line.startswith("~"):
            continue
        fields = line.replace(";", " ").split()
        if len(fields) < 5:
            continue
        init = int(fields[0]) - 1
        term = int(fields[1]) - 1
        free_flow_time = float(fields[4])
        if free_flow_time < 0 or not math.isfinite(free_flow_time):
            raise ValueError(f"invalid free-flow time in {raw!r}")
        edges.append((init, term, free_flow_time))

    expected = {
        "NUMBER OF ZONES": ZONE_COUNT,
        "NUMBER OF NODES": NODE_COUNT,
        "FIRST THRU NODE": FIRST_THRU_NODE,
        "NUMBER OF LINKS": 766,
    }
    for key, value in expected.items():
        if metadata.get(key) != value:
            raise ValueError(f"{key}: expected {value}, got {metadata.get(key)}")
    if len(edges) != expected["NUMBER OF LINKS"]:
        raise ValueError(f"expected 766 links, parsed {len(edges)}")

    adjacency: list[list[tuple[int, float]]] = [[] for _ in range(NODE_COUNT)]
    for init, term, weight in edges:
        adjacency[init].append((term, weight))
    return adjacency, metadata


def zone_shortest_paths(adjacency: list[list[tuple[int, float]]]) -> np.ndarray:
    """Directed free-flow shortest paths with TNTP no-through-zone semantics."""
    loss = np.full((ZONE_COUNT, ZONE_COUNT), np.inf, dtype=float)
    for source in range(ZONE_COUNT):
        dist = np.full(NODE_COUNT, np.inf, dtype=float)
        dist[source] = 0.0
        queue: list[tuple[float, int]] = [(0.0, source)]
        while queue:
            current, node = heapq.heappop(queue)
            if current != dist[node]:
                continue
            # A zone other than the source is a terminal, not a through node.
            if node < ZONE_COUNT and node != source:
                continue
            for nxt, weight in adjacency[node]:
                candidate = current + weight
                if candidate < dist[nxt]:
                    dist[nxt] = candidate
                    heapq.heappush(queue, (candidate, nxt))
        loss[source] = dist[:ZONE_COUNT]
    if not np.all(np.isfinite(loss)):
        bad = np.argwhere(~np.isfinite(loss))[0]
        raise RuntimeError(f"unreachable zone pair {tuple((bad + 1).tolist())}")
    if not np.allclose(np.diag(loss), 0.0, atol=1e-12):
        raise RuntimeError("nonzero diagonal travel time")
    return loss


def parse_trips(path: Path) -> tuple[np.ndarray, float]:
    demand = np.zeros((ZONE_COUNT, ZONE_COUNT), dtype=float)
    current: int | None = None
    declared_total: float | None = None
    for raw in path.read_text().splitlines():
        line = raw.strip()
        if not line:
            continue
        total_match = re.match(r"<TOTAL OD FLOW>\s+([0-9.Ee+-]+)", line)
        if total_match:
            declared_total = float(total_match.group(1))
            continue
        origin_match = re.match(r"Origin\s+(\d+)", line)
        if origin_match:
            current = int(origin_match.group(1)) - 1
            continue
        if current is None:
            continue
        for destination, flow in re.findall(r"(\d+)\s*:\s*([0-9.Ee+-]+)", line):
            demand[current, int(destination) - 1] = float(flow)
    total = float(demand.sum())
    if declared_total is None or not math.isclose(total, declared_total, rel_tol=0, abs_tol=1e-6):
        raise ValueError(f"OD total mismatch: parsed {total}, declared {declared_total}")
    if np.any(demand < 0):
        raise ValueError("negative OD demand")
    return demand, total


def load_zone_coordinates(path: Path) -> np.ndarray:
    frame = pd.read_csv(path)
    if list(frame.columns) != ["node", "x", "y"]:
        raise ValueError("unexpected zone-coordinate schema")
    if frame["node"].tolist() != list(range(1, ZONE_COUNT + 1)):
        raise ValueError("zone node IDs must be 1..26")
    points = frame[["x", "y"]].to_numpy(dtype=float)
    if len(np.unique(points, axis=0)) != ZONE_COUNT:
        raise ValueError("duplicate zone coordinates")
    return points


def zone_mesh(points: np.ndarray) -> tuple[np.ndarray, np.ndarray, Polygon]:
    hull = MultiPoint(points).convex_hull
    if not isinstance(hull, Polygon):
        raise ValueError("zone coordinates do not span a polygon")
    triangulation = Delaunay(points)
    triangles = orient_triangles(points, np.asarray(triangulation.simplices, dtype=np.int64))
    mesh_area = float(triangle_areas(points, triangles).sum())
    if not math.isclose(mesh_area, float(hull.area), rel_tol=1e-10, abs_tol=1e-12):
        raise RuntimeError((mesh_area, hull.area))
    return points.copy(), triangles, hull


def exponential_baselines(
    coordinates: np.ndarray,
    prior: np.ndarray,
    task_loss: np.ndarray,
    epsilon: float,
) -> dict[str, float | int]:
    privacy_distance = np.sum(np.abs(coordinates[:, None, :] - coordinates[None, :, :]), axis=2)
    scores = -0.5 * epsilon * privacy_distance
    scores -= scores.max(axis=1, keepdims=True)
    probabilities = np.exp(scores)
    probabilities /= probabilities.sum(axis=1, keepdims=True)
    em_utility = float(np.sum(prior[:, None] * task_loss * probabilities))

    # Deterministic Bayesian remapping is output-only post-processing.
    conditional_cost = np.einsum("i,ik,ij->kj", prior, probabilities, task_loss)
    mapping = np.argmin(conditional_cost, axis=1)
    remapped = np.zeros_like(probabilities)
    for raw_output, final_output in enumerate(mapping):
        remapped[:, final_output] += probabilities[:, raw_output]
    remapped_utility = float(np.sum(prior[:, None] * task_loss * remapped))

    # Finite-site sanity check; the continuous guarantee follows analytically
    # from two epsilon/2-Lipschitz log terms.
    positive_distance = privacy_distance > 0
    logs = np.log(probabilities)
    pairwise = np.abs(logs[:, None, :] - logs[None, :, :])
    pairwise_eps = float(np.max(pairwise[positive_distance] / privacy_distance[positive_distance, None]))
    return {
        "em_utility": em_utility,
        "em_remapped_utility": remapped_utility,
        "em_remapped_active_outputs": int(np.sum(remapped.max(axis=0) > 1e-14)),
        "em_pairwise_epsilon": pairwise_eps,
    }


def build_benchmark() -> tuple[CityBenchmark, dict[str, object]]:
    coordinates = load_zone_coordinates(ZONE_FILE)
    adjacency, metadata = parse_network(NET_FILE)
    task_loss = zone_shortest_paths(adjacency)
    demand, total = parse_trips(TRIPS_FILE)
    origin_mass = demand.sum(axis=1)
    if np.any(origin_mass <= 0):
        raise RuntimeError("every zone must have positive origin demand")
    prior = origin_mass / origin_mass.sum()
    vertices, triangles, hull = zone_mesh(coordinates)
    benchmark = CityBenchmark(
        name="berlin_tiergarten",
        polygon=hull,
        points=coordinates,
        point_area=np.ones(ZONE_COUNT),
        prior=prior,
        loss=task_loss,
        output_points=coordinates.copy(),
        reference_vertices=vertices.copy(),
        reference_triangles=triangles.copy(),
    )
    diagnostics: dict[str, object] = {
        "network_metadata": metadata,
        "od_total": total,
        "zone_count": ZONE_COUNT,
        "directed_link_count": sum(map(len, adjacency)),
        "zone_mesh_vertices": len(vertices),
        "zone_mesh_triangles": len(triangles),
        "zone_hull_area_coordinate_units_squared": float(hull.area),
        "travel_time_min_positive": float(np.min(task_loss[task_loss > 0])),
        "travel_time_max": float(np.max(task_loss)),
        "travel_time_asymmetry_max": float(np.max(np.abs(task_loss - task_loss.T))),
        "origin_prior_min": float(prior.min()),
        "origin_prior_max": float(prior.max()),
        "constant_report_utility": float(np.min(prior @ task_loss)),
    }
    return benchmark, diagnostics


def run(epsilons: tuple[float, ...], levels: int, force: bool) -> pd.DataFrame:
    if RESULT_FILE.exists() and not force:
        existing = pd.read_csv(RESULT_FILE)
        expected = len(epsilons) * (levels + 1)
        if len(existing) == expected and set(np.round(existing.epsilon, 12)) == set(np.round(epsilons, 12)):
            return existing

    benchmark, diagnostics = build_benchmark()
    base_vertices, base_triangles, _ = zone_mesh(benchmark.points)
    meshes: list[tuple[int, np.ndarray, np.ndarray]] = [(0, base_vertices, base_triangles)]
    vertices, triangles = base_vertices, base_triangles
    for level in range(1, levels + 1):
        vertices, triangles = refine_centroids(vertices, triangles)
        meshes.append((level, vertices, triangles))

    rows: list[dict[str, object]] = []
    baseline_by_epsilon = {
        epsilon: exponential_baselines(benchmark.points, benchmark.prior, benchmark.loss, epsilon)
        for epsilon in epsilons
    }
    for epsilon in epsilons:
        for level, vertices, triangles in meshes:
            started = perf_counter()
            record, z, _, _, history = solve_lazy(
                benchmark,
                vertices,
                triangles,
                epsilon=epsilon,
                solver_mode_override="full",
            )
            utility = float(record.pop("utility_km"))
            row = {
                **record,
                "workload": "Berlin-Tiergarten TNTP",
                "mesh_level": level,
                "utility_free_flow_time": utility,
                "constant_report_utility": diagnostics["constant_report_utility"],
                **baseline_by_epsilon[epsilon],
                "utility_improvement_vs_em_remapped_pct":
                    (float(baseline_by_epsilon[epsilon]["em_remapped_utility"]) / utility - 1.0) * 100.0,
                "wall_seconds_including_serialization": perf_counter() - started,
                "od_total": diagnostics["od_total"],
                "transport_nodes": NODE_COUNT,
                "transport_links": diagnostics["directed_link_count"],
                "source_zones": ZONE_COUNT,
            }
            rows.append(row)
            np.savez_compressed(
                MECHANISMS / f"berlin_tiergarten_level{level}_K26_eps{epsilon:.1f}_intrinsic_l1.npz",
                vertices=vertices,
                triangles=triangles,
                z=z,
                output_points=benchmark.output_points,
                source_points=benchmark.points,
                origin_prior=benchmark.prior,
                task_loss=benchmark.loss,
                epsilon=np.asarray(epsilon),
                metric=np.array("intrinsic-l1"),
                workload=np.array("Berlin-Tiergarten TNTP"),
            )
            pd.DataFrame(history).to_csv(
                RESULTS / f"berlin_tiergarten_level{level}_eps{epsilon:.1f}_history.csv",
                index=False,
            )

    frame = pd.DataFrame(rows).sort_values(["epsilon", "mesh_level"]).reset_index(drop=True)
    frame.to_csv(RESULT_FILE, index=False)
    diagnostics["epsilons"] = list(epsilons)
    diagnostics["mesh_levels"] = levels
    diagnostics["all_target_audits_pass"] = bool(np.all(frame.audit_ratio <= 1.0 + 1e-9))
    diagnostics["max_audit_ratio"] = float(frame.audit_ratio.max())
    diagnostics["result_rows"] = len(frame)
    DIAGNOSTICS_FILE.write_text(json.dumps(diagnostics, indent=2, sort_keys=True) + "\n")
    return frame


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--epsilon", type=float, action="append", dest="epsilons")
    parser.add_argument("--levels", type=int, default=1, choices=(0, 1))
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    epsilons = tuple(args.epsilons) if args.epsilons else DEFAULT_EPSILONS
    frame = run(epsilons, args.levels, args.force)
    columns = [
        "epsilon", "mesh_level", "vertices", "triangles", "utility_free_flow_time",
        "em_remapped_utility", "utility_improvement_vs_em_remapped_pct",
        "audit_ratio", "total_seconds",
    ]
    print(frame[columns].to_string(index=False))


if __name__ == "__main__":
    main()
