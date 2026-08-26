#!/usr/bin/env python3
"""Independent audit of the archived Berlin-Tiergarten CFEM workload."""
from __future__ import annotations

import hashlib
import heapq
import json
import math
import re
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
RESULTS = HERE / "results"
MECHANISMS = HERE / "mechanisms"
PROVENANCE = DATA / "berlin-tiergarten_provenance.json"
CSV = RESULTS / "revision_berlin_transport.csv"
OUT = RESULTS / "revision_berlin_transport_verification.json"
ZONES = 26
NODES = 361
FIRST_THRU = 27


def require(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)


def verify_hashes() -> list[dict[str, str]]:
    provenance = json.loads(PROVENANCE.read_text())
    checked = []
    for entry in provenance["files"]:
        path = HERE / entry["artifact_path"]
        require(path.is_file(), f"missing {path}")
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        require(digest == entry["sha256"], f"hash mismatch {path.name}")
        checked.append({"file": str(path.relative_to(HERE)), "sha256": digest})
    return checked


def parse_network() -> list[list[tuple[int, float]]]:
    path = DATA / "berlin-tiergarten_net.tntp"
    metadata: dict[str, int] = {}
    adjacency: list[list[tuple[int, float]]] = [[] for _ in range(NODES)]
    data = False
    links = 0
    for raw in path.read_text().splitlines():
        line = raw.strip()
        match = re.match(r"<([^>]+)>\s+([0-9]+)", line)
        if match:
            metadata[match.group(1).strip()] = int(match.group(2))
        if line.startswith("<END OF METADATA>"):
            data = True
            continue
        if not data or not line or line.startswith("~"):
            continue
        fields = line.replace(";", " ").split()
        if len(fields) < 5:
            continue
        u, v, weight = int(fields[0]) - 1, int(fields[1]) - 1, float(fields[4])
        require(weight >= 0 and math.isfinite(weight), "invalid link weight")
        adjacency[u].append((v, weight))
        links += 1
    require(metadata.get("NUMBER OF ZONES") == ZONES, "zone metadata")
    require(metadata.get("NUMBER OF NODES") == NODES, "node metadata")
    require(metadata.get("FIRST THRU NODE") == FIRST_THRU, "through-node metadata")
    require(metadata.get("NUMBER OF LINKS") == 766 and links == 766, "link metadata")
    return adjacency


def shortest_paths(adjacency: list[list[tuple[int, float]]]) -> np.ndarray:
    result = np.full((ZONES, ZONES), np.inf)
    for source in range(ZONES):
        distance = np.full(NODES, np.inf)
        distance[source] = 0.0
        queue = [(0.0, source)]
        while queue:
            d, u = heapq.heappop(queue)
            if d != distance[u]:
                continue
            if u < ZONES and u != source:
                continue
            for v, w in adjacency[u]:
                nd = d + w
                if nd < distance[v]:
                    distance[v] = nd
                    heapq.heappush(queue, (nd, v))
        result[source] = distance[:ZONES]
    require(np.all(np.isfinite(result)), "unreachable zone pair")
    return result


def parse_prior() -> tuple[np.ndarray, float]:
    text = (DATA / "berlin-tiergarten_trips.tntp").read_text()
    declared = float(re.search(r"<TOTAL OD FLOW>\s+([0-9.Ee+-]+)", text).group(1))
    demand = np.zeros((ZONES, ZONES))
    current = None
    for line in text.splitlines():
        origin = re.match(r"\s*Origin\s+(\d+)", line)
        if origin:
            current = int(origin.group(1)) - 1
            continue
        if current is None:
            continue
        for destination, flow in re.findall(r"(\d+)\s*:\s*([0-9.Ee+-]+)", line):
            demand[current, int(destination) - 1] = float(flow)
    total = float(demand.sum())
    require(math.isclose(total, declared, rel_tol=0, abs_tol=1e-6), "OD total")
    prior = demand.sum(axis=1) / total
    require(np.all(prior > 0) and math.isclose(float(prior.sum()), 1.0, abs_tol=1e-14), "prior")
    return prior, total


def gradients(vertices: np.ndarray, triangles: np.ndarray) -> np.ndarray:
    out = np.empty((len(triangles), 2, 3))
    for t, tri in enumerate(triangles):
        vv = vertices[tri]
        matrix = np.column_stack((vv[1] - vv[0], vv[2] - vv[0]))
        require(np.linalg.det(matrix) > 0, "non-CCW or degenerate triangle")
        out[t] = np.linalg.inv(matrix).T @ np.column_stack((-np.ones(2), np.eye(2)))
    return out


def baseline(coordinates: np.ndarray, prior: np.ndarray, loss: np.ndarray, epsilon: float) -> tuple[float, float, int]:
    metric = np.abs(coordinates[:, None, :] - coordinates[None, :, :]).sum(axis=2)
    scores = -0.5 * epsilon * metric
    scores -= scores.max(axis=1, keepdims=True)
    probs = np.exp(scores)
    probs /= probs.sum(axis=1, keepdims=True)
    cost = np.einsum("i,ik,ij->kj", prior, probs, loss)
    mapping = np.argmin(cost, axis=1)
    remapped = np.zeros_like(probs)
    for k, j in enumerate(mapping):
        remapped[:, j] += probs[:, k]
    utility = float(np.sum(prior[:, None] * loss * remapped))
    logs = np.log(probs)
    positive = metric > 0
    pair = np.abs(logs[:, None, :] - logs[None, :, :])
    audit = float(np.max(pair[positive] / metric[positive, None]))
    return utility, audit, int(np.sum(remapped.max(axis=0) > 1e-14))


def main() -> None:
    checked_hashes = verify_hashes()
    coordinates = pd.read_csv(DATA / "berlin-tiergarten_zone_nodes.csv")[["x", "y"]].to_numpy(float)
    adjacency = parse_network()
    loss = shortest_paths(adjacency)
    prior, total = parse_prior()
    rows = pd.read_csv(CSV)
    require(len(rows) == 6, "expected six archived rows")
    require(set(np.round(rows.epsilon, 12)) == {0.2, 0.8, 1.6}, "epsilon suite")
    require(set(rows.mesh_level) == {0, 1}, "mesh suite")

    audits = []
    max_utility_error = 0.0
    max_baseline_error = 0.0
    max_budget_ratio = 0.0
    for row in rows.itertuples():
        path = MECHANISMS / f"berlin_tiergarten_level{int(row.mesh_level)}_K26_eps{row.epsilon:.1f}_intrinsic_l1.npz"
        require(path.is_file(), f"missing {path.name}")
        with np.load(path, allow_pickle=False) as data:
            vertices = np.asarray(data["vertices"], dtype=float)
            triangles = np.asarray(data["triangles"], dtype=np.int64)
            z = np.asarray(data["z"], dtype=float)
            stored_prior = np.asarray(data["origin_prior"], dtype=float)
            stored_loss = np.asarray(data["task_loss"], dtype=float)
        require(z.shape == (len(vertices), ZONES), "mechanism shape")
        require(np.array_equal(vertices[:ZONES], coordinates), "zone vertices changed")
        require(np.max(np.abs(stored_prior - prior)) < 2e-15, "stored prior mismatch")
        require(np.max(np.abs(stored_loss - loss)) < 2e-12, "stored loss mismatch")
        require(np.min(z) >= -1e-13, "negative probability")
        require(np.max(np.abs(z.sum(axis=1) - 1.0)) < 2e-12, "normalization")
        grad = gradients(vertices, triangles)
        values = z[triangles]
        local_grad = np.einsum("tdr,trk->tdk", grad, values)
        minima = values.min(axis=1)
        ratios = np.max(np.abs(local_grad), axis=1) / np.maximum(minima, 1e-300)
        epsilon_hat = float(np.max(ratios))
        ratio = epsilon_hat / float(row.epsilon)
        require(ratio <= 1.0 + 2e-9, "privacy audit")
        max_budget_ratio = max(max_budget_ratio, ratio)
        utility = float(np.sum(prior[:, None] * loss * z[:ZONES]))
        utility_error = abs(utility - float(row.utility_free_flow_time))
        require(utility_error < 5e-11, "utility mismatch")
        max_utility_error = max(max_utility_error, utility_error)
        emr, em_audit, active = baseline(coordinates, prior, loss, float(row.epsilon))
        baseline_error = abs(emr - float(row.em_remapped_utility))
        require(baseline_error < 5e-11, "baseline mismatch")
        require(em_audit <= float(row.epsilon) + 5e-14, "baseline finite-site audit")
        require(active == int(row.em_remapped_active_outputs), "baseline active outputs")
        max_baseline_error = max(max_baseline_error, baseline_error)
        audits.append({
            "file": str(path.relative_to(HERE)),
            "epsilon": float(row.epsilon),
            "mesh_level": int(row.mesh_level),
            "audit_ratio": ratio,
            "utility": utility,
        })

    summary = {
        "status": "PASS",
        "schema": "cfem-berlin-transport-verification-v1",
        "checked_source_hashes": checked_hashes,
        "network_nodes": NODES,
        "network_links": sum(map(len, adjacency)),
        "zones": ZONES,
        "od_total": total,
        "mechanism_count": len(audits),
        "maximum_budget_ratio": max_budget_ratio,
        "maximum_utility_error": max_utility_error,
        "maximum_baseline_error": max_baseline_error,
        "mechanism_audits": audits,
    }
    OUT.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
