#!/usr/bin/env python3
"""Replay the 12 complete selected AIPO mechanisms and audit 108 run summaries.

Each sensitivity archive retains scalar objective, audit, and Frank--Wolfe-gap
summaries for nine executed runs, but only one complete anchor-probability table:
the selected best feasible mechanism.  This checker deliberately distinguishes
those two evidence levels.  It validates all 108 scalar summaries structurally
and against the displayed CSV, then independently recomputes deployment utility,
privacy slope, and exact stored support for the 12 complete selected mechanisms.
Support selection itself used max-anchor probability > 1e-7 in the base surrogate;
the R14 support-sensitivity experiment separately replays that rule and alternatives.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from r13_exact_chain import sha256_file, verify_semantic_binding
from run_berlin_aipo_matched import (
    NET_FILE,
    TRIPS_FILE,
    ZONE_FILE,
    audit_aipo_anchor_budget,
    basis,
    deploy_aipo,
    load_zone_coordinates,
    make_grid,
    od_conditioned_loss,
    parse_network,
    parse_trips,
    zone_shortest_paths,
)
from run_city_intrinsic_adaptive import triangle_areas
from run_continuous_dual_city import build_continuous_benchmark

HERE = Path(__file__).resolve().parent
DIRECTORY = HERE / "mechanisms" / "r11_aipo_sensitivity"
RESULTS = HERE / "results"
BINDINGS = RESULTS / "r13_semantic_bindings.json"
TABLE = RESULTS / "r11_aipo_sensitivity.csv"


def workload(name: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if name == "berlin_tiergarten":
        points = load_zone_coordinates(ZONE_FILE)
        adjacency, _ = parse_network(NET_FILE)
        shortest = zone_shortest_paths(adjacency)
        demand, total = parse_trips(TRIPS_FILE)
        return points, demand.sum(1) / total, od_conditioned_loss(shortest, demand)
    benchmark = build_continuous_benchmark(name, 8)
    areas = triangle_areas(benchmark.vertices, benchmark.triangles)
    lumped = np.zeros(len(benchmark.vertices))
    for area, triangle in zip(areas, benchmark.triangles):
        lumped[triangle] += area / 3
    prior = benchmark.prior_nodal * lumped
    prior /= prior.sum()
    loss = benchmark.cost_nodal / benchmark.prior_nodal[:, None]
    return benchmark.vertices, prior, loss


def scalar_close(actual: float, expected: float, label: str, tolerance: float = 2e-10) -> None:
    if not np.isclose(actual, expected, rtol=0.0, atol=tolerance):
        raise AssertionError(f"{label}: {actual} != {expected}")


def binding_for(bindings: dict[str, object], workload_name: str, epsilon: float) -> dict[str, object]:
    row_id = f"{workload_name}:eps={epsilon:.1f}"
    matches = [row for row in bindings["aipo_sensitivity"]["rows"] if row["row_id"] == row_id]
    if len(matches) != 1:
        raise AssertionError(f"missing or duplicate AIPO sensitivity binding {row_id}")
    return matches[0]


def verify_archive(
    path: Path,
    displayed: pd.Series,
    bindings: dict[str, object],
) -> dict[str, object]:
    with np.load(path, allow_pickle=False) as archive:
        if str(archive["schema_version"].item()) != "cfem-r11-aipo-sensitivity-v1":
            raise AssertionError("unexpected AIPO sensitivity archive schema")
        name = str(archive["workload"].item())
        epsilon = float(archive["epsilon"])
        floors = np.asarray(archive["floors"], dtype=np.float64)
        starts = np.asarray(archive["starts"]).astype(str)
        values = np.asarray(archive["values"], dtype=np.float64)
        final_gaps = np.asarray(archive["final_fw_gaps"], dtype=np.float64)
        audit_ratios = np.asarray(archive["audit_ratios"], dtype=np.float64)
        anchors = np.asarray(archive["best_anchor_probabilities"], dtype=np.float64)
        active_outputs = np.asarray(archive["active_outputs"], dtype=np.int64)
        vertices = np.asarray(archive["vertices"], dtype=np.float64)

    binding = binding_for(bindings, name, epsilon)
    verify_semantic_binding(binding["archive"], path, HERE, "AIPO sensitivity archive")
    if int(binding["executed_runs"]) != 9 or int(binding["retained_scalar_summaries"]) != 9:
        raise AssertionError("AIPO binding does not declare nine scalar run summaries")
    if int(binding["complete_selected_mechanisms"]) != 1:
        raise AssertionError("AIPO binding must declare exactly one complete selected mechanism")

    expected_floors = np.repeat(np.asarray([1e-6, 1e-4, 1e-3]), 3)
    expected_starts = np.tile(np.asarray(["surrogate", "midpoint", "uniform"]), 3)
    if not np.array_equal(floors, expected_floors) or not np.array_equal(starts, expected_starts):
        raise AssertionError("AIPO floor/start grid is incomplete or permuted")
    if values.shape != (9,) or final_gaps.shape != (9,) or audit_ratios.shape != (9,):
        raise AssertionError("AIPO scalar summary vectors must each contain nine runs")
    if not np.all(np.isfinite(values)) or not np.all(np.isfinite(final_gaps)) or not np.all(np.isfinite(audit_ratios)):
        raise AssertionError("AIPO scalar summaries contain non-finite values")
    if np.any(final_gaps < -1e-10) or np.any(audit_ratios < -1e-12) or np.any(audit_ratios > 1 + 1e-8):
        raise AssertionError("AIPO scalar gap/audit summary lies outside accepted range")

    if name != str(displayed.workload) or not np.isclose(epsilon, float(displayed.epsilon)):
        raise AssertionError("AIPO archive/CSV row identity mismatch")
    if int(displayed.candidate_runs) != 9:
        raise AssertionError("displayed AIPO run count is not nine")
    scalar_close(float(values.min()), float(displayed.best_aipo_direct), "best scalar objective")
    scalar_close(float(values.max()), float(displayed.worst_aipo_direct), "worst scalar objective")
    scalar_close(float(values.max() - values.min()), float(displayed.aipo_range_abs), "scalar objective range")
    scalar_close(float(final_gaps.max()), float(displayed.max_final_fw_gap), "maximum stored FW gap")
    scalar_close(float(final_gaps.min()), float(displayed.min_final_fw_gap), "minimum stored FW gap")
    scalar_close(float(audit_ratios.max()), float(displayed.max_audit_ratio), "maximum stored audit ratio")

    best_index = int(np.argmin(values))
    scalar_close(float(floors[best_index]), float(displayed.best_floor), "selected floor", tolerance=0.0)
    if starts[best_index] != str(displayed.best_start):
        raise AssertionError("selected start does not match displayed row")
    cfem = float(displayed.cfem_deployed)
    signs = np.sign(cfem - values)
    nonzero = signs[np.abs(cfem - values) > 1e-12]
    sign_stable = len(nonzero) == 0 or np.all(nonzero == nonzero[0])
    if bool(displayed.winner_sign_stable) != bool(sign_stable):
        raise AssertionError("winner-sign summary mismatch")

    points, prior, loss = workload(name)
    grid = make_grid(points, 8, 8)
    if not np.array_equal(grid.vertices, vertices):
        raise AssertionError("selected mechanism grid does not reconstruct")
    ids, weights = basis(points, grid, False)
    probabilities = deploy_aipo(anchors, ids, weights)
    selected_value = float(np.sum(prior[:, None] * loss * probabilities))
    scalar_close(selected_value, float(values.min()), "selected mechanism deployed objective")
    privacy = audit_aipo_anchor_budget(anchors, grid, epsilon)
    audit_ratio = float(privacy["normalized_epsilon_bound"] / epsilon)
    if audit_ratio > 1 + 1e-8:
        raise AssertionError("selected AIPO mechanism privacy audit fails")
    recomputed_active = np.flatnonzero(np.any(anchors != 0.0, axis=0))
    if not np.array_equal(recomputed_active, active_outputs):
        raise AssertionError("selected AIPO mechanism stored nonzero support mismatch")
    if int(displayed.active_outputs) != len(active_outputs):
        raise AssertionError("displayed active-output count mismatch")

    return {
        "archive": str(path.relative_to(HERE)),
        "sha256": sha256_file(path),
        "workload": name,
        "epsilon": epsilon,
        "executed_run_summaries_checked": 9,
        "complete_selected_mechanisms_replayed": 1,
        "selected_deployed_value": selected_value,
        "selected_active_outputs": len(active_outputs),
        "selected_audit_ratio": audit_ratio,
        "stored_objective_range": float(values.max() - values.min()),
        "stored_max_final_fw_gap": float(final_gaps.max()),
        "winner_sign_stable_from_summaries": bool(sign_stable),
        "status": "PASS",
    }


def main() -> None:
    displayed = pd.read_csv(TABLE).sort_values(["workload", "epsilon"]).reset_index(drop=True)
    bindings = json.loads(BINDINGS.read_text())
    if bindings.get("schema_version") != "cfem-r13-semantic-bindings-v1":
        raise AssertionError("unexpected semantic-binding schema")
    archives = sorted(DIRECTORY.glob("*.npz"))
    if len(archives) != 12 or len(displayed) != 12:
        raise AssertionError("expected exactly 12 AIPO sensitivity rows")
    by_identity = {(str(row.workload), float(row.epsilon)): row for _, row in displayed.iterrows()}
    rows = []
    for path in archives:
        with np.load(path, allow_pickle=False) as archive:
            identity = (str(archive["workload"].item()), float(archive["epsilon"]))
        if identity not in by_identity:
            raise AssertionError(f"AIPO archive has no displayed row: {identity}")
        rows.append(verify_archive(path, by_identity[identity], bindings))

    frame = pd.DataFrame(rows).sort_values(["workload", "epsilon"])
    frame.to_csv(RESULTS / "r11_aipo_sensitivity_verification.csv", index=False)
    summary = {
        "status": "PASS",
        "executed_run_summaries_checked": int(frame.executed_run_summaries_checked.sum()),
        "complete_selected_mechanisms_replayed": int(frame.complete_selected_mechanisms_replayed.sum()),
        "evidence_boundary": (
            "scalar objective/audit/FW summaries are retained for 108 executed runs; "
            "complete mechanism-level replay is available for 12 selected mechanisms"
        ),
        "winner_sign_rows_stable_from_summaries": int(frame.winner_sign_stable_from_summaries.sum()),
    }
    if summary["executed_run_summaries_checked"] != 108 or summary["complete_selected_mechanisms_replayed"] != 12:
        raise AssertionError("AIPO evidence counts are inconsistent")
    (RESULTS / "r13_aipo_sensitivity_verification.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n"
    )
    print(frame.to_string(index=False))
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
