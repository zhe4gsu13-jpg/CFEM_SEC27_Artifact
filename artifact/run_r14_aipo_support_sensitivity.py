#!/usr/bin/env python3
"""Executed support-selection sensitivity for the retained AIPO-Direct comparison.

For each of the 12 matched workload/budget rows, reconstruct the full-output
Approx-APO surrogate, form support sets from max-anchor thresholds 1e-12,
1e-9, and 1e-7, and add an all-output policy.  Each policy is then re-solved
with the same 1e-6 positivity floor and optimized from the surrogate start.
The experiment tests support-selection sensitivity only; it is not a global
optimality certificate for the nonlinear deployed objective.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from run_r11_aipo_sensitivity import (
    audit_aipo_anchor_budget,
    basis,
    berlin_workload,
    cfem_values,
    city_workload,
    make_grid,
    normalization,
    objective,
    solve,
    aipo_constraints,
)
from run_city_intrinsic_adaptive import CITY_SPECS
from run_r10_aipo_direct import optimize

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
MECHANISMS = HERE / "mechanisms" / "r14_aipo_support_sensitivity"
RESULTS.mkdir(exist_ok=True)
MECHANISMS.mkdir(parents=True, exist_ok=True)

POLICIES = (
    ("threshold_1e-12", 1e-12),
    ("threshold_1e-9", 1e-9),
    ("threshold_1e-7", 1e-7),
    ("all_outputs", None),
)
POSITIVE_FLOOR = 1e-6
MAX_ITER = 20


def support_mask(base_max: np.ndarray, threshold: float | None) -> np.ndarray:
    if threshold is None:
        return np.ones_like(base_max, dtype=bool)
    mask = base_max > threshold
    if not np.any(mask):
        mask[int(np.argmax(base_max))] = True
    return mask


def run_one(name: str, coords: np.ndarray, prior: np.ndarray, loss: np.ndarray,
            epsilon: float, cfem: float) -> list[dict[str, object]]:
    grid = make_grid(coords, 8, 8)
    ids, weights = basis(coords, grid, triangular=False)
    vertices = len(grid.vertices)
    outputs = loss.shape[1]

    full_a_ub = aipo_constraints(grid, outputs, epsilon)
    full_a_eq = normalization(vertices, outputs)
    full_objective = objective(prior, loss, ids, weights, vertices).ravel()
    base, _ = solve(full_objective, full_a_ub, full_a_eq)
    base_anchor = base.x.reshape(vertices, outputs)
    base_max = np.max(base_anchor, axis=0)

    anchors_by_policy = []
    masks_by_policy = []
    values = []
    gaps = []
    audits = []
    seconds = []
    rows: list[dict[str, object]] = []

    for policy, threshold in POLICIES:
        mask = support_mask(base_max, threshold)
        active = int(mask.sum())
        a_ub = aipo_constraints(grid, active, epsilon)
        a_eq = normalization(vertices, active)
        coefficient = objective(prior, loss[:, mask], ids, weights, vertices).ravel()
        surrogate_result, _ = solve(coefficient, a_ub, a_eq, bounds=(POSITIVE_FLOOR, None))
        surrogate = surrogate_result.x.reshape(vertices, active)
        optimized, value, history, elapsed = optimize(
            surrogate,
            ids,
            weights,
            prior,
            loss[:, mask],
            a_ub,
            a_eq,
            max_iter=MAX_ITER,
            positive_floor=POSITIVE_FLOOR,
        )
        full = np.zeros((vertices, outputs), dtype=np.float64)
        full[:, mask] = optimized
        audit_ratio = float(
            audit_aipo_anchor_budget(full, grid, epsilon)["normalized_epsilon_bound"] / epsilon
        )
        final_gap = float(history[-1]["fw_gap"])
        sign = int(np.sign(cfem - value))  # negative means CFEM has lower loss

        anchors_by_policy.append(full)
        masks_by_policy.append(mask)
        values.append(float(value))
        gaps.append(final_gap)
        audits.append(audit_ratio)
        seconds.append(float(elapsed))
        rows.append({
            "workload": name,
            "epsilon": epsilon,
            "policy": policy,
            "selection_threshold": "all" if threshold is None else f"{threshold:.0e}",
            "active_outputs": active,
            "positive_floor": POSITIVE_FLOOR,
            "start": "surrogate",
            "max_iterations": MAX_ITER,
            "aipo_direct_value": float(value),
            "cfem_deployed": cfem,
            "cfem_reduction_vs_aipo_pct": 100.0 * (1.0 - cfem / value),
            "winner_sign": sign,
            "final_fw_gap": final_gap,
            "audit_ratio": audit_ratio,
            "optimization_seconds": float(elapsed),
        })

    archive = MECHANISMS / f"{name}_eps{epsilon:.1f}_support_v1.npz"
    np.savez_compressed(
        archive,
        schema_version=np.array("cfem-r14-aipo-support-sensitivity-v1"),
        workload=np.array(name),
        epsilon=np.array(epsilon),
        policies=np.asarray([name for name, _ in POLICIES]),
        thresholds=np.asarray([np.nan if t is None else t for _, t in POLICIES], dtype=np.float64),
        positive_floor=np.array(POSITIVE_FLOOR),
        max_iterations=np.array(MAX_ITER),
        vertices=grid.vertices,
        base_anchor_maxima=base_max,
        support_masks=np.asarray(masks_by_policy, dtype=np.uint8),
        anchor_probabilities=np.asarray(anchors_by_policy, dtype=np.float64),
        deployed_values=np.asarray(values, dtype=np.float64),
        final_fw_gaps=np.asarray(gaps, dtype=np.float64),
        audit_ratios=np.asarray(audits, dtype=np.float64),
        optimization_seconds=np.asarray(seconds, dtype=np.float64),
        cfem_deployed=np.array(cfem),
    )
    for row in rows:
        row["archive_file"] = str(archive.relative_to(HERE))
        row["claim"] = (
            "executed support-selection sensitivity with fixed 1e-6 positivity floor and "
            "surrogate start; feasible candidates only"
        )
    return rows


def main() -> None:
    cfem = cfem_values()
    rows: list[dict[str, object]] = []
    berlin_coords, berlin_prior, berlin_loss, _ = berlin_workload()
    for epsilon in (0.2, 0.8, 1.6):
        batch = run_one(
            "berlin_tiergarten", berlin_coords, berlin_prior, berlin_loss,
            epsilon, cfem[("berlin_tiergarten", epsilon)],
        )
        rows.extend(batch)
        print(json.dumps(batch[-1], sort_keys=True), flush=True)
    for city in CITY_SPECS:
        coords, prior, loss, _ = city_workload(city)
        for epsilon in (0.2, 0.8, 1.6):
            batch = run_one(city, coords, prior, loss, epsilon, cfem[(city, epsilon)])
            rows.extend(batch)
            print(json.dumps(batch[-1], sort_keys=True), flush=True)

    frame = pd.DataFrame(rows).sort_values(["workload", "epsilon", "policy"])
    out = RESULTS / "r14_aipo_support_sensitivity.csv"
    frame.to_csv(out, index=False)

    grouped = frame.groupby(["workload", "epsilon"], sort=True)
    summary = grouped.agg(
        candidate_policies=("policy", "count"),
        min_active_outputs=("active_outputs", "min"),
        max_active_outputs=("active_outputs", "max"),
        min_aipo_value=("aipo_direct_value", "min"),
        max_aipo_value=("aipo_direct_value", "max"),
        max_fw_gap=("final_fw_gap", "max"),
        max_audit_ratio=("audit_ratio", "max"),
        distinct_winner_signs=("winner_sign", "nunique"),
    ).reset_index()
    summary["winner_sign_stable"] = summary["distinct_winner_signs"] == 1
    summary.to_csv(RESULTS / "r14_aipo_support_sensitivity_summary.csv", index=False)
    print(f"wrote {out}")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
