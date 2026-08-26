#!/usr/bin/env python3
"""Optimizer-free replay of the R17 deployment and city claims."""
from __future__ import annotations

from fractions import Fraction
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

import run_evaluation as base
import semantic_verifier
from exact_release_runtime import audit_cones_exact
from export_signed_release import exact_vertices
from run_berlin_aipo_matched import (
    make_grid,
    basis,
    deploy_cfem,
    deploy_aipo,
    audit_cfem,
    audit_aipo_anchor_budget,
)
from run_r17_continuous_deployment import nearest_cell_jump

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
DEPLOY = ROOT / "mechanisms" / "r17_deployment"
CITY = ROOT / "mechanisms" / "r17_city20"


def close(actual: float, expected: float, tol: float = 2e-7) -> None:
    if math.isinf(expected):
        if not math.isinf(actual):
            raise AssertionError(f"expected infinity, got {actual}")
        return
    if not math.isfinite(actual) or abs(actual - expected) > tol:
        raise AssertionError(f"numeric mismatch {actual} != {expected} (tol={tol})")


def verify_deployment() -> pd.DataFrame:
    rows = pd.read_csv(RESULTS / "r17_continuous_deployment.csv")
    provenance = json.loads((RESULTS / "r17_continuous_deployment_provenance.json").read_text())
    if provenance.get("projection_is_not_cfem_objective") is not True:
        raise AssertionError("deployment comparison boundary missing")
    if len(rows) != 3 or set(rows.benchmark) != {"grid", "corridor", "bridges"}:
        raise AssertionError("deployment ladder coverage mismatch")

    vertices, triangles, gradients = base.regular_mesh(12)
    r16 = pd.read_csv(RESULTS / "r16_refined_cfem.csv")
    for row in rows.itertuples():
        bench = base.build_benchmark(row.benchmark)
        source = ROOT / row.source_lpbd_file
        with np.load(source, allow_pickle=False) as data:
            node = np.asarray(data["probabilities"], dtype=float)
        close(base.utility(bench.prior, bench.loss, node), row.node_utility, 5e-10)
        direct = base.audit_cfem(node, triangles, gradients, 1)
        close(direct, row.direct_p1_epsilon_audit, 5e-10)
        close(direct / row.epsilon, row.direct_p1_audit_ratio, 5e-10)
        jump = nearest_cell_jump(bench, node)
        if int(jump["nearest_nonconstant_edges"]) != int(row.nearest_nonconstant_edges):
            raise AssertionError("nearest-cell edge count mismatch")
        close(float(jump["nearest_max_log_jump"]), row.nearest_max_log_jump, 5e-10)
        if not math.isinf(float(row.nearest_continuous_epsilon)):
            raise AssertionError("nearest-cell discontinuity was not retained as infinite epsilon")

        for filename, expected_utility, expected_audit in (
            (row.uniform_repair_file, row.uniform_repair_utility, row.uniform_repair_epsilon_audit),
            (row.tv_projection_file, row.tv_projection_utility, row.tv_projection_epsilon_audit),
        ):
            report = semantic_verifier.verify_file(DEPLOY / filename)
            if not report.valid or report.representation != "p1-simplicial":
                raise AssertionError(f"strict verifier rejected {filename}")
            close(report.utility_audit, float(expected_utility), 2e-7)
            close(report.epsilon_audit, float(expected_audit), 2e-7)

        cfem = r16[(r16.benchmark == row.benchmark) & np.isclose(r16.epsilon, row.epsilon)].iloc[0]
        close(float(cfem.utility), row.cfem_refine_utility, 5e-10)
        reduction = 100.0 * (1.0 - row.cfem_refine_utility / row.tv_projection_utility)
        close(reduction, row.cfem_reduction_vs_tv_projection_pct, 5e-10)
        if not row.cfem_refine_utility < row.tv_projection_utility:
            raise AssertionError("CFEM does not beat the retained P1 repair")
    return rows


def verify_city() -> pd.DataFrame:
    rows = pd.read_csv(RESULTS / "r17_city20.csv")
    provenance = json.loads((RESULTS / "r17_city20_provenance.json").read_text())
    if len(rows) != 9 or provenance.get("grid_n") != 20:
        raise AssertionError("city coverage/provenance mismatch")
    if set(np.round(rows.epsilon, 8)) != {0.2, 0.8, 1.6}:
        raise AssertionError("city epsilon coverage mismatch")

    for row in rows.itertuples():
        float_path = CITY / row.cfem_float_file
        with np.load(float_path, allow_pickle=False) as data:
            vertices = np.asarray(data["vertices"], dtype=float)
            triangles = np.asarray(data["triangles"], dtype=np.int64)
            z = np.asarray(data["z"], dtype=float)
            coords = np.asarray(data["objective_coords"], dtype=float)
            prior = np.asarray(data["prior"], dtype=float)
            loss = np.asarray(data["task_loss"], dtype=float)
            epsilon = float(np.asarray(data["epsilon"]).item())
        grid = make_grid(coords, 20, 20)
        if not np.array_equal(vertices, grid.vertices) or not np.array_equal(triangles, grid.triangles):
            raise AssertionError("city mesh mismatch")
        tri_ids, tri_weights = basis(coords, grid, triangular=True)
        float_utility = float(np.sum(prior[:, None] * loss * deploy_cfem(z, tri_ids, tri_weights)))
        close(float_utility, row.cfem_float_utility, 5e-9)
        close(audit_cfem(z, grid), row.cfem_float_epsilon_audit, 5e-9)

        exact_path = ROOT / row.cfem_exact_file
        with np.load(exact_path, allow_pickle=False) as data:
            counts = np.asarray(data["probability_counts"], dtype=np.int64)
            denominator = int(np.asarray(data["probability_denominator"]).item())
            exact_triangles = np.asarray(data["triangles"], dtype=np.int64)
        if not np.array_equal(exact_triangles, triangles):
            raise AssertionError("exact city triangle mismatch")
        if not np.all(np.sum(counts, axis=1, dtype=object) == denominator):
            raise AssertionError("exact city normalization mismatch")
        qz = counts.astype(float) / denominator
        qutility = float(np.sum(prior[:, None] * loss * deploy_cfem(qz, tri_ids, tri_weights)))
        close(qutility, row.cfem_exact_quantized_utility, 2e-9)
        exact_audit = audit_cones_exact(
            exact_vertices(vertices), triangles, counts, denominator,
            Fraction(str(epsilon)), 1,
        )
        close(float(exact_audit["audit_ratio_float"]), row.cfem_exact_audit_ratio, 2e-10)

        aipo_path = CITY / row.aipo_file
        with np.load(aipo_path, allow_pickle=False) as data:
            anchors = np.asarray(data["anchor_probabilities"], dtype=float)
            acoords = np.asarray(data["objective_coords"], dtype=float)
            aprior = np.asarray(data["prior"], dtype=float)
            aloss = np.asarray(data["task_loss"], dtype=float)
            candidates = np.asarray(data["candidate_values"], dtype=float)
        if not np.array_equal(acoords, coords) or not np.allclose(aprior, prior, atol=0, rtol=0):
            raise AssertionError("AIPO workload mismatch")
        box_ids, box_weights = basis(coords, grid, triangular=False)
        autility = float(np.sum(prior[:, None] * loss * deploy_aipo(anchors, box_ids, box_weights)))
        close(autility, row.aipo_best_deployed_utility, 2e-8)
        close(float(np.min(candidates)), row.aipo_best_deployed_utility, 2e-8)
        aaudit = audit_aipo_anchor_budget(anchors, grid, epsilon)
        close(float(aaudit["normalized_epsilon_bound"]) / epsilon, row.aipo_audit_ratio, 2e-8)

        reduction = 100.0 * (1.0 - row.cfem_exact_quantized_utility / row.aipo_best_deployed_utility)
        close(reduction, row.cfem_reduction_vs_best_aipo_pct, 2e-8)
        if not row.cfem_exact_quantized_utility < row.aipo_best_deployed_utility:
            raise AssertionError("city comparison is not a CFEM win")

    if int((rows.cfem_exact_quantized_utility < rows.aipo_best_deployed_utility).sum()) != 9:
        raise AssertionError("city aggregate win count mismatch")
    return rows


def verify_assets() -> None:
    names = [
        "r17_measured_macros.tex",
        "r17_lpbd_deployment_table.tex",
        "r17_city_summary_table.tex",
        "r17_city_full_table.tex",
        "r17_recent_status_table.tex",
    ]
    for name in names:
        a = (ROOT / "paper_tables" / name).read_bytes()
        b = (ROOT.parent / "source" / "tables" / name).read_bytes()
        if a != b:
            raise AssertionError(f"paper asset mismatch: {name}")


def main() -> None:
    deployment = verify_deployment()
    city = verify_city()
    verify_assets()
    print(
        "PASS: R17 replayed 3 LP+BD deployment ladders, "
        f"{len(city)} matched 20x20 city rows, exact count cones, and paper assets; "
        f"CFEM wins {int((city.cfem_exact_quantized_utility < city.aipo_best_deployed_utility).sum())}/9 city rows "
        f"and {int((deployment.cfem_refine_utility < deployment.tv_projection_utility).sum())}/3 continuous-repair rows"
    )


if __name__ == "__main__":
    main()
