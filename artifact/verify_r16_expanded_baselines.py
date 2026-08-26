#!/usr/bin/env python3
"""Optimizer-free replay of all R16 performance and expanded-baseline claims."""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

import run_evaluation as base
import run_r16_audit_baselines as audit
import run_r16_cgp_context as cgpmod
import semantic_verifier

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
REFINED = ROOT / "mechanisms" / "r16_refined"
AUDIT = ROOT / "mechanisms" / "r16_audit"
CGP = ROOT / "mechanisms" / "r16_cgp"


def close(actual: float, expected: float, tol: float = 5e-8) -> None:
    if math.isinf(expected):
        if not math.isinf(actual):
            raise AssertionError(f"expected infinity, got {actual}")
        return
    if not math.isfinite(actual) or abs(actual - expected) > tol:
        raise AssertionError(f"numeric mismatch: {actual} != {expected} (tol={tol})")


def verify_refined() -> tuple[pd.DataFrame, pd.DataFrame]:
    rows = pd.read_csv(RESULTS / "r16_refined_cfem.csv")
    provenance = json.loads((RESULTS / "r16_refined_cfem_provenance.json").read_text())
    if len(rows) != 9 or set(rows.benchmark) != {"grid", "corridor", "bridges"}:
        raise AssertionError("refined CFEM coverage mismatch")
    if set(np.round(rows.epsilon, 8)) != {0.2, 0.8, 1.6}:
        raise AssertionError("refined epsilon coverage mismatch")
    policy = provenance.get("policy", {})
    expected_policy = {
        "screen_mesh_n": 12,
        "final_mesh_n": 24,
        "active_threshold": 1e-9,
        "tie_break": 1e-10,
        "selected_after_r15_pilot": True,
        "same_policy_all_r16_rows": True,
        "per_row_baseline_tuning": False,
        "process_isolation": "one fresh worker per workload-budget row",
    }
    if policy != expected_policy:
        raise AssertionError(f"unexpected refinement policy: {policy}")

    for row in rows.itertuples():
        path = REFINED / row.mechanism_file
        result = semantic_verifier.verify_file(path)
        if not result.valid or result.representation != "p1-simplicial":
            raise AssertionError(f"strict verifier rejected {path.name}")
        if result.method != "CFEM-Refine" or result.benchmark != row.benchmark:
            raise AssertionError("refined mechanism identity mismatch")
        close(result.epsilon_audit, float(row.epsilon_audit), 2e-7)
        close(result.utility_audit, float(row.utility), 2e-7)
        if result.active_outputs != int(row.active_output_count):
            raise AssertionError("active support mismatch")
        with np.load(path, allow_pickle=False) as data:
            z = np.asarray(data["z"], dtype=np.float64)
        if not np.allclose(z.sum(axis=1), 1.0, atol=2e-9, rtol=0):
            raise AssertionError("refined mechanism normalization failure")
        if np.any(z < 0) or not np.isfinite(z).all():
            raise AssertionError("refined mechanism invalid coefficient")

    combined = pd.read_csv(RESULTS / "r16_matched_baselines_enriched.csv")
    summary = pd.read_csv(RESULTS / "r16_matched_summary.csv")
    required = {"Node-LP-LB", "LP+BD-port", "CFEM-Refine", "AIPO", "ConstOPT-port", "EM", "RMP"}
    if not required.issubset(set(combined.method)):
        raise AssertionError("expanded matched table missing methods")
    lower = combined[combined.method == "Node-LP-LB"].set_index(["benchmark", "epsilon"])
    for row in rows.itertuples():
        node = float(lower.loc[(row.benchmark, row.epsilon), "utility"])
        expected = 100.0 * (row.utility / node - 1.0)
        actual = float(
            combined[
                (combined.method == "CFEM-Refine")
                & (combined.benchmark == row.benchmark)
                & np.isclose(combined.epsilon, row.epsilon)
            ].iloc[0].excess_pct
        )
        close(actual, expected, 1e-9)
    s = summary.set_index("method")
    close(float(s.loc["CFEM-Refine", "median_excess_pct"]), 3.908984313090002, 5e-7)
    close(float(s.loc["CFEM-Refine", "max_excess_pct"]), 12.561970906603648, 5e-7)
    if tuple(int(s.loc[m, c]) for c in ("wins_vs_cfem", "ties_vs_cfem", "losses_vs_cfem") for m in []) != ():
        raise AssertionError("unreachable")
    for method in ("AIPO", "ConstOPT-port", "EM", "RMP"):
        if int(s.loc[method, "losses_vs_cfem"]) != 9:
            raise AssertionError(f"{method} aggregate comparison mismatch")
    if int(s.loc["LP+BD-port", "wins_vs_cfem"]) != 3:
        raise AssertionError("LP+BD aggregate comparison mismatch")
    if int(s.loc["CFEM-Refine", "ties_vs_cfem"]) != 9:
        raise AssertionError("CFEM self-comparison mismatch")
    return rows, combined


def verify_auditors() -> None:
    fields = pd.read_csv(RESULTS / "r16_audit_fields.csv")
    trials = pd.read_csv(RESULTS / "r16_auditor_pair_oracle.csv")
    trial_detail = pd.read_csv(RESULTS / "r16_auditor_pair_oracle_trials.csv")
    discovery = pd.read_csv(RESULTS / "r16_auditor_discovery.csv")
    discovery_detail = pd.read_csv(RESULTS / "r16_auditor_discovery_trials.csv")
    provenance = json.loads((RESULTS / "r16_auditor_provenance.json").read_text())
    if provenance.get("schema") != "cfem-r16-auditor-comparison-v1":
        raise AssertionError("bad auditor provenance")
    if provenance.get("source_pins", {}).get("BayBox-Cat") != "stoneboat/fdp-estimation@8da5d501f2504c692c682f0c21f56808b2aa2ff1":
        raise AssertionError("BayBox source pin mismatch")
    for value in provenance["baseline_scope"].values():
        if not any(marker in value for marker in ("paper-defined", "not official", "official USENIX'25")):
            raise AssertionError("auditor implementation boundary missing")

    with np.load(AUDIT / "r16_audit_fields.npz", allow_pickle=False) as data:
        vertices = np.asarray(data["vertices"], dtype=np.float64)
        triangles = np.asarray(data["triangles"], dtype=np.int64)
        _, expected_triangles, gradients = base.regular_mesh(audit.MESH_N, length=1.0)
        if not np.array_equal(triangles, expected_triangles):
            raise AssertionError("audit mesh mismatch")
        index = fields.set_index("case")
        for case in fields.case:
            z = np.asarray(data[f"z_{case.replace('-', '_')}"])
            exact = base.audit_cfem(z, triangles, gradients, 1)
            close(exact, float(index.loc[case, "exact_field_epsilon"]), 5e-9)
            ia, ib = int(index.loc[case, "input_a"]), int(index.loc[case, "input_b"])
            p, q = audit.normalize(z[ia]), audit.normalize(z[ib])
            pair = audit.pair_epsilon(p, q)
            close(pair, float(index.loc[case, "true_pair_epsilon"]), 5e-10)
            detected = exact > audit.CLAIM_PER_UNIT + 1e-12
            if detected != bool(index.loc[case, "exact_detected"]):
                raise AssertionError("exact detection flag mismatch")

    expected_cases = {"valid", "smooth-overbudget", "rare-ratio", "boundary-needle", "zero-jump"}
    expected_methods = {"Eureka-Cat", "BayBox-Cat", "BitsTrans-MR"}
    if set(fields.case) != expected_cases or set(trials.method) != expected_methods:
        raise AssertionError("auditor coverage mismatch")
    if len(trial_detail) != 5 * 3 * 3 * 300:
        raise AssertionError("pair-oracle trial-detail coverage mismatch")
    detail_group = trial_detail.groupby(["case", "method", "sample_budget"], sort=True).agg(
        trials=("detected", "size"), detection_rate=("detected", "mean"), median_score=("score", "median")
    ).reset_index()
    joined = trials.merge(detail_group, on=["case", "method", "sample_budget"], suffixes=("", "_detail"))
    if len(joined) != len(trials) or not np.all(joined.trials == joined.trials_detail):
        raise AssertionError("pair-oracle detailed trial counts mismatch")
    if not np.allclose(joined.detection_rate, joined.detection_rate_detail, atol=1e-15, rtol=0, equal_nan=True):
        raise AssertionError("pair-oracle detailed detection rates mismatch")
    if not np.allclose(joined.median_score, joined.median_score_detail, atol=1e-15, rtol=0, equal_nan=True):
        raise AssertionError("pair-oracle detailed scores mismatch")
    if set(trials.sample_budget) != {1000, 10000, 100000} or not np.all(trials.trials == 300):
        raise AssertionError("auditor budget/trial mismatch")
    if np.any((trials.detection_rate < 0) | (trials.detection_rate > 1)):
        raise AssertionError("invalid detection rate")
    at100 = trials[trials.sample_budget == 100000].pivot(index="case", columns="method", values="detection_rate")
    if not np.allclose(at100.loc["valid"].values, 0.0):
        raise AssertionError("valid field false positives")
    if not np.allclose(at100.loc["rare-ratio"].values, 0.0):
        raise AssertionError("rare-event result changed")
    if not np.allclose(at100.loc["zero-jump"].values, 0.0):
        raise AssertionError("zero-jump result changed")
    if not np.allclose(at100.loc["boundary-needle"].values, 1.0):
        raise AssertionError("boundary pair-oracle result changed")
    if int(fields.exact_detected.sum()) != 4:
        raise AssertionError("exact defect coverage mismatch")
    if set(discovery.random_cells) != {32, 128, 512} or not np.all(discovery.trials == 300):
        raise AssertionError("discovery coverage mismatch")
    if len(discovery_detail) != 3 * 3 * 3 * 300:
        raise AssertionError("discovery trial-detail coverage mismatch")
    dgroup = discovery_detail.groupby(["case", "method", "random_cells"], sort=True).agg(
        trials=("detected", "size"), detection_rate=("detected", "mean")
    ).reset_index()
    djoined = discovery.merge(dgroup, on=["case", "method", "random_cells"], suffixes=("", "_detail"))
    if len(djoined) != len(discovery) or not np.all(djoined.trials == djoined.trials_detail):
        raise AssertionError("discovery detailed trial counts mismatch")
    if not np.allclose(djoined.detection_rate, djoined.detection_rate_detail, atol=1e-15, rtol=0):
        raise AssertionError("discovery detailed detection rates mismatch")
    if np.any((discovery.detection_rate < 0) | (discovery.detection_rate > 1)):
        raise AssertionError("invalid discovery rate")


def verify_cgp() -> None:
    rows = pd.read_csv(RESULTS / "r16_cgp_identity.csv")
    provenance = json.loads((RESULTS / "r16_cgp_provenance.json").read_text())
    if provenance.get("schema") != "cfem-r16-cgp-context-v1" or "not a dominance claim" not in provenance.get("warning", ""):
        raise AssertionError("CGP definition boundary missing")
    bench = cgpmod.identity_benchmark()
    vertices, triangles, gradients = base.regular_mesh(cgpmod.MESH_N)
    ids, weights = base.point_basis(bench.points, cgpmod.MESH_N, True)
    for row in rows[rows.method == "CFEM"].itertuples():
        path = CGP / row.mechanism_file
        with np.load(path, allow_pickle=False) as data:
            z = np.asarray(data["z"], dtype=np.float64)
            stored_vertices = np.asarray(data["vertices"], dtype=np.float64)
            stored_triangles = np.asarray(data["triangles"], dtype=np.int64)
        if not np.allclose(stored_vertices, vertices) or not np.array_equal(stored_triangles, triangles):
            raise AssertionError("CGP-context CFEM mesh mismatch")
        probabilities = base.deploy_cfem(z, ids, weights)
        util = base.utility(bench.prior, bench.loss, probabilities)
        exact = base.audit_cfem(z, triangles, gradients, 2)
        close(util, float(row.expected_l2_error), 2e-8)
        close(exact, float(row.epsilon_audit), 2e-7)
    for row in rows[rows.method == "CGP-Gaussian"].itertuples():
        lhs = float(row.rho) + 2.0 * math.sqrt(float(row.rho) * math.log(1.0 / float(row.delta)))
        close(lhs, float(row.epsilon), 2e-12)
        close(float(row.sigma), 1.0 / math.sqrt(2.0 * float(row.rho)), 2e-12)
        if not (float(row.expected_l2_error) < float(row.unbounded_expected_l2_error)):
            raise AssertionError("projection should not increase distance beyond unbounded expectation")
    pivot = rows.pivot(index="epsilon", columns="method", values="expected_l2_error")
    if not np.all(pivot["CFEM"] < pivot["CGP-Gaussian"]):
        raise AssertionError("CGP-context ordering changed")


def verify_assets() -> None:
    required = {
        "r16_matched_summary_table.tex",
        "r16_eps08_table.tex",
        "r16_auditor_table.tex",
        "r16_cgp_table.tex",
        "r16_recent_status_table.tex",
        "r16_measured_macros.tex",
    }
    for directory in (ROOT / "paper_tables", ROOT.parent / "source" / "tables"):
        missing = [name for name in required if not (directory / name).is_file()]
        if missing:
            raise AssertionError(f"missing R16 assets in {directory}: {missing}")
    source = ROOT.parent / "source" / "tables"
    artifact = ROOT / "paper_tables"
    for name in required:
        if (source / name).read_bytes() != (artifact / name).read_bytes():
            raise AssertionError(f"paper/artifact asset mismatch: {name}")


def main() -> None:
    verify_refined()
    verify_auditors()
    verify_cgp()
    verify_assets()
    print(
        "PASS: 9 strict CFEM-Refine fields, matched summaries, 5 audit fields, "
        "13,500 pair-oracle and 8,100 discovery trials, CGP definition-separated "
        "context, and R16 paper assets"
    )


if __name__ == "__main__":
    main()
