#!/usr/bin/env python3
"""Optimizer-free verification of the CFEM R15 recent-baseline records."""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

import recent_baselines as rb
import run_evaluation as base

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
MECH = ROOT / "mechanisms" / "r15_recent"


def close(actual: float, expected: float, tol: float = 5e-9) -> None:
    if not math.isfinite(actual) or abs(actual - expected) > tol:
        raise AssertionError(f"numeric mismatch: {actual} != {expected} (tol={tol})")


def stem(method: str, benchmark: str, epsilon: float) -> str:
    prefix = "constopt" if method == "ConstOPT-port" else "lpbd"
    return f"{prefix}_{benchmark}_p1_eps{epsilon:.1f}"


def verify_mechanism(row: pd.Series) -> dict[str, object]:
    name = stem(str(row.method), str(row.benchmark), float(row.epsilon))
    npz_path, json_path = MECH / f"{name}.npz", MECH / f"{name}.json"
    if not npz_path.is_file() or not json_path.is_file():
        raise AssertionError(f"missing retained mechanism: {name}")
    with np.load(npz_path, allow_pickle=False) as archive:
        p = np.asarray(archive["probabilities"], dtype=np.float64)
    meta = json.loads(json_path.read_text())
    benchmark = base.build_benchmark(str(row.benchmark))
    if p.shape != (len(benchmark.points), benchmark.loss.shape[1]):
        raise AssertionError(f"shape mismatch: {name}")
    if not np.all(np.isfinite(p)) or np.any(p < 0):
        raise AssertionError(f"invalid probability: {name}")
    if not np.allclose(p.sum(axis=1), 1.0, atol=2e-9, rtol=0):
        raise AssertionError(f"normalization failed: {name}")
    float_audit = rb.node_privacy_audit(p, float(row.epsilon))
    if not math.isfinite(float_audit):
        raise AssertionError(f"floating diagnostic failed: {name}")
    exact = rb.exact_node_privacy_audit(p, float(row.epsilon))
    if exact["method"] != "exact-dyadic-taylor-lower-v1":
        raise AssertionError("bad exact audit method")
    utility = base.utility(benchmark.prior, benchmark.loss, p)
    close(utility, float(row.utility), 5e-9)
    close(float_audit, float(row.epsilon_audit), 5e-7)
    close(float(meta["utility"]), float(row.utility), 5e-12)
    if meta["method"] != row.method or meta["benchmark"] != row.benchmark:
        raise AssertionError(f"identity mismatch: {name}")
    return exact


def main() -> None:
    candidates = pd.read_csv(RESULTS / "r15_constopt_candidates.csv")
    selected = pd.read_csv(RESULTS / "r15_constopt_selected.csv")
    lpbd = pd.read_csv(RESULTS / "r15_lpbd_results.csv")
    history = pd.read_csv(RESULTS / "r15_lpbd_history.csv")
    matched = pd.read_csv(RESULTS / "r15_matched_baselines_enriched.csv")
    summary = pd.read_csv(RESULTS / "r15_matched_summary.csv")
    native = pd.read_csv(RESULTS / "r15_recent_native_context.csv")
    provenance = json.loads((RESULTS / "r15_recent_baseline_provenance.json").read_text())

    instances = {(b, e) for b in rb.BENCHMARKS for e in rb.P1_EPSILONS}
    if len(candidates) != len(instances) * len(rb.CONSTOPT_CONFIGS):
        raise AssertionError("candidate count mismatch")
    configs = {(int(r.replacement_count), float(r.lambda_multiplier)) for r in candidates.itertuples()}
    if configs != set(rb.CONSTOPT_CONFIGS):
        raise AssertionError(f"configuration mismatch: {configs}")
    if {(r.benchmark, float(r.epsilon)) for r in selected.itertuples()} != instances or len(selected) != 9:
        raise AssertionError("selected coverage mismatch")
    audits = []
    for _, row in selected.iterrows():
        group = candidates[(candidates.benchmark == row.benchmark) & np.isclose(candidates.epsilon, row.epsilon)]
        close(float(row.utility), float(group.utility.min()), 5e-9)
        audits.append(verify_mechanism(row))

    if set(lpbd.benchmark) != set(rb.BENCHMARKS) or len(lpbd) != 3 or not np.allclose(lpbd.epsilon, .8):
        raise AssertionError("LP+BD coverage mismatch")
    for _, row in lpbd.iterrows():
        audits.append(verify_mechanism(row))
        if float(row.benders_absolute_gap) > rb.BENDERS_ABS_GAP + 1e-4:
            raise AssertionError("LP+BD gap exceeds threshold")
        h = history[history.benchmark == row.benchmark]
        if h.empty or int(h.iteration.max()) != int(row.iterations):
            raise AssertionError("LP+BD history mismatch")
        close(float(h.iloc[-1].absolute_gap), float(row.benders_pre_repair_upper_bound - row.benders_lower_bound), 2e-8)

    required = {"CFEM", "AIPO", "ConstOPT-port", "LP+BD-port", "EM", "RMP", "Node-LP-LB"}
    if not required.issubset(set(matched.method)):
        raise AssertionError("matched table missing method")
    lower = matched[matched.method == "Node-LP-LB"].set_index(["benchmark", "epsilon"])
    for row in lpbd.itertuples():
        if row.utility + 1e-8 < float(lower.loc[(row.benchmark, row.epsilon), "utility"]):
            raise AssertionError("LP+BD below node lower benchmark")
    cfem = summary[summary.method == "CFEM"].iloc[0]
    if int(cfem.rows) != 9 or (int(cfem.wins_vs_cfem), int(cfem.ties_vs_cfem), int(cfem.losses_vs_cfem)) != (0,9,0):
        raise AssertionError("CFEM summary mismatch")
    for method in ("AIPO", "ConstOPT-port", "EM", "RMP"):
        row = summary[summary.method == method].iloc[0]
        if int(row.rows) != 9 or int(row.losses_vs_cfem) != 9:
            raise AssertionError(f"aggregate mismatch: {method}")
    row = summary[summary.method == "LP+BD-port"].iloc[0]
    if int(row.rows) != 3 or int(row.wins_vs_cfem) != 3:
        raise AssertionError("LP+BD aggregate mismatch")

    expected_native = {"AIPO", "PAnDA-e/p/l", "LR-Geo/LR-Geo-F", "LP+BD", "ConstOPTMech"}
    if set(native.method) != expected_native:
        raise AssertionError("native provenance table mismatch")
    statuses = dict(zip(native.method, native.r15_status))
    if "source pinned only" not in statuses["PAnDA-e/p/l"] or "source pinned only" not in statuses["LR-Geo/LR-Geo-F"]:
        raise AssertionError("source-only boundary missing")
    if provenance.get("schema") != "cfem-r15-recent-baselines-v1":
        raise AssertionError("bad provenance schema")
    if provenance.get("retained_privacy_verifier") != "exact-dyadic-taylor-lower-v1":
        raise AssertionError("bad privacy verifier provenance")
    if set(provenance.get("official_artifacts_not_executed", [])) != {"AIPO MATLAB", "PAnDA MATLAB", "LR-Geo MATLAB"}:
        raise AssertionError("official artifact boundary mismatch")
    if provenance["constopt"]["candidate_count"] != len(candidates):
        raise AssertionError("candidate provenance mismatch")
    if len(audits) != 12 or any(int(x["ordered_inequalities"]) <= 0 for x in audits):
        raise AssertionError("exact audit coverage mismatch")

    print("PASS: 9 selected ConstOPT ports, 3 retained LP+BD mechanisms, 36 tuning candidates, exact node audits, gaps, summaries, and source pins")


if __name__ == "__main__":
    main()
