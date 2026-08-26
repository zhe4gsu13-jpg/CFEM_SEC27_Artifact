#!/usr/bin/env python3
"""Generate the R15 matched recent-baseline records (optimizer-bearing)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

import recent_baselines as rb
import run_evaluation as base

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
MECH = ROOT / "mechanisms" / "r15_recent"
RESULTS.mkdir(exist_ok=True)
MECH.mkdir(parents=True, exist_ok=True)


def clean(value):
    if isinstance(value, (np.integer,)): return int(value)
    if isinstance(value, (np.floating,)): return float(value)
    if isinstance(value, (np.bool_,)): return bool(value)
    return value


def save_mechanism(record: dict[str, object], probabilities: np.ndarray) -> None:
    prefix = "constopt" if record["method"] == "ConstOPT-port" else "lpbd"
    name = f"{prefix}_{record['benchmark']}_p1_eps{float(record['epsilon']):.1f}"
    np.savez_compressed(MECH / f"{name}.npz", probabilities=np.asarray(probabilities, dtype=np.float64))
    payload = {str(k): clean(v) for k, v in record.items()}
    payload.update({
        "schema": "cfem-r15-retained-baseline-v1",
        "probability_file": f"{name}.npz",
        "privacy_verifier": "exact-dyadic-taylor-lower-v1",
    })
    (MECH / f"{name}.json").write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")


def run() -> None:
    candidates: list[dict[str, object]] = []
    candidate_tables: dict[tuple[str, float, int, float], np.ndarray] = {}
    for benchmark_name in rb.BENCHMARKS:
        benchmark = base.build_benchmark(benchmark_name)
        for epsilon in rb.P1_EPSILONS:
            for replacement_count, lambda_multiplier in rb.CONSTOPT_CONFIGS:
                record, probabilities = rb.constopt_candidate(
                    benchmark, epsilon, replacement_count, lambda_multiplier
                )
                candidates.append(record)
                candidate_tables[(benchmark_name, epsilon, replacement_count, lambda_multiplier)] = probabilities
                print(
                    f"ConstOPT {benchmark_name} eps={epsilon:.1f} r={replacement_count} "
                    f"lambda={lambda_multiplier:g} loss={record['utility']:.6f}"
                )
    candidate_df = pd.DataFrame(candidates).sort_values(
        ["benchmark", "epsilon", "utility", "replacement_count", "lambda_multiplier"]
    )
    candidate_df.to_csv(RESULTS / "r15_constopt_candidates.csv", index=False)
    selected = candidate_df.groupby(["benchmark", "epsilon"], sort=False, as_index=False).first()
    selected = selected.sort_values(["benchmark", "epsilon"])
    selected.to_csv(RESULTS / "r15_constopt_selected.csv", index=False)
    for row in selected.itertuples(index=False):
        key = (row.benchmark, float(row.epsilon), int(row.replacement_count), float(row.lambda_multiplier))
        save_mechanism(row._asdict(), candidate_tables[key])

    lpbd_records: list[dict[str, object]] = []
    history_records: list[dict[str, object]] = []
    for benchmark_name in rb.BENCHMARKS:
        benchmark = base.build_benchmark(benchmark_name)
        record, probabilities, history = rb.lpbd_port(benchmark, 0.8)
        lpbd_records.append(record)
        for item in history:
            history_records.append({"benchmark": benchmark_name, "epsilon": 0.8, **item})
        save_mechanism(record, probabilities)
        print(
            f"LP+BD {benchmark_name} loss={record['utility']:.6f} "
            f"gap={record['benders_absolute_gap']:.6f} iterations={record['iterations']}"
        )
    lpbd_df = pd.DataFrame(lpbd_records).sort_values("benchmark")
    history_df = pd.DataFrame(history_records).sort_values(["benchmark", "iteration"])
    lpbd_df.to_csv(RESULTS / "r15_lpbd_results.csv", index=False)
    history_df.to_csv(RESULTS / "r15_lpbd_history.csv", index=False)

    primary = pd.read_csv(RESULTS / "primary_results.csv")
    existing = primary[
        (primary.metric_p == 1)
        & primary.benchmark.isin(rb.BENCHMARKS)
        & primary.epsilon.isin(rb.P1_EPSILONS)
        & primary.method.isin(["CFEM", "AIPO", "AIPO-R", "EM", "RMP", "Grid-LP", "Node-LP-LB"])
    ].copy()
    common_columns = sorted(set(existing.columns) | set(selected.columns) | set(lpbd_df.columns))
    matched = pd.concat(
        [existing.reindex(columns=common_columns), selected.reindex(columns=common_columns), lpbd_df.reindex(columns=common_columns)],
        ignore_index=True,
    )
    matched.to_csv(RESULTS / "r15_matched_baselines.csv", index=False)

    lower = matched[matched.method == "Node-LP-LB"][
        ["benchmark", "epsilon", "utility"]
    ].rename(columns={"utility": "node_lp_utility"})
    enriched = matched.merge(lower, on=["benchmark", "epsilon"], how="left")
    enriched["excess_pct"] = (enriched.utility / enriched.node_lp_utility - 1.0) * 100.0
    cfem = enriched[enriched.method == "CFEM"][["benchmark", "epsilon", "utility"]].rename(
        columns={"utility": "cfem_utility"}
    )
    enriched = enriched.merge(cfem, on=["benchmark", "epsilon"], how="left")
    tol = 1e-9
    enriched["comparison_vs_cfem"] = np.where(
        enriched.utility < enriched.cfem_utility - tol, "W",
        np.where(enriched.utility > enriched.cfem_utility + tol, "L", "T"),
    )
    enriched.to_csv(RESULTS / "r15_matched_baselines_enriched.csv", index=False)

    aggregate_methods = ["LP+BD-port", "CFEM", "AIPO", "ConstOPT-port", "EM", "RMP"]
    summary_rows = []
    for method in aggregate_methods:
        rows = enriched[enriched.method == method]
        if rows.empty: continue
        counts = rows.comparison_vs_cfem.value_counts()
        summary_rows.append({
            "method": method,
            "rows": len(rows),
            "median_excess_pct": float(rows.excess_pct.median()),
            "max_excess_pct": float(rows.excess_pct.max()),
            "wins_vs_cfem": int(counts.get("W", 0)),
            "ties_vs_cfem": int(counts.get("T", 0)),
            "losses_vs_cfem": int(counts.get("L", 0)),
            "median_total_seconds": float(rows.total_seconds.median()),
        })
    summary = pd.DataFrame(summary_rows)
    summary.to_csv(RESULTS / "r15_matched_summary.csv", index=False)

    native = pd.DataFrame([
        {
            "method": "AIPO", "venue": "USENIX Security 2026", "guarantee": "pure continuous mDP",
            "source_pin": "official DOI recorded in OFFICIAL_AIPO_REPRODUCTION.md",
            "r15_status": "independent matched port + exact deployed audit; official MATLAB not executed",
        },
        {
            "method": "PAnDA-e/p/l", "venue": "ACM CCS 2025", "guarantee": "probabilistic mDP",
            "source_pin": "paopao128/CCS-2025-PAnDA@a3dbf85686153550249e75af486038654c763af3",
            "r15_status": "source pinned only; official MATLAB/toolboxes unavailable",
        },
        {
            "method": "LR-Geo/LR-Geo-F", "venue": "PoPETs 2025", "guarantee": "high-probability cross-user Geo-I",
            "source_pin": "chenxiunt/LocalRelevant_Geo-Obfuscation@d0a1f295db85889f91b6b6b08955c3bc2be8bf96",
            "r15_status": "source pinned only; official MATLAB/toolboxes unavailable",
        },
        {
            "method": "LP+BD", "venue": "IJCAI 2024", "guarantee": "pure finite-node mDP",
            "source_pin": "paper architecture; independent SciPy/HiGHS port in recent_baselines.py",
            "r15_status": "matched BD port executed; not official MATLAB/k-m-DV",
        },
        {
            "method": "ConstOPTMech", "venue": "UAI 2022", "guarantee": "pure finite-node mDP",
            "source_pin": "paper Algorithm 1; independent SciPy/HiGHS port in recent_baselines.py",
            "r15_status": "matched Algorithm-1 port executed; native objective generalized",
        },
    ])
    native.to_csv(RESULTS / "r15_recent_native_context.csv", index=False)

    provenance = {
        "schema": "cfem-r15-recent-baselines-v1",
        "matched_benchmarks": list(rb.BENCHMARKS),
        "matched_epsilons": list(rb.P1_EPSILONS),
        "metric_p": 1,
        "retained_privacy_verifier": "exact-dyadic-taylor-lower-v1",
        "constopt": {
            "configurations": [list(x) for x in rb.CONSTOPT_CONFIGS],
            "candidate_count": len(candidate_df),
            "scope": "independent matched-objective Algorithm-1 port",
        },
        "lpbd": {
            "partition": "deterministic 2x2 rectangular",
            "matched_epsilon": 0.8,
            "absolute_gap_threshold": rb.BENDERS_ABS_GAP,
            "maximum_retained_gap": float(lpbd_df.benders_absolute_gap.max()),
            "scope": "independent master/subproblem port, not official MATLAB/k-m-DV",
        },
        "official_artifacts_not_executed": ["AIPO MATLAB", "PAnDA MATLAB", "LR-Geo MATLAB"],
        "reason": "MATLAB and required proprietary toolboxes were unavailable in the build environment",
    }
    (RESULTS / "r15_recent_baseline_provenance.json").write_text(
        json.dumps(provenance, indent=2, sort_keys=True) + "\n"
    )
    print(summary.to_string(index=False))


if __name__ == "__main__":
    run()
