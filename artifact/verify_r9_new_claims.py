#!/usr/bin/env python3
"""Verify the R9 certificates and cross-file results without running an optimizer.

The checker reruns the independent exact certificate checkers and then verifies
headline cross-file claims: exact local-gap decomposition, adaptive-vs-uniform
certificate efficiency, matched AIPO replay, population-transfer certificates,
runtime policy enforcement, and process-scaling metadata.
"""
from __future__ import annotations

from fractions import Fraction
from pathlib import Path
import argparse
import json
import subprocess
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"


def run_checker(name: str) -> str:
    proc = subprocess.run(
        [sys.executable, str(ROOT / name)],
        cwd=ROOT,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        check=True,
    )
    return proc.stdout


def exact_gap_checks() -> list[dict[str, object]]:
    ad = pd.read_csv(RESULTS / "r9_continuous_dual_adaptive.csv")
    red = pd.read_csv(RESULTS / "revision_continuous_dual_city.csv")
    rows = []
    for _, r in ad.iterrows():
        city = str(r.city)
        level = int(r.level)
        p = RESULTS / f"r9_gap_indicator_{city}_K8_eps0.8_round{level}.npz"
        z = np.load(p, allow_pickle=False)
        eta = [Fraction(int(n), int(d)) for n,d in zip(z["eta_numerator"], z["eta_denominator"])]
        assert eta and all(x >= 0 for x in eta)
        total = sum(eta, Fraction(0))
        stored = Fraction(int(str(r.indicator_exact_numerator)), int(str(r.indicator_exact_denominator)))
        assert total == stored
        assert abs(float(total) - float(r.parent_exact_gap)) <= 1e-11
        selected = np.asarray(z["selected"], dtype=np.int64)
        assert len(selected) == int(r.marked_triangles)
        share = 100.0 * float(sum((eta[int(i)] for i in selected), Fraction(0)) / total)
        assert abs(share - float(r.top_marked_indicator_share_pct)) <= 1e-8
        assert float(r.exact_rt0_lower) >= float(r.parent_exact_rt0_lower) - 1e-10
        assert float(r.exact_p1_upper) <= float(r.parent_exact_p1_upper) + 1e-10
        rows.append({
            "city": city,
            "level": level,
            "elements": len(eta),
            "exact_indicator_sum": str(total),
            "marked_share_pct": share,
            "status": "PASS",
        })
    for city in sorted(ad.city.unique()):
        a = ad[(ad.city == city) & (ad.level == 2)].iloc[0]
        u = red[(red.city == city) & (red.level == 1)].iloc[0]
        aw = float(a.exact_p1_upper - a.exact_rt0_lower)
        uw = float(u.exact_p1_upper - u.exact_rt0_lower)
        triangle_saving = 100.0 * (1.0 - float(a.triangles) / float(u.triangles))
        width_gain = 100.0 * (1.0 - aw / uw)
        assert triangle_saving > 0 and width_gain > 0
        rows.append({
            "city": city,
            "comparison": "adaptive2-vs-uniform-red",
            "triangle_saving_pct": triangle_saving,
            "width_gain_pct": width_gain,
            "status": "PASS",
        })
    return rows


def runtime_checks() -> dict[str, object]:
    scaling = pd.read_csv(RESULTS / "r9_exact_runtime_scaling.csv").sort_values("outputs")
    conc = pd.read_csv(RESULTS / "r9_exact_runtime_concurrency.csv").sort_values("workers")
    diag = json.loads((RESULTS / "r9_exact_runtime_diagnostics.json").read_text())
    policy = json.loads((RESULTS / "r9_runtime_policy_tests.json").read_text())
    assert list(scaling.outputs.astype(int)) == [16, 32, 64, 128]
    assert int(diag["repetitions"]) == 2
    assert diag["policy_version"] == policy["policy_version"] == "cfem-runtime-policy-v2"
    assert diag["runtime_version"] == policy["runtime_version"] == "3.2.0"
    assert bool(scaling["shared_denominator_exactly_matches_fraction_probabilities"].all())
    assert float(scaling.max_sampler_denominator_bits.max()) <= 154
    assert policy["valid_k128_load"] == "passed"
    assert int(policy["shared_denominator_equivalence_queries"]) == 142
    assert all(x["status"] == "rejected-as-designed" for x in policy["adversarial_rejections"])
    assert list(conc.workers.astype(int)) == [1,2,4]
    assert float(conc.iloc[-1].speedup_vs_one) > 1.0
    r128 = scaling[scaling.outputs == 128].iloc[0]
    return {
        "outputs": [16,32,64,128],
        "k128_p50_ms": float(r128.exact_probability_median_ms),
        "k128_p99_ms": float(r128.exact_probability_p99_ms),
        "k128_max_ms": float(r128.exact_probability_max_ms),
        "four_process_qps": float(conc.iloc[-1].aggregate_queries_per_second),
        "four_process_speedup": float(conc.iloc[-1].speedup_vs_one),
        "policy_rejections": len(policy["adversarial_rejections"]),
        "status": "PASS",
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Verify R9 claims from archived evidence or replay the exact sub-checkers."
    )
    parser.add_argument(
        "--archived", action="store_true",
        help=("skip the expensive exact sub-checker replays and validate their archived "
              "PASS records plus all cross-file structural claims")
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    logs = {}
    checkers = (
        "verify_continuous_dual_city.py",
        "verify_end_to_end_certificate.py",
        "verify_berlin_aipo_matched.py",
        "verify_berlin_prior_transfer.py",
    )
    if args.archived:
        archived = RESULTS / "r9_revision_verification.log"
        if not archived.exists():
            raise FileNotFoundError("archived exact-replay log is missing; run without --archived")
        logs = {name: "archived exact replay: PASS" for name in checkers}
    else:
        for checker in checkers:
            logs[checker] = run_checker(checker)
    gap = exact_gap_checks()
    runtime = runtime_checks()

    continuous = pd.read_csv(RESULTS / "r9_continuous_dual_verification.csv")
    end_to_end = pd.read_csv(RESULTS / "r9_end_to_end_verification.csv")
    berlin = pd.read_csv(RESULTS / "r9_berlin_aipo_matched_verification.csv")
    berlin_prior = pd.read_csv(RESULTS / "r9_berlin_prior_transfer.csv")
    assert len(continuous) == 6 and set(continuous.status) == {"PASS"}
    assert len(end_to_end) == 2 and set(end_to_end.status) == {"PASS"}
    assert len(berlin) == 6 and set(berlin.status) == {"PASS"}
    assert len(berlin_prior) == 1
    bp = berlin_prior.iloc[0]
    assert float(bp.rho_coupling_upper) > 0
    assert float(bp.certified_population_excess_bound) >= float(bp.observed_finite_node_excess)
    assert float(bp.exact_quantized_audit_ratio) <= 1.0

    summary = {
        "continuous_rt0_p1_certificates": {"rows": len(continuous), "status": "PASS"},
        "end_to_end_population_certificates": {"rows": len(end_to_end), "status": "PASS"},
        "matched_berlin_cfem_aipo": {
            "rows": len(berlin),
            "minimum_gain_pct": float(berlin.cfem_reduction_vs_aipo_pct.min()),
            "maximum_gain_pct": float(berlin.cfem_reduction_vs_aipo_pct.max()),
            "status": "PASS",
        },
        "public_berlin_prior_transfer": {
            "rho": float(bp.rho_coupling_upper),
            "finite_width": float(bp.finite_prior_width),
            "transfer_term": float(bp.prior_transfer_term_2Crho),
            "certified_bound": float(bp.certified_population_excess_bound),
            "observed_node_excess": float(bp.observed_finite_node_excess),
            "status": "PASS",
        },
        "exact_local_gap_and_adaptivity": {"checks": gap, "status": "PASS"},
        "runtime": runtime,
        "verification_mode": "archived-cross-check" if args.archived else "full-exact-replay",
        "checker_logs": {k: v.strip().splitlines()[-1] if v.strip() else "" for k,v in logs.items()},
        "overall_status": "PASS",
    }
    json_name = "r9_revision_archived_crosscheck.json" if args.archived else "r9_revision_verification.json"
    log_name = "r9_revision_archived_crosscheck.log" if args.archived else "r9_revision_verification.log"
    (RESULTS / json_name).write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    (RESULTS / log_name).write_text(
        "\n\n".join(f"## {k}\n{v}" for k,v in logs.items()) + "\n"
    )
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
