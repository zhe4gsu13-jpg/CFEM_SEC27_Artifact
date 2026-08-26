#!/usr/bin/env python3
"""R16 exact-versus-black-box privacy-auditor comparison.

The black-box baselines are finite-alphabet specializations of the published
methods, not claims of executing their end-to-end reference experiments:

* Eureka-Cat (IEEE S&P 2024): the paper's Bayes-risk-to-delta reduction,
  using a categorical histogram classifier and a held-out Clopper-Pearson
  risk upper bound.
* BayBox-Cat (USENIX Security 2025): the official critical-point rule
  ``beta + omega < f(alpha + omega)`` and the official Hoeffding radius,
  with an empirical likelihood-ratio classifier on the finite alphabet.
* BitsTrans-MR (USENIX Security 2025): the paper's no-interference,
  multiple-run bit channel with a held-out optimal categorical classifier and
  a one-sided binomial confidence bound.

CFEM's white-box result is the deterministic exact audit of every serialized
P1 simplex.  All random experiments use frozen seeds and multinomial count
sampling, which is distributionally identical to drawing individual reports.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from scipy.stats import beta as beta_dist

import run_evaluation as base

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
MECH = ROOT / "mechanisms" / "r16_audit"
RESULTS.mkdir(exist_ok=True)
MECH.mkdir(parents=True, exist_ok=True)

SEED = 2026081201
CLAIM_PER_UNIT = 0.1
MESH_N = 64
TAU = 1e-5
GAMMA = 0.05
TRIALS = 300
SAMPLE_BUDGETS = (1_000, 10_000, 100_000)
METHODS = ("Eureka-Cat", "BayBox-Cat", "BitsTrans-MR")


def cp_upper(k: int, n: int, gamma: float = GAMMA) -> float:
    if n <= 0:
        raise ValueError("n must be positive")
    if k >= n:
        return 1.0
    return float(beta_dist.ppf(1.0 - gamma, k + 1, n - k))


def pure_tradeoff(alpha: float, epsilon: float) -> float:
    return max(0.0, 1.0 - math.exp(epsilon) * alpha, math.exp(-epsilon) * (1.0 - alpha))


def normalize(p: np.ndarray) -> np.ndarray:
    p = np.asarray(p, dtype=np.float64)
    if np.any(p < 0) or not np.isfinite(p).all() or p.sum() <= 0:
        raise ValueError("invalid distribution")
    return p / p.sum()


def empirical_classifier(train_p: np.ndarray, train_q: np.ndarray) -> np.ndarray:
    """Return category decisions, 1 meaning Q; deterministic ties favor P."""
    return np.asarray(train_q > train_p, dtype=np.bool_)


def eureka_one_direction(
    p: np.ndarray,
    q: np.ndarray,
    epsilon: float,
    n_train: int,
    n_test: int,
    rng: np.random.Generator,
) -> float:
    # Eureka's [P]_epsilon distribution includes a null symbol.
    retain = math.exp(-epsilon)
    p0 = np.concatenate((retain * p, [1.0 - retain]))
    q1 = np.concatenate((q, [0.0]))
    tr0 = rng.multinomial(n_train, p0)
    tr1 = rng.multinomial(n_train, q1)
    predict_q = empirical_classifier(tr0, tr1)
    te0 = rng.multinomial(n_test, p0)
    te1 = rng.multinomial(n_test, q1)
    errors = int(te0[predict_q].sum() + te1[~predict_q].sum())
    risk_upper = cp_upper(errors, 2 * n_test)
    return max(0.0, 1.0 - 2.0 * math.exp(epsilon) * risk_upper)


def eureka_detect(
    p: np.ndarray,
    q: np.ndarray,
    epsilon: float,
    n_train: int,
    n_test: int,
    rng: np.random.Generator,
) -> tuple[bool, float]:
    forward = eureka_one_direction(p, q, epsilon, n_train, n_test, rng)
    reverse = eureka_one_direction(q, p, epsilon, n_train, n_test, rng)
    lower_delta = max(forward, reverse)
    return lower_delta > 0.0, lower_delta


def baybox_detect(
    p: np.ndarray,
    q: np.ndarray,
    epsilon: float,
    n_train: int,
    n_test: int,
    rng: np.random.Generator,
) -> tuple[bool, float]:
    # Stage 1: find the empirical critical likelihood-ratio threshold.
    trp = rng.multinomial(n_train, p)
    trq = rng.multinomial(n_train, q)
    smooth = 0.5
    ratio = (trq + smooth) / (trp + smooth)
    candidates = np.unique(np.concatenate(([0.0], ratio, [np.inf])))
    best_margin = float("inf")
    best_decision = np.zeros(len(p), dtype=np.bool_)
    phat, qhat = trp / n_train, trq / n_train
    for eta in candidates:
        decision = ratio > eta
        alpha = float(phat[decision].sum())
        beta = float(qhat[~decision].sum())
        margin = beta - pure_tradeoff(alpha, epsilon)
        if margin < best_margin:
            best_margin = margin
            best_decision = decision

    # Stage 2: independently estimate the selected critical point.
    tep = rng.multinomial(n_test, p)
    teq = rng.multinomial(n_test, q)
    alpha = float(tep[best_decision].sum() / n_test)
    beta = float(teq[~best_decision].sum() / n_test)
    omega = math.sqrt(math.log(4.0 / GAMMA) / (2.0 * n_test))
    margin = pure_tradeoff(min(1.0, alpha + omega), epsilon) - (beta + omega)
    return margin > 0.0, margin


def bits_detect(
    p: np.ndarray,
    q: np.ndarray,
    epsilon: float,
    n_train: int,
    n_test: int,
    rng: np.random.Generator,
) -> tuple[bool, float]:
    trp = rng.multinomial(n_train, p)
    trq = rng.multinomial(n_train, q)
    decision = empirical_classifier(trp, trq)
    tep = rng.multinomial(n_test, p)
    teq = rng.multinomial(n_test, q)
    errors = int(tep[decision].sum() + teq[~decision].sum())
    error_upper = cp_upper(errors, 2 * n_test)
    minimum_private_error = 1.0 / (1.0 + math.exp(epsilon))
    detected = error_upper < minimum_private_error
    if error_upper <= 0.0:
        lower_eps = float("inf")
    elif error_upper >= 0.5:
        lower_eps = 0.0
    else:
        lower_eps = math.log((1.0 - error_upper) / error_upper)
    return detected, lower_eps


def pair_epsilon(p: np.ndarray, q: np.ndarray) -> float:
    value = 0.0
    for a, b in zip(p, q):
        if a == 0.0 and b == 0.0:
            continue
        if a == 0.0 or b == 0.0:
            return float("inf")
        value = max(value, abs(math.log(a / b)))
    return value


def build_fields():
    vertices, triangles, gradients = base.regular_mesh(MESH_N, length=1.0)
    m = MESH_N + 1
    idx = lambda ix, iy: iy * m + ix
    center_y = MESH_N // 2
    records = []

    # Constant valid mechanism.
    valid = np.column_stack((np.full(len(vertices), 0.5), np.full(len(vertices), 0.5)))
    records.append(("valid", valid, idx(0, center_y), idx(MESH_N, center_y)))

    # Smooth 20%-overbudget field: a/(0.5-a/2)=0.12.
    target = 0.12
    slope = 0.5 * target / (1.0 + 0.5 * target)
    p1 = 0.5 + slope * (vertices[:, 0] - 0.5)
    smooth = np.column_stack((p1, 1.0 - p1))
    records.append(("smooth-overbudget", smooth, idx(0, center_y), idx(MESH_N, center_y)))

    # Rare fourfold likelihood-ratio event on one serialized edge.
    rare = np.column_stack((np.full(len(vertices), TAU), np.full(len(vertices), 1.0 - TAU)))
    rare[idx(0, 0)] = (4.0 * TAU, 1.0 - 4.0 * TAU)
    records.append(("rare-ratio", rare, idx(1, 0), idx(0, 0)))

    # Common-probability defect localized to one vertex/handful of triangles.
    needle = np.column_stack((np.full(len(vertices), 0.5), np.full(len(vertices), 0.5)))
    needle[idx(MESH_N, MESH_N)] = (0.55, 0.45)
    records.append(("boundary-needle", needle, idx(MESH_N - 1, MESH_N), idx(MESH_N, MESH_N)))

    # Infinite ordered loss hidden in a rare zero-to-positive report.
    zero = np.column_stack((np.full(len(vertices), TAU), np.full(len(vertices), 1.0 - TAU)))
    zero[idx(0, MESH_N)] = (0.0, 1.0)
    records.append(("zero-jump", zero, idx(0, MESH_N), idx(1, MESH_N)))

    fields = []
    for name, z, ia, ib in records:
        start = perf_counter()
        exact_audit = base.audit_cfem(z, triangles, gradients, 1)
        exact_seconds = perf_counter() - start
        p, q = normalize(z[ia]), normalize(z[ib])
        distance = float(np.linalg.norm(vertices[ia] - vertices[ib], ord=1))
        claimed_pair_epsilon = CLAIM_PER_UNIT * distance
        true_pair_epsilon = pair_epsilon(p, q)
        fields.append(
            {
                "case": name,
                "z": z,
                "p": p,
                "q": q,
                "input_a": int(ia),
                "input_b": int(ib),
                "distance": distance,
                "claimed_pair_epsilon": claimed_pair_epsilon,
                "true_pair_epsilon": true_pair_epsilon,
                "exact_field_epsilon": exact_audit,
                "exact_detected": bool(exact_audit > CLAIM_PER_UNIT + 1e-12),
                "exact_seconds": exact_seconds,
            }
        )

    np.savez_compressed(
        MECH / "r16_audit_fields.npz",
        vertices=vertices,
        triangles=triangles,
        **{f"z_{x['case'].replace('-', '_')}": x["z"] for x in fields},
    )
    return fields, len(triangles)


def run_trials(fields):
    rng = np.random.default_rng(SEED)
    rows = []
    detail_rows = []
    functions = {
        "Eureka-Cat": eureka_detect,
        "BayBox-Cat": baybox_detect,
        "BitsTrans-MR": bits_detect,
    }
    for field in fields:
        p, q = field["p"], field["q"]
        eps = float(field["claimed_pair_epsilon"])
        for budget in SAMPLE_BUDGETS:
            n_train = budget // 2
            n_test = budget - n_train
            for method, function in functions.items():
                detected = 0
                scores = []
                start = perf_counter()
                for trial in range(TRIALS):
                    hit, score = function(p, q, eps, n_train, n_test, rng)
                    detected += int(hit)
                    scores.append(float(score))
                    detail_rows.append(
                        {
                            "case": field["case"],
                            "method": method,
                            "sample_budget": budget,
                            "trial": trial,
                            "detected": int(hit),
                            "score": float(score),
                            "claimed_pair_epsilon": eps,
                            "true_pair_epsilon": field["true_pair_epsilon"],
                        }
                    )
                seconds = perf_counter() - start
                rows.append(
                    {
                        "case": field["case"],
                        "method": method,
                        "sample_budget": budget,
                        "trials": TRIALS,
                        "detection_rate": detected / TRIALS,
                        "median_score": float(np.median(scores)),
                        "mean_seconds_per_trial": seconds / TRIALS,
                        "claimed_pair_epsilon": eps,
                        "true_pair_epsilon": field["true_pair_epsilon"],
                    }
                )
                print(
                    f"{field['case']:17s} {method:14s} n={budget:6d} "
                    f"detect={detected/TRIALS:.3f}",
                    flush=True,
                )
    return pd.DataFrame(rows), pd.DataFrame(detail_rows)


def discovery_experiment(fields, triangle_count: int):
    # Only a small number of serialized cells contain the localized defects.
    # We give the black-box methods a favorable oracle once a bad cell is drawn.
    localized = {x["case"]: x for x in fields if x["case"] in {"rare-ratio", "boundary-needle", "zero-jump"}}
    bad_cells = {"rare-ratio": 2, "boundary-needle": 2, "zero-jump": 2}
    pair_counts = (32, 128, 512)
    oracle_budget = 10_000
    rng = np.random.default_rng(SEED + 1)
    rows = []
    detail_rows = []
    functions = {
        "Eureka-Cat": eureka_detect,
        "BayBox-Cat": baybox_detect,
        "BitsTrans-MR": bits_detect,
    }
    for case, field in localized.items():
        for pairs in pair_counts:
            for method, function in functions.items():
                detected = 0
                for trial in range(TRIALS):
                    # Uniform independent cell probes; duplicates are harmless.
                    hits = int(rng.binomial(pairs, bad_cells[case] / triangle_count))
                    oracle_hit = hits > 0
                    hit = False
                    if oracle_hit:
                        n_train = oracle_budget // 2
                        n_test = oracle_budget - n_train
                        hit, _ = function(
                            field["p"], field["q"], float(field["claimed_pair_epsilon"]),
                            n_train, n_test, rng,
                        )
                        detected += int(hit)
                    detail_rows.append(
                        {
                            "case": case,
                            "method": method,
                            "random_cells": pairs,
                            "trial": trial,
                            "sampled_bad_cells": hits,
                            "oracle_pair_reached": int(oracle_hit),
                            "detected": int(hit),
                        }
                    )
                rows.append(
                    {
                        "case": case,
                        "method": method,
                        "random_cells": pairs,
                        "oracle_sample_budget": oracle_budget,
                        "trials": TRIALS,
                        "detection_rate": detected / TRIALS,
                    }
                )
    return pd.DataFrame(rows), pd.DataFrame(detail_rows)


def main() -> None:
    fields, triangle_count = build_fields()
    field_rows = []
    for f in fields:
        field_rows.append({k: v for k, v in f.items() if k not in {"z", "p", "q"}})
    field_df = pd.DataFrame(field_rows)
    field_df.to_csv(RESULTS / "r16_audit_fields.csv", index=False)

    trial_df, trial_detail = run_trials(fields)
    trial_df.to_csv(RESULTS / "r16_auditor_pair_oracle.csv", index=False)
    trial_detail.to_csv(RESULTS / "r16_auditor_pair_oracle_trials.csv", index=False)
    discovery_df, discovery_detail = discovery_experiment(fields, triangle_count)
    discovery_df.to_csv(RESULTS / "r16_auditor_discovery.csv", index=False)
    discovery_detail.to_csv(RESULTS / "r16_auditor_discovery_trials.csv", index=False)

    summary = {
        "schema": "cfem-r16-auditor-comparison-v1",
        "seed": SEED,
        "trials": TRIALS,
        "sample_budgets": list(SAMPLE_BUDGETS),
        "gamma": GAMMA,
        "claim_per_unit": CLAIM_PER_UNIT,
        "mesh_n": MESH_N,
        "triangle_count": triangle_count,
        "baseline_scope": {
            "Eureka-Cat": "paper-defined finite-alphabet Bayes-risk specialization; not official end-to-end code",
            "BayBox-Cat": "official USENIX'25 decision rule/radius with categorical likelihood-ratio classifier",
            "BitsTrans-MR": "paper-defined no-interference multiple-run specialization",
        },
        "source_pins": {
            "BayBox-Cat": "stoneboat/fdp-estimation@8da5d501f2504c692c682f0c21f56808b2aa2ff1",
        },
    }
    (RESULTS / "r16_auditor_provenance.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n"
    )
    print(field_df.to_string(index=False))


if __name__ == "__main__":
    main()
