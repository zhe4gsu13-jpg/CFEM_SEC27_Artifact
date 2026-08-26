#!/usr/bin/env python3
"""Matched prior/output sensitivity experiments for the controlled benchmarks.

For each selected network, this script retrains CFEM-Poly16 and the
factor-two-certified AIPO implementation at epsilon=0.8 under four secret
priors and three 16-report layouts.  Service tasks and task priors remain fixed
within each network so output-placement effects are comparable.
"""
from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd

import run_evaluation as base

RESULT = base.RESULTS / "revision_prior_output_sensitivity.csv"
OUTPUT_LAYOUTS = {
    "boundary-grid": (0, 4, 8, 12),       # 0, 2, 4, 6 km
    "inset-grid": (1, 4, 8, 11),         # 0.5, 2, 4, 5.5 km
    "edge-clustered": (0, 2, 10, 12),    # 0, 1, 5, 6 km
}

# Four matched perturbation scenarios cover four priors and three output layouts
# without turning the sensitivity check into a second full primary sweep.
SCENARIOS = (
    ("baseline", "boundary-grid"),
    ("uniform", "boundary-grid"),
    ("x-reflected", "inset-grid"),
    ("northeast-tilt", "edge-clustered"),
)


def _prior(benchmark: base.Benchmark, name: str) -> np.ndarray:
    coords = benchmark.points
    if name == "baseline":
        prior = benchmark.prior.copy()
    elif name == "uniform":
        prior = np.ones(len(coords), dtype=float)
    elif name == "x-reflected":
        m = base.FINE_N + 1
        reflected = np.empty(len(coords), dtype=float)
        for j in range(m):
            for i in range(m):
                reflected[j * m + i] = benchmark.prior[j * m + (m - 1 - i)]
        prior = reflected
    elif name == "northeast-tilt":
        tilt = np.exp(1.5 * ((coords[:, 0] + coords[:, 1]) / (2.0 * base.L) - 0.5))
        prior = benchmark.prior * tilt
    else:
        raise ValueError(name)
    prior = np.asarray(prior, dtype=float)
    prior /= prior.sum()
    return prior


def _loss_for_outputs(benchmark: base.Benchmark, output_positions: tuple[int, ...]) -> tuple[np.ndarray, np.ndarray]:
    m = base.FINE_N + 1
    outputs = np.array(
        [j * m + i for j in output_positions for i in output_positions],
        dtype=np.int32,
    )
    tasks = benchmark.outputs
    distance_to_tasks = np.empty((len(benchmark.points), len(tasks)), dtype=float)
    for qi, task in enumerate(tasks):
        distances = nx.single_source_dijkstra_path_length(
            benchmark.graph, int(task), weight="weight"
        )
        distance_to_tasks[:, qi] = np.fromiter(
            (distances[i] for i in range(len(benchmark.points))), dtype=float
        )
    output_distances = distance_to_tasks[outputs]
    loss = np.sum(
        benchmark.task_prior[None, None, :]
        * np.abs(distance_to_tasks[:, None, :] - output_distances[None, :, :]),
        axis=2,
    )
    return outputs, loss


def variant_benchmark(
    network: str,
    prior_name: str,
    output_name: str,
) -> base.Benchmark:
    benchmark = base.build_benchmark(network)
    outputs, loss = _loss_for_outputs(benchmark, OUTPUT_LAYOUTS[output_name])
    return replace(
        benchmark,
        name=f"{network}:{prior_name}:{output_name}",
        prior=_prior(benchmark, prior_name),
        loss=loss,
        outputs=outputs,
    )


def run_network(network: str, *, force: bool = False) -> pd.DataFrame:
    old = pd.read_csv(RESULT).to_dict("records") if RESULT.exists() else []
    allowed = {
        (name, prior_name, output_name)
        for name in base.NETWORKS
        for prior_name, output_name in SCENARIOS
    }
    old = [
        row for row in old
        if (row["network"], row["prior_variant"], row["output_layout"]) in allowed
    ]
    selected = {
        (network, prior_name, output_name)
        for prior_name, output_name in SCENARIOS
    }
    if force:
        old = [
            row for row in old
            if (row["network"], row["prior_variant"], row["output_layout"]) not in selected
        ]
    done = {
        (row["network"], row["prior_variant"], row["output_layout"])
        for row in old
    }
    rows = list(old)

    for prior_name, output_name in SCENARIOS:
        key = (network, prior_name, output_name)
        if key in done:
            continue
        benchmark = variant_benchmark(network, prior_name, output_name)
        cfem_record, _ = base.solve_cfem_method(benchmark, 2, 0.8)
        aipo_record, _ = base.solve_aipo_method(benchmark, 2, 0.8, relaxed=False)
        excess = 100.0 * (aipo_record.utility / cfem_record.utility - 1.0)
        row = {
            "network": network,
            "prior_variant": prior_name,
            "output_layout": output_name,
            "epsilon": 0.8,
            "metric_p": 2,
            "cfem_utility": cfem_record.utility,
            "aipo_cert_utility": aipo_record.utility,
            "aipo_excess_percent": excess,
            "cfem_epsilon_audit": cfem_record.epsilon_audit,
            "cfem_active_outputs": cfem_record.globally_active_outputs,
            "aipo_active_outputs": aipo_record.globally_active_outputs,
            "cfem_seconds": cfem_record.total_seconds,
            "aipo_seconds": aipo_record.total_seconds,
        }
        rows.append(row)
        pd.DataFrame(rows).sort_values(
            ["network", "prior_variant", "output_layout"]
        ).to_csv(RESULT, index=False)
        print(
            f"{network:8s} {prior_name:14s} {output_name:14s} "
            f"CFEM={cfem_record.utility:.6f} AIPO={aipo_record.utility:.6f} "
            f"excess={excess:.3f}%",
            flush=True,
        )
    return pd.DataFrame(rows)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--network", choices=base.NETWORKS + ("all",), default="all")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    networks = base.NETWORKS if args.network == "all" else (args.network,)
    frame = pd.DataFrame()
    for network in networks:
        frame = run_network(network, force=args.force)
    subset = frame[frame.network.isin(networks)]
    print(
        "SUMMARY",
        {
            "conditions": int(len(subset)),
            "mean_aipo_excess_percent": float(subset.aipo_excess_percent.mean()),
            "min_aipo_excess_percent": float(subset.aipo_excess_percent.min()),
            "max_aipo_excess_percent": float(subset.aipo_excess_percent.max()),
            "max_cfem_audit_ratio": float((subset.cfem_epsilon_audit / 0.8).max()),
        },
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
