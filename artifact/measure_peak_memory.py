#!/usr/bin/env python3
"""Measure clean-process peak RSS for the primary l2/epsilon=0.8 solves.

By default the script reproduces the Grid measurements reported in the paper.
Pass ``--all-networks`` to run the same three clean-process memory repetitions on Corridor and
Bridges as well. The separate wall-time table uses five repetitions. Each observation starts a fresh Python process, and Linux
``ru_maxrss`` is converted from KiB to MiB.
"""
from __future__ import annotations

import argparse
import json
import os
import resource
import subprocess
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results" / "revision_peak_memory.csv"
OUT_JSONL = ROOT / "results" / "revision_peak_memory.jsonl"
NETWORKS = ("grid", "corridor", "bridges")
METHODS = ("CFEM", "AIPO-Cert", "Grid-LP")


def child(network: str, method: str) -> None:
    import run_evaluation as base

    bench = base.build_benchmark(network)
    if method == "CFEM":
        rec, _ = base.solve_cfem_method(bench, 2, 0.8)
    elif method == "AIPO-Cert":
        rec, _ = base.solve_aipo_method(bench, 2, 0.8, relaxed=False)
    elif method == "Grid-LP":
        rec, _ = base.solve_discrete_method(bench, 2, 0.8)
    else:  # pragma: no cover - argparse prevents this branch
        raise ValueError(method)

    rss_kib = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    print(json.dumps({
        "network": network,
        "method": method,
        "peak_rss_mib": float(rss_kib) / 1024.0,
        "reported_total_seconds": float(rec.total_seconds),
        "utility": float(rec.utility),
        "variables": int(rec.variables),
        "inequalities": int(rec.inequalities),
    }))


def parent(force: bool, all_networks: bool) -> None:
    if OUT.exists() and not force:
        print(f"Using stored measurements: {OUT}")
        return

    networks = NETWORKS if all_networks else ("grid",)
    rows: list[dict[str, object]] = []
    env = os.environ.copy()
    env.update({
        "OMP_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "NUMEXPR_NUM_THREADS": "1",
    })

    for network in networks:
        for method in METHODS:
            for repetition in range(1, 4):
                cmd = [
                    sys.executable,
                    str(Path(__file__).resolve()),
                    "--child",
                    "--network",
                    network,
                    "--method",
                    method,
                ]
                cp = subprocess.run(
                    cmd,
                    cwd=ROOT,
                    env=env,
                    check=True,
                    capture_output=True,
                    text=True,
                )
                record = json.loads(cp.stdout.strip().splitlines()[-1])
                record["repetition"] = repetition
                rows.append(record)
                print(record, flush=True)

    frame = pd.DataFrame(rows)
    frame.to_csv(OUT, index=False)
    OUT_JSONL.write_text("\n".join(json.dumps(row, sort_keys=True) for row in rows) + "\n")
    print(OUT)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--child", action="store_true")
    parser.add_argument("--network", choices=NETWORKS)
    parser.add_argument("--method", choices=METHODS)
    parser.add_argument("--force", action="store_true")
    parser.add_argument(
        "--all-networks",
        action="store_true",
        help="measure Grid, Corridor, and Bridges instead of the reported Grid condition only",
    )
    args = parser.parse_args()
    if args.child:
        if args.network is None or args.method is None:
            parser.error("--child requires --network and --method")
        child(args.network, args.method)
    else:
        parent(args.force, args.all_networks)
