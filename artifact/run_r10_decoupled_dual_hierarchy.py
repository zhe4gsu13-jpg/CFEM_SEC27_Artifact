#!/usr/bin/env python3
"""Decoupled RT0 lower hierarchy for R10.

The primal and dual certificates need not use the same mesh.  This script
refines only the inexpensive representation-independent RT0 lower certificate,
then combines it with the best independently archived exact P1 upper bound.
Every floating flux is repaired in Fraction arithmetic by the existing solver.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from run_city_intrinsic_adaptive import CITY_SPECS
from run_continuous_dual_city import (
    build_continuous_benchmark,
    red_refine,
    solve_rt0_dual,
)

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
CERTS = HERE / "certificates" / "r10_decoupled_dual"
RESULTS.mkdir(parents=True, exist_ok=True)
CERTS.mkdir(parents=True, exist_ok=True)


def best_archived_uppers(outputs: int, epsilon: float) -> dict[str, float]:
    path = RESULTS / "r9_continuous_dual_adaptive.csv"
    frame = pd.read_csv(path)
    frame = frame[(frame["outputs"] == outputs) & (np.isclose(frame["epsilon"], epsilon))]
    if frame.empty:
        raise RuntimeError("no archived adaptive uppers for requested K/epsilon")
    return frame.groupby("city")["exact_p1_upper"].min().to_dict()


def save_dual(path: Path, city: str, level: int, epsilon: float,
              vertices: np.ndarray, triangles: np.ndarray, cost: np.ndarray,
              dual: dict) -> None:
    cert = dual["certificate"]
    np.savez_compressed(
        path,
        schema_version=np.array("cfem-r10-decoupled-rt0-lower-v1"),
        city=np.array(city), level=np.asarray(level, dtype=np.int64),
        epsilon_decimal=np.array(str(epsilon)), metric_p=np.asarray(1, dtype=np.int64),
        vertices=vertices, triangles=triangles, cost_nodal=cost,
        interior_edges=np.asarray(cert["interior_edges"], dtype=np.int64),
        flux_numerator=np.asarray([str(v.numerator) for v in cert["flux"]]),
        flux_denominator=np.asarray([str(v.denominator) for v in cert["flux"]]),
        lambda_numerator=np.asarray([str(v.numerator) for v in cert["lambda"]]),
        lambda_denominator=np.asarray([str(v.denominator) for v in cert["lambda"]]),
        lower_numerator=np.array(str(cert["lower"].numerator)),
        lower_denominator=np.array(str(cert["lower"].denominator)),
        minimum_slack_numerator=np.array(str(cert["minimum_exact_cone_slack"].numerator)),
        minimum_slack_denominator=np.array(str(cert["minimum_exact_cone_slack"].denominator)),
    )


def run_city(city: str, outputs: int, epsilon: float, levels: int,
             upper: float, start_level: int = 0) -> list[dict[str, object]]:
    bench = build_continuous_benchmark(city, outputs)
    vertices, triangles, cost, rho = bench.vertices, bench.triangles, bench.cost_nodal, bench.prior_nodal
    rows: list[dict[str, object]] = []
    previous = -math.inf
    for level in range(levels + 1):
        if level < start_level:
            vertices, triangles, cost, rho = red_refine(vertices, triangles, cost, rho)
            continue
        print(f"[r10-dual] {city} red={level} V={len(vertices)} T={len(triangles)} K={outputs}", flush=True)
        started = perf_counter()
        dual = solve_rt0_dual(vertices, triangles, cost, epsilon)
        lower = float(dual["certificate"]["lower"])
        if lower + 1e-10 < previous:
            raise AssertionError("lower hierarchy decreased")
        if lower > upper + 1e-8:
            raise AssertionError("decoupled lower exceeds archived exact upper")
        previous = lower
        path = CERTS / f"{city}_K{outputs}_eps{epsilon:.1f}_red{level}_rt0_lower_v1.npz"
        save_dual(path, city, level, epsilon, vertices, triangles, cost, dual)
        row = {
            "city": city,
            "level": level,
            "epsilon": epsilon,
            "metric_p": 1,
            "outputs": outputs,
            "vertices": len(vertices),
            "triangles": len(triangles),
            "exact_rt0_lower": lower,
            "independent_best_p1_upper": upper,
            "decoupled_gap": upper - lower,
            "decoupled_gap_pct_of_upper": 100.0 * (upper - lower) / upper,
            "dual_variables": dual["variables"],
            "dual_inequalities": dual["inequalities"],
            "dual_solve_seconds": dual["solve_seconds"],
            "total_seconds": perf_counter() - started,
            "certificate_file": str(path.relative_to(HERE)),
            "statement": "exact RT0 lower on an independently refined mesh <= unrestricted continuous optimum <= best exact P1 upper",
        }
        rows.append(row)
        print(json.dumps(row, sort_keys=True), flush=True)
        if level < levels:
            vertices, triangles, cost, rho = red_refine(vertices, triangles, cost, rho)
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--city", choices=tuple(CITY_SPECS) + ("all",), default="all")
    ap.add_argument("--outputs", type=int, default=8)
    ap.add_argument("--epsilon", type=float, default=0.8)
    ap.add_argument("--levels", type=int, default=2, choices=(0, 1, 2, 3))
    ap.add_argument("--start-level", type=int, default=0, choices=(0, 1, 2, 3))
    args = ap.parse_args()
    uppers = best_archived_uppers(args.outputs, args.epsilon)
    cities = tuple(CITY_SPECS) if args.city == "all" else (args.city,)
    rows: list[dict[str, object]] = []
    for city in cities:
        rows.extend(run_city(city, args.outputs, args.epsilon, args.levels, float(uppers[city]), args.start_level))
    out = RESULTS / "r10_decoupled_dual_hierarchy.csv"
    pd.DataFrame(rows).sort_values(["city", "level"]).to_csv(out, index=False)
    print(f"wrote {out}", flush=True)


if __name__ == "__main__":
    main()
