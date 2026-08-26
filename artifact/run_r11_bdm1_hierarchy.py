#!/usr/bin/env python3
"""Generate exact BDM1 lower certificates used by the R11 paper.

The primary matrix covers base and first-red city meshes.  A second-red San
Francisco run demonstrates that the richer space continues to improve on a
larger mesh without using any floating solver status in the final claim.
"""
from __future__ import annotations

import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from r11_bdm1 import save_certificate, solve_bdm1_dual
from run_continuous_dual_city import build_continuous_benchmark, red_refine

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
CERTS = HERE / "certificates" / "r11_bdm1"
RESULTS.mkdir(parents=True, exist_ok=True)
CERTS.mkdir(parents=True, exist_ok=True)

CITY_LABEL = {
    "manhattan": "Manhattan",
    "san_francisco": "San Francisco",
    "washington_dc": "Washington, DC",
}
BEST_UPPER = {
    "manhattan": 4.549605,
    "san_francisco": 6.670797,
    "washington_dc": 4.928911,
}
DEEP_RT0 = {
    "manhattan": (3648, 3.270283),
    "san_francisco": (5888, 4.654260),
    "washington_dc": (10752, 3.824183),
}


def one(city: str, level: int, metric_p: int = 1) -> dict[str, object]:
    bench = build_continuous_benchmark(city, 8)
    v, t, c, rho = bench.vertices, bench.triangles, bench.cost_nodal, bench.prior_nodal
    for _ in range(level):
        v, t, c, rho = red_refine(v, t, c, rho)
    print(f"[r11-bdm1] city={city} level={level} V={len(v)} T={len(t)}", flush=True)
    started = perf_counter()
    out = solve_bdm1_dual(v, t, c, 0.8, metric_p=metric_p)
    cert_path = CERTS / f"{city}_K8_eps0.8_red{level}_bdm1_p{metric_p}_v1.npz"
    save_certificate(cert_path, city=city, level=level, epsilon=0.8, metric_p=metric_p,
                     vertices=v, triangles=t, cost_nodal=c, result=out)
    lower = float(out["exact_lower"])
    upper = BEST_UPPER[city]
    deep_t, deep_lb = DEEP_RT0[city]
    row = {
        "city": city,
        "city_label": CITY_LABEL[city],
        "level": level,
        "metric_p": metric_p,
        "outputs": 8,
        "epsilon": 0.8,
        "vertices": len(v),
        "triangles": len(t),
        "interior_edges": out["interior_edges"],
        "variables": out["variables"],
        "inequalities": out["inequalities"],
        "exact_bdm1_lower": lower,
        "best_signed_p1_upper": upper,
        "gap": upper - lower,
        "gap_pct_upper": 100.0 * (upper - lower) / upper,
        "deep_rt0_triangles": deep_t,
        "deep_rt0_lower": deep_lb,
        "bdm1_minus_deep_rt0": lower - deep_lb,
        "triangle_reduction_vs_deep_rt0_pct": 100.0 * (deep_t - len(t)) / deep_t,
        "floating_objective": out["floating_objective"],
        "exact_repair_loss": out["repair_loss"],
        "floating_max_row_violation": out["floating_max_row_violation"],
        "solver_iterations": out["solver_iterations"],
        "solve_seconds": out["solve_seconds"],
        "repair_seconds": out["repair_seconds"],
        "total_seconds": perf_counter() - started,
        "max_local_dof_condition": out["max_local_dof_condition"],
        "certificate_file": str(cert_path.relative_to(HERE)),
        "claim": "exact feasible BDM1 lower; floating optimality status is diagnostic only",
    }
    print(json.dumps(row, sort_keys=True), flush=True)
    return row


def main() -> None:
    rows: list[dict[str, object]] = []
    for city in CITY_LABEL:
        rows.append(one(city, 0))
        rows.append(one(city, 1))
    frame = pd.DataFrame(rows).sort_values(["city", "level"])
    path = RESULTS / "r11_bdm1_hierarchy.csv"
    frame.to_csv(path, index=False)
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
