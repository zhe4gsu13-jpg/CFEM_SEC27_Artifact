#!/usr/bin/env python3
"""Generate the R16 certified multilevel CFEM mechanisms.

The policy was selected after the R15 pilot and then frozen uniformly across
all R16 workloads and budgets (no per-row tuning):
  1. solve the full 16-report P1 problem on a 12x12 mesh;
  2. retain every report whose maximum serialized coefficient exceeds 1e-9;
  3. solve the restricted report family on a 24x24 mesh.

Both LPs use a deterministic 1e-10 lexicographic tie-break only to remove
HiGHS degeneracy.  Reported utility is always the original, unregularized
objective.  The final 16-column serialized field is independently audited.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from scipy.optimize import linprog

import run_evaluation as base

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
MECH = ROOT / "mechanisms" / "r16_refined"
RESULTS.mkdir(exist_ok=True)
MECH.mkdir(parents=True, exist_ok=True)

BENCHMARKS = ("grid", "corridor", "bridges")
EPSILONS = (0.2, 0.8, 1.6)
SCREEN_N = 12
FINAL_N = 24
ACTIVE_TOL = 1e-9
TIE_BREAK = 1e-10


def solve_ipm(benchmark: base.Benchmark, epsilon: float, n: int):
    c, aub, bub, aeq, beq, geom, assembly, note = base.assemble_cfem(
        benchmark, n, 1, epsilon
    )
    scale = np.arange(len(c), dtype=np.float64) / max(1, len(c) - 1)
    c_regularized = c + TIE_BREAK * scale
    start = perf_counter()
    result = linprog(
        c_regularized,
        A_ub=aub,
        b_ub=bub,
        A_eq=aeq,
        b_eq=beq,
        bounds=(0.0, None),
        method="highs-ipm",
        options={
            "primal_feasibility_tolerance": 1e-9,
            "dual_feasibility_tolerance": 1e-9,
            "ipm_optimality_tolerance": 1e-9,
            "presolve": True,
            "time_limit": 300.0,
        },
    )
    solve_seconds = perf_counter() - start
    if not result.success:
        raise RuntimeError(
            f"CFEM-IPM failed for {benchmark.name}, eps={epsilon}, n={n}: "
            f"{result.message}"
        )
    return result, geom, assembly, solve_seconds, c, aub, bub, aeq, beq, note


def run_instance(name: str, epsilon: float) -> dict[str, object]:
    full = base.build_benchmark(name)

    # Stage 1: screen all reports on a moderate mesh.
    screen, screen_geom, screen_assembly, screen_solve, *_ = solve_ipm(
        full, epsilon, SCREEN_N
    )
    screen_vertices, _, _, _, _ = screen_geom
    screen_z = screen.x.reshape(len(screen_vertices), full.loss.shape[1])
    active = np.flatnonzero(np.max(screen_z, axis=0) > ACTIVE_TOL).astype(np.int64)
    if active.size == 0:
        raise AssertionError("normalization requires at least one active report")

    # Stage 2: refine the globally used support only.
    reduced = base.Benchmark(
        name=full.name,
        points=full.points,
        prior=full.prior,
        loss=full.loss[:, active],
        outputs=full.outputs[active],
        task_prior=full.task_prior,
        graph=full.graph,
    )
    (
        final,
        final_geom,
        final_assembly,
        final_solve,
        original_c,
        aub,
        bub,
        aeq,
        beq,
        note,
    ) = solve_ipm(reduced, epsilon, FINAL_N)
    vertices, triangles, gradients, ids, weights = final_geom
    z_active = final.x.reshape(len(vertices), len(active))
    z = np.zeros((len(vertices), full.loss.shape[1]), dtype=np.float64)
    z[:, active] = z_active
    probabilities = base.deploy_cfem(z, ids, weights)
    measured_utility = base.utility(full.prior, full.loss, probabilities)
    audit = base.audit_cfem(z, triangles, gradients, 1)
    residual = base.max_residual(final, aub, bub, aeq, beq)
    if not np.isfinite(audit) or audit > epsilon + 2e-7:
        raise AssertionError(f"final audit exceeds budget: {audit} > {epsilon}")
    if not np.allclose(z.sum(axis=1), 1.0, atol=2e-9, rtol=0):
        raise AssertionError("final vertex rows are not normalized")

    mechanism_name = f"cfem_refined_{name}_p1_eps{epsilon:.1f}_n{FINAL_N}.npz"
    base.save_mechanism(
        MECH / mechanism_name,
        z,
        representation="p1-simplicial",
        vertices=vertices,
        triangles=triangles,
        benchmark=name,
        p=1,
        epsilon=epsilon,
        method="CFEM-Refine",
    )

    original_lp_value = float(original_c @ final.x)
    record: dict[str, object] = {
        "schema": "cfem-r16-refined-record-v1",
        "benchmark": name,
        "metric_p": 1,
        "epsilon": epsilon,
        "method": "CFEM-Refine",
        "utility": measured_utility,
        "surrogate_utility": original_lp_value,
        "screen_mesh_n": SCREEN_N,
        "final_mesh_n": FINAL_N,
        "screen_variables": int(screen.x.size),
        "final_variables": int(final.x.size),
        "final_inequalities": int(aub.shape[0]),
        "final_equalities": int(aeq.shape[0]),
        "screen_assembly_seconds": screen_assembly,
        "screen_solve_seconds": screen_solve,
        "final_assembly_seconds": final_assembly,
        "final_solve_seconds": final_solve,
        "total_seconds": screen_assembly + screen_solve + final_assembly + final_solve,
        "active_output_count": int(active.size),
        "active_output_indices": json.dumps(active.tolist()),
        "active_threshold": ACTIVE_TOL,
        "tie_break": TIE_BREAK,
        "epsilon_audit": audit,
        "max_primal_residual": residual,
        "solver": "SciPy linprog/HiGHS-IPM",
        "solver_status": int(final.status),
        "solver_message": str(final.message),
        "solver_iterations": int(getattr(final, "nit", -1)),
        "mechanism_file": mechanism_name,
        "notes": (
            "fixed two-stage support-screen/refine policy; all-zero omitted columns "
            "restored before exact continuous audit; reported utility excludes tie-break"
        ),
    }
    (MECH / mechanism_name.replace(".npz", ".json")).write_text(
        json.dumps(record, indent=2, sort_keys=True) + "\n"
    )
    return record


def worker(name: str, epsilon: float) -> None:
    row = run_instance(name, epsilon)
    part_dir = RESULTS / "r16_refined_parts"
    part_dir.mkdir(exist_ok=True)
    part = part_dir / f"{name}_eps{epsilon:.1f}.json"
    part.write_text(json.dumps(row, indent=2, sort_keys=True) + "\n")
    print(
        f"{name:8s} eps={epsilon:.1f} loss={row['utility']:.9f} "
        f"active={row['active_output_count']} audit={row['epsilon_audit']:.9f} "
        f"time={row['total_seconds']:.2f}s",
        flush=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker", nargs=2, metavar=("BENCHMARK", "EPSILON"))
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    if args.worker:
        worker(args.worker[0], float(args.worker[1]))
        return

    part_dir = RESULTS / "r16_refined_parts"
    part_dir.mkdir(exist_ok=True)
    for name in BENCHMARKS:
        for epsilon in EPSILONS:
            part = part_dir / f"{name}_eps{epsilon:.1f}.json"
            if part.is_file() and not args.force:
                print(f"reuse {part.name}", flush=True)
                continue
            env = dict(os.environ)
            env.setdefault("PYTHONHASHSEED", "0")
            subprocess.run(
                [sys.executable, str(Path(__file__).resolve()), "--worker", name, f"{epsilon:.1f}"],
                cwd=ROOT,
                env=env,
                check=True,
                timeout=420,
            )

    rows = []
    for name in BENCHMARKS:
        for epsilon in EPSILONS:
            part = part_dir / f"{name}_eps{epsilon:.1f}.json"
            rows.append(json.loads(part.read_text()))
    frame = pd.DataFrame(rows).sort_values(["benchmark", "epsilon"])
    frame.to_csv(RESULTS / "r16_refined_cfem.csv", index=False)
    provenance = {
        "schema": "cfem-r16-refined-provenance-v1",
        "policy": {
            "screen_mesh_n": SCREEN_N,
            "final_mesh_n": FINAL_N,
            "active_threshold": ACTIVE_TOL,
            "tie_break": TIE_BREAK,
            "selected_after_r15_pilot": True,
            "same_policy_all_r16_rows": True,
            "per_row_baseline_tuning": False,
            "process_isolation": "one fresh worker per workload-budget row",
        },
        "coverage": {
            "benchmarks": list(BENCHMARKS),
            "epsilons": list(EPSILONS),
            "metric_p": 1,
            "rows": len(frame),
        },
        "guarantee": "pure continuous p=1 mDP; exact serialized P1 audit",
    }
    (RESULTS / "r16_refined_cfem_provenance.json").write_text(
        json.dumps(provenance, indent=2, sort_keys=True) + "\n"
    )


if __name__ == "__main__":
    main()
