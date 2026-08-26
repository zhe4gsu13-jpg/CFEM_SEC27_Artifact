#!/usr/bin/env python3
"""R17 resource-matched 20x20 CFEM/AIPO city comparison.

The earlier city comparison used an 8x8 anchor grid and exposed a large P1
representation error at weak privacy.  R17 fixes one 20x20 grid over each city
point set's axis-aligned enclosing orthotope for both continuous
representations.  The polygon supplies the objective points, prior, reports,
and intrinsic task loss; it is not the privacy domain in this comparison.  CFEM uses a deterministic solver fallback: HiGHS-IPM gets
15 wall-clock seconds; only if that process has not returned is it terminated
and HiGHS dual simplex is run.  The policy is identical for all nine rows.

AIPO uses the smallest tested positive floor (1e-6) and three feasible starts
(surrogate, midpoint, uniform).  The best retained deployed objective is used;
this remains a multistart feasible-candidate comparison, not a proof of the
nonlinear global optimum or an execution of the official MATLAB package.
"""
from __future__ import annotations

import argparse
import json
import math
import multiprocessing as mp
import os
import subprocess
import sys
import time
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from scipy.optimize import linprog, minimize_scalar

from run_city_intrinsic_adaptive import CITY_SPECS
from run_r10_multicity_aipo import workload
from run_berlin_aipo_matched import (
    DESIGN_MARGIN,
    aipo_constraints,
    audit_aipo_anchor_budget,
    audit_cfem,
    basis,
    cfem_constraints,
    deploy_aipo,
    deploy_cfem,
    exact_cfem_node_upper,
    make_grid,
    normalization,
    objective,
    solve as published_lp_solve,
)

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
MECH = ROOT / "mechanisms" / "r17_city20"
RESULTS.mkdir(exist_ok=True)
MECH.mkdir(parents=True, exist_ok=True)

GRID_N = 20
EPSILONS = (0.2, 0.8, 1.6)
FLOOR = 1e-6
STARTS = ("surrogate", "midpoint", "uniform")
SUPPORT_THRESHOLD = 1e-7
CFEM_IPM_TIMEOUT = 15.0
CFEM_DS_TIME_LIMIT = 180.0
AIPO_MAX_ITERATIONS = 12
AIPO_IPM_TIMEOUT = 25.0
AIPO_DS_TIME_LIMIT = 90.0


def _linprog_child(queue, c, aub, aeq, bounds, method, time_limit):
    started = perf_counter()
    try:
        result = linprog(
            c,
            A_ub=aub,
            b_ub=np.zeros(aub.shape[0]),
            A_eq=aeq,
            b_eq=np.ones(aeq.shape[0]),
            bounds=bounds,
            method=method,
            options={
                "presolve": True,
                "time_limit": time_limit,
                "primal_feasibility_tolerance": 1e-9,
                "dual_feasibility_tolerance": 1e-9,
                "ipm_optimality_tolerance": 1e-9,
            },
        )
        queue.put({
            "success": bool(result.success),
            "status": int(result.status),
            "message": str(result.message),
            "x": None if result.x is None else np.asarray(result.x, dtype=np.float64),
            "fun": None if result.fun is None else float(result.fun),
            "nit": int(getattr(result, "nit", -1)),
            "seconds": perf_counter() - started,
            "method": method,
        })
    except BaseException as exc:  # fail closed in the parent
        queue.put({"success": False, "message": repr(exc), "method": method, "seconds": perf_counter() - started})


def isolated_solve(c, aub, aeq, *, bounds=(0.0, None), method="highs-ipm", timeout=60.0, time_limit=60.0):
    ctx = mp.get_context("fork")
    queue = ctx.Queue()
    proc = ctx.Process(target=_linprog_child, args=(queue, c, aub, aeq, bounds, method, time_limit))
    proc.start()
    deadline = time.monotonic() + timeout
    # Drain the queue before joining.  Waiting for process exit first can
    # deadlock when the child is flushing a NumPy solution through the pipe.
    while time.monotonic() < deadline:
        if not queue.empty():
            out = queue.get()
            proc.join(5)
            if proc.is_alive():
                proc.terminate(); proc.join(5)
            out["timed_out"] = False
            return out
        if not proc.is_alive():
            break
        time.sleep(0.05)
    if proc.is_alive():
        proc.terminate(); proc.join(5)
        return {"success": False, "timed_out": True, "method": method, "seconds": timeout,
                "message": f"external wall-clock timeout after {timeout}s"}
    if not queue.empty():
        out = queue.get()
        out["timed_out"] = False
        return out
    return {"success": False, "timed_out": False, "method": method, "seconds": 0.0,
            "message": "solver child exited without a result"}


def _attempt_summary(result: dict[str, object]) -> dict[str, object]:
    """Drop the potentially large solution vector before retaining provenance."""
    return {key: value for key, value in result.items() if key != "x"}


def cfem_portfolio(c, aub, aeq):
    """Apply the same IPM-then-dual-simplex policy to every city row.

    HiGHS-IPM receives a 15-second external wall-clock budget.  A returned
    feasible optimum is retained.  Otherwise the process is terminated and
    dual simplex receives the declared 180-second solver limit.  The fallback
    is therefore triggered by an observed solver failure/timeout, not by the
    workload identity or the resulting utility.
    """
    wall = perf_counter()
    attempts: list[dict[str, object]] = []
    ipm = isolated_solve(
        c, aub, aeq, method="highs-ipm",
        timeout=CFEM_IPM_TIMEOUT, time_limit=CFEM_DS_TIME_LIMIT,
    )
    attempts.append(_attempt_summary(ipm))
    selected = ipm
    if not bool(ipm.get("success")):
        ds = isolated_solve(
            c, aub, aeq, method="highs-ds",
            timeout=CFEM_DS_TIME_LIMIT + 20.0, time_limit=CFEM_DS_TIME_LIMIT,
        )
        attempts.append(_attempt_summary(ds))
        selected = ds
    if not bool(selected.get("success")) or selected.get("x") is None:
        raise RuntimeError(
            "fixed CFEM IPM/dual-simplex portfolio failed: "
            + "; ".join(str(x.get("message", "unknown")) for x in attempts)
        )
    return {
        **selected,
        "portfolio_wall_seconds": perf_counter() - wall,
        "attempts": attempts,
    }

def direct_solve(c, aub, aeq, *, bounds=(0.0, None), method="highs-ipm", time_limit=120.0):
    """Fixed IPM solve for the AIPO surrogate initialization LPs."""
    started = perf_counter()
    result = linprog(
        c,
        A_ub=aub,
        b_ub=np.zeros(aub.shape[0]),
        A_eq=aeq,
        b_eq=np.ones(aeq.shape[0]),
        bounds=bounds,
        method="highs-ipm",
        options={
            "presolve": True,
            "time_limit": time_limit,
            "primal_feasibility_tolerance": 1e-9,
            "dual_feasibility_tolerance": 1e-9,
            "ipm_optimality_tolerance": 1e-9,
        },
    )
    seconds = perf_counter() - started
    if not result.success:
        raise RuntimeError(f"AIPO initialization IPM failed: {result.message}")
    return result, seconds

def deployed_value_gradient(z, ids, weights, prior, loss):
    local = z[ids]
    if np.any(local <= 0):
        raise RuntimeError("AIPO active support lost positivity")
    logs = np.sum(weights[:, :, None] * np.log(local), axis=1)
    shift = logs.max(axis=1, keepdims=True)
    score = np.exp(logs - shift)
    probabilities = score / score.sum(axis=1, keepdims=True)
    point_loss = np.sum(loss * probabilities, axis=1)
    value = float(np.sum(prior * point_loss))
    gradient = np.zeros_like(z)
    common = prior[:, None] * probabilities * (loss - point_loss[:, None])
    for a in range(ids.shape[1]):
        np.add.at(gradient, ids[:, a], common * weights[:, a, None] / z[ids[:, a]])
    return value, gradient, probabilities


def optimize_aipo(start, ids, weights, prior, loss, aub, aeq, floor):
    z = np.asarray(start, dtype=float).copy()
    history = []
    total_linear_seconds = 0.0
    started = perf_counter()
    value, gradient, _ = deployed_value_gradient(z, ids, weights, prior, loss)
    for iteration in range(AIPO_MAX_ITERATIONS):
        # Match the published paper-faithful direct optimizer: use the
        # repository's HiGHS auto-method wrapper for each Frank--Wolfe oracle.
        linear, seconds = published_lp_solve(
            gradient.ravel(), aub, aeq, bounds=(floor, None), time_limit=300.0
        )
        total_linear_seconds += seconds
        direction = linear.x.reshape(z.shape)
        gap = float(np.sum(gradient * (z - direction)))
        if gap <= 1e-9 * max(1.0, abs(value)):
            history.append({"iteration": iteration, "value": value, "fw_gap": gap, "gamma": 0.0})
            break

        def line_value(gamma):
            return deployed_value_gradient((1.0 - gamma) * z + gamma * direction,
                                           ids, weights, prior, loss)[0]

        search = minimize_scalar(
            line_value, bounds=(0.0, 0.999999), method="bounded",
            options={"xatol": 1e-8, "maxiter": 60},
        )
        gamma = float(search.x)
        candidate = (1.0 - gamma) * z + gamma * direction
        new_value, gradient, _ = deployed_value_gradient(candidate, ids, weights, prior, loss)
        if new_value > value + 1e-9:
            raise AssertionError("AIPO direct objective increased")
        z, value = candidate, new_value
        history.append({"iteration": iteration + 1, "value": value, "fw_gap": gap, "gamma": gamma})
        if gamma < 1e-7:
            break
    return z, value, history, perf_counter() - started, total_linear_seconds


def _component_dir() -> Path:
    path = RESULTS / "r17_city20_components"
    path.mkdir(exist_ok=True)
    return path


def run_aipo_component(city: str, epsilon: float) -> dict[str, object]:
    coords, prior, loss, _ = workload(city)
    grid = make_grid(coords, GRID_N, GRID_N)
    box_ids, box_weights = basis(coords, grid, triangular=False)
    v, k = len(grid.vertices), loss.shape[1]
    full_norm = normalization(v, k)
    c_full = objective(prior, loss, box_ids, box_weights, v).ravel()
    a_full = aipo_constraints(grid, k, epsilon)
    base_res, base_seconds = direct_solve(c_full, a_full, full_norm)
    z0 = base_res.x.reshape(v, k)
    active = np.max(z0, axis=0) > SUPPORT_THRESHOLD
    if not np.any(active):
        active[np.argmax(np.max(z0, axis=0))] = True
    ka = int(np.sum(active))
    a_reduced = aipo_constraints(grid, ka, epsilon)
    norm_reduced = normalization(v, ka)
    c_reduced = objective(prior, loss[:, active], box_ids, box_weights, v).ravel()
    surrogate_res, surrogate_seconds = direct_solve(
        c_reduced, a_reduced, norm_reduced, bounds=(FLOOR, None)
    )
    surrogate = surrogate_res.x.reshape(v, ka)
    uniform = np.full_like(surrogate, 1.0 / ka)
    starts = {
        "surrogate": surrogate,
        "midpoint": 0.5 * (surrogate + uniform),
        "uniform": uniform,
    }
    candidates = []
    best_z = None
    best_value = math.inf
    for label in STARTS:
        candidate, value, history, seconds, linear_seconds = optimize_aipo(
            starts[label], box_ids, box_weights, prior, loss[:, active],
            a_reduced, norm_reduced, FLOOR,
        )
        candidates.append({
            "start": label,
            "value": value,
            "seconds": seconds,
            "linear_seconds": linear_seconds,
            "iterations": len(history),
            "final_fw_gap": float(history[-1]["fw_gap"]),
            "history": history,
        })
        if value < best_value:
            best_value = value
            best_z = candidate.copy()
    if best_z is None:
        raise AssertionError("no AIPO candidate retained")
    full_aipo = np.zeros((v, k), dtype=float)
    full_aipo[:, active] = best_z
    aipo_audit = audit_aipo_anchor_budget(full_aipo, grid, epsilon)
    if aipo_audit["normalized_epsilon_bound"] > epsilon + 2e-7:
        raise AssertionError("AIPO anchor audit exceeds budget")
    aipo_name = f"aipo20_{city}_eps{epsilon:.1f}_three_start.npz"
    np.savez_compressed(
        MECH / aipo_name,
        vertices=grid.vertices,
        anchor_probabilities=full_aipo,
        active_outputs=np.flatnonzero(active),
        objective_coords=coords,
        prior=prior,
        task_loss=loss,
        epsilon=np.asarray(epsilon),
        floor=np.asarray(FLOOR),
        starts=np.asarray(STARTS),
        candidate_values=np.asarray([x["value"] for x in candidates]),
        histories_json=np.asarray(json.dumps([x["history"] for x in candidates], sort_keys=True)),
    )
    record = {
        "schema": "cfem-r17-city20-aipo-component-v1",
        "city": city,
        "epsilon": epsilon,
        "best_deployed_utility": best_value,
        "three_start_worst": max(x["value"] for x in candidates),
        "three_start_spread_pct": 100.0 * (max(x["value"] for x in candidates) / best_value - 1.0),
        "best_start": min(candidates, key=lambda x: x["value"])["start"],
        "floor": FLOOR,
        "active_outputs": ka,
        "audit_ratio": aipo_audit["normalized_epsilon_bound"] / epsilon,
        "total_seconds": base_seconds + surrogate_seconds + sum(x["seconds"] for x in candidates),
        "candidates_json": json.dumps([{k: v for k, v in x.items() if k != "history"} for x in candidates], sort_keys=True),
        "mechanism_file": aipo_name,
    }
    out = _component_dir() / f"{city}_eps{epsilon:.1f}_aipo.json"
    out.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n")
    print(f"AIPO component {city} eps={epsilon:.1f}: {best_value:.6f}", flush=True)
    if os.environ.get("R17_COMPONENT_HARD_EXIT") == "1":
        sys.stdout.flush()
        os._exit(0)
    return record


def run_cfem_component(city: str, epsilon: float) -> dict[str, object]:
    coords, prior, loss, _ = workload(city)
    grid = make_grid(coords, GRID_N, GRID_N)
    tri_ids, tri_weights = basis(coords, grid, triangular=True)
    v, k = len(grid.vertices), loss.shape[1]
    full_norm = normalization(v, k)
    c_cfem = objective(prior, loss, tri_ids, tri_weights, v).ravel()
    a_cfem = cfem_constraints(grid, k, epsilon)
    cfem = cfem_portfolio(c_cfem, a_cfem, full_norm)
    z_cfem = np.asarray(cfem["x"], dtype=float).reshape(v, k)
    p_cfem = deploy_cfem(z_cfem, tri_ids, tri_weights)
    cfem_float_utility = float(np.sum(prior[:, None] * loss * p_cfem))
    cfem_float_audit = audit_cfem(z_cfem, grid)
    if cfem_float_audit > epsilon + 2e-7:
        raise AssertionError("CFEM floating field exceeds budget")
    exact_utility, qmargin, exact_audit, exact_file = exact_cfem_node_upper(
        z_cfem, grid, coords, prior, loss, epsilon,
        mech_stem=f"r17_{city}_matched_cfem",
    )
    strict_name = f"cfem20_{city}_eps{epsilon:.1f}.npz"
    np.savez_compressed(
        MECH / strict_name,
        vertices=grid.vertices,
        triangles=grid.triangles,
        z=z_cfem,
        objective_coords=coords,
        prior=prior,
        task_loss=loss,
        epsilon=np.asarray(epsilon),
        metric_p=np.asarray(1),
    )
    record = {
        "schema": "cfem-r17-city20-cfem-component-v1",
        "city": city,
        "epsilon": epsilon,
        "float_utility": cfem_float_utility,
        "exact_quantized_utility": exact_utility,
        "float_epsilon_audit": cfem_float_audit,
        "exact_audit_ratio": float(exact_audit["audit_ratio_float"]),
        "quantization_margin": qmargin,
        "solver": cfem["method"],
        "solver_seconds": float(cfem["seconds"]),
        "portfolio_wall_seconds": float(cfem["portfolio_wall_seconds"]),
        "attempts_json": json.dumps(cfem["attempts"], sort_keys=True),
        "variables": v * k,
        "inequalities": a_cfem.shape[0],
        "exact_file": str(exact_file.relative_to(ROOT)),
        "float_file": strict_name,
        "anchors": v,
        "triangles": len(grid.triangles),
        "outputs": k,
        "objective_points": len(coords),
    }
    out = _component_dir() / f"{city}_eps{epsilon:.1f}_cfem.json"
    out.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n")
    print(f"CFEM component {city} eps={epsilon:.1f}: {exact_utility:.6f}", flush=True)
    if os.environ.get("R17_COMPONENT_HARD_EXIT") == "1":
        sys.stdout.flush()
        os._exit(0)
    return record


def merge_instance(city: str, epsilon: float) -> dict[str, object]:
    component_dir = _component_dir()
    aipo = json.loads((component_dir / f"{city}_eps{epsilon:.1f}_aipo.json").read_text())
    cfem = json.loads((component_dir / f"{city}_eps{epsilon:.1f}_cfem.json").read_text())
    old = pd.read_csv(RESULTS / "r10_multicity_aipo.csv")
    old_row = old[(old.city == city) & np.isclose(old.epsilon, epsilon)].iloc[0]
    node_lower = float(old_row.finite_node_lower)
    old_cfem = float(old_row.cfem_deployed)
    old_aipo = float(old_row.aipo_direct_deployed)
    exact_utility = float(cfem["exact_quantized_utility"])
    best_value = float(aipo["best_deployed_utility"])
    record: dict[str, object] = {
        "schema": "cfem-r17-city20-v1",
        "city": city,
        "epsilon": epsilon,
        "metric_p": 1,
        "grid_n": GRID_N,
        "anchors": int(cfem["anchors"]),
        "triangles": int(cfem["triangles"]),
        "outputs": int(cfem["outputs"]),
        "objective_points": int(cfem["objective_points"]),
        "cfem_float_utility": float(cfem["float_utility"]),
        "cfem_exact_quantized_utility": exact_utility,
        "cfem_float_epsilon_audit": float(cfem["float_epsilon_audit"]),
        "cfem_exact_audit_ratio": float(cfem["exact_audit_ratio"]),
        "cfem_quantization_margin": float(cfem["quantization_margin"]),
        "cfem_solver": cfem["solver"],
        "cfem_solver_seconds": float(cfem["solver_seconds"]),
        "cfem_portfolio_wall_seconds": float(cfem["portfolio_wall_seconds"]),
        "cfem_attempts_json": cfem["attempts_json"],
        "cfem_variables": int(cfem["variables"]),
        "cfem_inequalities": int(cfem["inequalities"]),
        "aipo_best_deployed_utility": best_value,
        "aipo_three_start_worst": float(aipo["three_start_worst"]),
        "aipo_three_start_spread_pct": float(aipo["three_start_spread_pct"]),
        "aipo_best_start": aipo["best_start"],
        "aipo_floor": float(aipo["floor"]),
        "aipo_active_outputs": int(aipo["active_outputs"]),
        "aipo_audit_ratio": float(aipo["audit_ratio"]),
        "aipo_total_seconds": float(aipo["total_seconds"]),
        "aipo_candidates_json": aipo["candidates_json"],
        "cfem_reduction_vs_best_aipo_pct": 100.0 * (1.0 - exact_utility / best_value),
        "node_lower": node_lower,
        "cfem_excess_vs_node_lower_pct": 100.0 * (exact_utility / node_lower - 1.0),
        "old_grid_n": 8,
        "old_cfem_utility": old_cfem,
        "cfem_improvement_vs_old_pct": 100.0 * (1.0 - exact_utility / old_cfem),
        "old_aipo_utility": old_aipo,
        "cfem_exact_file": cfem["exact_file"],
        "cfem_float_file": cfem["float_file"],
        "aipo_file": aipo["mechanism_file"],
        "comparison_scope": (
            "same 20x20 anchor grid; exact quantized CFEM versus best of three "
            "paper-faithful AIPO feasible starts at floor 1e-6; components solved "
            "in fresh processes; not official MATLAB"
        ),
    }
    part = RESULTS / "r17_city20_parts"
    part.mkdir(exist_ok=True)
    (part / f"{city}_eps{epsilon:.1f}.json").write_text(
        json.dumps(record, indent=2, sort_keys=True) + "\n"
    )
    print(
        f"{city:13s} eps={epsilon:.1f} CFEM={exact_utility:.6f} "
        f"AIPO={best_value:.6f} reduction={record['cfem_reduction_vs_best_aipo_pct']:.3f}%",
        flush=True,
    )
    return record


def run_instance(city: str, epsilon: float) -> dict[str, object]:
    env = dict(os.environ)
    env.setdefault("PYTHONHASHSEED", "0")
    here = str(Path(__file__).resolve())
    subprocess.run(
        [sys.executable, here, "--component", "cfem", city, f"{epsilon:.1f}"],
        cwd=ROOT, env=env, check=True, timeout=240,
    )
    subprocess.run(
        [sys.executable, here, "--component", "aipo", city, f"{epsilon:.1f}"],
        cwd=ROOT, env=env, check=True, timeout=240,
    )
    return merge_instance(city, epsilon)


def worker(city: str, epsilon: float) -> None:
    run_instance(city, epsilon)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker", nargs=2, metavar=("CITY", "EPSILON"))
    parser.add_argument("--component", nargs=3, metavar=("KIND", "CITY", "EPSILON"))
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    if args.component:
        kind, city, epsilon_text = args.component
        epsilon = float(epsilon_text)
        os.environ["R17_COMPONENT_HARD_EXIT"] = "1"
        if kind == "aipo":
            run_aipo_component(city, epsilon)
        elif kind == "cfem":
            run_cfem_component(city, epsilon)
        else:
            raise SystemExit(f"unknown component {kind}")
        # Some linked HiGHS/OpenMP builds keep non-daemon runtime state alive
        # after a sequence of solves.  All evidence is fsync-complete here;
        # force a clean component-process exit so the orchestrator cannot hang
        # during interpreter teardown.
        sys.stdout.flush()
        os._exit(0)
    if args.worker:
        worker(args.worker[0], float(args.worker[1]))
        return

    part = RESULTS / "r17_city20_parts"
    part.mkdir(exist_ok=True)
    for city in CITY_SPECS:
        for epsilon in EPSILONS:
            destination = part / f"{city}_eps{epsilon:.1f}.json"
            if destination.is_file() and not args.force:
                print(f"reuse {destination.name}", flush=True)
                continue
            env = dict(os.environ)
            env.setdefault("PYTHONHASHSEED", "0")
            subprocess.run(
                [sys.executable, str(Path(__file__).resolve()), "--worker", city, f"{epsilon:.1f}"],
                cwd=ROOT,
                env=env,
                check=True,
                timeout=520,
            )

    rows = []
    for city in CITY_SPECS:
        for epsilon in EPSILONS:
            rows.append(json.loads((part / f"{city}_eps{epsilon:.1f}.json").read_text()))
    frame = pd.DataFrame(rows).sort_values(["city", "epsilon"])
    frame.to_csv(RESULTS / "r17_city20.csv", index=False)
    provenance = {
        "schema": "cfem-r17-city20-provenance-v1",
        "grid_n": GRID_N,
        "same_grid_both_representations": True,
        "epsilons": list(EPSILONS),
        "cities": list(CITY_SPECS),
        "fresh_process_per_component": True,
        "cfem_solver_policy": {
            "primary_method": "highs-ipm",
            "primary_external_timeout_seconds": CFEM_IPM_TIMEOUT,
            "fallback_method": "highs-ds",
            "fallback_time_limit_seconds": CFEM_DS_TIME_LIMIT,
            "fallback_trigger": "primary failure or external timeout",
            "same_policy_all_rows": True,
        },
        "aipo_policy": {
            "positive_floor": FLOOR,
            "starts": list(STARTS),
            "support_threshold": SUPPORT_THRESHOLD,
            "max_iterations": AIPO_MAX_ITERATIONS,
            "initialization_lp_method": "highs-ipm",
            "frank_wolfe_oracle_method": "HiGHS auto",
            "lp_time_limit_seconds": 300.0,
            "official_matlab_executed": False,
        },
        "comparison": "exact quantized CFEM utility versus best retained AIPO feasible candidate",
    }
    (RESULTS / "r17_city20_provenance.json").write_text(
        json.dumps(provenance, indent=2, sort_keys=True) + "\n"
    )

if __name__ == "__main__":
    main()
