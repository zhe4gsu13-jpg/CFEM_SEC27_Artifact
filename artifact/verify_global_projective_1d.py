#!/usr/bin/env python3
"""Independent regression checker for the matched projective certificates.

The checker reruns the deterministic branch-and-bound calculation, recomputes
CFEM, and evaluates each stored projective incumbent's exact segment conditions
with 100-decimal-digit arithmetic.  It does not treat SLSQP as a lower bound.
"""
from __future__ import annotations

import json
from pathlib import Path

import mpmath as mp
import numpy as np
import pandas as pd

import run_global_projective_1d as core

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"


def mp_sigmoid(x: mp.mpf) -> mp.mpf:
    return 1 / (1 + mp.e ** (-x))


def main() -> None:
    archived = pd.read_csv(RESULTS / "revision_global_projective_1d.csv")
    rows = []
    mp.mp.dps = 100
    for task in core.TASKS:
        x, weights, loss = core.benchmark(task)
        for epsilon in core.EPSILONS:
            row = archived[(archived.task == task) & np.isclose(archived.epsilon, epsilon)]
            if len(row) != 1:
                raise RuntimeError(f"missing/duplicate archived row: {task} {epsilon}")
            r = row.iloc[0]
            cfem, _, cfem_resid = core.solve_cfem(x, weights, loss, epsilon)
            cert = core.solve_projective_global(x, weights, loss, epsilon)
            if abs(cfem - float(r.cfem_objective)) > 2e-12:
                raise RuntimeError("CFEM objective drift")
            for key, col in (
                ("objective_lower", "projective_objective_lower"),
                ("objective_upper", "projective_objective_upper"),
                ("absolute_certificate_gap", "projective_certificate_gap"),
            ):
                if abs(float(cert[key]) - float(r[col])) > 2e-10:
                    raise RuntimeError(f"certificate drift: {task} {epsilon} {key}")
            if float(r.projective_certificate_gap) > core.ABS_TOL * 1.001:
                raise RuntimeError("certificate gap exceeds tolerance")
            if float(r.rounding_reserve) != core.ROUNDING_RESERVE:
                raise RuntimeError("rounding reserve mismatch")

            logits = [mp.mpf(str(v)) for v in json.loads(r.projective_anchor_logits)]
            h = mp.mpf(1) / (len(logits) - 1)
            eps = mp.mpf(str(float(epsilon)))
            min_slack = mp.inf
            for i in range(len(logits) - 1):
                d = logits[i + 1] - logits[i]
                for s in (logits[i], logits[i + 1]):
                    p = mp_sigmoid(s)
                    min_slack = min(
                        min_slack,
                        eps * h - abs(d) * p,
                        eps * h - abs(d) * (1 - p),
                    )
            if min_slack < mp.mpf("-1e-12"):
                raise RuntimeError(f"stored incumbent violates exact projective privacy: {min_slack}")

            winner = "CFEM" if cfem < cert["objective_lower"] else (
                "Projective" if cert["objective_upper"] < cfem else "Unresolved"
            )
            if winner != r.winner:
                raise RuntimeError("winner classification drift")
            rows.append({
                "task": task,
                "epsilon": epsilon,
                "winner": winner,
                "cfem_residual": cfem_resid,
                "projective_min_100digit_slack": float(min_slack),
                "certificate_gap": cert["absolute_certificate_gap"],
                "rounding_reserve": core.ROUNDING_RESERVE,
                "status": "PASS",
            })
            print(f"PASS {task} eps={epsilon}: {winner}, gap={cert['absolute_certificate_gap']:.8g}")
    pd.DataFrame(rows).to_csv(RESULTS / "revision_global_projective_verification.csv", index=False)


if __name__ == "__main__":
    main()
