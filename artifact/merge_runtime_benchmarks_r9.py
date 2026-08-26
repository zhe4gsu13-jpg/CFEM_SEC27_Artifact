#!/usr/bin/env python3
"""Validate and merge isolated per-K runtime and concurrency records."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
KS = (16, 32, 64, 128)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repeats", type=int, default=2)
    args = parser.parse_args()
    frames = []
    for k in KS:
        path = RESULTS / f"r9_exact_runtime_scaling_{k}.csv"
        frame = pd.read_csv(path)
        if len(frame) != 1 or int(frame.iloc[0]["outputs"]) != k:
            raise RuntimeError(f"invalid isolated row: {path}")
        flag = frame.iloc[0].get("shared_denominator_exactly_matches_fraction_probabilities", False)
        if str(flag).lower() not in {"true", "1"}:
            raise RuntimeError(f"sampling-denominator equivalence failed for K={k}")
        frames.append(frame)
    merged = pd.concat(frames, ignore_index=True).sort_values("outputs")
    merged.to_csv(RESULTS / "r9_exact_runtime_scaling.csv", index=False)

    conc_src = RESULTS / "r9_exact_runtime_concurrency_128.csv"
    conc = pd.read_csv(conc_src)
    if set(conc.workers.astype(int)) != {1, 2, 4}:
        raise RuntimeError("concurrency record must contain 1, 2, and 4 workers")
    conc.to_csv(RESULTS / "r9_exact_runtime_concurrency.csv", index=False)

    diag_path = RESULTS / "r9_exact_runtime_diagnostics.json"
    diag = json.loads(diag_path.read_text(encoding="utf-8")) if diag_path.exists() else {}
    diag.update(
        {
            "runtime_version": "3.2.0",
            "policy_version": "cfem-runtime-policy-v2",
            "repetitions": args.repeats,
            "isolation": "each output alphabet measured by a separate exec-replaced Python interpreter",
            "merged_rows": list(KS),
            "concurrency": conc.to_dict(orient="records"),
            "notes": [
                "Run run_runtime_benchmark_isolated.py once per K; the wrapper exec-replaces itself.",
                "K=128 process scaling is measured separately by run_runtime_concurrency_r9.py.",
            ],
        }
    )
    diag_path.write_text(json.dumps(diag, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(merged[["outputs", "authenticated_load_audit_median_seconds", "exact_probability_median_ms", "exact_probability_p99_ms", "exact_probability_max_ms", "exact_sample_median_ms", "max_sampler_denominator_bits"]].to_string(index=False))
    print(conc.to_string(index=False))


if __name__ == "__main__":
    main()
