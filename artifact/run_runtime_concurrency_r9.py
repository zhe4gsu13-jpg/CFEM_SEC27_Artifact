#!/usr/bin/env python3
"""Run only the K=128 exact-probability process-scaling experiment."""
from __future__ import annotations
from pathlib import Path
import pandas as pd
import benchmark_exact_runtime_r9 as bench


def main() -> None:
    path = bench.release_path(128)
    release = bench.load(path)
    points, _ = bench.query_set(release)
    rows = bench.concurrency(release, points, path)
    out = bench.RESULTS / "r9_exact_runtime_concurrency_128.csv"
    pd.DataFrame(rows).to_csv(out, index=False)
    pd.DataFrame(rows).to_csv(bench.RESULTS / "r9_exact_runtime_concurrency.csv", index=False)
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    main()
