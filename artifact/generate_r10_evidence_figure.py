#!/usr/bin/env python3
"""Generate the R10 convergence/comparison evidence figure from retained CSVs."""
from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
OUT = ROOT.parent / "source" / "figures"
OUT.mkdir(parents=True, exist_ok=True)

NAMES = {
    "manhattan": "Manhattan",
    "san_francisco": "San Francisco",
    "washington_dc": "Washington, DC",
}

# Lower hierarchy.  Pair every exact-feasible lower with the best independently
# signed upper retained for that city, matching the paper's bracket convention.
r9 = pd.read_csv(RESULTS / "r9_continuous_dual_verification.csv")
r10 = pd.read_csv(RESULTS / "r10_continuous_hierarchy_verification.csv")
best_upper = r10.groupby("city")["best_exact_upper"].first().to_dict()
rows = []
for _, r in r9.iterrows():
    rows.append({
        "city": r.city,
        "level": int(r.level),
        "triangles": int(r.triangles),
        "gap_pct": 100.0 * (best_upper[r.city] - float(r.exact_lower)) / best_upper[r.city],
    })
for _, r in r10.iterrows():
    if int(r.level) >= 2:
        rows.append({
            "city": r.city,
            "level": int(r.level),
            "triangles": int(r.triangles),
            "gap_pct": float(r.gap_pct_upper),
        })
hier = pd.DataFrame(rows).drop_duplicates(["city", "level"]).sort_values(["city", "level"])

# Direct deployed-objective AIPO comparison at matched 8x8 anchors.
berlin = pd.read_csv(RESULTS / "r10_aipo_direct.csv")
berlin = berlin[berlin.anchor_nx == 8][["epsilon", "cfem_reduction_vs_direct_aipo_pct"]].copy()
berlin["workload"] = "Berlin"
city = pd.read_csv(RESULTS / "r10_multicity_aipo.csv")[["city", "epsilon", "cfem_reduction_vs_direct_aipo_pct"]].copy()
city["workload"] = city.city.map({
    "manhattan": "Manhattan",
    "san_francisco": "San Francisco",
    "washington_dc": "Washington, DC",
})
cmp = pd.concat([
    berlin[["workload", "epsilon", "cfem_reduction_vs_direct_aipo_pct"]],
    city[["workload", "epsilon", "cfem_reduction_vs_direct_aipo_pct"]],
], ignore_index=True)

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 8,
    "axes.titlesize": 9,
    "axes.labelsize": 8,
    "legend.fontsize": 7,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
})
fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.55), constrained_layout=True)

ax = axes[0]
markers = ["o", "s", "^"]
for marker, key in zip(markers, NAMES):
    d = hier[hier.city == key]
    ax.plot(d.triangles, d.gap_pct, marker=marker, linewidth=1.2, markersize=4, label=NAMES[key])
ax.set_xscale("log")
ax.set_xlabel("dual triangles (log scale)")
ax.set_ylabel("certified width / best upper (%)")
ax.set_title("(a) Exact lower-hierarchy enrichment")
ax.grid(True, linewidth=0.35, alpha=0.5)
ax.legend(frameon=True)

ax = axes[1]
workloads = ["Berlin", "Manhattan", "San Francisco", "Washington, DC"]
epsilons = [0.2, 0.8, 1.6]
x = np.arange(len(workloads), dtype=float)
width = 0.22
for j, eps in enumerate(epsilons):
    vals = []
    for w in workloads:
        row = cmp[(cmp.workload == w) & (np.isclose(cmp.epsilon, eps))]
        vals.append(float(row.cfem_reduction_vs_direct_aipo_pct.iloc[0]))
    ax.bar(x + (j - 1) * width, vals, width=width, label=rf"$\varepsilon={eps:g}$")
ax.axhline(0.0, linewidth=0.8)
ax.set_xticks(x)
ax.set_xticklabels(["Berlin", "Manh.", "San Fran.", "Wash., DC"], rotation=0)
ax.set_ylabel("CFEM loss reduction vs AIPO-Direct (%)")
ax.set_title("(b) Matched deployed-objective comparison")
ax.grid(True, axis="y", linewidth=0.35, alpha=0.5)
ax.legend(frameon=True, ncol=3, loc="lower left")

pdf = OUT / "r10_convergence_comparison.pdf"
png = OUT / "r10_convergence_comparison.png"
fig.savefig(pdf, bbox_inches="tight")
fig.savefig(png, dpi=220, bbox_inches="tight")
plt.close(fig)
print(pdf)
print(png)
