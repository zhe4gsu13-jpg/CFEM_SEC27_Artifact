#!/usr/bin/env python3
"""Generate R21 external-baseline and ablation paper assets from retained records."""
from __future__ import annotations

from pathlib import Path
import math
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
SOURCE = ROOT.parent / "source"
TABLES = SOURCE / "tables"
FIGURES = SOURCE / "figures"
PAPER_TABLES = ROOT / "paper_tables"
PAPER_FIGURES = ROOT / "paper_figures"
for d in (TABLES, FIGURES, PAPER_TABLES, PAPER_FIGURES):
    d.mkdir(parents=True, exist_ok=True)

BR = r"\\"


def fmt(x: float, digits: int = 1) -> str:
    return f"{x:.{digits}f}"


def write_asset(rel: str, text: str) -> None:
    (SOURCE / rel).write_text(text)
    if rel.startswith("tables/"):
        (PAPER_TABLES / Path(rel).name).write_text(text)


r16 = pd.read_csv(RESULTS / "r16_matched_baselines_enriched.csv")
r15 = pd.read_csv(RESULTS / "r15_matched_baselines_enriched.csv")
cfem = r16[r16.method == "CFEM-Refine"][
    ["benchmark", "epsilon", "utility", "node_lp_utility", "total_seconds"]
].rename(columns={"utility": "cfem_utility", "total_seconds": "cfem_seconds"})
node = r16[r16.method == "Node-LP-LB"][
    ["benchmark", "epsilon", "utility", "total_seconds"]
].rename(columns={"utility": "node_lower", "total_seconds": "node_seconds"})

lp_grid = pd.read_csv(RESULTS / "r21_lp_grid_deployment.csv")
lp_grid = lp_grid.merge(node, on=["benchmark", "epsilon"], how="left")
source_grid = r15[r15.method == "Grid-LP"][
    ["benchmark", "epsilon", "total_seconds"]
].rename(columns={"total_seconds": "source_seconds"})
lp_grid = lp_grid.merge(source_grid, on=["benchmark", "epsilon"], how="left")
lp_grid["excess_pct"] = 100 * (lp_grid.tv_projection_utility / lp_grid.node_lower - 1)
lp_grid["total_seconds"] = (
    lp_grid.source_seconds
    + lp_grid.projection_assembly_seconds
    + lp_grid.projection_solve_seconds
)

lpbd = pd.read_csv(RESULTS / "r17_continuous_deployment.csv")
lpbd = lpbd.merge(node[np.isclose(node.epsilon, 0.8)], on=["benchmark", "epsilon"], how="left")
source_lpbd = r16[r16.method == "LP+BD-port"][
    ["benchmark", "epsilon", "total_seconds"]
].rename(columns={"total_seconds": "source_seconds"})
lpbd = lpbd.merge(source_lpbd, on=["benchmark", "epsilon"], how="left")
lpbd["excess_pct"] = 100 * (lpbd.tv_projection_utility / lpbd.node_lower - 1)
lpbd["total_seconds"] = (
    lpbd.source_seconds
    + lpbd.projection_assembly_seconds
    + lpbd.projection_solve_seconds
)

vlp = pd.read_csv(RESULTS / "r21_vlp_cr_deployment.csv")
vlp = vlp.merge(node[np.isclose(node.epsilon, 0.8)], on=["benchmark", "epsilon"], how="left")
vlp["excess_pct"] = 100 * (vlp.tv_projection_utility / vlp.node_lower - 1)
vlp["total_seconds"] = (
    vlp.node_seconds
    + vlp.projection_assembly_seconds
    + vlp.projection_solve_seconds
)

# Summary rows.  W/T/L is from CFEM's perspective: lower/equal/higher loss.
summary_rows: list[dict[str, object]] = []
for method, label, status in (
    ("CFEM-Refine", "CFEM", "exact P1"),
    ("AIPO", "AIPO-port (USENIX'26)", "projective audit"),
    ("ConstOPT-port", "ConstOPT-port (UAI'22)", "direct P1 audit"),
    ("EM", "EM (FOCS'07)", "analytic"),
    ("RMP", "EM+BR (PoPETs'17)", "analytic postprocess"),
):
    d = r16[r16.method == method].copy()
    if "cfem_utility" not in d.columns:
        d = d.merge(cfem[["benchmark", "epsilon", "cfem_utility"]], on=["benchmark", "epsilon"])
    wins = int((d.utility > d.cfem_utility + 1e-9).sum())
    ties = int(np.isclose(d.utility, d.cfem_utility, atol=1e-9).sum())
    losses = int((d.utility < d.cfem_utility - 1e-9).sum())
    if method == "CFEM-Refine":
        wins, ties, losses = 0, len(d), 0
    summary_rows.append(
        dict(
            method=label,
            rows=len(d),
            median_excess=float(d.excess_pct.median()),
            max_excess=float(d.excess_pct.max()),
            wtl=f"{wins}/{ties}/{losses}",
            median_seconds=float(d.total_seconds.median()),
            field=status,
        )
    )

for d, label, status in (
    (lp_grid, "LP-Grid-port+P1 (CCS'14)", "exact repaired P1"),
    (lpbd, "LP+BD-port+P1 (IJCAI'24)", "exact repaired P1"),
    (vlp, "VLP-CR-port+P1 (TMC'22)", "exact repaired P1"),
):
    summary_rows.append(
        dict(
            method=label,
            rows=len(d),
            median_excess=float(d.excess_pct.median()),
            max_excess=float(d.excess_pct.max()),
            wtl=f"{int((d.tv_projection_utility > d.cfem_refine_utility + 1e-9).sum())}/0/{int((d.tv_projection_utility < d.cfem_refine_utility - 1e-9).sum())}",
            median_seconds=float(d.total_seconds.median()),
            field=status,
        )
    )
summary = pd.DataFrame(summary_rows)
summary.to_csv(RESULTS / "r21_external_summary.csv", index=False)

# Measured macros.
all_repair_gains = pd.concat(
    [
        lp_grid.cfem_reduction_vs_tv_projection_pct,
        lpbd.cfem_reduction_vs_tv_projection_pct,
        vlp.cfem_reduction_vs_tv_projection_pct,
    ],
    ignore_index=True,
)
base = r15[r15.method == "CFEM"][["benchmark", "epsilon", "utility", "total_seconds"]].rename(
    columns={"utility": "base_utility", "total_seconds": "base_seconds"}
)
refined = pd.read_csv(RESULTS / "r16_refined_cfem.csv")[
    ["benchmark", "epsilon", "utility", "total_seconds", "active_output_count"]
].rename(columns={"utility": "refined_utility", "total_seconds": "refined_seconds"})
ablation = base.merge(refined, on=["benchmark", "epsilon"])
ablation["loss_reduction_pct"] = 100 * (1 - ablation.refined_utility / ablation.base_utility)
ablation.to_csv(RESULTS / "r21_refinement_ablation.csv", index=False)

macros = "\n".join(
    [
        rf"\newcommand{{\RTwentyOneExternalMethods}}{{7}}",
        rf"\newcommand{{\RTwentyOneRepairRows}}{{{len(all_repair_gains)}}}",
        rf"\newcommand{{\RTwentyOneRepairGainRange}}{{{all_repair_gains.min():.1f}--{all_repair_gains.max():.1f}\%}}",
        rf"\newcommand{{\RTwentyOneLPGridGainRange}}{{{lp_grid.cfem_reduction_vs_tv_projection_pct.min():.1f}--{lp_grid.cfem_reduction_vs_tv_projection_pct.max():.1f}\%}}",
        rf"\newcommand{{\RTwentyOneLPGridMedianGain}}{{{lp_grid.cfem_reduction_vs_tv_projection_pct.median():.1f}\%}}",
        rf"\newcommand{{\RTwentyOneVLPRange}}{{{vlp.cfem_reduction_vs_tv_projection_pct.min():.1f}--{vlp.cfem_reduction_vs_tv_projection_pct.max():.1f}\%}}",
        rf"\newcommand{{\RTwentyOneVLPMedianGain}}{{{vlp.cfem_reduction_vs_tv_projection_pct.median():.1f}\%}}",
        rf"\newcommand{{\RTwentyOneRefineGainRange}}{{{ablation.loss_reduction_pct.min():.1f}--{ablation.loss_reduction_pct.max():.1f}\%}}",
        rf"\newcommand{{\RTwentyOneRefineMedianGain}}{{{ablation.loss_reduction_pct.median():.1f}\%}}",
    ]
) + "\n"
write_asset("tables/r21_measured_macros.tex", macros)

# External baseline contract.
contract_lines = [
    r"\begin{tabular}{@{}llll@{}}",
    r"\toprule",
    "Method (venue/year) & original guarantee & evidence here & ranking " + BR,
    r"\midrule",
    "AIPO-port (USENIX'26) & pure continuous mDP & selected field replay & main " + BR,
    "PAnDA-e/p/l (CCS'25) & probabilistic mDP & source pinned; no MATLAB & separate " + BR,
    "LR-Geo-F (PoPETs'25) & high-prob. Geo-I & source pinned; no MATLAB & separate " + BR,
    "VLP-CR-port+P1 (TMC'22) & finite-node Geo-I & exact optimum + P1 repair & main " + BR,
    "LP+BD-port+P1 (IJCAI'24) & finite-node mDP & port + P1 repair & main " + BR,
    "ConstOPT-port (UAI'22) & finite-node mDP & direct P1 replay & main " + BR,
    "LP-Grid-port+P1 (CCS'14) & finite-node Geo-I & port + P1 repair & main " + BR,
    "CGP-Gaussian (CCS'23) & concentrated Geo-P & local specialization & context " + BR,
    r"\bottomrule",
    r"\end{tabular}",
]
write_asset("tables/r21_external_contract_table.tex", "\n".join(contract_lines) + "\n")

# Same-guarantee summary.
lines = [
    r"\begin{tabular}{@{}lrrrrrl@{}}",
    r"\toprule",
    "Method (venue/year) & rows & med. excess & max excess & CFEM W/T/L & med. s & field " + BR,
    r"\midrule",
]
for row in summary.itertuples(index=False):
    seconds = "<.001" if row.median_seconds < 0.001 else f"{row.median_seconds:.3f}"
    lines.append(
        f"{row.method} & {row.rows} & {row.median_excess:.1f}\\% & {row.max_excess:.1f}\\% & {row.wtl} & {seconds} & {row.field} {BR}"
    )
lines += [r"\bottomrule", r"\end{tabular}"]
write_asset("tables/r21_external_summary_table.tex", "\n".join(lines) + "\n")

# Deployment table at epsilon=.8.
rows = []
for method, d in (("LP-Grid-port+P1 (CCS'14)", lp_grid[np.isclose(lp_grid.epsilon, 0.8)]), ("LP+BD-port+P1 (IJCAI'24)", lpbd), ("VLP-CR-port+P1 (TMC'22)", vlp)):
    for row in d.sort_values("benchmark").itertuples(index=False):
        direct = r"$\infty$" if not math.isfinite(row.direct_p1_audit_ratio) else f"{row.direct_p1_audit_ratio:.3f}$\times$"
        nearest = "invalid" if int(row.nearest_nonconstant_edges) > 0 else "constant"
        rows.append(
            f"{method} & {row.benchmark.title()} & {row.node_utility if hasattr(row,'node_utility') else row.nearest_utility:.3f} & {nearest} & {direct} & {row.tv_projection_utility:.3f} & {row.cfem_refine_utility:.3f} & {row.cfem_reduction_vs_tv_projection_pct:.1f}\\% {BR}"
        )
lines = [
    r"\begin{tabular}{@{}llrrrrrr@{}}",
    r"\toprule",
    "Method (venue/year) & workload & raw loss & nearest & direct audit & repaired & CFEM & gain " + BR,
    r"\midrule",
    *rows,
    r"\bottomrule",
    r"\end{tabular}",
]
write_asset("tables/r21_deployment_table.tex", "\n".join(lines) + "\n")

# Native/source execution matrix.
lines = [
    r"\begin{tabular}{@{}llll@{}}",
    r"\toprule",
    "Method (venue/year) & pinned source & required environment & result status " + BR,
    r"\midrule",
    "AIPO (USENIX'26) & official Zenodo artifact & MATLAB + toolboxes & port measured; native not run " + BR,
    "PAnDA (CCS'25) & a3dbf856... & MATLAB R2024b, Opt./Stats & source-only; no utility row " + BR,
    "LR-Geo (PoPETs'25) & d0a1f295... & MATLAB + Optimization & source-only; no utility row " + BR,
    r"\bottomrule",
    r"\end{tabular}",
]
write_asset("tables/r21_native_status_table.tex", "\n".join(lines) + "\n")

# Ablation summary (strictly internal choices).
rate = pd.read_csv(RESULTS / "r11_rate_study.csv")
finest = rate.sort_values("triangles").iloc[-1]
rt0_bdm = 100 * (1 - finest.bdm1_width / finest.rt0_width)
rt0_rt1 = 100 * (1 - finest.rt1_width / finest.rt0_width)
lines = [
    r"\begin{tabular}{@{}lll@{}}",
    r"\toprule",
    "Internal change & measured effect & cost / boundary " + BR,
    r"\midrule",
    f"12-to-24 screen/refine & {ablation.loss_reduction_pct.median():.1f}\\% median loss reduction & {ablation.loss_reduction_pct.min():.1f}--{ablation.loss_reduction_pct.max():.1f}\\% across 9 rows {BR}",
    f"RT0 $\\rightarrow$ BDM1 at 128 triangles & {rt0_bdm:.1f}\\% narrower exact width & 0.650 s candidate generation {BR}",
    f"RT0 $\\rightarrow$ RT1/Bernstein & {rt0_rt1:.1f}\\% narrower exact width & 23.063 s candidate generation {BR}",
    "uniform red $\\rightarrow$ adaptive two rounds & 36.9--40.8\\% fewer triangles & 5.5--8.7\\% narrower intervals " + BR,
    "$K=16\\rightarrow128$ signed runtime & 3.45$\\rightarrow$5.56 ms p50 & audit ratio remains 0.9999 " + BR,
    r"\bottomrule",
    r"\end{tabular}",
]
write_asset("tables/r21_ablation_summary_table.tex", "\n".join(lines) + "\n")

# Complete epsilon=.8 external rows for appendix.
eps08 = r16[np.isclose(r16.epsilon, 0.8)]
raw_lines = [
    r"\begin{tabular}{@{}lrrrrrrr@{}}",
    r"\toprule",
    r"Workload & CFEM & \shortstack{AIPO-port\\(USENIX'26)} & \shortstack{ConstOPT-port\\(UAI'22)} & \shortstack{EM\\(FOCS'07)} & \shortstack{EM+BR\\(PoPETs'17)} & \shortstack{LP-Grid-port+P1\\(CCS'14)} & \shortstack{LP+BD-port+P1 / VLP-CR-port+P1\\(IJCAI'24 / TMC'22)} " + BR,
    r"\midrule",
]
for bench in ("grid", "corridor", "bridges"):
    values = {m: float(eps08[(eps08.benchmark == bench) & (eps08.method == m)].utility.iloc[0]) for m in ("CFEM-Refine", "AIPO", "ConstOPT-port", "EM", "RMP")}
    g = float(lp_grid[(lp_grid.benchmark == bench) & np.isclose(lp_grid.epsilon, .8)].tv_projection_utility.iloc[0])
    b = float(lpbd[lpbd.benchmark == bench].tv_projection_utility.iloc[0])
    v = float(vlp[vlp.benchmark == bench].tv_projection_utility.iloc[0])
    raw_lines.append(
        f"{bench.title()} & {values['CFEM-Refine']:.3f} & {values['AIPO']:.3f} & {values['ConstOPT-port']:.3f} & {values['EM']:.3f} & {values['RMP']:.3f} & {g:.3f} & {b:.3f} / {v:.3f} {BR}"
    )
raw_lines += [r"\bottomrule", r"\end{tabular}"]
write_asset("tables/r21_external_eps08_table.tex", "\n".join(raw_lines) + "\n")


# Complete LP-Grid deployment rows for appendix.
lpgrid_lines = [
    r"\begin{tabular}{@{}lrrrrrr@{}}",
    r"\toprule",
    r"Workload & $\varepsilon$ & nearest loss & direct audit/$\varepsilon$ & repaired & CFEM & gain " + BR,
    r"\midrule",
]
for row in lp_grid.sort_values(["benchmark", "epsilon"]).itertuples(index=False):
    direct = r"$\infty$" if not math.isfinite(row.direct_p1_audit_ratio) else f"{row.direct_p1_audit_ratio:.3f}$\\times$"
    lpgrid_lines.append(
        f"{row.benchmark.title()} & {row.epsilon:.1f} & {row.nearest_utility:.3f} & {direct} & {row.tv_projection_utility:.3f} & {row.cfem_refine_utility:.3f} & {row.cfem_reduction_vs_tv_projection_pct:.1f}\\% {BR}"
    )
lpgrid_lines += [r"\bottomrule", r"\end{tabular}"]
write_asset("tables/r21_lpgrid_full_table.tex", "\n".join(lpgrid_lines) + "\n")

# Figure 1: paired external loss differences.
fig, ax = plt.subplots(figsize=(8.4, 4.8))
series: list[tuple[str, np.ndarray]] = []
for method, label in (("AIPO", "AIPO-port (USENIX'26)"), ("ConstOPT-port", "ConstOPT-port (UAI'22)"), ("EM", "EM (FOCS'07)"), ("RMP", "EM+BR (PoPETs'17)")):
    d = r16[r16.method == method].copy()
    if "cfem_utility" not in d.columns:
        d = d.merge(cfem[["benchmark", "epsilon", "cfem_utility"]], on=["benchmark", "epsilon"])
    series.append((label, 100 * (d.utility / d.cfem_utility - 1)))
series.extend(
    [
        ("LP-Grid-port+P1 (CCS'14)", 100 * (lp_grid.tv_projection_utility / lp_grid.cfem_refine_utility - 1)),
        ("LP+BD-port+P1 (IJCAI'24)", 100 * (lpbd.tv_projection_utility / lpbd.cfem_refine_utility - 1)),
        ("VLP-CR-port+P1 (TMC'22)", 100 * (vlp.tv_projection_utility / vlp.cfem_refine_utility - 1)),
    ]
)
for yi, (label, values) in enumerate(series):
    offsets = np.linspace(-0.13, 0.13, len(values)) if len(values) > 1 else np.array([0.0])
    ax.scatter(values, yi + offsets, s=25, alpha=0.78)
    ax.scatter([np.median(values)], [yi], marker="D", s=45, edgecolor="black", linewidth=0.6)
ax.axvline(0, linewidth=1)
ax.set_yticks(range(len(series)), [x[0] for x in series])
ax.set_xlabel("Baseline loss relative to CFEM (%) - positive favors CFEM")
ax.set_title("Paired same-workload external comparisons")
ax.grid(axis="x", alpha=0.25)
fig.tight_layout()
for ext in ("pdf", "png"):
    path = FIGURES / f"r21_external_paired.{ext}"
    fig.savefig(path, dpi=220, bbox_inches="tight")
    (PAPER_FIGURES / path.name).write_bytes(path.read_bytes())
plt.close(fig)

# Figure 2: deployment ladder at epsilon=.8.
fig, axes = plt.subplots(1, 3, figsize=(10.8, 3.7), sharey=True)
methods = (("LP-Grid-port+P1 (CCS'14)", lp_grid[np.isclose(lp_grid.epsilon, .8)]), ("LP+BD-port+P1 (IJCAI'24)", lpbd), ("VLP-CR-port+P1 (TMC'22)", vlp))
for ax, bench in zip(axes, ("grid", "corridor", "bridges")):
    for label, d in methods:
        row = d[d.benchmark == bench].iloc[0]
        if label.startswith("LP-Grid"):
            node_u = float(row.nearest_utility)
            direct_u = float(row.direct_p1_utility)
        else:
            node_u = float(row.node_utility)
            direct_u = float(row.node_utility)
        cf = float(row.cfem_refine_utility)
        y = np.array([node_u, direct_u, float(row.tv_projection_utility)]) / cf
        ax.plot([0, 1, 2], y, marker="o", label=label)
        ratio = row.direct_p1_audit_ratio
        ratio_text = r"$\infty$" if not math.isfinite(ratio) else f"{ratio:.2f}x"
        text_offsets = {"LP-Grid-port+P1 (CCS'14)": (-14, 18), "LP+BD-port+P1 (IJCAI'24)": (0, 8), "VLP-CR-port+P1 (TMC'22)": (14, -10)}
        dx, dy = text_offsets[label]
        ax.annotate(ratio_text, (1, y[1]), xytext=(dx, dy), textcoords="offset points", ha="center", fontsize=7)
    ax.axhline(1.0, linestyle="--", linewidth=1, label="CFEM" if bench == "grid" else None)
    ax.set_xticks([0, 1, 2], ["node /\nnearest", "direct P1", "exact P1\nrepair"])
    ax.set_title(bench.replace("_", " ").title())
    ax.grid(axis="y", alpha=0.25)
axes[0].set_ylabel("Loss normalized by CFEM")
handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles, labels, loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.04))
fig.suptitle("Continuous deployment reverses finite-node utility leads", y=1.11)
fig.tight_layout()
for ext in ("pdf", "png"):
    path = FIGURES / f"r21_deployment_ladder.{ext}"
    fig.savefig(path, dpi=220, bbox_inches="tight")
    (PAPER_FIGURES / path.name).write_bytes(path.read_bytes())
plt.close(fig)

# Figure 3: utility-runtime frontier.
fig, ax = plt.subplots(figsize=(7.6, 4.7))
for row in summary.itertuples(index=False):
    ax.scatter(row.median_seconds, row.median_excess, s=58, label=row.method)
ax.set_xscale("log")
ax.set_xlabel("Median construction time (s, log scale)")
ax.set_ylabel("Median excess over node-LP lower bound (%)")
ax.set_title("Utility-runtime frontier after enforcing the declared deployment")
ax.set_xlim(8e-5, 18)
ax.set_ylim(2.0, 42.0)
ax.grid(alpha=0.25)
ax.legend(ncol=2, fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.18))
fig.subplots_adjust(left=0.16, right=0.98, top=0.90, bottom=0.34)
for ext in ("pdf", "png"):
    path = FIGURES / f"r21_external_frontier.{ext}"
    fig.savefig(path, dpi=220, bbox_inches="tight")
    (PAPER_FIGURES / path.name).write_bytes(path.read_bytes())
plt.close(fig)

# Figure 4: internal refinement ablation only.
fig, axes = plt.subplots(1, 2, figsize=(8.8, 3.7))
for bench, d in ablation.groupby("benchmark"):
    d = d.sort_values("epsilon")
    axes[0].plot(d.epsilon, d.loss_reduction_pct, marker="o", label=bench.title())
    axes[1].plot(d.epsilon, d.active_output_count, marker="o", label=bench.title())
axes[0].set_xlabel("epsilon")
axes[0].set_ylabel("Loss reduction from screen/refine (%)")
axes[0].set_title("Utility effect")
axes[1].set_xlabel("epsilon")
axes[1].set_ylabel("Retained output columns")
axes[1].set_title("Support selected by frozen rule")
for ax in axes:
    ax.grid(alpha=0.25)
axes[0].legend(fontsize=7)
fig.suptitle("Internal ablation: frozen 12-to-24 CFEM refinement")
fig.tight_layout()
for ext in ("pdf", "png"):
    path = FIGURES / f"r21_refinement_ablation.{ext}"
    fig.savefig(path, dpi=220, bbox_inches="tight")
    (PAPER_FIGURES / path.name).write_bytes(path.read_bytes())
plt.close(fig)

provenance = {
    "schema": "cfem-r21-external-assets-v1",
    "inputs": [
        "r16_matched_baselines_enriched.csv",
        "r17_continuous_deployment.csv",
        "r21_vlp_cr_deployment.csv",
        "r21_lp_grid_deployment.csv",
        "r16_refined_cfem.csv",
        "r11_rate_study.csv",
    ],
    "external_summary_rows": summary.to_dict(orient="records"),
    "repair_gain_min_pct": float(all_repair_gains.min()),
    "repair_gain_max_pct": float(all_repair_gains.max()),
    "internal_ablation_is_separate": True,
}
(RESULTS / "r21_external_asset_provenance.json").write_text(json.dumps(provenance, indent=2, sort_keys=True) + "\n")
print(summary.to_string(index=False))
