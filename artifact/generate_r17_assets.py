#!/usr/bin/env python3
"""Generate R17 manuscript assets only from retained R17 records."""
from __future__ import annotations

from pathlib import Path
import json
import math
import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
AT = ROOT / "paper_tables"
ST = ROOT.parent / "source" / "tables"
AT.mkdir(exist_ok=True)
ST.mkdir(exist_ok=True)


def write(name: str, text: str) -> None:
    for directory in (AT, ST):
        (directory / name).write_text(text, encoding="utf-8")


def pct(value: float, digits: int = 1) -> str:
    return f"{float(value):.{digits}f}\\%"


def main() -> None:
    deployment = pd.read_csv(RESULTS / "r17_continuous_deployment.csv").sort_values("benchmark")
    city = pd.read_csv(RESULTS / "r17_city20.csv").sort_values(["city", "epsilon"])

    required_deploy = {"grid", "corridor", "bridges"}
    if set(deployment.benchmark) != required_deploy or len(deployment) != 3:
        raise AssertionError("incomplete R17 deployment ladder")
    if len(city) != 9 or not np.all(city.cfem_exact_quantized_utility < city.aipo_best_deployed_utility):
        raise AssertionError("R17 city campaign is incomplete or has a non-win")
    if not np.allclose(deployment.tv_projection_epsilon_audit, 0.7992, atol=2e-7, rtol=0):
        raise AssertionError("unexpected repaired LP+BD audit")

    # Main-text LP+BD deployment ladder.
    labels = {"grid": "Grid", "corridor": "Corridor", "bridges": "Bridges"}
    lines = [
        r"\begin{tabular}{@{}lrrrrr@{}}",
        r"\toprule",
        r"Domain & \shortstack{node LP+BD-port\\(IJCAI'24)} & direct audit/$\varepsilon$ & P1-TV repair & CFEM-R & CFEM reduction \\",
        r"\midrule",
    ]
    for key in ("grid", "corridor", "bridges"):
        row = deployment[deployment.benchmark == key].iloc[0]
        lines.append(
            f"{labels[key]} & {row.node_utility:.3f} & {row.direct_p1_audit_ratio:.3f}$\\times$ & "
            f"{row.tv_projection_utility:.3f} & {row.cfem_refine_utility:.3f} & "
            f"{row.cfem_reduction_vs_tv_projection_pct:.1f}\\% \\\\"
        )
    lines += [r"\bottomrule", r"\end{tabular}"]
    write("r17_lpbd_deployment_table.tex", "\n".join(lines) + "\n")

    # Compact main-text city comparison.
    city_labels = {"manhattan": "Manhattan", "san_francisco": "San Francisco", "washington_dc": "Washington, DC"}
    lines = [
        r"\begin{tabular}{@{}lrrrr@{}}",
        r"\toprule",
        r"City & $\varepsilon=.2$ & $.8$ & $1.6$ & wins \\",
        r"\midrule",
    ]
    for key in ("manhattan", "san_francisco", "washington_dc"):
        group = city[city.city == key].set_index("epsilon")
        vals = [float(group.loc[e, "cfem_reduction_vs_best_aipo_pct"]) for e in (0.2, 0.8, 1.6)]
        wins = sum(float(group.loc[e, "cfem_exact_quantized_utility"]) < float(group.loc[e, "aipo_best_deployed_utility"]) for e in (0.2, 0.8, 1.6))
        lines.append(
            f"{city_labels[key]} & {vals[0]:.1f}\\% & {vals[1]:.1f}\\% & {vals[2]:.1f}\\% & {wins}/3 \\\\"
        )
    lines += [r"\bottomrule", r"\end{tabular}"]
    write("r17_city_summary_table.tex", "\n".join(lines) + "\n")

    # Full appendix city evidence.
    lines = [
        r"\begin{tabular}{@{}lrrrrrr@{}}",
        r"\toprule",
        r"City & $\varepsilon$ & \shortstack{Node-LP LB\\(CCS'14)} & CFEM-8 & CFEM-20 & \shortstack{AIPO-20\\(USENIX'26)} & CFEM reduction \\",
        r"\midrule",
    ]
    for _, row in city.iterrows():
        lines.append(
            f"{city_labels[row.city]} & {row.epsilon:.1f} & {row.node_lower:.3f} & "
            f"{row.old_cfem_utility:.3f} & {row.cfem_exact_quantized_utility:.3f} & "
            f"{row.aipo_best_deployed_utility:.3f} & {row.cfem_reduction_vs_best_aipo_pct:.1f}\\% \\\\"
        )
    lines += [r"\bottomrule", r"\end{tabular}"]
    write("r17_city_full_table.tex", "\n".join(lines) + "\n")

    # Updated external-baseline evidence boundary.
    status = [
        ("AIPO-port", "USENIX'26", "pure continuous mDP", "20$\\times$20 matched port, 3 starts; exact audit"),
        ("PAnDA-e/p/l", "CCS'25", "probabilistic mDP", "official source pinned; native MATLAB not run"),
        ("LR-Geo/LR-Geo-F", "PoPETs'25", "high-probability Geo-I", "official source pinned; native MATLAB not run"),
        ("CGP-Gaussian", "CCS'23", "concentrated geo-privacy", "canonical identity specialization"),
        ("LP+BD-port", "IJCAI'24", "pure finite-node mDP", "matched port + continuous deployment ladder"),
        ("ConstOPTMech", "UAI'22", "pure finite-node mDP", "matched Algorithm-1 port"),
        ("Eureka", "S\\&P'24", "black-box DP estimate", "categorical paper specialization"),
        ("$f$-DP auditor", "USENIX'25", "black-box trade-off audit", "official rule + categorical classifier"),
        ("Bits Transmission", "USENIX'25", "black-box privacy lower bound", "multiple-run paper specialization"),
    ]
    lines = [
        r"\begin{tabular}{@{}llll@{}}",
        r"\toprule",
        r"Method & Venue & guarantee / role & evidence here \\",
        r"\midrule",
    ]
    for method, venue, guarantee, evidence in status:
        lines.append(f"{method} & {venue} & {guarantee} & {evidence} \\\\ ")
    lines += [r"\bottomrule", r"\end{tabular}"]
    write("r17_recent_status_table.tex", "\n".join(lines) + "\n")

    deploy_reduction = deployment.cfem_reduction_vs_tv_projection_pct
    city_reduction = city.cfem_reduction_vs_best_aipo_pct
    city_improvement = city.cfem_improvement_vs_old_pct
    direct_ratio = deployment.direct_p1_audit_ratio
    uniform_alpha = deployment.uniform_repair_alpha
    nonconstant = deployment.nearest_nonconstant_edges
    city_cfem_seconds = city.cfem_solver_seconds
    city_aipo_seconds = city.aipo_total_seconds
    synth_median_s = 4.662  # retained R16 matched-table median, replayed unchanged in R17
    amortized_ms = 1000.0 * synth_median_s / 1_000_000.0

    macros = "\n".join([
        r"\newcommand{\RSeventeenCityWins}{9/9}",
        rf"\newcommand{{\RSeventeenCityReductionRange}}{{{city_reduction.min():.1f}--{city_reduction.max():.1f}\%}}",
        rf"\newcommand{{\RSeventeenCityMedianReduction}}{{{city_reduction.median():.1f}\%}}",
        rf"\newcommand{{\RSeventeenCityMeanReduction}}{{{city_reduction.mean():.1f}\%}}",
        rf"\newcommand{{\RSeventeenCityRefineImprovementRange}}{{{city_improvement.min():.1f}--{city_improvement.max():.1f}\%}}",
        rf"\newcommand{{\RSeventeenCityRefineMedianImprovement}}{{{city_improvement.median():.1f}\%}}",
        rf"\newcommand{{\RSeventeenCityCFEMMedianSeconds}}{{{city_cfem_seconds.median():.2f}}}",
        rf"\newcommand{{\RSeventeenCityAIPOMedianSeconds}}{{{city_aipo_seconds.median():.2f}}}",
        r"\newcommand{\RSeventeenCityAnchors}{441}",
        r"\newcommand{\RSeventeenCityTriangles}{800}",
        rf"\newcommand{{\RSeventeenLPBDAuditRatio}}{{{direct_ratio.max():.3f}$\times$}}",
        rf"\newcommand{{\RSeventeenLPBDRepairReductionRange}}{{{deploy_reduction.min():.1f}--{deploy_reduction.max():.1f}\%}}",
        rf"\newcommand{{\RSeventeenLPBDRepairMeanReduction}}{{{deploy_reduction.mean():.1f}\%}}",
        rf"\newcommand{{\RSeventeenLPBDUniformAlphaRange}}{{{uniform_alpha.min():.3f}--{uniform_alpha.max():.3f}}}",
        rf"\newcommand{{\RSeventeenNearestNonconstantRange}}{{{int(nonconstant.min())}--{int(nonconstant.max())}}}",
        rf"\newcommand{{\RSeventeenAmortizedBuildMillis}}{{{amortized_ms:.4f}}}",
    ]) + "\n"
    write("r17_measured_macros.tex", macros)

    summary = {
        "schema": "cfem-r17-asset-summary-v1",
        "city_wins": int((city.cfem_exact_quantized_utility < city.aipo_best_deployed_utility).sum()),
        "city_rows": int(len(city)),
        "city_reduction_mean_pct": float(city_reduction.mean()),
        "city_reduction_median_pct": float(city_reduction.median()),
        "city_reduction_min_pct": float(city_reduction.min()),
        "city_reduction_max_pct": float(city_reduction.max()),
        "lpbd_direct_max_audit_ratio": float(direct_ratio.max()),
        "lpbd_repair_cfem_mean_reduction_pct": float(deploy_reduction.mean()),
        "lpbd_repair_cfem_min_reduction_pct": float(deploy_reduction.min()),
        "lpbd_repair_cfem_max_reduction_pct": float(deploy_reduction.max()),
    }
    (RESULTS / "r17_asset_summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    print("PASS: generated R17 deployment, city, status, and macro assets")


if __name__ == "__main__":
    main()
