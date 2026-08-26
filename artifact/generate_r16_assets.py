#!/usr/bin/env python3
"""Generate R16 manuscript assets only from retained measurement records."""
from __future__ import annotations

from pathlib import Path
import math
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
AT = ROOT / "paper_tables"
ST = ROOT.parent / "source" / "tables"
AT.mkdir(exist_ok=True)
ST.mkdir(exist_ok=True)


def write(name: str, text: str) -> None:
    for directory in (AT, ST):
        (directory / name).write_text(text, encoding="utf-8")


def esc(value: object) -> str:
    return str(value).replace("%", r"\%").replace("&", r"\&").replace("_", r"\_")


def fmt_inf(value: float, digits: int = 3) -> str:
    if math.isinf(float(value)):
        return r"$\infty$"
    return f"{float(value):.{digits}f}"


def build_matched() -> tuple[pd.DataFrame, pd.DataFrame]:
    old = pd.read_csv(RESULTS / "r15_matched_baselines_enriched.csv")
    refined = pd.read_csv(RESULTS / "r16_refined_cfem.csv")
    keep_methods = ["Node-LP-LB", "LP+BD-port", "AIPO", "ConstOPT-port", "EM", "RMP"]
    matched = old[old.method.isin(keep_methods)].copy()

    # Map the refined records into the common schema while retaining all R16 columns.
    ref = refined.copy()
    ref["method"] = "CFEM-Refine"
    ref["node_lp_utility"] = np.nan
    lower = matched[matched.method == "Node-LP-LB"][["benchmark", "epsilon", "utility"]].rename(
        columns={"utility": "node_lp_utility"}
    )
    ref = ref.merge(lower, on=["benchmark", "epsilon"], how="left", suffixes=("", "_lower"))
    if "node_lp_utility_lower" in ref:
        ref["node_lp_utility"] = ref.pop("node_lp_utility_lower")
    ref["excess_pct"] = 100.0 * (ref.utility / ref.node_lp_utility - 1.0)
    ref["cfem_utility"] = ref.utility
    ref["comparison_vs_cfem"] = "T"

    # Make every row compare against the refined CFEM field, not the superseded R15 mesh.
    cfem = ref[["benchmark", "epsilon", "utility"]].rename(columns={"utility": "r16_cfem_utility"})
    matched = matched.merge(cfem, on=["benchmark", "epsilon"], how="left")
    matched["cfem_utility"] = matched.r16_cfem_utility
    matched["comparison_vs_cfem"] = np.where(
        matched.utility < matched.cfem_utility - 1e-9,
        "W",
        np.where(matched.utility > matched.cfem_utility + 1e-9, "L", "T"),
    )
    matched = matched.drop(columns=["r16_cfem_utility"])
    combined = pd.concat([matched, ref], ignore_index=True, sort=False)
    combined = combined.sort_values(["benchmark", "epsilon", "method"]).reset_index(drop=True)
    combined.to_csv(RESULTS / "r16_matched_baselines_enriched.csv", index=False)

    summary_rows: list[dict[str, object]] = []
    for method in ["LP+BD-port", "CFEM-Refine", "AIPO", "ConstOPT-port", "EM", "RMP"]:
        group = combined[combined.method == method].copy()
        summary_rows.append(
            {
                "method": method,
                "rows": len(group),
                "median_excess_pct": float(group.excess_pct.median()),
                "max_excess_pct": float(group.excess_pct.max()),
                "wins_vs_cfem": int((group.comparison_vs_cfem == "W").sum()),
                "ties_vs_cfem": int((group.comparison_vs_cfem == "T").sum()),
                "losses_vs_cfem": int((group.comparison_vs_cfem == "L").sum()),
                "median_total_seconds": float(group.total_seconds.median()),
            }
        )
    summary = pd.DataFrame(summary_rows)
    summary.to_csv(RESULTS / "r16_matched_summary.csv", index=False)
    return combined, summary


def main() -> None:
    combined, summary = build_matched()
    refined = pd.read_csv(RESULTS / "r16_refined_cfem.csv")
    old = pd.read_csv(RESULTS / "r15_matched_baselines_enriched.csv")
    fields = pd.read_csv(RESULTS / "r16_audit_fields.csv")
    auditors = pd.read_csv(RESULTS / "r16_auditor_pair_oracle.csv")
    discovery = pd.read_csv(RESULTS / "r16_auditor_discovery.csv")
    cgp = pd.read_csv(RESULTS / "r16_cgp_identity.csv")

    # Matched pure-mDP summary.
    labels = {
        "LP+BD-port": "LP+BD-port (IJCAI'24)",
        "CFEM-Refine": "CFEM-Refine",
        "AIPO": "AIPO-port (USENIX'26)",
        "ConstOPT-port": "ConstOPT-port (UAI'22)",
        "EM": "EM (FOCS'07)",
        "RMP": "EM+BR (PoPETs'17)",
    }
    lines = [
        r"\begin{tabular}{@{}lrrrrr@{}}",
        r"\toprule",
        r"Method & rows & median excess & max excess & W/T/L vs. CFEM & median s \\",
        r"\midrule",
    ]
    for _, row in summary.iterrows():
        lines.append(
            f"{labels[str(row.method)]} & {int(row.rows)} & "
            f"{row.median_excess_pct:.1f}\\% & {row.max_excess_pct:.1f}\\% & "
            f"{int(row.wins_vs_cfem)}/{int(row.ties_vs_cfem)}/{int(row.losses_vs_cfem)} & "
            f"{row.median_total_seconds:.3f} \\\\"
        )
    lines += [r"\bottomrule", r"\end{tabular}"]
    write("r16_matched_summary_table.tex", "\n".join(lines) + "\n")

    # Matched losses at the certificate operating point.
    eps = combined[np.isclose(combined.epsilon, 0.8)]
    methods = ["Node-LP-LB", "LP+BD-port", "CFEM-Refine", "AIPO", "ConstOPT-port", "EM", "RMP"]
    lines = [
        r"\begin{tabular}{@{}lrrrrrrr@{}}",
        r"\toprule",
        r"Domain & \shortstack{Node-LP LB\\(CCS'14)} & \shortstack{LP+BD-port\\(IJCAI'24)} & CFEM-R & \shortstack{AIPO-port\\(USENIX'26)} & \shortstack{ConstOPT-port\\(UAI'22)} & \shortstack{EM\\(FOCS'07)} & \shortstack{EM+BR\\(PoPETs'17)} \\",
        r"\midrule",
    ]
    for domain, label in [("grid", "Grid"), ("corridor", "Corridor"), ("bridges", "Bridges")]:
        row = eps[eps.benchmark == domain].set_index("method")
        values = [float(row.loc[m, "utility"]) for m in methods]
        lines.append(label + " & " + " & ".join(f"{value:.3f}" for value in values) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    write("r16_eps08_table.tex", "\n".join(lines) + "\n")

    # 100k-sample pair-oracle auditor table. Exact detection is deterministic.
    at100 = auditors[auditors.sample_budget == 100000].pivot(index="case", columns="method", values="detection_rate")
    fidx = fields.set_index("case")
    case_order = ["valid", "smooth-overbudget", "rare-ratio", "boundary-needle", "zero-jump"]
    case_labels = {
        "valid": "valid",
        "smooth-overbudget": "smooth excess",
        "rare-ratio": "rare 4$\\times$ ratio",
        "boundary-needle": "boundary needle",
        "zero-jump": "zero$\\rightarrow$positive",
    }

    def fmt_count(rate: float, trials: int = 300) -> str:
        return f"{int(round(float(rate) * trials))}/{trials}"

    def fmt_pair_loss(value: float) -> str:
        if math.isinf(float(value)):
            return r"$\infty$"
        if abs(float(value)) < 5e-8:
            return "0"
        return f"{float(value):.4f}"

    lines = [
        r"\begin{tabular}{@{}lrrrrlrrr@{}}",
        r"\toprule",
        r"Field & $d$ & pair $\ell$ & allowed $\varepsilon_0d$ & audit ratio & exact & \shortstack{Eureka-Cat\\(S\&P'24)} & \shortstack{BayBox-Cat\\(USENIX'25)} & \shortstack{BitsTrans-MR\\(USENIX'25)} \\",
        r"\midrule",
    ]
    epsilon0 = 0.1
    for case in case_order:
        row = fidx.loc[case]
        distance = float(row["distance"])
        distance_label = "1" if np.isclose(distance, 1.0) else "1/64"
        pair_loss = fmt_pair_loss(float(row["true_pair_epsilon"]))
        allowed = epsilon0 * distance
        allowed_label = f"{allowed:.4f}" if np.isclose(distance, 1.0) else f"{allowed:.6f}"
        exact_field_epsilon = float(row["exact_field_epsilon"])
        ratio = exact_field_epsilon / epsilon0
        ratio_label = r"$\infty$" if math.isinf(ratio) else (f"{ratio:.3f}" if ratio < 100 else f"{ratio:.0f}")
        exact = "reject" if bool(row["exact_detected"]) else "pass"
        lines.append(
            f"{case_labels[case]} & {distance_label} & {pair_loss} & {allowed_label} & {ratio_label} & {exact} & "
            f"{fmt_count(at100.loc[case, 'Eureka-Cat'])} & "
            f"{fmt_count(at100.loc[case, 'BayBox-Cat'])} & "
            f"{fmt_count(at100.loc[case, 'BitsTrans-MR'])} " + r"\\"
        )
    lines += [r"\bottomrule", r"\end{tabular}"]
    write("r16_auditor_table.tex", "\n".join(lines) + "\n")

    # Alternative-definition CGP context.
    lines = [
        r"\begin{tabular}{@{}lrrr@{}}",
        r"\toprule",
        r"$\varepsilon$ & CFEM pure $p=2$ & \shortstack{CGP projected\\(CCS'23)} & CFEM reduction \\",
        r"\midrule",
    ]
    for epsilon in sorted(cgp.epsilon.unique()):
        rows = cgp[np.isclose(cgp.epsilon, epsilon)].set_index("method")
        cf = float(rows.loc["CFEM", "expected_l2_error"])
        cg = float(rows.loc["CGP-Gaussian", "expected_l2_error"])
        reduction = 100.0 * (1.0 - cf / cg)
        lines.append(f"{epsilon:.1f} & {cf:.3f} & {cg:.3f} & {reduction:.1f}\\% " + r"\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    write("r16_cgp_table.tex", "\n".join(lines) + "\n")

    # Broad recent-baseline status. Keep implementation boundaries visible.
    status = [
        ("AIPO-port", "USENIX'26", "pure continuous mDP", "matched port + exact audit"),
        ("PAnDA-e/p/l", "CCS'25", "probabilistic mDP", "official source pinned; native protocol"),
        ("LR-Geo/LR-Geo-F", "PoPETs'25", "high-probability Geo-I", "official source pinned; native protocol"),
        ("CGP-Gaussian", "CCS'23", "concentrated geo-privacy", "canonical identity specialization"),
        ("LP+BD-port", "IJCAI'24", "pure finite-node mDP", "matched Benders port"),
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
        lines.append(f"{method} & {venue} & {guarantee} & {evidence} " + r"\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    write("r16_recent_status_table.tex", "\n".join(lines) + "\n")

    # Measured macros.
    def srow(method: str) -> pd.Series:
        return summary[summary.method == method].iloc[0]

    cf = srow("CFEM-Refine")
    aip = srow("AIPO")
    con = srow("ConstOPT-port")
    lpbd = srow("LP+BD-port")
    rmp = srow("RMP")
    em = srow("EM")
    oldcf = old[old.method == "CFEM"][["benchmark", "epsilon", "utility"]].rename(columns={"utility": "old_utility"})
    reductions = refined.merge(oldcf, on=["benchmark", "epsilon"])
    reductions["reduction_pct"] = 100.0 * (1.0 - reductions.utility / reductions.old_utility)
    benchmark_reductions = {}
    for method in ["AIPO", "ConstOPT-port", "EM", "RMP"]:
        other = combined[combined.method == method][["benchmark", "epsilon", "utility"]].rename(columns={"utility": "other"})
        temp = refined.merge(other, on=["benchmark", "epsilon"])
        benchmark_reductions[method] = float((100.0 * (1.0 - temp.utility / temp.other)).mean())
    lp = combined[combined.method == "LP+BD-port"][["benchmark", "epsilon", "utility"]].rename(columns={"utility": "lpbd"})
    lpcomp = refined.merge(lp, on=["benchmark", "epsilon"])
    lpcomp["cfem_over_lpbd_pct"] = 100.0 * (lpcomp.utility / lpcomp.lpbd - 1.0)
    cgp_pairs = cgp.pivot(index="epsilon", columns="method", values="expected_l2_error")
    cgp_reduction = 100.0 * (1.0 - cgp_pairs["CFEM"] / cgp_pairs["CGP-Gaussian"])
    exact_defects = int(fields.exact_detected.sum())
    at100_defects = at100.drop(index="valid")
    rare_miss = float(at100.loc["rare-ratio"].max())
    zero_miss = float(at100.loc["zero-jump"].max())
    discovery512 = discovery[discovery.random_cells == 512]
    boundary_discovery = discovery512[discovery512.case == "boundary-needle"].detection_rate
    macros = "\n".join(
        [
            r"\newcommand{\RSixteenMatchedRows}{9}",
            rf"\newcommand{{\RSixteenCFEMMedianExcess}}{{{cf.median_excess_pct:.1f}\%}}",
            rf"\newcommand{{\RSixteenCFEMMaxExcess}}{{{cf.max_excess_pct:.1f}\%}}",
            rf"\newcommand{{\RSixteenAIPOMedianExcess}}{{{aip.median_excess_pct:.1f}\%}}",
            rf"\newcommand{{\RSixteenConstMedianExcess}}{{{con.median_excess_pct:.1f}\%}}",
            rf"\newcommand{{\RSixteenLPMedianExcess}}{{{lpbd.median_excess_pct:.1f}\%}}",
            rf"\newcommand{{\RSixteenEMMedianExcess}}{{{em.median_excess_pct:.1f}\%}}",
            rf"\newcommand{{\RSixteenRMPMedianExcess}}{{{rmp.median_excess_pct:.1f}\%}}",
            rf"\newcommand{{\RSixteenRefineMedianReduction}}{{{reductions.reduction_pct.median():.1f}\%}}",
            rf"\newcommand{{\RSixteenRefineReductionRange}}{{{reductions.reduction_pct.min():.1f}--{reductions.reduction_pct.max():.1f}\%}}",
            rf"\newcommand{{\RSixteenAIPOMeanReduction}}{{{benchmark_reductions['AIPO']:.1f}\%}}",
            rf"\newcommand{{\RSixteenConstMeanReduction}}{{{benchmark_reductions['ConstOPT-port']:.1f}\%}}",
            rf"\newcommand{{\RSixteenEMMeanReduction}}{{{benchmark_reductions['EM']:.1f}\%}}",
            rf"\newcommand{{\RSixteenRMPMeanReduction}}{{{benchmark_reductions['RMP']:.1f}\%}}",
            rf"\newcommand{{\RSixteenCFEMOverLPBD}}{{{lpcomp.cfem_over_lpbd_pct.mean():.1f}\%}}",
            rf"\newcommand{{\RSixteenExactDefects}}{{{exact_defects}}}",
            rf"\newcommand{{\RSixteenExactMedianAuditSeconds}}{{{fields.exact_seconds.median():.3f}}}",
            rf"\newcommand{{\RSixteenRareAuditorRate}}{{{100*rare_miss:.0f}\%}}",
            rf"\newcommand{{\RSixteenZeroAuditorRate}}{{{100*zero_miss:.0f}\%}}",
            rf"\newcommand{{\RSixteenBoundaryDiscoveryRange}}{{{100*boundary_discovery.min():.1f}--{100*boundary_discovery.max():.1f}\%}}",
            rf"\newcommand{{\RSixteenCGPReductionRange}}{{{cgp_reduction.min():.1f}--{cgp_reduction.max():.1f}\%}}",
            r"\newcommand{\RSixteenAuditorTrials}{300}",
            r"\newcommand{\RSixteenAuditorBudget}{100{,}000}",
        ]
    ) + "\n"
    write("r16_measured_macros.tex", macros)
    print("PASS: regenerated R16 matched, auditor, CGP, status, and macro assets")


if __name__ == "__main__":
    main()
