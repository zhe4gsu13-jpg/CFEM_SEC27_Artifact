#!/usr/bin/env python3
"""Generate R14 manuscript macros/tables from executed support-sensitivity records."""
from pathlib import Path
import pandas as pd

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent / "source"
TABLES = SOURCE / "tables"
PAPER_TABLES = HERE / "paper_tables"
RESULTS = HERE / "results"
TABLES.mkdir(exist_ok=True)
PAPER_TABLES.mkdir(exist_ok=True)

frame = pd.read_csv(RESULTS / "r14_aipo_support_sensitivity.csv")
summary = pd.read_csv(RESULTS / "r14_aipo_support_sensitivity_summary.csv")
summary["spread_pct_best"] = 100.0 * (summary.max_aipo_value / summary.min_aipo_value - 1.0)

max_spread = float(summary.spread_pct_best.max())
stable_rows = int(summary.winner_sign_stable.sum())
macros = "\n".join([
    rf"\newcommand{{\RFourteenSupportRuns}}{{{len(frame)}}}",
    rf"\newcommand{{\RFourteenSupportRows}}{{{len(summary)}}}",
    rf"\newcommand{{\RFourteenSupportStableRows}}{{{stable_rows}}}",
    rf"\newcommand{{\RFourteenSupportMaxSpread}}{{{max_spread:.4f}\%}}",
]) + "\n"
(TABLES / "r14_measured_macros.tex").write_text(macros)
(PAPER_TABLES / "r14_measured_macros.tex").write_text(macros)

labels = {
    "berlin_tiergarten": "Berlin--Tiergarten",
    "manhattan": "Manhattan",
    "san_francisco": "San Francisco",
    "washington_dc": "Washington, DC",
}
lines = [
    r"\begin{tabular}{@{}lrrrc@{}}",
    r"\toprule",
    r"Workload & threshold support & all & max spread & stable \\",
    r"\midrule",
]
for workload in ["berlin_tiergarten", "manhattan", "san_francisco", "washington_dc"]:
    rows = summary[summary.workload == workload]
    threshold_min = int(rows.min_active_outputs.min())
    threshold_max = int(rows.min_active_outputs.max())
    all_outputs = int(rows.max_active_outputs.max())
    spread = float(rows.spread_pct_best.max())
    stable = int(rows.winner_sign_stable.sum())
    lines.append(
        f"{labels[workload]} & {threshold_min}--{threshold_max} & {all_outputs} & {spread:.4f}\\% & {stable}/3 \\\\"
    )
lines.extend([r"\bottomrule", r"\end{tabular}"])
text = "\n".join(lines) + "\n"
(TABLES / "r14_aipo_support_table.tex").write_text(text)
(PAPER_TABLES / "r14_aipo_support_table.tex").write_text(text)
