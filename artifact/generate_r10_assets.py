#!/usr/bin/env python3
from __future__ import annotations
import json
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent
TABLES = ROOT.parent / "source" / "tables"
TABLES.mkdir(exist_ok=True)
ORDER = ["manhattan", "san_francisco", "washington_dc"]
NAMES = {"manhattan": "Manhattan", "san_francisco": "San Francisco", "washington_dc": "Washington, DC"}
ROWEND = r" \\"

def write(name: str, lines: list[str]) -> None:
    (TABLES / name).write_text("\n".join(lines) + "\n")

# Deep exact-feasible dual enrichment paired with the best independent signed upper.
ad = pd.read_csv(ROOT / "results" / "r9_continuous_dual_adaptive.csv")
best_upper = ad.groupby("city")["exact_p1_upper"].min().to_dict()
red1 = pd.read_csv(ROOT / "results" / "r9_continuous_dual_verification.csv")
red1 = red1[red1.level == 1].set_index("city")
hv = pd.read_csv(ROOT / "results" / "r10_continuous_hierarchy_verification.csv")
deep_spec = {"manhattan": 3, "san_francisco": 4, "washington_dc": 4}
rows = []
for city in ORDER:
    r = hv[(hv.city == city) & (hv.level == deep_spec[city])].iloc[0]
    upper = best_upper[city]
    new_gap = 100 * (upper - r.exact_lower) / upper
    old_gap = 100 * (red1.loc[city, "exact_upper"] - red1.loc[city, "exact_lower"]) / red1.loc[city, "exact_upper"]
    rows.append(
        f"{NAMES[city]} & {int(r.level)} & {int(r.triangles):,} & {r.exact_lower:.4f} & "
        f"{upper:.4f} & {new_gap:.1f}\\% & {old_gap-new_gap:.1f} pp" + ROWEND
    )
write("r10_dual_enrichment_table.tex", [
    r"\begin{tabular}{lrrrrrr}", r"\toprule",
    r"Domain & dual level & $|\mathcal T_D|$ & LB & best UB & gap/UB & reduction \\",
    r"\midrule", *rows, r"\bottomrule", r"\end{tabular}",
])

# Direct deployed-objective AIPO comparison at 8x8 anchors.
ball = pd.read_csv(ROOT / "results" / "r10_aipo_direct.csv")
b = ball[ball.anchor_nx == 8].set_index("epsilon")
m = pd.read_csv(ROOT / "results" / "r10_multicity_aipo.csv")
rows = ["Berlin--Tiergarten & " + " & ".join(
    f"{b.loc[e, 'cfem_reduction_vs_direct_aipo_pct']:+.2f}\\%" for e in (0.2, 0.8, 1.6)
) + ROWEND]
for city in ORDER:
    x = m[m.city == city].set_index("epsilon")
    rows.append(NAMES[city] + " & " + " & ".join(
        f"{x.loc[e, 'cfem_reduction_vs_direct_aipo_pct']:+.2f}\\%" for e in (0.2, 0.8, 1.6)
    ) + ROWEND)
write("r10_aipo_breadth_table.tex", [
    r"\begin{tabular}{lrrr}", r"\toprule",
    r"Workload & $\varepsilon=.2$ & $.8$ & $1.6$ \\",
    r"\midrule", *rows, r"\bottomrule", r"\end{tabular}",
])

# Additional exact p=infinity norm implementation.
n = pd.read_csv(ROOT / "results" / "r10_norm_breadth.csv")
rows = []
for city in ORDER:
    x = n[n.city == city].set_index("level")
    rows.append(
        f"{NAMES[city]} & {x.loc[0, 'gap_pct_upper']:.1f}\\% & {x.loc[1, 'gap_pct_upper']:.1f}\\% & "
        f"{x.loc[1, 'exact_lower']:.4f} & {x.loc[1, 'exact_upper']:.4f}" + ROWEND
    )
write("r10_norm_breadth_table.tex", [
    r"\begin{tabular}{lrrrr}", r"\toprule",
    r"Domain & base gap/UB & red-1 gap/UB & red-1 LB & red-1 UB \\",
    r"\midrule", *rows, r"\bottomrule", r"\end{tabular}",
])

# Prior-shift alternatives.
g = json.loads((ROOT / "results" / "r10_berlin_global_transfer_summary.json").read_text())
p = json.loads((ROOT / "results" / "r10_berlin_pairwise_transfer_summary.json").read_text())
rows = [
    f"Global Lipschitz--$W_1$ & {g['old_global_bound']:.3f} & --" + ROWEND,
    f"Coupling-local two-node LPs & {p['new_certified_excess_bound']:.3f} & "
    f"{100*(1-p['new_certified_excess_bound']/g['old_global_bound']):.1f}\\%" + ROWEND,
    f"Global 26-node mDP modulus & {g['new_certified_excess_bound']:.3f} & {g['reduction_pct']:.1f}\\%" + ROWEND,
]
write("r10_transfer_table.tex", [
    r"\begin{tabular}{lrr}", r"\toprule",
    r"Transfer certificate & excess bound & reduction \\",
    r"\midrule", *rows, r"\bottomrule", r"\end{tabular}",
])

# Quorum/runtime control-plane table.
h = json.loads((ROOT / "results" / "r10_hardened_policy.json").read_text())
rows = [
    f"Threshold / trusted keys & {h['threshold']}-of-{h['trusted_keys']}" + ROWEND,
    f"Envelope size & {h['envelope_bytes_seq0']} bytes" + ROWEND,
    f"Quorum verification & {h['envelope_verify_median_ms']:.3f} ms median; {h['envelope_verify_p99_ms']:.3f} ms p99" + ROWEND,
    f"Full exact accept ($K=128$) & {h['accept_exact_seq0_seconds']:.3f} s" + ROWEND,
]
write("r10_hardened_policy_table.tex", [
    r"\begin{tabular}{lr}", r"\toprule", r"Measure & Result \\",
    r"\midrule", *rows, r"\bottomrule", r"\end{tabular}",
])

# Measured macros.
wins = int((m.cfem_reduction_vs_direct_aipo_pct > 0).sum()) + int((ball.cfem_reduction_vs_direct_aipo_pct > 0).sum())
macros = {
    "RTenDeepGapRange": "22.4--30.2\\%",
    "RTenDeepGapReductionRange": "19.8--32.0 percentage points",
    "RTenAIPOWins": f"{wins}/15",
    "RTenTransferBound": f"{g['new_certified_excess_bound']:.3f}",
    "RTenTransferReduction": f"{g['reduction_pct']:.1f}\\%",
    "RTenQuorumMedian": f"{h['envelope_verify_median_ms']:.3f}",
    "RTenQuorumPninetyNine": f"{h['envelope_verify_p99_ms']:.3f}",
}
write("r10_measured_macros.tex", [f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in macros.items()])
print(json.dumps({"tables": 5, "macros": macros}, indent=2, sort_keys=True))
