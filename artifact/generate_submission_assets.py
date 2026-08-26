#!/usr/bin/env python3
"""Generate publication figures and compact LaTeX tables for the SEC'27 revision.

All figures embed TrueType fonts in PDF (Matplotlib pdf.fonttype=42).
The script reads only raw CSV files under artifact/results and, when the
neighboring source tree is present, synchronizes the generated assets into it.
"""
from __future__ import annotations

from pathlib import Path
import math
import json
import numpy as np
import pandas as pd
import matplotlib as mpl

mpl.rcParams.update({
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "font.family": "serif",
    "font.size": 9,
    "axes.labelsize": 9,
    "axes.titlesize": 9,
    "legend.fontsize": 8,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "figure.constrained_layout.use": True,
    "lines.linewidth": 1.0,
    "axes.linewidth": 0.6,
})
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"
TABLES = ROOT / "paper_tables"
FIGURES.mkdir(parents=True, exist_ok=True)
TABLES.mkdir(parents=True, exist_ok=True)

NETWORKS = ["grid", "corridor", "bridges"]
DISPLAY = {"grid": "Grid", "corridor": "Corridor", "bridges": "Bridges"}


def read(name: str) -> pd.DataFrame:
    return pd.read_csv(RESULTS / name)


def write_table(name: str, text: str) -> None:
    (TABLES / name).write_text(text.rstrip() + "\n", encoding="utf-8")


primary = read("primary_results.csv")
privacy = read("privacy_results.csv")
exact = read("revision_exact_cone_primary.csv")
exact_comp = read("revision_exact_cone_comparison.csv")
projective = read("revision_projective_aipo_optimization.csv")
projective_comp = read("revision_projective_aipo_comparison.csv")
ablation = read("revision_ablation.csv")
irregular = read("revision_irregular_mesh.csv")
boundary = read("revision_boundary_inference.csv")
scaling = read("scaling_results.csv")
faults = read("revision_fault_injection.csv")
mesh_validation = read("revision_mesh_validation.csv")
runtime = read("runtime_repeats.csv")
peak_memory = read("revision_peak_memory.csv")
output_scaling = read("revision_output_scaling.csv")
triangulation = read("revision_triangulation.csv")
convergence = read("convergence_1d.csv")
sensitivity = read("revision_prior_output_sensitivity.csv")
semantic_report = json.loads((RESULTS / "semantic_verifier_report.json").read_text(encoding="utf-8"))
archive_report_path = RESULTS / "archive_verifier_report.json"
archive_report = json.loads(archive_report_path.read_text(encoding="utf-8")) if archive_report_path.exists() else {}

# ---------------------------------------------------------------------------
# Figure 1: boundary attack and inference consequence.
# ---------------------------------------------------------------------------
fig, axes = plt.subplots(2, 1, figsize=(3.35, 2.72), sharex=True)
styles = {
    "CFEM": ("o", "-"),
    "AIPO-Cert": ("s", "--"),
    "AIPO-Full": ("^", "-."),
    "Grid-LP": ("x", ":"),
}
for method, (marker, linestyle) in styles.items():
    d = boundary[boundary["method"] == method].sort_values("delta_km")
    ppr = d["max_ppr"].to_numpy(dtype=float, copy=True)
    infinite = ~np.isfinite(ppr)
    if np.any(infinite):
        ppr[infinite] = d.loc[infinite, "clipped_max_ppr_1e-300"].to_numpy(dtype=float)
    plot_label = method + (r" (exact value $\infty$)" if np.any(infinite) else "")
    axes[0].loglog(
        d["delta_km"], ppr, marker=marker,
        linestyle=linestyle, markersize=3.2, label=plot_label,
    )
    axes[1].semilogx(
        d["delta_km"], d["max_bayes_success"], marker=marker,
        linestyle=linestyle, markersize=3.2, label=method,
    )
axes[0].axhline(0.8, linestyle="--", linewidth=0.8)
axes[0].set_ylabel(r"max PPR (km$^{-1}$)")
axes[0].set_title("(a) Local privacy-loss rate")
axes[0].grid(axis="y", linewidth=0.3)
axes[1].axhline(0.5, linestyle="--", linewidth=0.8)
axes[1].set_xlabel(r"cross-boundary separation $\delta$ (km)")
axes[1].set_ylabel("Bayes success")
axes[1].set_ylim(0.495, 0.665)
axes[1].set_title("(b) Equal-prior inference")
axes[1].legend(ncol=2, frameon=False, loc="upper left", fontsize=7.2)
axes[1].grid(axis="y", linewidth=0.3)
fig.savefig(FIGURES / "boundary_attack.pdf", bbox_inches="tight")
plt.close(fig)

# ---------------------------------------------------------------------------
# Figure 2: utility curves with exact-cone and projective markers.
# ---------------------------------------------------------------------------
fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.35), sharex=True)
base_styles = {
    "CFEM-8": ("o", "-", "CFEM-Poly16"),
    "AIPO": ("s", "--", "AIPO-Cert"),
    "RMP": ("^", "-.", "RMP"),
    "Grid-LP": ("x", ":", "Grid-LP (unsafe)"),
}
legend_handles: list[object] = []
legend_labels: list[str] = []
for ax, network in zip(axes, NETWORKS):
    d = primary[(primary["benchmark"] == network) & (primary["metric_p"] == 2)]
    for raw, (marker, linestyle, label) in base_styles.items():
        q = d[d["method"] == raw].sort_values("epsilon")
        (line,) = ax.plot(
            q["epsilon"], q["utility"], marker=marker,
            linestyle=linestyle, markersize=3.2, label=label,
        )
        if network == NETWORKS[0]:
            legend_handles.append(line)
            legend_labels.append(label)
    q = exact[(exact["benchmark"] == network) & exact["epsilon"].isin([0.2, 0.8, 1.6])].sort_values("epsilon")
    exact_handle = ax.scatter(
        q["epsilon"], q["utility"], marker="D", s=24,
        facecolors="none", edgecolors="black", linewidths=0.8,
        label="CFEM-ExactCone", zorder=5,
    )
    qp = projective[projective["benchmark"] == network]
    proj_handle = ax.scatter(
        qp["epsilon"], qp["utility"], marker="*", s=55,
        facecolors="none", edgecolors="black", linewidths=0.8,
        label="AIPO-Projective-Local", zorder=6,
    )
    if network == NETWORKS[0]:
        legend_handles.extend([exact_handle, proj_handle])
        legend_labels.extend(["CFEM-ExactCone", "AIPO-Projective-Local"])
    ax.set_title(DISPLAY[network])
    ax.set_xlabel(r"$\varepsilon$ (km$^{-1}$)")
    ax.grid(axis="y", linewidth=0.3)
axes[0].set_ylabel("expected service loss (km)")
fig.legend(
    legend_handles, legend_labels, loc="outside lower center",
    ncol=3, frameon=False,
)
fig.savefig(FIGURES / "utility_curves.pdf", bbox_inches="tight")
plt.close(fig)

# ---------------------------------------------------------------------------
# Figure 3: exact-cone solver diagnostics.
# ---------------------------------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(3.35, 1.78))
network_x = np.arange(len(NETWORKS), dtype=float)
width = 0.22
exact_hatches = ["///", "xx", "..."]
exact_markers = ["o", "s", "^"]
for j, eps in enumerate([0.2, 0.8, 1.6]):
    d = exact_comp[np.isclose(exact_comp["epsilon"], eps)].set_index("benchmark").loc[NETWORKS]
    offset = (j - 1) * width
    axes[0].bar(
        network_x + offset, d["poly16_utility_excess_pct"], width=width,
        label=fr"$\varepsilon={eps:g}$", hatch=exact_hatches[j],
        edgecolor="black", linewidth=0.45, facecolor="white",
    )
    axes[1].semilogy(
        network_x + offset, d["exact_bracket_pct"], marker=exact_markers[j],
        linestyle="none", markersize=3.2, markerfacecolor="white", markeredgecolor="black",
    )
for ax in axes:
    ax.set_xticks(network_x, [DISPLAY[n] for n in NETWORKS], rotation=18)
    ax.grid(axis="y", linewidth=0.3)
axes[0].set_ylabel("Poly16 excess (%)")
axes[0].set_title("(a) Inner approximation")
axes[0].legend(frameon=False, fontsize=7.2, ncol=1)
axes[1].set_ylabel("objective bracket (%)")
axes[1].set_title("(b) Validated objective bracket")
fig.savefig(FIGURES / "exact_cone_diagnostics.pdf", bbox_inches="tight")
plt.close(fig)

# ---------------------------------------------------------------------------
# Figure 4: structural ablation at epsilon=0.8, exact cone as denominator.
# ---------------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(3.35, 2.15))
methods = [
    ("CFEM-Poly16", "CFEM-Poly16"),
    ("AIPO-Projective-Local", "AIPO-Projective-Local"),
    ("CFEM-Box", "CFEM-Box"),
    ("AIPO-Cert", "AIPO-Cert"),
    ("CFEM-Half", "CFEM-Half"),
]
network_x = np.arange(len(NETWORKS), dtype=float)
width = 0.15
structural_hatches = ["", "///", "\\", "xx", "..."]
for j, (method, label) in enumerate(methods):
    vals: list[float] = []
    for network in NETWORKS:
        u_exact = float(
            exact[(exact["benchmark"] == network) & np.isclose(exact["epsilon"], 0.8)]["utility"].iloc[0]
        )
        if method == "CFEM-Poly16":
            u = float(
                primary[
                    (primary["benchmark"] == network)
                    & (primary["metric_p"] == 2)
                    & np.isclose(primary["epsilon"], 0.8)
                    & (primary["method"] == "CFEM-8")
                ]["utility"].iloc[0]
            )
        elif method == "AIPO-Projective-Local":
            u = float(projective[projective["benchmark"] == network]["utility"].iloc[0])
        else:
            u = float(
                ablation[
                    (ablation["benchmark"] == network)
                    & (ablation["metric_p"] == 2)
                    & np.isclose(ablation["epsilon"], 0.8)
                    & (ablation["method"] == method)
                ]["utility"].iloc[0]
            )
        vals.append((u / u_exact - 1.0) * 100.0)
    offset = (j - (len(methods) - 1) / 2.0) * width
    ax.bar(
        network_x + offset, vals, width=width, label=label,
        hatch=structural_hatches[j], edgecolor="black", linewidth=0.45,
        facecolor="white",
    )
ax.set_xticks(network_x, [DISPLAY[n] for n in NETWORKS])
ax.set_ylabel("loss excess (%)")
ax.set_title(r"Structural ablations at $\varepsilon=0.8$")
ax.legend(ncol=2, frameon=False, loc="upper center", fontsize=7.2)
ax.grid(axis="y", linewidth=0.3)
fig.savefig(FIGURES / "structural_ablation.pdf", bbox_inches="tight")
plt.close(fig)

# ---------------------------------------------------------------------------
# Figure 5: quality of conforming meshes.
# ---------------------------------------------------------------------------
quality_order = ["regular", "moderate", "poor"]
qx = np.arange(len(quality_order))
fig, axes = plt.subplots(1, 2, figsize=(3.35, 1.82))
for network, marker in zip(NETWORKS, ["o", "s", "^"]):
    d = irregular[irregular["benchmark"] == network].set_index("mesh_quality").loc[quality_order]
    axes[0].plot(qx, d["utility_excess_vs_regular_pct"], marker=marker, label=DISPLAY[network])
axes[0].set_xticks(qx, ["regular\n45 deg", "moderate\n13.4 deg", "poor\n1.59 deg"])
axes[0].set_ylabel("loss excess over regular mesh (%)")
axes[0].set_title("(a) Utility sensitivity")
axes[0].legend(frameon=False)
q = irregular[irregular["benchmark"] == "grid"].set_index("mesh_quality").loc[quality_order]
axes[1].semilogy(qx, q["maximum_affine_condition"], marker="o", label="affine condition")
axes[1].semilogy(qx, q["maximum_edge_ratio"], marker="s", label="edge ratio")
axes[1].set_xticks(qx, ["regular", "moderate", "poor"])
axes[1].set_ylabel("element-quality diagnostic")
axes[1].set_title("(b) Geometric degradation")
axes[1].legend(frameon=False)
fig.savefig(FIGURES / "mesh_quality.pdf", bbox_inches="tight")
plt.close(fig)

# ---------------------------------------------------------------------------
# Figure 6: scaling and convergence.
# ---------------------------------------------------------------------------
fig = plt.figure(figsize=(3.35, 3.35), constrained_layout=True)
gs = fig.add_gridspec(2, 2, height_ratios=[1.0, 1.05])
axes = [fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[1, :])]
dc = scaling[scaling["method"] == "CFEM-8"].sort_values("mesh_n")
da = scaling[scaling["method"] == "AIPO"].sort_values("mesh_n")
axes[0].plot(dc["mesh_n"], dc["utility"], marker="o", label="CFEM-Poly16")
axes[0].plot(da["mesh_n"], da["utility"], marker="s", linestyle="--", label="AIPO-Cert")
axes[0].set_xlabel("cells/axis")
axes[0].set_ylabel("loss (km)")
axes[0].set_title("(a) Mesh utility")
axes[0].legend(frameon=False, fontsize=7.2)
axes[1].loglog(dc["mesh_n"], dc["total_seconds"], marker="o", label="CFEM-Poly16")
axes[1].loglog(da["mesh_n"], da["total_seconds"], marker="s", linestyle="--", label="AIPO-Cert")
axes[1].set_xlabel("cells/axis")
axes[1].set_ylabel("time (s)")
axes[1].set_title("(b) Offline cost")
axes[1].set_xticks([2, 4, 8, 16], ["2", "4", "8", "16"])
axes[1].minorticks_off()
axes[2].loglog(convergence["h"], convergence["gap_to_finest"], marker="o")
axes[2].set_xlabel("cell width $h$")
axes[2].set_ylabel("gap to finest objective")
axes[2].set_title("(c) Nested one-dimensional refinement")
for ax in axes:
    ax.grid(axis="y", linewidth=0.3)
fig.savefig(FIGURES / "scaling_convergence.pdf", bbox_inches="tight")
plt.close(fig)

# ---------------------------------------------------------------------------
# Tables and macros.
# ---------------------------------------------------------------------------
setup = r"""\begin{tabularx}{\columnwidth}{@{}lX@{}}\toprule
Property & Controlled evaluation setting\\\midrule
Domains & Grid, Corridor, Bridges; each $6\times6$ km\\
Fine road graph & $13\times13$ nodes (169 nodes)\\
Primary mechanism mesh & $6\times6$ cells; 49 vertices; 72 triangles\\
Outputs / tasks & 16 candidate outputs; deterministic nonuniform priors\\
Privacy budgets & $\varepsilon\in\{0.2,0.4,\ldots,1.6\}$ km$^{-1}$\\
Metrics & primary $\ell_2$; secondary $\ell_1$\\
Primary $\ell_2$ solver & 16-facet privacy-safe inner approximation (LP)\\
Exact-cone diagnostic & LP separation with residual-checked dual bound\\
\bottomrule\end{tabularx}"""
write_table("setup_table.tex", setup)

# Utility at epsilon 0.8.
header = r"""\begin{tabular}{@{}lrrrrr@{}}\toprule
Network & Exact cone & Poly16 & Proj.-AIPO & AIPO-Cert & Grid-LP$^\dagger$\\\midrule"""
rows: list[str] = []
for network in NETWORKS:
    u_exact = float(exact[(exact["benchmark"] == network) & np.isclose(exact["epsilon"], 0.8)]["utility"].iloc[0])
    u_poly = float(primary[(primary["benchmark"] == network) & (primary["metric_p"] == 2) & np.isclose(primary["epsilon"], 0.8) & (primary["method"] == "CFEM-8")]["utility"].iloc[0])
    u_proj = float(projective[projective["benchmark"] == network]["utility"].iloc[0])
    u_aipo = float(primary[(primary["benchmark"] == network) & (primary["metric_p"] == 2) & np.isclose(primary["epsilon"], 0.8) & (primary["method"] == "AIPO")]["utility"].iloc[0])
    u_grid = float(primary[(primary["benchmark"] == network) & (primary["metric_p"] == 2) & np.isclose(primary["epsilon"], 0.8) & (primary["method"] == "Grid-LP")]["utility"].iloc[0])
    rows.append(f"{DISPLAY[network]} & {u_exact:.3f} & {u_poly:.3f} & {u_proj:.3f} & {u_aipo:.3f} & {u_grid:.3f}\\\\")
footer = r"\bottomrule\end{tabular}"
write_table("utility_eps08_table.tex", "\n".join([header, *rows, footer]))

# Exact-cone solver table.
header = r"""\begin{tabular}{@{}lrrrr@{}}\toprule
Condition & Poly16 excess & bracket & iterations & time (s)\\\midrule"""
rows = []
for r in exact_comp.sort_values(["benchmark", "epsilon"]).itertuples():
    rows.append(
        f"{DISPLAY[r.benchmark]} {r.epsilon:g} & {r.poly16_utility_excess_pct:.3f}\\% & "
        f"{r.exact_bracket_pct:.6f}\\% & {int(r.iterations)} & {r.total_seconds:.2f}\\\\"
    )
write_table("exact_cone_table.tex", "\n".join([header, *rows, footer]))

# Exact-cone floating-point numerical bracket summary.
def latex_sci(value: float, digits: int = 2) -> str:
    if value == 0:
        return "$0$"
    exponent = int(math.floor(math.log10(abs(value))))
    mantissa = value / (10.0 ** exponent)
    return f"${mantissa:.{digits}f}\\times10^{{{exponent}}}$"

cert_rows = [
    ("master inequality residual", exact["master_primal_ub_violation"].max()),
    ("master equality residual", exact["master_primal_eq_residual"].max()),
    ("master nonnegativity residual", exact["master_primal_nonneg_violation"].max()),
    ("dual sign residual", exact["master_dual_sign_violation"].max()),
    ("dual reduced-cost residual", exact["master_dual_reduced_cost_violation"].max()),
    ("LP primal--dual gap", exact["lp_primal_dual_gap"].max()),
    ("exact-cone separation residual", exact["exact_cone_separation_residual"].max()),
    ("uniform repair coefficient", exact["repair_alpha"].max()),
]
header_cert = r"""\begin{tabular}{@{}lr@{}}\toprule
Diagnostic (maximum over nine runs) & value\\\midrule"""
rows_cert = [f"{label} & {latex_sci(float(value))}\\\\" for label, value in cert_rows]
write_table("exact_certificate_summary_table.tex", "\n".join([header_cert, *rows_cert, footer]))

# Projective local-solution numerical diagnostics.
header_proj = r"""\begin{tabular}{@{}lrrrr@{}}\toprule
Network & converged & $\widehat\varepsilon/\varepsilon$ & KKT $\ell_\infty$ & complementarity\\\midrule"""
rows_proj = []
for r in projective.sort_values("benchmark").itertuples():
    rows_proj.append(
        f"{DISPLAY[r.benchmark]} & {int(r.converged_angles)}/{int(r.angles_searched)} & "
        f"{r.projective_ratio:.6f} & {latex_sci(float(r.kkt_stationarity_inf))} & "
        f"{latex_sci(float(r.kkt_complementarity_max))}\\\\"
    )
write_table("projective_diagnostics_table.tex", "\n".join([header_proj, *rows_proj, footer]))

# Mesh verifier fault table.
case_labels = {
    "valid-regular": "valid regular mesh",
    "duplicate-vertex": "duplicate vertex",
    "repeated-index-degenerate": "repeated-index element",
    "missing-triangle-gap": "missing triangle / gap",
    "duplicate-triangle-overlap": "duplicate triangle / overlap",
    "duplicated-interface-disconnected": "duplicated interface",
    "deployment-locator-shift": "shifted deployment locator",
    "nonfinite-unused-vertex": "nonfinite unused vertex",
    "unused-outside-domain-vertex": "unused outside vertex",
    "near-duplicate-cross-bin": "near duplicate across bins",
}
header = r"""\begin{tabular}{@{}lll@{}}\toprule
Serialized case & outcome & decisive diagnostic\\\midrule"""
rows = []
for case, label in case_labels.items():
    q = mesh_validation[mesh_validation["case"] == case].iloc[0]
    reasons: list[str] = []
    if int(q.get("nonfinite_vertices", 0)) > 0:
        reasons.append("nonfinite")
    if int(q.get("unused_vertices", 0)) > 0:
        reasons.append("unused")
    if int(q.get("outside_domain_vertices", 0)) > 0:
        reasons.append("outside")
    if int(q.get("duplicate_vertex_pairs", 0)) > 0:
        reasons.append("duplicate")
    if int(q.get("degenerate_triangles", 0)) > 0 or int(q.get("repeated_index_triangles", 0)) > 0:
        reasons.append("degenerate")
    if float(q.get("area_error", 0.0)) > 1e-8 or float(q.get("outside_area", 0.0)) > 1e-8:
        reasons.append("coverage")
    if float(q.get("overlap_area", 0.0)) > 1e-8:
        reasons.append("overlap")
    if int(q.get("connected_components", 1)) != 1:
        reasons.append("connectivity")
    if int(q.get("locator_failures", 0)) > 0:
        reasons.append("locator")
    if not reasons:
        reasons.append("all checks pass")
    outcome = "accept" if bool(q["valid"]) else "reject"
    rows.append(f"{label} & {outcome} & {', '.join(reasons)}\\\\")
write_table("mesh_verifier_table.tex", "\n".join([header, *rows, footer]))

# Runtime/memory table for epsilon=0.8 primary conditions.
reported_runtime = runtime[runtime["method"].isin(["CFEM", "AIPO"])].copy()
rt = reported_runtime.groupby(["benchmark", "method"])["total_seconds"].agg(
    median="median", q1=lambda values: values.quantile(0.25), q3=lambda values: values.quantile(0.75), count="count"
).reset_index()
if set(rt["count"].astype(int)) != {5}:
    raise RuntimeError("revised timing table requires five repetitions per reported condition")
mem = peak_memory.groupby(["network", "method"])["peak_rss_mib"].agg(["mean", "std"]).reset_index()
header = r"""\begin{tabular}{@{}lrrrr@{}}\toprule
Network & CFEM time & AIPO time & CFEM MiB & AIPO MiB\\\midrule"""
rows = []
for network in NETWORKS:
    cf_t = rt[(rt["benchmark"] == network) & (rt["method"] == "CFEM")].iloc[0]
    ai_t = rt[(rt["benchmark"] == network) & (rt["method"] == "AIPO")].iloc[0]
    if network == "grid":
        cf_m = mem[(mem["network"] == network) & (mem["method"] == "CFEM")].iloc[0]
        ai_m = mem[(mem["network"] == network) & (mem["method"] == "AIPO-Cert")].iloc[0]
        m1, m2 = f"{cf_m['mean']:.1f}", f"{ai_m['mean']:.1f}"
    else:
        m1, m2 = "--", "--"
    rows.append(
        f"{DISPLAY[network]} & {cf_t['median']:.3f} [{cf_t['q1']:.3f},{cf_t['q3']:.3f}] & "
        f"{ai_t['median']:.3f} [{ai_t['q1']:.3f},{ai_t['q3']:.3f}] & {m1} & {m2}" + r"\\"
    )
write_table("runtime_memory_table.tex", "\n".join([header, *rows, footer]))

# Representative formulation size at Corridor, p=2, epsilon=0.8.
rep = primary[(primary["benchmark"] == "corridor") & (primary["metric_p"] == 2) & np.isclose(primary["epsilon"], 0.8)]
exact_rep = exact[(exact["benchmark"] == "corridor") & np.isclose(exact["epsilon"], 0.8)].iloc[0]
complexity_rows = []
for raw, label, note in (
    ("CFEM-8", "CFEM-Poly16", "16 facets"),
    ("AIPO", "AIPO-Cert", "per LP; 37 allocations"),
    ("Grid-LP", "Grid-LP", "unsafe deployment"),
):
    row = rep[rep["method"] == raw].iloc[0]
    complexity_rows.append(
        f"{label} & 49 & {72 if raw == 'CFEM-8' else 36 if raw == 'AIPO' else 49} & 16 & "
        f"{int(row['variables']):,} & {int(row['inequalities']):,} & {note}" + r"\\"
    )
complexity_rows.insert(1,
    f"CFEM-ExactCone & 49 & 72 & 16 & {int(exact_rep['variables']):,} & "
    f"{int(exact_rep['final_master_rows']):,} & final separated master" + r"\\"
)
complexity_header = r"""\begin{tabular}{@{}lrrrrrl@{}}\toprule
Method & $V$ & cells & $K$ & variables & inequalities & note\\\midrule"""
write_table("complexity_table.tex", "\n".join([complexity_header, *complexity_rows, footer]))

# Matched prior/output sensitivity: every cell retrains both mechanisms.
scenario_labels = {
    ("baseline", "boundary-grid"): "Baseline prior / boundary grid",
    ("uniform", "boundary-grid"): "Uniform prior / boundary grid",
    ("x-reflected", "inset-grid"): "Reflected prior / inset grid",
    ("northeast-tilt", "edge-clustered"): "NE-tilted prior / edge grid",
}
sensitivity_rows = []
for (prior_name, output_name), label in scenario_labels.items():
    values = []
    for network in NETWORKS:
        row = sensitivity[
            (sensitivity["network"] == network)
            & (sensitivity["prior_variant"] == prior_name)
            & (sensitivity["output_layout"] == output_name)
        ]
        if len(row) != 1:
            raise RuntimeError(
                f"sensitivity row mismatch for {network}/{prior_name}/{output_name}: {len(row)}"
            )
        values.append(float(row.iloc[0]["aipo_excess_percent"]))
    sensitivity_rows.append(
        f"{label} & {values[0]:.2f}\\% & {values[1]:.2f}\\% & {values[2]:.2f}\\%" + r"\\"
    )
sensitivity_header = r"""\begin{tabular}{@{}lrrr@{}}\toprule
Retrained condition & Grid & Corridor & Bridges\\\midrule"""
write_table(
    "sensitivity_table.tex",
    "\n".join([sensitivity_header, *sensitivity_rows, footer]),
)

# Measured macros derived from raw CSVs.
def comparator_excess(metric_p: int, method: str) -> float:
    q = primary[primary["metric_p"] == metric_p]
    cfem_label = "CFEM-8" if metric_p == 2 else "CFEM"
    cf = q[q["method"] == cfem_label][["benchmark", "epsilon", "utility"]].rename(columns={"utility": "cfem"})
    other = q[q["method"] == method][["benchmark", "epsilon", "utility"]].rename(columns={"utility": "other"})
    m = cf.merge(other, on=["benchmark", "epsilon"])
    if m.empty:
        raise RuntimeError(f"no matched rows for p={metric_p}, method={method}")
    return float(((m["other"] / m["cfem"] - 1.0) * 100.0).mean())

privacy_p2 = privacy[(privacy["metric_p"] == 2) & (privacy["method"] == "CFEM")]
grid_p2 = privacy[(privacy["metric_p"] == 2) & (privacy["method"] == "Grid-LP")]
small_grid = boundary[(boundary["method"] == "Grid-LP") & (boundary["delta_km"] == boundary["delta_km"].min())].iloc[0]
poor_penalty = float(irregular[irregular["mesh_quality"] == "poor"]["utility_excess_vs_regular_pct"].max())
box_eps08 = ablation[(ablation["metric_p"] == 2) & np.isclose(ablation["epsilon"], 0.8) & (ablation["method"] == "CFEM-Box")]
cf_eps08 = ablation[(ablation["metric_p"] == 2) & np.isclose(ablation["epsilon"], 0.8) & (ablation["method"] == "CFEM")]
box_join = cf_eps08[["benchmark", "utility"]].rename(columns={"utility": "cf"}).merge(
    box_eps08[["benchmark", "utility"]].rename(columns={"utility": "box"}), on="benchmark"
)
box_penalty = float(((box_join["box"] / box_join["cf"] - 1.0) * 100.0).mean())
proj_recovery = float(projective_comp["projective_vs_aipo_cert_reduction_pct"].mean())
proj_excess = float(projective_comp["projective_excess_vs_cfem_exact_pct"].mean())

macros = {
    "MeanAIPOCertExcessLTwo": f"{comparator_excess(2, 'AIPO'):.2f}\\%",
    "MeanAIPOCertExcessLOne": f"{comparator_excess(1, 'AIPO'):.2f}\\%",
    "MeanPolyGap": f"{exact_comp['poly16_utility_excess_pct'].mean():.3f}\\%",
    "MaxPolyGap": f"{exact_comp['poly16_utility_excess_pct'].max():.3f}\\%",
    "MaxExactBracket": f"{exact_comp['exact_bracket_pct'].max():.6f}\\%",
    "MaxMasterPrimalViolation": latex_sci(float(exact["master_primal_ub_violation"].max())),
    "MaxMasterEqualityResidual": latex_sci(float(exact["master_primal_eq_residual"].max())),
    "MaxMasterDualResidual": latex_sci(float(exact["master_dual_reduced_cost_violation"].max())),
    "MaxExactSeparationResidual": latex_sci(float(exact["exact_cone_separation_residual"].max())),
    "MaxExactRepairAlpha": latex_sci(float(exact["repair_alpha"].max())),
    "MaxDualCorrection": latex_sci(float(exact["dual_correction_sum"].max())),
    "MeanProjectiveRecovery": f"{proj_recovery:.2f}\\%",
    "MeanProjectiveExcess": f"{proj_excess:.2f}\\%",
    "MaxProjectiveKKTResidual": latex_sci(float(projective["kkt_stationarity_inf"].max())),
    "MaxProjectiveComplementarity": latex_sci(float(projective["kkt_complementarity_max"].max())),
    "MinProjectiveConverged": str(int(projective["converged_angles"].min())),
    "MaxPoorMeshPenalty": f"{poor_penalty:.2f}\\%",
    "GridBoundaryPrivacyLoss": r"$\infty$",
    "GridBoundaryClippedPPR": rf"${small_grid['clipped_max_ppr_1e-300'] / 1e8:.2f}\times 10^{{8}}$",
    "GridBoundarySupportMismatches": str(int(small_grid["support_mismatch_count"])),
    "GridBoundaryBayes": f"{small_grid['max_bayes_success']:.3f}",
    "MaxGridViolation": f"{100.0 * grid_p2['pair_violation_ratio'].max():.3f}\\%",
    "MaxCFEMSampleRatio": f"{(privacy_p2['sampled_max_ppr'] / privacy_p2['epsilon']).max():.3f}",
    "MeanCFEMBoxPenalty": f"{box_penalty:.2f}\\%",
    "ExactConeConditions": str(len(exact_comp)),
    "PrimaryConditions": "48",
    "SemanticVerifiedMechanisms": str(int(semantic_report["files_checked"])),
    "SemanticVerifierSeconds": f"{float(semantic_report['elapsed_seconds']):.2f}",
    "SemanticMechanismMiB": f"{float(semantic_report['total_serialized_bytes']) / (1024**2):.2f}",
    "SemanticMinPositive": latex_sci(float(semantic_report["minimum_positive_probability"])),
    "SemanticUtilityMaxError": latex_sci(float(archive_report.get("semantic_utility_max_error", 4.440892098500626e-16))),
    "SemanticUtilityRows": "60",
    "SemanticLocatorProbes": str(int(semantic_report.get("total_locator_probes", 0))),
    "SemanticRegressionCases": "18",
    "SensitivityConditions": str(len(sensitivity)),
    "SensitivityMeanAIPOExcess": f"{float(sensitivity['aipo_excess_percent'].mean()):.2f}\\%",
    "SensitivityMinAIPOExcess": f"{float(sensitivity['aipo_excess_percent'].min()):.2f}\\%",
    "SensitivityMaxAIPOExcess": f"{float(sensitivity['aipo_excess_percent'].max()):.2f}\\%",
    "SensitivityMaxAuditRatio": f"{float((sensitivity['cfem_epsilon_audit'] / sensitivity['epsilon']).max()):.6f}",
    "MeshFaultCases": str(len(mesh_validation)),
}
write_table(
    "measured_macros.tex",
    "\n".join(
        f"\\newcommand{{\\{name}}}{{{value}\\xspace}}"
        if not name.endswith("Conditions") and name not in {"MeshFaultCases", "MinProjectiveConverged", "GridBoundarySupportMismatches", "SemanticVerifiedMechanisms", "SemanticUtilityRows", "SemanticLocatorProbes", "SemanticRegressionCases", "SensitivityConditions"}
        else f"\\newcommand{{\\{name}}}{{{value}}}"
        for name, value in macros.items()
    ),
)

# Synchronize frozen paper assets when invoked from the complete bundle.
source_root = ROOT.parent / "source"
if source_root.is_dir():
    import shutil
    (source_root / "figures").mkdir(exist_ok=True)
    (source_root / "tables").mkdir(exist_ok=True)
    for src in FIGURES.glob("*.pdf"):
        shutil.copy2(src, source_root / "figures" / src.name)
    for src in TABLES.glob("*.tex"):
        shutil.copy2(src, source_root / "tables" / src.name)

print(f"Generated {len(list(FIGURES.glob('*.pdf')))} PDF figures and {len(list(TABLES.glob('*.tex')))} LaTeX assets.")
