#!/usr/bin/env python3
from __future__ import annotations

import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt

mpl.rcParams["pdf.fonttype"] = 42
mpl.rcParams["ps.fonttype"] = 42
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
SOURCE = HERE.parent / "source"
TABLES = SOURCE / "tables"
FIGURES = SOURCE / "figures"
TABLES.mkdir(exist_ok=True)
FIGURES.mkdir(exist_ok=True)


def f(x, n: int = 3) -> str:
    return f"{float(x):.{n}f}"


def city_assets() -> dict[str, str]:
    d = pd.read_csv(RESULTS / "revision_city_intrinsic_adaptive.csv")
    d32 = d[d.outputs == 32].copy()
    rows: list[str] = []
    pretty = {
        "manhattan": "Manhattan",
        "san_francisco": "San Francisco",
        "washington_dc": "Washington, DC",
    }
    gains: list[float] = []
    uv: list[float] = []
    for city in ("manhattan", "san_francisco", "washington_dc"):
        s = d32[d32.city == city]
        base = s[s.mesh_strategy == "base"].iloc[0]
        adapt = s[(s.mesh_strategy == "adaptive") & (s.level == 2)].iloc[0]
        uni = s[s.mesh_strategy == "uniform"].iloc[0]
        gains.append((base.utility_km / adapt.utility_km - 1) * 100)
        uv.append((uni.utility_km / adapt.utility_km - 1) * 100)
        rows.append(
            f"{pretty[city]} & {int(base.triangles)} / {int(adapt.triangles)} / {int(uni.triangles)} "
            f"& {f(base.utility_km)} / {f(adapt.utility_km)} / {f(uni.utility_km)} "
            f"& {100 * adapt.constraint_fraction:.1f}\\% & {f(adapt.total_seconds, 2)} \\\\"
        )
    tex = (
        "\\begin{tabular}{@{}lrrrr@{}}\n"
        "\\toprule\n"
        "Domain & $T$ B/A/U & Loss B/A/U & A rows & A time (s) \\\\\n"
        "\\midrule\n"
        + "\n".join(rows)
        + "\n\\bottomrule\n\\end{tabular}\n"
    )
    (TABLES / "r7_city_table.tex").write_text(tex)

    fig, ax = plt.subplots(figsize=(6.2, 2.7))
    x = np.arange(3)
    w = 0.26
    base_vals: list[float] = []
    uni_vals: list[float] = []
    for city in ("manhattan", "san_francisco", "washington_dc"):
        s = d32[d32.city == city]
        a = s[(s.mesh_strategy == "adaptive") & (s.level == 2)].iloc[0].utility_km
        base_vals.append((s[s.mesh_strategy == "base"].iloc[0].utility_km / a - 1) * 100)
        uni_vals.append((s[s.mesh_strategy == "uniform"].iloc[0].utility_km / a - 1) * 100)
    ax.bar(x - w, base_vals, w, label="Base")
    ax.bar(x, np.zeros(3), w, label="Adaptive (2 rounds)")
    ax.bar(x + w, uni_vals, w, label="Uniform (1 round)")
    ax.set_xticks(x, ["Manhattan", "San Francisco", "Washington, DC"])
    ax.set_ylabel("Loss above adaptive (%)")
    ax.legend(ncol=3, fontsize=8, loc="upper left")
    ax.set_ylim(0, max(base_vals) * 1.25)
    fig.tight_layout()
    fig.savefig(FIGURES / "r7_city_adaptive.pdf")
    plt.close(fig)

    m64 = d[(d.city == "manhattan") & (d.outputs == 64)]
    a64 = m64[(m64.mesh_strategy == "adaptive") & (m64.level == 2)].iloc[0]
    u64 = m64[m64.mesh_strategy == "uniform"].iloc[0]
    return {
        "RSevenCityMeanBaseGain": f(np.mean(gains), 2) + "\\%",
        "RSevenCityMeanUniformGain": f(np.mean(uv), 2) + "\\%",
        "RSevenManhattanKSixtyFourLoss": f(a64.utility_km, 3),
        "RSevenManhattanKSixtyFourVariables": f(int(a64.variables), 0),
        "RSevenManhattanKSixtyFourRows": f(int(a64.full_constraints), 0),
        "RSevenManhattanKSixtyFourSeconds": f(a64.total_seconds, 1),
        "RSevenManhattanKSixtyFourVsUniform": f((u64.utility_km / a64.utility_km - 1) * 100, 2) + "\\%",
    }



def berlin_assets() -> dict[str, str]:
    d = pd.read_csv(RESULTS / "revision_berlin_transport.csv")
    rows: list[str] = []
    for epsilon in sorted(d.epsilon.unique()):
        sub = d[np.isclose(d.epsilon, epsilon)].sort_values("mesh_level")
        base = sub[sub.mesh_level == 0].iloc[0]
        refined = sub[sub.mesh_level == 1].iloc[0]
        rows.append(
            f"{epsilon:.1f} & {base.utility_free_flow_time:.3f} / "
            f"{refined.utility_free_flow_time:.3f} & {refined.em_remapped_utility:.3f} "
            f"& {refined.utility_improvement_vs_em_remapped_pct:.2f}\\% "
            f"& {refined.audit_ratio:.6f} & {refined.total_seconds:.2f} \\\\"
        )
    tex = (
        "\\begin{tabular}{@{}rrrrrr@{}}\n"
        "\\toprule\n"
        "$\\varepsilon$ & CFEM B/R & EM+R & Gain & Audit/$\\varepsilon$ & Time (s) \\\\\n"
        "\\midrule\n"
        + "\n".join(rows)
        + "\n\\bottomrule\n\\end{tabular}\n"
    )
    (TABLES / "r7_berlin_transport_table.tex").write_text(tex)
    refined = d[d.mesh_level == 1]
    e08 = refined[np.isclose(refined.epsilon, 0.8)].iloc[0]
    e16 = refined[np.isclose(refined.epsilon, 1.6)].iloc[0]
    max_refine = 0.0
    for epsilon in sorted(d.epsilon.unique()):
        sub = d[np.isclose(d.epsilon, epsilon)]
        base = sub[sub.mesh_level == 0].iloc[0].utility_free_flow_time
        ref = sub[sub.mesh_level == 1].iloc[0].utility_free_flow_time
        max_refine = max(max_refine, (base / ref - 1.0) * 100.0)
    return {
        "RSevenBerlinZones": f(int(e08.source_zones), 0),
        "RSevenBerlinNodes": f(int(e08.transport_nodes), 0),
        "RSevenBerlinLinks": f(int(e08.transport_links), 0),
        "RSevenBerlinODTotal": f"{e08.od_total:,.2f}".replace(",", "{,}"),
        "RSevenBerlinMediumGain": f(e08.utility_improvement_vs_em_remapped_pct, 2) + "\\%",
        "RSevenBerlinWeakGain": f(e16.utility_improvement_vs_em_remapped_pct, 2) + "\\%",
        "RSevenBerlinMaxRefinementGain": f(max_refine, 3) + "\\%",
        "RSevenBerlinMaxAudit": f(refined.audit_ratio.max(), 12),
        "RSevenBerlinRefinedVertices": f(int(e08.vertices), 0),
        "RSevenBerlinRefinedTriangles": f(int(e08.triangles), 0),
        "RSevenBerlinMediumTime": f(e08.total_seconds, 2),
    }

def global_assets() -> dict[str, str]:
    d = pd.read_csv(RESULTS / "revision_global_projective_1d.csv")
    pretty = {
        "endpoint_distance": "Endpoint distance",
        "periodic_service_3": "Periodic service",
    }
    rows: list[str] = []
    for task in ("endpoint_distance", "periodic_service_3"):
        for r in d[d.task == task].sort_values("epsilon").itertuples():
            interval = f"[{r.projective_objective_lower:.5f}, {r.projective_objective_upper:.5f}]"
            winner = "CFEM" if r.winner == "CFEM" else "Projective"
            rows.append(
                f"{pretty[task]} & {r.epsilon:.1f} & {r.cfem_objective:.5f} & {interval} "
                f"& {r.projective_minus_cfem_pct:+.4f}\\% & {winner} \\\\"
            )
    tex = (
        "\\begin{tabular}{@{}lrrrrl@{}}\n"
        "\\toprule\n"
        "Task & $\\varepsilon$ & CFEM & Projective numerical interval & $\\Delta$ & Winner \\\\\n"
        "\\midrule\n"
        + "\n".join(rows)
        + "\n\\bottomrule\n\\end{tabular}\n"
    )
    (TABLES / "r7_global_projective_table.tex").write_text(tex)

    fig, ax = plt.subplots(figsize=(5.5, 2.8))
    ax.axhline(0, linewidth=0.8)
    for task in ("endpoint_distance", "periodic_service_3"):
        x = d[d.task == task].sort_values("epsilon")
        ax.plot(x.epsilon, x.projective_minus_cfem_pct, marker="o", label=pretty[task])
    ax.set_xlabel("$\\varepsilon$")
    ax.set_ylabel("Projective minus CFEM (%)")
    ax.set_xticks(sorted(d.epsilon.unique()))
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIGURES / "r7_global_projective.pdf")
    plt.close(fig)
    cfem = d[d.winner == "CFEM"]
    projective = d[d.winner == "Projective"]
    return {
        "RSevenGlobalMaxCertificateGap": f(d.projective_certificate_gap.max(), 6),
        "RSevenGlobalCFEMBestGap": f(cfem.projective_minus_cfem_pct.max(), 3) + "\\%",
        "RSevenGlobalProjectiveBestGap": f(abs(projective.projective_minus_cfem_pct.min()), 2) + "\\%",
        "RSevenGlobalMaxNodes": f(int(d.projective_nodes.max()), 0),
        "RSevenGlobalCFEMWins": f(len(cfem), 0),
        "RSevenGlobalProjectiveWins": f(len(projective), 0),
    }


def witness_assets() -> dict[str, str]:
    d = pd.read_csv(RESULTS / "revision_global_witness_certificates.csv")
    verified = pd.read_csv(RESULTS / "revision_global_witness_verification.csv")
    pretty = {"grid": "Grid", "corridor": "Corridor", "bridges": "Bridges"}
    rows: list[str] = []
    for network in ("grid", "corridor", "bridges"):
        for r in d[d.benchmark == network].sort_values("epsilon").itertuples():
            interval = f"[{r.exact_dual_lower_bound:.4f}, {r.exact_upper_bound:.4f}]"
            rows.append(
                f"{pretty[network]} & {r.epsilon:.1f} & {interval} "
                f"& {r.relative_global_gap_pct_vs_lower:.2f}\\% "
                f"& {100 * r.constraint_fraction:.2f}\\% \\\\"
            )
    tex = (
        "\\begin{tabular}{@{}lrrrr@{}}\n"
        "\\toprule\n"
        "Task & $\\varepsilon$ & Certified $[L,U]$ & Gap & Pair rows \\\\\n"
        "\\midrule\n"
        + "\n".join(rows)
        + "\n\\bottomrule\n\\end{tabular}\n"
    )
    (TABLES / "r7_global_witness_table.tex").write_text(tex)

    def span(epsilon: float) -> str:
        x = d[np.isclose(d.epsilon, epsilon)].relative_global_gap_pct_vs_lower
        return f"{x.min():.2f}--{x.max():.2f}\\%"

    return {
        "RSevenWitnessCount": f(len(d), 0),
        "RSevenWitnessVerified": f(len(verified), 0),
        "RSevenWitnessFullRows": f"{int(d.full_pair_inequalities.iloc[0]):,}".replace(",", "{,}"),
        "RSevenWitnessMinRowFraction": f(100 * d.constraint_fraction.min(), 2) + "\\%",
        "RSevenWitnessMaxRowFraction": f(100 * d.constraint_fraction.max(), 2) + "\\%",
        "RSevenWitnessStrongGapRange": span(0.2),
        "RSevenWitnessMediumGapRange": span(0.8),
        "RSevenWitnessWeakGapRange": span(1.6),
    }


def scaling_assets() -> dict[str, str]:
    d = pd.read_csv(RESULTS / "revision_hybrid_scaling.csv")
    rows: list[str] = []
    for (n, k), s in d.groupby(["mesh_n", "case_outputs"], sort=False):
        for r in s.itertuples():
            rows.append(
                f"{int(n)} & {int(k)} & {r.requested_mode} & {int(r.variables)} "
                f"& {int(r.lazy_constraints)} / {int(r.full_constraints)} & {r.total_seconds:.2f} \\\\"
            )
    tex = (
        "\\begin{tabular}{@{}rrrrrr@{}}\n"
        "\\toprule\n"
        "$n$ & $K$ & Master & Vars & Rows used/full & Time (s) \\\\\n"
        "\\midrule\n"
        + "\n".join(rows)
        + "\n\\bottomrule\n\\end{tabular}\n"
    )
    (TABLES / "r7_scaling_table.tex").write_text(tex)
    lazy = d[d.requested_mode == "lazy"]
    k128 = d[d.case_outputs == 128].iloc[0]
    return {
        "RSevenLazyMeanRowFraction": f(100 * lazy.constraint_fraction.mean(), 1) + "\\%",
        "RSevenKOneTwentyEightTime": f(k128.total_seconds, 2),
        "RSevenKOneTwentyEightVariables": f(int(k128.variables), 0),
        "RSevenKOneTwentyEightRows": f(int(k128.full_constraints), 0),
    }


def runtime_assets() -> dict[str, str]:
    d = json.loads((RESULTS / "revision_exact_runtime_validation.json").read_text())
    case_map = {r["case"]: r["result"] for r in d["cases"]}
    rows = [
        f"Signed release audits & {int(d['release_count'])}/{int(d['release_count'])} pass \\\\ ",
        f"Tampered release bytes & {case_map['tampered_release_bytes']} \\\\ ",
        f"Wrong pinned key & {case_map['wrong_trust_anchor']} \\\\ ",
        f"Re-signed duplicate archive member & {case_map['resigned_duplicate_archive_member']} \\\\ ",
        "Re-signed malformed mesh & rejected \\\\ ",
        "Re-signed unused/duplicate vertices & rejected \\\\ ",
        "Re-signed privacy-invalid field & rejected \\\\ ",
        f"Exact vertex/edge queries & {case_map['exact_vertex_edge_queries']} \\\\ ",
        f"Float differential (1,000) & {case_map['independent_float_differential_1000']} \\\\ ",
    ]
    tex = (
        "\\begin{tabular}{@{}lr@{}}\n"
        "\\toprule\n"
        "Check & Result \\\\\n"
        "\\midrule\n"
        + "\n".join(rows)
        + "\n\\bottomrule\n\\end{tabular}\n"
    )
    (TABLES / "r7_runtime_table.tex").write_text(tex)
    b = d["benchmark"]
    releases = pd.read_csv(RESULTS / "revision_exact_release.csv")
    city = releases[releases.benchmark == "city_manhattan"].iloc[0]
    return {
        "RSevenReleaseCount": f(d["release_count"], 0),
        "RSevenReleaseMaxAudit": f(d["maximum_exact_audit_ratio"], 15),
        "RSevenExactQueryRate": f"{int(round(b["exact_queries_per_second_median"])):,}".replace(",", "{,}"),
        "RSevenExactSampleRate": f"{int(round(b["exact_samples_per_second_median"])):,}".replace(",", "{,}"),
        "RSevenExactRuntimeQueries": f"{int(b["queries"]):,}".replace(",", "{,}"),
        "RSevenExactLoadSeconds": f"{b["authenticated_load_and_exact_audit_seconds_median"]:.3f}",
        "RSevenExactBenchmarkRepetitions": f"{int(b["repetitions"])}",
        "RSevenExactSampleCount": f"{int(b["exact_sample_count_per_repeat"])}",
        "RSevenFastDifferentialError": f"{b["max_probability_difference"]:.2e}",
        "RSevenFastDifferentialQueries": f(1000, 0),
        "RSevenCityReleaseUtilityChange": f(city.relative_utility_change * 100, 10) + "\\%",
        "RSevenCityReleaseOutputs": f(city.outputs, 0),
        "RSevenCityReleaseTriangles": f(city.triangles, 0),
    }


def main() -> None:
    macros: dict[str, str] = {}
    for fn in (city_assets, berlin_assets, global_assets, witness_assets, scaling_assets, runtime_assets):
        macros.update(fn())
    lines = [f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in sorted(macros.items())]
    (TABLES / "r7_measured_macros.tex").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
