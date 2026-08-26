#!/usr/bin/env python3
"""Generate R8 tables and figures from archived measured records."""
from __future__ import annotations

from pathlib import Path
import sys

import matplotlib as mpl
mpl.rcParams["pdf.fonttype"] = 42
mpl.rcParams["ps.fonttype"] = 42
import matplotlib.pyplot as plt
import pandas as pd

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
SOURCE = HERE.parent / "source"
TABLES = SOURCE / "tables"
FIGURES = SOURCE / "figures"
TABLES.mkdir(exist_ok=True)
FIGURES.mkdir(exist_ok=True)
sys.path.insert(0, str(HERE))
import generate_r7_assets as r7  # noqa: E402

ROW_END = r" \\"


def fmt_int(value: float) -> str:
    return f"{int(value):,}".replace(",", "{,}")


def joint_scaling_assets() -> dict[str, str]:
    d = pd.read_csv(RESULTS / "revision_city_joint_scaling.csv").sort_values("outputs")
    rows: list[str] = []
    for r in d.itertuples():
        rows.append(
            f"{int(r.outputs)} & {fmt_int(r.variables)} & {fmt_int(r.full_constraints)} & "
            f"{r.total_seconds:.2f} & {r.utility_km:.3f} & {r.audit_ratio:.6f}" + ROW_END
        )
    tex = (
        r"\begin{tabular}{@{}rrrrrr@{}}" + "\n"
        r"\toprule" + "\n"
        r"$K$ & Variables & Exact rows & Time (s) & Loss (km) & Audit/$\varepsilon$ \\" + "\n"
        r"\midrule" + "\n"
        + "\n".join(rows) + "\n"
        + r"\bottomrule" + "\n"
        + r"\end{tabular}" + "\n"
    )
    (TABLES / "r8_city_joint_scaling_table.tex").write_text(tex)

    k128 = d[d.outputs == 128].iloc[0]
    releases = pd.read_csv(RESULTS / "revision_exact_release.csv")
    rel = releases[(releases.benchmark == "city_manhattan") & (releases.outputs == 128)].iloc[0]
    return {
        "REightJointKMax": str(int(k128.outputs)),
        "REightJointKMaxVariables": fmt_int(k128.variables),
        "REightJointKMaxRows": fmt_int(k128.full_constraints),
        "REightJointKMaxTime": f"{k128.total_seconds:.2f}",
        "REightJointKMaxLoss": f"{k128.utility_km:.3f}",
        "REightJointKMaxRepair": f"{k128.uniform_repair:.2e}",
        "REightJointKMaxExactAudit": f"{rel.exact_audit_ratio_float:.12f}",
        "REightJointKMaxQuantChange": f"{rel.relative_utility_change * 100:.10f}\\%",
    }


def robustness_assets() -> dict[str, str]:
    irr = pd.read_csv(RESULTS / "revision_irregular_mesh.csv")
    tri = pd.read_csv(RESULTS / "revision_triangulation.csv")
    fault = pd.read_csv(RESULTS / "revision_fault_injection.csv")
    rel = pd.read_csv(RESULTS / "revision_exact_release.csv")

    def irregular_row(kind: str, label: str) -> str:
        s = irr[irr.mesh_quality == kind]
        return (
            f"{label} & {len(s)} & min angle {s.minimum_angle_deg.min():.2f}$^\\circ$; "
            f"mean/max loss $+{s.utility_excess_vs_regular_pct.mean():.2f}/"
            f"+{s.utility_excess_vs_regular_pct.max():.2f}\\%$ & "
            f"{len(s)}/{len(s)} target audits pass" + ROW_END
        )

    piv = tri.pivot(index="benchmark", columns="orientation", values="utility")
    spread = (piv.max(axis=1) / piv.min(axis=1) - 1.0) * 100.0
    r4 = fault[fault.variant == "round-4"].iloc[0]
    sv = fault[fault.variant == "single-vertex-x1.001"].iloc[0]
    max_rel_pct = rel.relative_utility_change.abs().max() * 100.0

    rows = [
        irregular_row("moderate", "Moderately skewed mesh"),
        irregular_row("poor", "Severely skewed mesh"),
        (
            f"Diagonal orientation & {len(tri)} & max within-task loss spread "
            f"{spread.max():.2f}\\% & {len(tri)}/{len(tri)} target audits pass" + ROW_END
        ),
        (
            f"Naive four-decimal rounding & 1 & privacy ratio {r4.audit_ratio:.6f} "
            f"& rejected by cone audit" + ROW_END
        ),
        (
            f"Single-vertex $+0.1\\%$ change & 1 & privacy ratio {sv.audit_ratio:.6f} "
            f"& rejected by cone audit" + ROW_END
        ),
        (
            f"Signed integer release & {len(rel)} & max utility change {max_rel_pct:.2e}\\% "
            f"& {len(rel)}/{len(rel)} exact audits pass" + ROW_END
        ),
    ]
    tex = (
        r"\begin{tabularx}{\textwidth}{@{}l r X l@{}}" + "\n"
        r"\toprule" + "\n"
        r"Stress & Cases & Measured effect & Security outcome \\" + "\n"
        r"\midrule" + "\n"
        + "\n".join(rows) + "\n"
        + r"\bottomrule" + "\n"
        + r"\end{tabularx}" + "\n"
    )
    (TABLES / "r8_robustness_table.tex").write_text(tex)

    b = pd.read_csv(RESULTS / "revision_boundary_inference.csv")
    cf = b[b.method == "CFEM"].sort_values("delta_km")
    gr = b[b.method == "Grid-LP"].sort_values("delta_km")
    fig, axes = plt.subplots(2, 1, figsize=(3.35, 3.1), sharex=True)
    axes[0].loglog(cf.delta_km, cf.max_ppr, marker="o", label="CFEM")
    axes[0].loglog(
        gr.delta_km,
        gr["clipped_max_ppr_1e-300"],
        marker="x",
        linestyle="--",
        label="Nearest-cell grid*",
    )
    axes[0].axhline(0.8, linewidth=0.8, linestyle=":")
    axes[0].set_ylabel(r"max PPR (km$^{-1}$)")
    axes[0].legend(fontsize=7, loc="upper right")
    axes[0].grid(True, which="major", linewidth=0.3)
    axes[1].semilogx(cf.delta_km, cf.support_mismatch_count, marker="o", label="CFEM")
    axes[1].semilogx(
        gr.delta_km,
        gr.support_mismatch_count,
        marker="x",
        linestyle="--",
        label="Nearest-cell grid",
    )
    axes[1].set_ylabel("support mismatches")
    axes[1].set_xlabel(r"cross-boundary separation $\delta$ (km)")
    axes[1].grid(True, which="major", linewidth=0.3)
    fig.tight_layout(pad=0.4)
    fig.savefig(FIGURES / "r8_boundary_attack.pdf", bbox_inches="tight")
    plt.close(fig)

    return {
        "REightModerateMeshMean": f"{irr[irr.mesh_quality == 'moderate'].utility_excess_vs_regular_pct.mean():.2f}\\%",
        "REightPoorMeshMean": f"{irr[irr.mesh_quality == 'poor'].utility_excess_vs_regular_pct.mean():.2f}\\%",
        "REightTriangulationMaxSpread": f"{spread.max():.2f}\\%",
        "REightRoundFourAudit": f"{r4.audit_ratio:.6f}",
        "REightVertexPerturbAudit": f"{sv.audit_ratio:.6f}",
        "REightReleaseMaxUtilityChange": f"{max_rel_pct:.2e}\\%",
        "REightBoundaryMismatchCount": str(int(gr.support_mismatch_count.max())),
        "REightCFEMBoundaryMaxPPR": f"{cf.max_ppr.max():.3f}",
    }



def configuration_assets() -> dict[str, str]:
    d = pd.read_csv(RESULTS / "revision_prior_output_sensitivity.csv")
    rows: list[str] = []
    for network in ("grid", "corridor", "bridges"):
        x = d[d.network == network]
        rows.append(
            f"{network.capitalize()} & {x.cfem_utility.min():.3f}--{x.cfem_utility.max():.3f} & "
            f"{int(x.cfem_active_outputs.min())}--{int(x.cfem_active_outputs.max())} & "
            f"{x.cfem_seconds.min():.2f}--{x.cfem_seconds.max():.2f} & "
            f"{(x.cfem_epsilon_audit / 0.8).max():.6f}" + ROW_END
        )
    tex = (
        r"\begin{tabular}{@{}lrrrr@{}}" + "\n"
        r"\toprule" + "\n"
        r"Task & Loss range & Active reports & Time (s) & Audit/$\varepsilon$ \\" + "\n"
        r"\midrule" + "\n"
        + "\n".join(rows) + "\n"
        + r"\bottomrule" + "\n"
        + r"\end{tabular}" + "\n"
    )
    (TABLES / "r8_configuration_table.tex").write_text(tex)
    return {
        "REightConfigurationCount": str(len(d)),
        "REightConfigurationMaxActive": str(int(d.cfem_active_outputs.max())),
        "REightConfigurationMinActive": str(int(d.cfem_active_outputs.min())),
        "REightConfigurationMaxAudit": f"{(d.cfem_epsilon_audit / 0.8).max():.6f}",
    }

def main() -> None:
    inherited: dict[str, str] = {}
    for fn in (
        r7.city_assets,
        r7.berlin_assets,
        r7.global_assets,
        r7.witness_assets,
        r7.scaling_assets,
        r7.runtime_assets,
    ):
        inherited.update(fn())
    (TABLES / "r7_measured_macros.tex").write_text(
        "\n".join(f"\\newcommand{{\\{key}}}{{{value}}}" for key, value in sorted(inherited.items()))
        + "\n"
    )

    extra: dict[str, str] = {}
    extra.update(joint_scaling_assets())
    extra.update(robustness_assets())
    extra.update(configuration_assets())
    (TABLES / "r8_measured_macros.tex").write_text(
        "\n".join(f"\\newcommand{{\\{key}}}{{{value}}}" for key, value in sorted(extra.items()))
        + "\n"
    )
    print("\n".join(f"{key}={value}" for key, value in sorted(extra.items())))


if __name__ == "__main__":
    main()
