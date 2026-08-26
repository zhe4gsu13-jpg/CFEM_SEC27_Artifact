#!/usr/bin/env python3
"""Deterministic archive-integrity and result-regression checker.

Core mechanism semantics are checked by ``semantic_verifier.py``, which does
not import optimization or experiment-generation modules.  This script then
checks that archived CSVs, stored finite-direction LP-master archives, figures'
source values, and injected-fault outcomes remain consistent with those
semantically verified mechanisms and the declared controlled benchmarks.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp

import run_evaluation as base
import run_mesh_validation as mesh_tests
import run_revision_experiments as rev
import semantic_verifier as semantic
import test_semantic_verifier

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
MECH = ROOT / "mechanisms"
MANIFEST = ROOT / "MANIFEST.sha256"
MANIFEST_EXCLUDED = {
    "MANIFEST.sha256",
    "results/semantic_verifier_report.json",
    "results/archive_verifier_report.json",
    "results/r7_revision_verification.json",
    "results/r8_revision_verification.json",
    "results/revision_global_projective_verification.csv",
    "results/revision_global_witness_verification.csv",
    "results/revision_exact_runtime_validation.json",
    "results/revision_berlin_transport_verification.json",
    "results/revision_city_intrinsic_verification.json",
    "results/revision_city_scaling_verification.json",
    "results/revision_hybrid_scaling_verification.json",
    "results/r9_continuous_dual_verification.csv",
    "results/r9_continuous_dual_verification.log",
    "results/r9_end_to_end_verification.csv",
    "results/r9_end_to_end_verification.log",
    "results/r9_berlin_aipo_matched_verification.csv",
    "results/r9_berlin_aipo_matched_verification.json",
    "results/r9_berlin_aipo_matched_verification.log",
    "results/r9_revision_verification.json",
    "results/r9_revision_verification.log",
    "results/r9_revision_verification_stdout.log",
    "results/r9_revision_archived_crosscheck.json",
    "results/r9_revision_archived_crosscheck.log",
    "results/r9_runtime_policy_tests.json",
    "results/r9_runtime_policy_tests.log",
    "results/r9_exact_runtime_unit_tests.log",
    "results/r9_runtime_merge.log",
}


def fail(message: str) -> None:
    raise AssertionError(message)


def close(a, b, *, atol=1e-9, rtol=1e-9, label="value") -> None:
    if not math.isclose(float(a), float(b), abs_tol=atol, rel_tol=rtol):
        fail(f"{label}: expected {b}, got {a}")


def load(name: str, min_rows: int = 1) -> pd.DataFrame:
    path = RESULTS / name
    if not path.exists():
        fail(f"missing {name}")
    data = pd.read_csv(path)
    if len(data) < min_rows:
        fail(f"{name}: expected >= {min_rows} rows, got {len(data)}")
    return data


def _manifest_file_set() -> set[str]:
    files: set[str] = set()
    for path in ROOT.rglob("*"):
        if not path.is_file():
            continue
        rel = path.relative_to(ROOT).as_posix()
        if rel in MANIFEST_EXCLUDED or "__pycache__" in path.parts or path.suffix == ".pyc":
            continue
        files.add(rel)
    return files


def verify_manifest() -> int:
    if not MANIFEST.exists():
        fail("MANIFEST.sha256 missing")
    listed: set[str] = set()
    for line in MANIFEST.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        digest, rel = line.split("  ", 1)
        if rel in listed:
            fail(f"duplicate manifest entry: {rel}")
        if rel in MANIFEST_EXCLUDED:
            fail(f"generated report must be excluded from manifest: {rel}")
        path = ROOT / rel
        if not path.is_file():
            fail(f"manifest entry missing: {rel}")
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            fail(f"manifest mismatch: {rel}")
        listed.add(rel)
    expected = _manifest_file_set()
    missing = sorted(expected - listed)
    extra = sorted(listed - expected)
    if missing or extra:
        fail(
            "manifest coverage mismatch: "
            f"missing={missing[:5]}{'...' if len(missing) > 5 else ''}; "
            f"extra={extra[:5]}{'...' if len(extra) > 5 else ''}"
        )
    if len(listed) < 100:
        fail(f"manifest unexpectedly small: {len(listed)}")
    return len(listed)


def _parse_mechanism_name(name: str) -> tuple[str, int, float]:
    match = re.search(
        r"(?:revision_)?(?P<benchmark>grid|corridor|bridges)_p(?P<p>[12])_eps(?P<eps>[0-9]+(?:\.[0-9]+)?)_",
        name,
    )
    if not match:
        fail(f"cannot parse mechanism name: {name}")
    return match.group("benchmark"), int(match.group("p")), float(match.group("eps"))


def verify_semantic_suite(
    primary: pd.DataFrame,
    exact_primary: pd.DataFrame,
    projective: pd.DataFrame,
) -> tuple[list[semantic.VerificationResult], float]:
    paths = semantic.discover_headline_mechanisms()
    results = semantic.verify_many(paths, recompute_headline_utility=True)
    failures = [r for r in results if not r.valid]
    if failures:
        fail("semantic mechanism failures: " + "; ".join(f"{r.path}: {r.status}" for r in failures[:5]))
    if len(results) != 64:
        fail(f"semantic verifier expected 64 headline files, got {len(results)}")

    max_utility_error = 0.0
    matched = 0
    for result in results:
        name = Path(result.path).name
        benchmark, metric_p, epsilon = _parse_mechanism_name(name)
        if name.endswith("_CFEM_n6_m8.npz"):
            method = "CFEM-8" if metric_p == 2 else "CFEM"
            row = primary[
                (primary.benchmark == benchmark)
                & (primary.metric_p == metric_p)
                & np.isclose(primary.epsilon, epsilon)
                & (primary.method == method)
            ]
        elif "CFEM-ExactCone-CP" in name:
            row = exact_primary[
                (exact_primary.benchmark == benchmark)
                & np.isclose(exact_primary.epsilon, epsilon)
            ]
            if row.empty:  # Four additional Grid exact-cone records are not headline comparison rows.
                continue
        elif "AIPO-Projective-Local" in name:
            row = projective[
                (projective.benchmark == benchmark)
                & np.isclose(projective.epsilon, epsilon)
            ]
        else:
            continue
        if len(row) != 1:
            fail(f"utility reference match for {name}: {len(row)} rows")
        error = abs(float(result.utility_audit) - float(row.iloc[0].utility))
        max_utility_error = max(max_utility_error, error)
        matched += 1
    if matched != 60:
        fail(f"expected 60 headline utility comparisons, got {matched}")
    if max_utility_error > 2e-12:
        fail(f"semantic utility reconstruction error {max_utility_error:.3e}")

    # Retain the two review counterexamples and exact-zero controls as executable tests.
    outcomes = test_semantic_verifier.run_tests(verbose=False)
    if len(outcomes) != 18:
        fail("semantic verifier regression suite changed")
    return results, max_utility_error


def verify_stored_master_archives(exact_primary: pd.DataFrame) -> None:
    """Check numerical primal/dual self-consistency of each stored LP master."""
    for row in exact_primary.itertuples():
        mechanism_file = MECH / f"{row.benchmark}_p2_eps{row.epsilon:.1f}_CFEM-ExactCone-CP_n6.npz"
        with np.load(mechanism_file, allow_pickle=False) as mechanism:
            z = np.asarray(mechanism["z"], dtype=float)
            vertices = np.asarray(mechanism["vertices"], dtype=float)

        cert_file = MECH / f"{row.benchmark}_p2_eps{row.epsilon:.1f}_ExactCone-MasterCertificate_n6.npz"
        if not cert_file.exists():
            fail(f"missing exact LP-master archive: {cert_file.name}")
        with np.load(cert_file, allow_pickle=False) as cert:
            shape = tuple(int(v) for v in cert["aub_shape"])
            aub = sp.csr_matrix(
                (cert["aub_data"], cert["aub_indices"], cert["aub_indptr"]),
                shape=shape,
            )
            c = np.asarray(cert["c"], dtype=float)
            x = np.asarray(cert["master_x"], dtype=float)
            mu = np.asarray(cert["corrected_mu"], dtype=float)
            nu = np.asarray(cert["corrected_nu"], dtype=float)
            beq = np.asarray(cert["beq"], dtype=float)
            repaired = np.asarray(cert["repaired_x"], dtype=float)
            outputs = int(cert["outputs"])
            alpha = float(cert["repair_alpha"])

        rows = np.repeat(np.arange(len(vertices), dtype=np.int64), outputs)
        cols = np.arange(len(vertices) * outputs, dtype=np.int64)
        aeq = sp.csr_matrix(
            (np.ones(len(cols)), (rows, cols)),
            shape=(len(vertices), len(vertices) * outputs),
        )
        if aub.shape[1] != len(x) or aeq.shape[1] != len(x):
            fail(f"LP-master archive shape {cert_file.name}")
        ax = np.asarray(aub @ x).ravel()
        eq = np.asarray(aeq @ x - beq).ravel()
        reduced = c - np.asarray(aub.T @ mu).ravel() - np.asarray(aeq.T @ nu).ravel()
        primal_ub = max(0.0, float(np.max(ax, initial=-np.inf)))
        primal_eq = float(np.max(np.abs(eq), initial=0.0))
        primal_lb = max(0.0, float(-np.min(x, initial=np.inf)))
        dual_sign = max(0.0, float(np.max(mu, initial=-np.inf)))
        dual_reduced = max(0.0, float(-np.min(reduced, initial=np.inf)))
        primal = float(c @ x)
        dual = float(beq @ nu)
        upper = float(c @ repaired)
        expected_repaired = (1.0 - alpha) * x + alpha / outputs

        if np.max(np.abs(expected_repaired - repaired)) > 2e-14:
            fail(f"repair reconstruction {cert_file.name}")
        if np.max(np.abs(repaired - z.ravel())) > 2e-14:
            fail(f"LP-master archive/mechanism mismatch {cert_file.name}")
        if primal_ub > 1.1e-9 or primal_eq > 1.1e-12 or primal_lb > 1e-13:
            fail(f"LP-master archive primal residual {cert_file.name}")
        if dual_sign > 1e-13 or dual_reduced > 1e-13:
            fail(f"LP-master archive dual residual {cert_file.name}")
        close(primal, row.lp_relaxation_primal, atol=2e-11, rtol=1e-11, label=f"stored-master primal {cert_file.name}")
        close(dual, row.lp_dual_lower_bound, atol=2e-11, rtol=1e-11, label=f"stored-master dual {cert_file.name}")
        close(upper, row.utility, atol=2e-11, rtol=1e-11, label=f"stored-master upper {cert_file.name}")
        if dual > primal + 1e-11 or primal > upper + 1e-8:
            fail(f"LP-master archive ordering {cert_file.name}")


def rerun_mesh_faults(archived: pd.DataFrame) -> None:
    with tempfile.TemporaryDirectory(prefix="cfem-mesh-regression-") as tmp:
        fresh = mesh_tests.run(force=True, output=Path(tmp) / "mesh.csv")
    if not bool(fresh.detected_as_expected.all()):
        fail("fresh mesh fault matrix mismatch")
    if set(fresh.case) != set(archived.case):
        fail("archived mesh case set differs from rerun")
    merged = fresh[["case", "valid"]].merge(
        archived[["case", "valid"]], on="case", suffixes=("_fresh", "_archived")
    )
    if not bool((merged.valid_fresh == merged.valid_archived).all()):
        fail("archived mesh outcomes differ from rerun")
    near = fresh[fresh.case == "near-duplicate-cross-bin"].iloc[0]
    if int(near.duplicate_vertex_pairs) < 1:
        fail("cross-bin near-duplicate was not detected")
    outside = fresh[fresh.case == "unused-outside-domain-vertex"].iloc[0]
    if int(outside.unused_vertices) != 1 or int(outside.outside_domain_vertices) != 1:
        fail("unused/outside vertex diagnostics changed")


def rerun_fault_transformations(fault: pd.DataFrame) -> None:
    epsilon = 0.8
    z = rev.load_stored_z("corridor", 2, epsilon, "CFEM")
    checks: dict[str, dict[str, object]] = {}
    checks["float64-baseline"] = rev.verify_variant("float64-baseline", z.copy(), epsilon, "stored float64")
    checks["round-4"] = rev.verify_variant(
        "round-4", rev.renormalize_rows(np.round(z, 4)), epsilon, "round then renormalize"
    )
    _, _, witness = rev.audit_cfem_detailed(z)
    corrupt = z.copy()
    corrupt[witness[2], witness[1]] *= 1.001
    corrupt[witness[2]] /= corrupt[witness[2]].sum()
    checks["single-vertex-x1.001"] = rev.verify_variant(
        "single-vertex-x1.001", corrupt, epsilon, "witness perturbation"
    )
    for variant, expected in (
        ("float64-baseline", True),
        ("round-4", False),
        ("single-vertex-x1.001", False),
    ):
        if bool(checks[variant]["certified_1e-10"]) != expected:
            fail(f"fresh fault outcome {variant}")
        archived = fault[fault.variant == variant]
        if len(archived) != 1 or bool(archived.iloc[0]["certified_1e-10"]) != expected:
            fail(f"archived fault outcome {variant}")


def rerun_boundary_attack(boundary: pd.DataFrame) -> int:
    bench = base.build_benchmark("corridor")
    epsilon = 0.8
    delta = 1e-6
    ys = np.linspace(0.25, 5.75, 200)
    left = np.column_stack((np.full_like(ys, 2.5 - delta / 2), ys))
    right = np.column_stack((np.full_like(ys, 2.5 + delta / 2), ys))
    points = np.vstack((left, right))

    mismatch_count = 0
    cfem_success = []
    for method in ("Grid-LP", "CFEM"):
        probabilities = base.probabilities_at(points, bench, 2, epsilon, method)
        for i in range(len(ys)):
            stats = rev.posterior_statistics(probabilities[i], probabilities[len(ys) + i])
            if method == "Grid-LP":
                mismatch_count += int(stats[3])
            else:
                cfem_success.append(float(stats[0]))
    if mismatch_count <= 0:
        fail("fresh Grid-LP boundary attack found no zero/positive support mismatch")

    row = boundary[(boundary.method == "Grid-LP") & np.isclose(boundary.delta_km, delta)]
    if len(row) != 1:
        fail("missing archived Grid-LP boundary row")
    row = row.iloc[0]
    if not math.isinf(float(row.max_log_odds)) or not math.isinf(float(row.max_ppr)):
        fail("Grid-LP boundary privacy loss must be infinite")
    if int(row.support_mismatch_count) != mismatch_count:
        fail(f"boundary mismatch count: archived {row.support_mismatch_count}, rerun {mismatch_count}")
    close(row.clipped_max_ppr_1e_300 if "clipped_max_ppr_1e_300" in row.index else row["clipped_max_ppr_1e-300"], 660832649.2159922, atol=0.2, rtol=1e-12, label="clipped boundary plotting diagnostic")
    if max(cfem_success) > 0.500001:
        fail("CFEM boundary inference advantage too large")
    return mismatch_count


def verify() -> dict[str, int | float]:
    primary = load("primary_results.csv", 336)
    privacy = load("privacy_results.csv", 288)
    exact = load("revision_exact_cone_comparison.csv", 9)
    exact_primary = load("revision_exact_cone_primary.csv", 9)
    projective = load("revision_projective_aipo_optimization.csv", 3)
    projective_comparison = load("revision_projective_aipo_comparison.csv", 3)
    irregular = load("revision_irregular_mesh.csv", 9)
    mesh_faults = load("revision_mesh_validation.csv", 10)
    ablation = load("revision_ablation.csv", 54)
    fault = load("revision_fault_injection.csv", 16)
    boundary = load("revision_boundary_inference.csv", 24)

    semantic_results, utility_error = verify_semantic_suite(primary, exact_primary, projective)

    cfem = primary[
        ((primary.metric_p == 2) & (primary.method == "CFEM-8"))
        | ((primary.metric_p == 1) & (primary.method == "CFEM"))
    ]
    if len(cfem) != 48:
        fail(f"primary CFEM count {len(cfem)}")
    ratios = cfem.epsilon_audit / cfem.epsilon
    if not np.allclose(ratios, 0.999, atol=1e-9, rtol=0):
        fail("primary CFEM audit ratios changed")

    if len(exact) != 9:
        fail("expected nine representative exact-cone conditions")
    if (exact.exact_bracket_pct > 2e-4).any():
        fail("exact-cone objective bracket exceeds 0.0002%")
    if (exact.poly16_utility_excess_pct > 0.45).any():
        fail("Poly16 gap exceeds 0.45%")
    if not np.all(exact.audit_ratio <= 1 + 2e-9):
        fail("exact-cone audit exceeds target")
    if exact_primary.master_primal_ub_violation.max() > 1.1e-9:
        fail("stored-master primal inequality residual too large")
    if exact_primary.master_dual_reduced_cost_violation.max() > 1e-13:
        fail("stored-master dual reduced-cost residual too large")
    if exact_primary.exact_cone_separation_residual.max() > 2e-7:
        fail("exact cone separation residual too large")
    if exact_primary.repair_alpha.max() > 4e-6:
        fail("uniform repair coefficient too large")
    if (exact_primary.lp_dual_lower_bound > exact_primary.utility + 1e-12).any():
        fail("numerical lower bound exceeds feasible upper bound")
    verify_stored_master_archives(exact_primary)

    p = primary.copy()
    p["label"] = p.method.replace({"CFEM-8": "CFEM", "AIPO": "AIPO-Cert"})
    for metric, expected in ((2, 7.938119869663975), (1, 4.405764017304503)):
        pivot = p[p.metric_p == metric].pivot_table(
            index=["benchmark", "epsilon"], columns="label", values="utility"
        )
        value = float(((pivot["AIPO-Cert"] / pivot["CFEM"] - 1) * 100).mean())
        close(value, expected, atol=2e-8, rtol=0, label=f"p={metric} AIPO-Cert excess")
    p2 = ablation[ablation.metric_p == 2].pivot_table(
        index=["benchmark", "epsilon"], columns="method", values="utility"
    )
    box = p2.dropna(subset=["CFEM-Box"])
    close(
        ((box["CFEM-Box"] / box.CFEM - 1) * 100).mean(),
        2.933922696396318,
        atol=2e-8,
        rtol=0,
        label="CFEM-Box excess",
    )

    if not np.all(projective.projective_ratio <= 1 + 2e-9):
        fail("projective local audit exceeds target")
    if set(projective.angles_searched.astype(int)) != {19}:
        fail("unexpected projective angle count")
    required = {
        "kkt_stationarity_inf",
        "kkt_complementarity_max",
        "independent_primal_linear_violation",
        "converged_angles",
    }
    if not required.issubset(projective.columns):
        fail("projective first-order diagnostics missing")
    if projective.kkt_stationarity_inf.max() > 2.1e-6:
        fail("projective KKT diagnostic changed")
    if projective.converged_angles.min() < 10:
        fail("too few converged projective angle solves")
    close(
        projective_comparison.projective_vs_aipo_cert_reduction_pct.mean(),
        3.608529,
        atol=2e-6,
        rtol=0,
        label="projective recovery",
    )
    close(
        projective_comparison.projective_excess_vs_cfem_exact_pct.mean(),
        5.293622,
        atol=2e-6,
        rtol=0,
        label="projective-vs-CFEM",
    )

    rerun_mesh_faults(mesh_faults)
    if not bool(irregular.mesh_valid.all()):
        fail("an irregular test mesh is invalid")
    poor = irregular[irregular.mesh_quality == "poor"]
    if poor.minimum_angle_deg.min() > 1.60 or poor.maximum_affine_condition.max() < 70:
        fail("poor mesh no longer poor")
    close(
        poor.utility_excess_vs_regular_pct.max(),
        3.669703,
        atol=2e-6,
        rtol=0,
        label="poor-mesh max utility excess",
    )

    rerun_fault_transformations(fault)
    mismatch_count = rerun_boundary_attack(boundary)

    for metric in (1, 2):
        q = privacy[(privacy.metric_p == metric) & (privacy.method == "CFEM")]
        if q.pair_violation_ratio.max() != 0:
            fail(f"CFEM sampled violation p={metric}")

    return {
        "semantic_mechanisms": len(semantic_results),
        "semantic_utility_max_error": utility_error,
        "primary": len(cfem),
        "exact": len(exact),
        "projective": len(projective),
        "mesh_faults": len(mesh_faults),
        "boundary_support_mismatches": mismatch_count,
    }


def main() -> int:
    try:
        summary = verify()
        manifest_entries = verify_manifest()
    except Exception as exc:
        print(f"FAIL: {exc}", file=sys.stderr)
        return 1
    report = {"manifest_entries": manifest_entries, **summary}
    report_path = RESULTS / "archive_verifier_report.json"
    report_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"PASS: {manifest_entries} manifest entries; {summary}; report={report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
