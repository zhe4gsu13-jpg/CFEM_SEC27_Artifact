#!/usr/bin/env python3
"""Top-level independent verification driver for the R8 submission.

The driver invokes independent checkers rather than optimization generators.
It also reconstructs the new fixed-city-resolution K=16--128 records directly
from serialized meshes, mechanisms, public boundary data, and archived task
semantics. ``--quick`` skips only the slow exact-rational witness suite and the
complete retained controlled regression/manifest check.
"""
from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from shapely.geometry import Polygon

import verify_city_intrinsic_adaptive as citycheck

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
MECH = ROOT / "mechanisms"
SOURCE = ROOT.parent / "source"
REPORT = RESULTS / "r8_revision_verification.json"


def require(ok: bool, message: str) -> None:
    if not ok:
        raise AssertionError(message)


def run_check(name: str, argv: list[str]) -> dict[str, object]:
    proc = subprocess.run(
        argv,
        cwd=ROOT,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        check=False,
    )
    output = proc.stdout.strip().splitlines()
    tail = output[-8:]
    print(f"[{name}] {'PASS' if proc.returncode == 0 else 'FAIL'}")
    for line in tail:
        print(f"  {line}")
    return {
        "name": name,
        "command": argv,
        "returncode": proc.returncode,
        "status": "PASS" if proc.returncode == 0 else "FAIL",
        "output_tail": tail,
    }


def reconstruct_joint_city_scaling() -> dict[str, object]:
    frame = pd.read_csv(RESULTS / "revision_city_joint_scaling.csv").sort_values("outputs")
    require(list(frame.outputs.astype(int)) == [16, 32, 64, 128], "joint-scaling K set")
    payload = json.loads((ROOT / "data/city_boundaries_projected.json").read_text())
    poly = Polygon(np.asarray(payload["cities"]["manhattan"]["exterior_km"], dtype=float))
    require(poly.is_valid and poly.is_simple, "invalid Manhattan polygon")

    max_utility_error = 0.0
    max_audit_error = 0.0
    max_output_error = 0.0
    audited: list[dict[str, object]] = []
    previous_utility = math.inf
    for row in frame.itertuples(index=False):
        k = int(row.outputs)
        path = MECH / f"city_manhattan_fixed_adaptive2mesh_K{k}_intrinsic_l1.npz"
        require(path.is_file(), f"missing {path.name}")
        with np.load(path, allow_pickle=False) as data:
            vertices = np.asarray(data["vertices"], dtype=float)
            triangles = np.asarray(data["triangles"], dtype=np.int64)
            z = np.asarray(data["z"], dtype=float)
            output_points = np.asarray(data["output_points"], dtype=float)
            epsilon = float(np.asarray(data["epsilon"]).item())
        require(z.shape == (len(vertices), k), f"shape {path.name}")
        require(len(vertices) == int(row.vertices) and len(triangles) == int(row.triangles), f"mesh size {path.name}")
        require(int(row.variables) == len(vertices) * k, f"variable count K={k}")
        require(int(row.full_constraints) == 12 * len(triangles) * k, f"row count K={k}")
        require(float(np.min(z)) >= -1e-12, f"negative probability {path.name}")
        require(float(np.max(np.abs(z.sum(axis=1) - 1.0))) < 2e-12, f"normalization {path.name}")

        points, prior, loss = citycheck.benchmark(poly, k)
        expected_outputs = points[citycheck.farthest(points, k)]
        output_error = float(np.max(np.abs(output_points - expected_outputs)))
        max_output_error = max(max_output_error, output_error)
        require(output_error < 2e-12, f"report selection {path.name}")

        ids, weights = citycheck.locate(points, vertices, triangles)
        probabilities = np.sum(z[ids] * weights[:, :, None], axis=1)
        utility = float(np.sum(prior[:, None] * loss * probabilities))
        utility_error = abs(utility - float(row.utility_km))
        max_utility_error = max(max_utility_error, utility_error)
        require(utility_error < 3e-8, f"utility reconstruction {path.name}")
        require(utility <= previous_utility + 2e-8, "nested-alphabet objective is not monotone")
        previous_utility = utility

        local = z[triangles]
        local_grad = np.einsum("tdr,trk->tdk", citycheck.gradients(vertices, triangles), local)
        minima = np.min(local, axis=1)
        audit = float(np.max(np.max(np.abs(local_grad), axis=1) / np.maximum(minima, 1e-300)))
        audit_error = abs(audit - float(row.epsilon_audit))
        max_audit_error = max(max_audit_error, audit_error)
        require(audit <= epsilon + 3e-10, f"privacy {path.name}")
        require(audit_error < 3e-9, f"audit reconstruction {path.name}")
        audited.append(
            {
                "outputs": k,
                "variables": int(row.variables),
                "rows": int(row.full_constraints),
                "utility_error": utility_error,
                "audit_ratio": audit / epsilon,
            }
        )

    k128 = frame[frame.outputs == 128].iloc[0]
    require(int(k128.variables) == 14080, "K=128 variable count")
    require(int(k128.full_constraints) == 244224, "K=128 row count")
    require(float(k128.uniform_repair) > 0.0, "K=128 repair was not archived")
    require(float(k128.raw_audit_ratio) > 1.0, "K=128 raw violation missing")
    require(float(k128.audit_ratio) <= 0.9999 + 2e-12, "K=128 repaired audit")

    return {
        "rows": len(frame),
        "maximum_utility_reconstruction_error": max_utility_error,
        "maximum_audit_reconstruction_error": max_audit_error,
        "maximum_output_coordinate_error": max_output_error,
        "k128_variables": int(k128.variables),
        "k128_rows": int(k128.full_constraints),
        "k128_seconds": float(k128.total_seconds),
        "k128_repair": float(k128.uniform_repair),
        "mechanism_audits": audited,
    }


def verify_r8_records() -> dict[str, object]:
    joint = reconstruct_joint_city_scaling()

    configs = pd.read_csv(RESULTS / "revision_prior_output_sensitivity.csv")
    require(len(configs) == 12, "expected 12 configuration records")
    require(set(configs.network) == {"grid", "corridor", "bridges"}, "configuration task set")
    require(bool((configs.groupby("network").size() == 4).all()), "four configurations per task")
    ratios = configs.cfem_epsilon_audit / 0.8
    require(float(ratios.max()) <= 0.9990001, "configuration audit ratio")
    require(int(configs.cfem_active_outputs.min()) == 4, "minimum active outputs")
    require(int(configs.cfem_active_outputs.max()) == 12, "maximum active outputs")

    boundary = pd.read_csv(RESULTS / "revision_boundary_inference.csv")
    grid = boundary[boundary.method == "Grid-LP"]
    cfem = boundary[boundary.method == "CFEM"]
    require(len(grid) == len(cfem) == 6, "boundary separation count")
    require(bool(np.isinf(grid.max_ppr).all()), "nearest-cell loss must be infinite")
    require(int(grid.support_mismatch_count.max()) == 82, "boundary support mismatch count")
    require(int(cfem.support_mismatch_count.max()) == 0, "CFEM support mismatch")
    require(float(cfem.max_ppr.max()) < 0.8, "CFEM boundary PPR")

    irregular = pd.read_csv(RESULTS / "revision_irregular_mesh.csv")
    require(len(irregular) == 9, "irregular mesh record count")
    require(set(irregular.mesh_quality) == {"regular", "moderate", "poor"}, "irregular mesh quality set")
    require(bool((irregular.groupby("mesh_quality").size() == 3).all()), "three tasks per mesh quality")
    require(bool((irregular.epsilon_audit <= irregular.epsilon + 3e-9).all()), "irregular mesh privacy")
    triangulation = pd.read_csv(RESULTS / "revision_triangulation.csv")
    require(len(triangulation) == 9, "triangulation record count")
    require(bool((triangulation.epsilon_audit <= triangulation.epsilon + 3e-9).all()), "triangulation privacy")

    faults = pd.read_csv(RESULTS / "revision_fault_injection.csv")
    for name in ("round-4", "single-vertex-x1.001"):
        row = faults[faults.variant == name]
        require(len(row) == 1 and not bool(row.iloc[0]["certified_1e-10"]), f"fault acceptance {name}")

    releases = pd.read_csv(RESULTS / "revision_exact_release.csv")
    require(len(releases) == 16, "signed release count")
    k128_release = releases[(releases.benchmark == "city_manhattan") & (releases.outputs == 128)]
    require(len(k128_release) == 1, "K=128 exact release")
    require(float(k128_release.iloc[0].exact_audit_ratio_float) < 1.0, "K=128 exact audit")
    require(abs(float(k128_release.iloc[0].relative_utility_change)) < 1e-10, "K=128 quantization utility")

    exact_report = json.loads((RESULTS / "revision_exact_runtime_validation.json").read_text())
    require(int(exact_report["release_count"]) == 16, "exact runtime release count")
    require(int(exact_report["p1_release_count"]) == 3, "p=1 release count")
    require(int(exact_report["p2_release_count"]) == 13, "p=2 release count")

    expected_assets = (
        SOURCE / "tables/r8_city_joint_scaling_table.tex",
        SOURCE / "tables/r8_robustness_table.tex",
        SOURCE / "tables/r8_configuration_table.tex",
        SOURCE / "tables/r8_measured_macros.tex",
        SOURCE / "figures/r8_boundary_attack.pdf",
    )
    for path in expected_assets:
        require(path.is_file() and path.stat().st_size > 100, f"missing generated asset {path.name}")

    return {
        "joint_city_scaling": joint,
        "configuration_records": len(configs),
        "configuration_audit_ratio_max": float(ratios.max()),
        "active_output_range": [int(configs.cfem_active_outputs.min()), int(configs.cfem_active_outputs.max())],
        "boundary_grid_support_mismatches_max": int(grid.support_mismatch_count.max()),
        "boundary_cfem_ppr_max": float(cfem.max_ppr.max()),
        "signed_exact_releases": len(releases),
        "signed_exact_max_audit_ratio": float(releases.exact_audit_ratio_float.max()),
    }


def archived_counts(r8: dict[str, object]) -> dict[str, object]:
    projective = pd.read_csv(RESULTS / "revision_global_projective_verification.csv")
    witness = pd.read_csv(RESULTS / "revision_global_witness_verification.csv")
    city_scaling = json.loads((RESULTS / "revision_city_scaling_verification.json").read_text())
    berlin = json.loads((RESULTS / "revision_berlin_transport_verification.json").read_text())
    exact = json.loads((RESULTS / "revision_exact_runtime_validation.json").read_text())
    legacy = json.loads((RESULTS / "archive_verifier_report.json").read_text())
    return {
        "global_projective_certificates": int(len(projective)),
        "global_projective_all_pass": bool((projective.status == "PASS").all()),
        "unrestricted_witness_certificates": int(len(witness)),
        "unrestricted_witness_all_pass": bool((witness.status == "PASS").all()),
        "real_boundary_mechanisms": int(city_scaling["city"]["mechanism_count"]),
        "berlin_mechanisms": int(berlin["mechanism_count"]),
        "coarse_scaling_k128_variables": int(city_scaling["scaling"]["k128_variables"]),
        "city_resolution_k128_variables": int(r8["joint_city_scaling"]["k128_variables"]),
        "city_resolution_k128_rows": int(r8["joint_city_scaling"]["k128_rows"]),
        "signed_exact_releases": int(exact["release_count"]),
        "legacy_semantic_mechanisms": int(legacy["semantic_mechanisms"]),
        "manifest_entries": int(legacy["manifest_entries"]),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--quick",
        action="store_true",
        help="skip exact-rational witness certificates and retained regression/manifest suite",
    )
    args = parser.parse_args()

    py = sys.executable
    checks: list[tuple[str, list[str]]] = [
        ("global-projective-structural-certificates", [py, "verify_global_projective_certificates.py"]),
        ("city-and-scaling-independent-reconstruction", [py, "verify_city_scaling_results.py"]),
        ("berlin-transport-independent-reconstruction", [py, "verify_berlin_transport_workload.py"]),
        ("exact-release-unit-tests", [py, "-m", "unittest", "-q", "test_exact_release_runtime.py"]),
        ("exact-release-validation", [py, "run_exact_release_validation.py"]),
    ]
    if not args.quick:
        checks.extend(
            [
                ("unrestricted-witness-rational-certificates", [py, "verify_global_witness_certificates.py"]),
                ("legacy-controlled-regressions-and-manifest", [py, "verify_artifact.py"]),
            ]
        )

    records = [run_check(name, argv) for name, argv in checks]
    failed: list[object] = [record for record in records if record["returncode"] != 0]
    summary: dict[str, object] = {
        "schema": "cfem-r8-revision-verification-v1",
        "mode": "quick" if args.quick else "full",
        "status": "FAIL" if failed else "PASS",
        "checks": records,
    }
    try:
        r8 = verify_r8_records()
        summary["r8_records"] = r8
        if not args.quick:
            summary["archived_counts"] = archived_counts(r8)
        print("[r8-new-evidence-reconstruction] PASS")
    except Exception as exc:
        summary["r8_record_error"] = f"{type(exc).__name__}: {exc}"
        failed.append({"name": "r8-new-evidence-reconstruction"})
        summary["status"] = "FAIL"
        print(f"[r8-new-evidence-reconstruction] FAIL: {exc}")

    REPORT.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"{summary['status']}: report={REPORT}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
