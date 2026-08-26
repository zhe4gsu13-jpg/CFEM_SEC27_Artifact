#!/usr/bin/env python3
"""Authoritative, optimizer-free, read-only verification gate for CFEM R21.

The original authenticated bundle is checked, copied to an isolated temporary
folder, and every retained checker is executed there.  The original tree is
then re-hashed and its manifests are re-verified.  Candidate generators and
optimizers are never invoked.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

BUNDLE = Path(__file__).resolve().parent.parent
ARTIFACT = BUNDLE / "artifact"
IGNORED_PARTS = {".git", "__pycache__", ".pytest_cache", ".mypy_cache"}
IGNORED_SUFFIXES = {".pyc", ".pyo", ".swp", ".tmp"}


@dataclass(frozen=True)
class Check:
    name: str
    argv: tuple[str, ...]
    slow: bool = False


CHECKS = (
    Check("R13 semantic bindings and negative substitution tests", ("test_r13_certificate_chain.py",)),
    Check("Berlin matched CFEM/AIPO endpoints", ("verify_berlin_aipo_matched.py",)),
    Check("Berlin prior-transfer certificate", ("verify_berlin_prior_transfer.py",)),
    Check("R10 task-specific transfer certificates", ("verify_r10_transfer.py",)),
    Check("R11 direct population certificate", ("verify_r11_population.py",)),
    Check("R11 controlled rate hierarchy", ("verify_r11_rate.py",)),
    Check("R11 BDM1 city certificates", ("verify_r11_bdm1.py",)),
    Check("R11 AIPO evidence boundary and selected mechanisms", ("verify_r11_aipo_sensitivity.py",)),
    Check("R14 AIPO support-selection sensitivity", ("verify_r14_aipo_support_sensitivity.py",)),
    Check("R15 recent matched baselines and guarantee boundary", ("verify_r15_recent_baselines.py",)),
    Check("R16 refined CFEM, recent auditors, and CGP context", ("verify_r16_expanded_baselines.py",)),
    Check("R17 continuous-deployment and resource-matched city claims", ("verify_r17_claims.py",)),
    Check("R21 expanded external baselines and separated ablations", ("verify_r21_external_baselines.py",)),
    Check("R11 Euclidean certificates", ("verify_r11_l2.py",)),
    Check("R11 rotation/transparency/recovery policy", ("-m", "unittest", "-q", "test_r11_transparency_policy.py")),
    Check("R10 exact decoupled RT0 hierarchy", ("verify_r10_continuous_hierarchy.py",), slow=True),
    Check("R10 p-infinity certificate breadth", ("verify_r10_norm_breadth.py",)),
    Check("R10 expanded deployed AIPO comparison", ("verify_r10_aipo_expanded.py",)),
    Check("Retained release-state policy", ("-m", "unittest", "-q", "test_hardened_release_policy.py")),
    Check("R9 full exact replay and cross-file claims", ("verify_r9_new_claims.py",), slow=True),
    Check("R9 runtime policy adversarial tests", ("run_runtime_policy_tests_r9.py",)),
    Check("Exact release runtime unit tests", ("-m", "unittest", "-q", "test_exact_release_runtime.py")),
    Check("Semantic verifier negative tests", ("test_semantic_verifier.py", "--quiet")),
    Check("Main-body scaling, control, and runtime records", ("verify_r13_main_body.py",), slow=True),
    Check("Claim-bearing paper assets", ("verify_paper_assets.py",)),
)


def all_files(root: Path) -> list[Path]:
    files: list[Path] = []
    for path in root.rglob("*"):
        if not path.is_file():
            continue
        rel_parts = path.relative_to(root).parts
        if any(part in IGNORED_PARTS for part in rel_parts):
            continue
        if path.suffix in IGNORED_SUFFIXES:
            continue
        files.append(path)
    return sorted(files, key=lambda p: p.relative_to(root).as_posix())


def fingerprint(root: Path) -> dict[str, str]:
    return {
        p.relative_to(root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in all_files(root)
    }


def parse_manifest(root: Path, manifest: Path) -> dict[str, str]:
    if not manifest.is_file():
        raise AssertionError(f"missing manifest: {manifest}")
    records: dict[str, str] = {}
    for line_no, line in enumerate(manifest.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            digest, rel = line.split("  ", 1)
        except ValueError as exc:
            raise AssertionError(f"malformed manifest line {line_no}: {manifest}") from exc
        if rel in records:
            raise AssertionError(f"duplicate manifest entry: {rel}")
        path = root / rel
        if not path.is_file():
            raise AssertionError(f"manifest entry missing: {rel}")
        actual = hashlib.sha256(path.read_bytes()).hexdigest()
        if actual != digest:
            raise AssertionError(f"manifest mismatch: {rel}")
        records[rel] = digest
    return records


def verify_manifests(bundle: Path) -> dict[str, int]:
    artifact = bundle / "artifact"
    art_records = parse_manifest(artifact, artifact / "MANIFEST.sha256")
    root_records = parse_manifest(bundle, bundle / "SHA256SUMS.txt")

    expected_art = {
        p.relative_to(artifact).as_posix()
        for p in all_files(artifact)
        if p.name != "MANIFEST.sha256"
    }
    expected_root = {
        p.relative_to(bundle).as_posix()
        for p in all_files(bundle)
        if p.name != "SHA256SUMS.txt"
    }
    if set(art_records) != expected_art:
        missing = sorted(expected_art - set(art_records))
        extra = sorted(set(art_records) - expected_art)
        raise AssertionError(f"artifact manifest coverage mismatch: missing={missing[:8]}, extra={extra[:8]}")
    if set(root_records) != expected_root:
        missing = sorted(expected_root - set(root_records))
        extra = sorted(set(root_records) - expected_root)
        raise AssertionError(f"bundle manifest coverage mismatch: missing={missing[:8]}, extra={extra[:8]}")
    return {"artifact_entries": len(art_records), "bundle_entries": len(root_records)}


def copy_bundle(destination: Path) -> Path:
    target = destination / BUNDLE.name

    def ignore(_directory: str, names: list[str]) -> set[str]:
        ignored = {name for name in names if name in IGNORED_PARTS}
        ignored.update(name for name in names if Path(name).suffix in IGNORED_SUFFIXES)
        return ignored

    shutil.copytree(BUNDLE, target, ignore=ignore)
    return target


def run_checks(temp_bundle: Path, quick: bool) -> list[dict[str, object]]:
    root = temp_bundle / "artifact"
    env = dict(os.environ)
    env.update({
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONHASHSEED": "0",
        "OMP_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "NUMEXPR_NUM_THREADS": "1",
        "MPLCONFIGDIR": str(temp_bundle / ".mplconfig"),
        "TERM": "xterm",
    })
    records: list[dict[str, object]] = []
    selected = [check for check in CHECKS if not (quick and check.slow)]
    for index, check in enumerate(selected, 1):
        argv = [sys.executable, *check.argv]
        print(f"[{index:02d}/{len(selected):02d}] {check.name}", flush=True)
        # Write check output to a regular temporary file rather than a PIPE.
        # Some numerical-library resource-tracker descendants briefly retain
        # inherited stdout after the checker process exits; PIPE-based
        # communicate() would then wait forever for EOF even though the check
        # itself has completed.  A file preserves the complete diagnostic
        # record without coupling completion to descendant file-descriptor
        # teardown.
        with tempfile.TemporaryFile(mode="w+t", encoding="utf-8") as stream:
            try:
                proc = subprocess.run(
                    argv,
                    cwd=root,
                    env=env,
                    text=True,
                    stdout=stream,
                    stderr=subprocess.STDOUT,
                    timeout=3600,
                    check=False,
                )
            except subprocess.TimeoutExpired as exc:
                stream.flush()
                stream.seek(0)
                output = stream.read()
                print(output[-6000:], flush=True)
                raise AssertionError(f"verification timed out: {check.name}") from exc
            stream.flush()
            stream.seek(0)
            output = stream.read()
        record = {
            "name": check.name,
            "command": "python " + " ".join(check.argv),
            "status": "PASS" if proc.returncode == 0 else "FAIL",
            "returncode": proc.returncode,
        }
        records.append(record)
        if proc.returncode != 0:
            print(output[-12000:], flush=True)
            raise AssertionError(f"component failed: {check.name}")
        tail = [line for line in output.strip().splitlines() if line.strip()][-2:]
        for line in tail:
            print(f"    {line[:500]}", flush=True)
        print("    PASS", flush=True)
    return records


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true", help="skip the three slow retained-evidence checks")
    parser.add_argument("--skip-manifest", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()

    before = fingerprint(BUNDLE)
    manifest_summary = {} if args.skip_manifest else verify_manifests(BUNDLE)
    with tempfile.TemporaryDirectory(prefix="cfem-r21-readonly-") as tmp:
        temp_bundle = copy_bundle(Path(tmp))
        if not args.skip_manifest:
            verify_manifests(temp_bundle)
        records = run_checks(temp_bundle, args.quick)

    after = fingerprint(BUNDLE)
    if before != after:
        changed = sorted(set(before) ^ set(after) | {p for p in before.keys() & after.keys() if before[p] != after[p]})
        raise AssertionError("verification modified the authenticated source tree: " + ", ".join(changed[:20]))
    if not args.skip_manifest:
        verify_manifests(BUNDLE)

    payload = {
        "schema": "cfem-r21-submission-verification-v1",
        "mode": "quick" if args.quick else "comprehensive",
        "optimizer_invoked": False,
        "original_tree_unchanged": True,
        "manifests": manifest_summary,
        "components": records,
        "overall_status": "PASS",
    }
    print(json.dumps(payload, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
