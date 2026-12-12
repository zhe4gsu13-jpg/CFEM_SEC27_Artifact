#!/usr/bin/env python3
"""Regenerate claim-bearing paper assets and require byte-identical source values.

Run only inside the temporary copy created by verify_submission.py.  PDF files
are intentionally excluded because PDF metadata may vary; generated TeX tables,
macros, and PNG figure payloads are compared byte-for-byte.
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT.parent / "source"

GENERATORS = (
    "generate_r9_assets.py",
    "generate_r10_assets.py",
    "generate_r10_evidence_figure.py",
    "generate_r11_assets.py",
    "generate_r14_assets.py",
    "generate_r15_assets.py",
    "generate_r16_assets.py",
    "generate_r17_assets.py",
    "generate_r21_external_assets.py",
)


def claim_assets() -> list[Path]:
    files: list[Path] = []
    for pattern in ("tables/r9_*.tex", "tables/r10_*.tex", "tables/r11_*.tex", "tables/r14_*.tex", "tables/r15_*.tex", "tables/r16_*.tex", "tables/r17_*.tex", "tables/r21_*.tex"):
        files.extend(SOURCE.glob(pattern))
    for pattern in ("figures/r9_*.png", "figures/r10_*.png", "figures/r11_*.png", "figures/r14_*.png", "figures/r15_*.png", "figures/r16_*.png", "figures/r21_*.png"):
        files.extend(SOURCE.glob(pattern))
    return sorted(set(files))


def main() -> None:
    before_paths = claim_assets()
    if not before_paths:
        raise AssertionError("no claim-bearing paper assets found")
    before = {p.relative_to(SOURCE).as_posix(): p.read_bytes() for p in before_paths}
    for script in GENERATORS:
        subprocess.run([sys.executable, script], cwd=ROOT, check=True)
    after_paths = claim_assets()
    after = {p.relative_to(SOURCE).as_posix(): p.read_bytes() for p in after_paths}
    if before.keys() != after.keys():
        raise AssertionError(
            f"generated asset set changed: missing={sorted(before.keys()-after.keys())}, "
            f"extra={sorted(after.keys()-before.keys())}"
        )
    changed = [name for name in before if before[name] != after[name]]
    if changed:
        raise AssertionError("paper assets are stale: " + ", ".join(changed))
    print(f"PASS: {len(before)} claim-bearing TeX/PNG assets regenerate byte-identically")


if __name__ == "__main__":
    main()
