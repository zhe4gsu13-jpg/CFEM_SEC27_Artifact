#!/usr/bin/env python3
"""Generate deterministic SHA-256 manifests for the CFEM research artifact."""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

ARTIFACT_EXCLUDES = {
    "MANIFEST.sha256",
}
ROOT_EXCLUDES = {
    "SHA256SUMS.txt",
}
IGNORED_PARTS = {".git", "__pycache__", ".pytest_cache", ".mypy_cache"}
IGNORED_SUFFIXES = {".pyc", ".pyo", ".swp", ".tmp"}


def included_files(root: Path, excludes: set[str]) -> list[Path]:
    out: list[Path] = []
    for path in root.rglob("*"):
        if not path.is_file():
            continue
        rel = path.relative_to(root).as_posix()
        if rel in excludes:
            continue
        if any(part in IGNORED_PARTS for part in path.relative_to(root).parts):
            continue
        if path.suffix in IGNORED_SUFFIXES:
            continue
        out.append(path)
    return sorted(out, key=lambda p: p.relative_to(root).as_posix())


def write_manifest(root: Path, destination: Path, excludes: set[str]) -> int:
    lines = []
    for path in included_files(root, excludes):
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        lines.append(f"{digest}  {path.relative_to(root).as_posix()}")
    destination.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    return len(lines)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--bundle", type=Path, default=Path(__file__).resolve().parent.parent)
    args = parser.parse_args()
    bundle = args.bundle.resolve()
    artifact = bundle / "artifact"
    if not artifact.is_dir():
        raise SystemExit(f"artifact directory not found: {artifact}")
    artifact_count = write_manifest(artifact, artifact / "MANIFEST.sha256", ARTIFACT_EXCLUDES)
    root_count = write_manifest(bundle, bundle / "SHA256SUMS.txt", ROOT_EXCLUDES)
    print(f"artifact manifest: {artifact_count} files")
    print(f"bundle manifest: {root_count} files")


if __name__ == "__main__":
    main()
