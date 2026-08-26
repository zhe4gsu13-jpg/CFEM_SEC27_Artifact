#!/usr/bin/env python3
"""Validate and safely stage the official AIPO v11 archive for a later city study.

This utility does not download the source artifact, run MATLAB, or produce paper
measurements.  It accepts an author-supplied AIPO_artifact.zip, verifies the
published MD5 digest, prevents path traversal during extraction, inventories
required scripts/data directories, and writes a machine-readable staging
record.  City results must be generated and reviewed separately.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import shutil
import sys
import zipfile

EXPECTED_NAME = "AIPO_artifact.zip"
EXPECTED_MD5 = "36406e15bd1c9b8c02c2e39a5a7fdd5d"
REQUIRED_FILES = {
    "main_2norm.m",
}
REQUIRED_DIRS = {
    "datasets",
    "functions",
}


def digest(path: Path, algorithm: str) -> str:
    h = hashlib.new(algorithm)
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def safe_extract(zf: zipfile.ZipFile, destination: Path) -> None:
    destination = destination.resolve()
    for info in zf.infolist():
        posix = PurePosixPath(info.filename)
        if posix.is_absolute() or ".." in posix.parts:
            raise ValueError(f"unsafe ZIP member: {info.filename}")
        target = (destination / Path(*posix.parts)).resolve()
        if destination != target and destination not in target.parents:
            raise ValueError(f"ZIP member escapes destination: {info.filename}")
    zf.extractall(destination)


def locate(root: Path, name: str, directory: bool = False) -> list[Path]:
    hits = []
    for p in root.rglob(name):
        if (p.is_dir() if directory else p.is_file()):
            hits.append(p)
    return sorted(hits)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("archive", type=Path, help="author-supplied official AIPO_artifact.zip")
    ap.add_argument("--destination", type=Path, default=Path("external/aipo_official_v11"))
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    archive = args.archive.resolve()
    if not archive.is_file():
        print(f"missing archive: {archive}", file=sys.stderr)
        return 2
    actual_md5 = digest(archive, "md5")
    if actual_md5.lower() != EXPECTED_MD5:
        print(
            f"MD5 mismatch for {archive.name}: expected {EXPECTED_MD5}, got {actual_md5}",
            file=sys.stderr,
        )
        return 3

    destination = args.destination.resolve()
    if destination.exists():
        if not args.force:
            print(f"destination exists; pass --force to replace: {destination}", file=sys.stderr)
            return 4
        shutil.rmtree(destination)
    destination.mkdir(parents=True)

    with zipfile.ZipFile(archive) as zf:
        safe_extract(zf, destination)

    files = {name: [str(p.relative_to(destination)) for p in locate(destination, name)]
             for name in sorted(REQUIRED_FILES)}
    dirs = {name: [str(p.relative_to(destination)) for p in locate(destination, name, directory=True)]
            for name in sorted(REQUIRED_DIRS)}
    missing = [name for name, hits in {**files, **dirs}.items() if not hits]

    inventory = {
        "source_record": "https://zenodo.org/records/18626383",
        "version": "v11",
        "expected_archive_name": EXPECTED_NAME,
        "archive_path": str(archive),
        "archive_bytes": archive.stat().st_size,
        "md5": actual_md5,
        "sha256": digest(archive, "sha256"),
        "destination": str(destination),
        "required_file_matches": files,
        "required_directory_matches": dirs,
        "missing_required_items": missing,
        "status": "staged" if not missing else "incomplete",
        "note": "No MATLAB or CFEM city experiment was run by this staging utility.",
    }
    out = destination / "CFEM_CITY_IMPORT_INVENTORY.json"
    out.write_text(json.dumps(inventory, indent=2, sort_keys=True) + "\n")
    print(json.dumps(inventory, indent=2, sort_keys=True))
    return 0 if not missing else 5


if __name__ == "__main__":
    raise SystemExit(main())
