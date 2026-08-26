#!/usr/bin/env python3
"""Migrate the 64 headline mechanisms to the strict v2 deployment schema.

Filename parsing is used only by this one-time migration utility.  The v2
semantic verifier never infers security-relevant semantics from a filename.
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np

from mechanism_format import SCHEMA_VERSION, build_payload, save_payload

ROOT = Path(__file__).resolve().parent
MECH = ROOT / "mechanisms"


def _scalar(payload: dict[str, np.ndarray], key: str, default=None):
    if key not in payload:
        return default
    value = np.asarray(payload[key])
    if value.ndim != 0:
        return default
    return value.item()


def _metadata(payload: dict[str, np.ndarray]) -> dict[str, object]:
    raw = _scalar(payload, "metadata", None)
    if raw is None:
        return {}
    try:
        value = json.loads(str(raw))
    except Exception:
        return {}
    return value if isinstance(value, dict) else {}


def _parse_filename(path: Path) -> tuple[str, float, int, str]:
    match = re.search(
        r"(?:revision_)?(?P<benchmark>grid|corridor|bridges)_p(?P<p>[12])_"
        r"eps(?P<eps>[0-9]+(?:\.[0-9]+)?)_(?P<method>.+?)(?:_n\d+(?:_m\d+)?)?\.npz$",
        path.name,
    )
    if not match:
        raise ValueError(f"cannot parse migration fields from {path.name}")
    return (
        match.group("benchmark"),
        float(match.group("eps")),
        int(match.group("p")),
        match.group("method"),
    )


def _read(path: Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as data:
        return {key: np.asarray(data[key]) for key in data.files}


def migrate(path: Path) -> None:
    old = _read(path)
    filename_benchmark, filename_epsilon, filename_p, filename_method = _parse_filename(path)
    md = _metadata(old)
    benchmark = str(_scalar(old, "benchmark", md.get("benchmark", filename_benchmark)))
    epsilon = float(_scalar(old, "epsilon", md.get("epsilon", filename_epsilon)))
    metric_p = float(_scalar(old, "metric_p", md.get("p", filename_p)))
    method = str(md.get("method", filename_method))
    representation = str(_scalar(old, "representation", md.get("representation", "")))
    z = np.asarray(old["z"], dtype=np.float64)
    vertices = np.asarray(old["vertices"], dtype=np.float64)

    if representation == "p1-simplicial":
        triangles = np.asarray(old["triangles"], dtype=np.int64)
        payload = build_payload(
            z,
            representation=representation,
            benchmark=benchmark,
            method=method,
            metric_p=metric_p,
            epsilon=epsilon,
            vertices=vertices,
            triangles=triangles,
            locator_triangles=triangles.copy(),
            active_mask=np.any(z != 0.0, axis=0),
        )
    elif representation == "projective-orthotope":
        active = np.asarray(old.get("active_outputs", np.flatnonzero(np.any(z != 0.0, axis=0))), dtype=np.int64)
        mask = np.zeros(z.shape[1], dtype=np.bool_)
        mask[active] = True
        payload = build_payload(
            z,
            representation=representation,
            benchmark=benchmark,
            method=method,
            metric_p=metric_p,
            epsilon=epsilon,
            vertices=vertices,
            active_mask=mask,
        )
    else:
        raise ValueError(f"{path.name}: unsupported old representation {representation!r}")

    save_payload(path, payload)
    print(f"migrated {path.name} -> {SCHEMA_VERSION}")


def discover(root: Path) -> list[Path]:
    primary = sorted(root.glob("*_p[12]_eps*_CFEM_n6_m8.npz"))
    exact = sorted(root.glob("*_CFEM-ExactCone-CP_n6.npz"))
    projective = sorted(root.glob("revision_*_p2_eps0.8_AIPO-Projective-Local_n6.npz"))
    if len(primary) != 48:
        raise RuntimeError(f"expected 48 primary CFEM mechanisms, found {len(primary)}")
    if len(exact) != 13:
        raise RuntimeError(f"expected 13 exact-cone mechanisms, found {len(exact)}")
    if len(projective) != 3:
        raise RuntimeError(f"expected 3 projective mechanisms, found {len(projective)}")
    return primary + exact + projective


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mechanisms", type=Path, default=MECH)
    args = parser.parse_args(argv)
    paths = discover(args.mechanisms)
    for path in paths:
        migrate(path)
    print(f"SUMMARY: migrated {len(paths)} headline mechanisms to {SCHEMA_VERSION}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
