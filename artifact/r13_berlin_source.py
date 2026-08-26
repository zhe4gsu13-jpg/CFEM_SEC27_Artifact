#!/usr/bin/env python3
"""Canonical reconstruction of the archived Berlin evaluation workload."""
from __future__ import annotations

import math
import re
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

import numpy as np

from run_berlin_transport_workload import (
    NET_FILE,
    TRIPS_FILE,
    ZONE_FILE,
    load_zone_coordinates,
    parse_network,
    zone_shortest_paths,
)


@dataclass(frozen=True)
class BerlinSource:
    coords: np.ndarray
    demand_exact: tuple[tuple[Fraction, ...], ...]
    prior_exact: tuple[Fraction, ...]
    prior_float: np.ndarray
    task_loss: np.ndarray
    network_file: Path
    trips_file: Path
    zone_file: Path


def parse_trips_fraction(path: Path, zones: int = 26) -> list[list[Fraction]]:
    demand = [[Fraction(0) for _ in range(zones)] for _ in range(zones)]
    current: int | None = None
    declared: Fraction | None = None
    for raw in path.read_text().splitlines():
        line = raw.strip()
        if not line:
            continue
        match = re.match(r"<TOTAL OD FLOW>\s+([0-9.Ee+-]+)", line)
        if match:
            declared = Fraction(match.group(1))
            continue
        match = re.match(r"Origin\s+(\d+)", line)
        if match:
            current = int(match.group(1)) - 1
            continue
        if current is None:
            continue
        for destination, flow in re.findall(r"(\d+)\s*:\s*([0-9.Ee+-]+)", line):
            demand[current][int(destination) - 1] = Fraction(flow)
    total = sum((sum(row, Fraction(0)) for row in demand), Fraction(0))
    # TNTP stores the declared total after a floating-point aggregation
    # (10754.870000000004), whereas the decimal OD entries sum exactly to
    # 10754.87.  Treat the OD entries as authoritative and verify the header
    # only to the dataset's declared 1e-6 tolerance.
    if declared is None or abs(float(total - declared)) > 1e-6:
        raise RuntimeError(f"OD total mismatch: {total} != {declared}")
    return demand


def od_conditioned_loss(shortest: np.ndarray, demand: np.ndarray) -> np.ndarray:
    origin = demand.sum(axis=1)
    if np.any(origin <= 0):
        raise ValueError("every origin must have positive demand")
    conditional = demand / origin[:, None]
    return np.einsum("id,ijd->ij", conditional, np.abs(shortest[:, None, :] - shortest[None, :, :]))


def load_berlin_source() -> BerlinSource:
    coords = np.asarray(load_zone_coordinates(ZONE_FILE), dtype=np.float64)
    adjacency, _ = parse_network(NET_FILE)
    shortest = zone_shortest_paths(adjacency)
    demand_rows = parse_trips_fraction(TRIPS_FILE)
    demand_exact = tuple(tuple(value for value in row) for row in demand_rows)
    origin = [sum(row, Fraction(0)) for row in demand_rows]
    total = sum(origin, Fraction(0))
    if total <= 0:
        raise ValueError("nonpositive total demand")
    prior = tuple(value / total for value in origin)
    demand_float = np.asarray([[float(value) for value in row] for row in demand_rows], dtype=np.float64)
    # Match the archived evaluation's binary64 computation exactly: sum the
    # parsed floating-point OD entries, then normalize their origin marginal.
    float_total = float(demand_float.sum())
    prior_float = np.asarray(demand_float.sum(axis=1) / float_total, dtype=np.float64)
    task_loss = np.asarray(od_conditioned_loss(shortest, demand_float), dtype=np.float64)
    if coords.shape != (26, 2) or task_loss.shape != (26, 26):
        raise AssertionError("unexpected Berlin workload dimensions")
    if not np.all(np.isfinite(task_loss)) or np.any(task_loss < 0):
        raise AssertionError("invalid Berlin task loss")
    if not math.isclose(float(sum(prior, Fraction(0))), 1.0, rel_tol=0.0, abs_tol=0.0):
        raise AssertionError("prior does not sum to one")
    return BerlinSource(
        coords=coords,
        demand_exact=demand_exact,
        prior_exact=prior,
        prior_float=prior_float,
        task_loss=task_loss,
        network_file=NET_FILE,
        trips_file=TRIPS_FILE,
        zone_file=ZONE_FILE,
    )
