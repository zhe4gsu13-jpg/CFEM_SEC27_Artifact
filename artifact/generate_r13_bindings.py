#!/usr/bin/env python3
"""Generate the deterministic R13 semantic evidence-binding map.

The map binds every displayed Berlin endpoint and every retained AIPO
sensitivity archive to its exact bytes and to the canonical public workload.
It is itself covered by the artifact manifest.  Certificate verifiers use the
map to reject filename-preserving substitution attacks.
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from r13_berlin_source import load_berlin_source
from r13_exact_chain import sha256_file, source_metadata

HERE = Path(__file__).resolve().parent
OUT = HERE / "results" / "r13_semantic_bindings.json"


def bind(relative: str) -> dict[str, str]:
    path = HERE / relative
    if not path.is_file():
        raise FileNotFoundError(path)
    return {"path": relative, "sha256": sha256_file(path)}


def main() -> None:
    source = load_berlin_source()
    source_meta = source_metadata(
        zone_file=source.zone_file,
        network_file=source.network_file,
        trips_file=source.trips_file,
        coords=source.coords,
        prior=source.prior_exact,
        prior_float=source.prior_float,
        task_loss=source.task_loss,
    )

    matched = pd.read_csv(HERE / "results" / "r9_berlin_aipo_matched.csv")
    matched_rows = []
    for _, row in matched.sort_values(["anchor_nx", "anchor_ny", "epsilon"]).iterrows():
        matched_rows.append({
            "row_id": f"berlin:{int(row.anchor_nx)}x{int(row.anchor_ny)}:eps={float(row.epsilon):.1f}",
            "epsilon": f"{float(row.epsilon):.1f}",
            "nodes": 26,
            "reports": 26,
            "finite_node_certificate": bind(str(row.finite_node_certificate_file)),
            "cfem_exact_mechanism": bind(str(row.cfem_exact_mechanism_file)),
            "aipo_selected_mechanism": bind(str(row.aipo_mechanism_file)),
        })

    sensitivity = pd.read_csv(HERE / "results" / "r11_aipo_sensitivity.csv")
    sensitivity_rows = []
    for _, row in sensitivity.sort_values(["workload", "epsilon"]).iterrows():
        sensitivity_rows.append({
            "row_id": f"{row.workload}:eps={float(row.epsilon):.1f}",
            "executed_runs": int(row.candidate_runs),
            "retained_scalar_summaries": int(row.candidate_runs),
            "complete_selected_mechanisms": 1,
            "archive": bind(str(row.archive_file)),
        })

    payload = {
        "schema_version": "cfem-r13-semantic-bindings-v1",
        "source": source_meta,
        "matched_berlin_rows": matched_rows,
        "prior_transfer": {
            "certificate": bind("certificates/berlin_matched/berlin_prior_transfer_coreset13_eps0.8_v1.npz"),
            "mechanism": bind("mechanisms/berlin_prior_transfer_coreset13_8x8_eps0.8_exact_counts.npz"),
        },
        "r10_transfer": {
            "pairwise_certificate": bind("certificates/berlin_matched/berlin_pairwise_transfer_coreset13_eps0.8_v1.npz"),
            "global_certificate": bind("certificates/berlin_matched/berlin_global_transfer_modulus_eps0.8_v1.npz"),
        },
        "r11_population": {
            "certificate": bind("certificates/r11_population/berlin_full_prior_node_lower_eps0.8_v1.npz"),
            "source_prior_transfer_certificate": bind("certificates/berlin_matched/berlin_prior_transfer_coreset13_eps0.8_v1.npz"),
            "source_global_transfer_certificate": bind("certificates/berlin_matched/berlin_global_transfer_modulus_eps0.8_v1.npz"),
        },
        "aipo_sensitivity": {
            "executed_runs": int(sensitivity["candidate_runs"].sum()),
            "retained_scalar_summaries": int(sensitivity["candidate_runs"].sum()),
            "complete_selected_mechanisms": int(len(sensitivity)),
            "rows": sensitivity_rows,
        },
    }
    OUT.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    print(OUT.relative_to(HERE))


if __name__ == "__main__":
    main()
