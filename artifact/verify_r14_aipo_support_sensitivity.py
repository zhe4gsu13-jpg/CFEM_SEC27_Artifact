#!/usr/bin/env python3
"""Independently replay the R14 AIPO support-selection sensitivity archives."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from r13_exact_chain import sha256_file
from run_berlin_aipo_matched import audit_aipo_anchor_budget, basis, deploy_aipo, make_grid
from verify_r11_aipo_sensitivity import workload, scalar_close

HERE = Path(__file__).resolve().parent
DIRECTORY = HERE / "mechanisms" / "r14_aipo_support_sensitivity"
RESULTS = HERE / "results"
TABLE = RESULTS / "r14_aipo_support_sensitivity.csv"
POLICIES = np.asarray(["threshold_1e-12", "threshold_1e-9", "threshold_1e-7", "all_outputs"])
THRESHOLDS = np.asarray([1e-12, 1e-9, 1e-7, np.nan], dtype=np.float64)


def selected_mask(base_maxima: np.ndarray, threshold: float) -> np.ndarray:
    if np.isnan(threshold):
        return np.ones_like(base_maxima, dtype=bool)
    mask = base_maxima > threshold
    if not np.any(mask):
        mask[int(np.argmax(base_maxima))] = True
    return mask


def main() -> None:
    displayed = pd.read_csv(TABLE)
    archives = sorted(DIRECTORY.glob("*_support_v1.npz"))
    if len(archives) != 12 or len(displayed) != 48:
        raise AssertionError("expected 12 archives and 48 displayed support-policy rows")

    records: list[dict[str, object]] = []
    for path in archives:
        with np.load(path, allow_pickle=False) as archive:
            if str(archive["schema_version"].item()) != "cfem-r14-aipo-support-sensitivity-v1":
                raise AssertionError("unexpected R14 support-sensitivity schema")
            name = str(archive["workload"].item())
            epsilon = float(archive["epsilon"])
            policies = np.asarray(archive["policies"]).astype(str)
            thresholds = np.asarray(archive["thresholds"], dtype=np.float64)
            floor = float(archive["positive_floor"])
            vertices = np.asarray(archive["vertices"], dtype=np.float64)
            base_maxima = np.asarray(archive["base_anchor_maxima"], dtype=np.float64)
            masks = np.asarray(archive["support_masks"], dtype=np.uint8).astype(bool)
            anchors = np.asarray(archive["anchor_probabilities"], dtype=np.float64)
            values = np.asarray(archive["deployed_values"], dtype=np.float64)
            gaps = np.asarray(archive["final_fw_gaps"], dtype=np.float64)
            audits = np.asarray(archive["audit_ratios"], dtype=np.float64)
            cfem = float(archive["cfem_deployed"])

        if not np.array_equal(policies, POLICIES) or not np.allclose(thresholds[:3], THRESHOLDS[:3], rtol=0, atol=0) or not np.isnan(thresholds[3]):
            raise AssertionError("support policy grid is incomplete or permuted")
        if floor != 1e-6 or anchors.shape[0] != 4 or masks.shape[0] != 4:
            raise AssertionError("unexpected support experiment configuration")

        points, prior, loss = workload(name)
        grid = make_grid(points, 8, 8)
        if not np.array_equal(grid.vertices, vertices):
            raise AssertionError("support archive grid does not reconstruct")
        ids, weights = basis(points, grid, False)

        rowset = displayed[(displayed.workload == name) & np.isclose(displayed.epsilon, epsilon)]
        if len(rowset) != 4:
            raise AssertionError("missing displayed support rows")
        signs = []
        for index, policy in enumerate(policies):
            expected_mask = selected_mask(base_maxima, thresholds[index])
            if not np.array_equal(masks[index], expected_mask):
                raise AssertionError(f"support-selection rule mismatch for {name} {epsilon} {policy}")
            inactive = np.flatnonzero(~masks[index])
            if inactive.size and np.any(anchors[index, :, inactive] != 0.0):
                raise AssertionError("inactive output contains a nonzero stored probability")
            active = np.flatnonzero(masks[index])
            if np.any(anchors[index, :, active] < floor - 1e-12):
                raise AssertionError("active output violates the declared positivity floor")
            probabilities = deploy_aipo(anchors[index], ids, weights)
            value = float(np.sum(prior[:, None] * loss * probabilities))
            scalar_close(value, float(values[index]), "support deployed objective", tolerance=3e-10)
            audit = float(audit_aipo_anchor_budget(anchors[index], grid, epsilon)["normalized_epsilon_bound"] / epsilon)
            scalar_close(audit, float(audits[index]), "support privacy audit", tolerance=3e-10)
            if audit > 1 + 1e-8 or gaps[index] < -1e-10:
                raise AssertionError("support candidate fails privacy/gap sanity check")

            shown = rowset[rowset.policy == policy]
            if len(shown) != 1:
                raise AssertionError("missing or duplicate support policy row")
            shown = shown.iloc[0]
            scalar_close(value, float(shown.aipo_direct_value), "displayed support objective", tolerance=3e-10)
            scalar_close(audit, float(shown.audit_ratio), "displayed support audit", tolerance=3e-10)
            if int(shown.active_outputs) != int(masks[index].sum()):
                raise AssertionError("displayed active-output count mismatch")
            sign = int(np.sign(cfem - value))
            if sign != int(shown.winner_sign):
                raise AssertionError("displayed support winner sign mismatch")
            signs.append(sign)

        records.append({
            "archive": str(path.relative_to(HERE)),
            "sha256": sha256_file(path),
            "workload": name,
            "epsilon": epsilon,
            "policies_replayed": 4,
            "support_counts": [int(mask.sum()) for mask in masks],
            "winner_sign_stable": len(set(signs)) == 1,
            "max_audit_ratio": float(np.max(audits)),
            "max_final_fw_gap": float(np.max(gaps)),
            "status": "PASS",
        })

    frame = pd.DataFrame(records).sort_values(["workload", "epsilon"])
    frame.to_csv(RESULTS / "r14_aipo_support_sensitivity_verification.csv", index=False)
    summary = {
        "schema": "cfem-r14-aipo-support-sensitivity-verification-v1",
        "status": "PASS",
        "archives_replayed": len(records),
        "complete_policy_mechanisms_replayed": int(frame.policies_replayed.sum()),
        "winner_sign_stable_rows": int(frame.winner_sign_stable.sum()),
        "evidence_boundary": (
            "four complete feasible mechanisms per matched row are replayed; the experiment fixes "
            "the 1e-6 positivity floor and surrogate start and does not certify a nonlinear global optimum"
        ),
    }
    (RESULTS / "r14_aipo_support_sensitivity_verification.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n"
    )
    print(frame.to_string(index=False))
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
