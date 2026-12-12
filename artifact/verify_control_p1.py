#!/usr/bin/env python3
"""Audit the archived R16 fields and R17/R21 ranked TV repairs using exact arithmetic.

Raw binary64 coefficients are dyadic rationals. We also test the P1 field
obtained by dividing each vertex row by its exact sum before interpolation.
No files are rewritten. The loss comparison checks normalization sensitivity
only and takes the archived decimal losses as inputs.
"""
import csv
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
BUDGETS = ("0.2", "0.8", "1.6")
TABLES = (
    # CSV stem, mechanism folder, method, cells per axis, budgets
    ("r16_refined_cfem", "r16_refined", "CFEM-Refine", 24, BUDGETS),
    ("r17_continuous_deployment", "r17_deployment", "LP+BD-TV-P1-repair", 12, ("0.8",)),
    ("r21_lp_grid_deployment", "r21_external", "LP-Grid-TV-P1-repair", 6, BUDGETS),
    ("r21_vlp_cr_deployment", "r21_external", "VLP-CR-TV-P1-repair", 12, ("0.8",)),
)


@dataclass
class Totals:
    fields: int = 0
    rows: int = 0
    nonunit: int = 0
    worst: Fraction = Fraction(0)
    cones: int = 0

    def report(self, name):
        print(f"{name}: {self.fields} fields, {self.nonunit}/{self.rows} raw nonunit rows, "
              f"max |sum-1| = {float(self.worst):.16g}, "
              f"{self.cones} raw and {self.cones} normalized cones passed")


def load_field(path, method, case, budget, n):
    # The grid steps 1, 1/2 and 1/4 are exactly representable.
    axis = np.arange(n + 1) * (6 / n)
    triangles = []
    for j in range(n):
        for i in range(n):
            k = j * (n + 1) + i
            triangles.extend([(k, k + 1, k + n + 2), (k, k + n + 2, k + n + 1)])
    expected = dict(
        benchmark=case, epsilon=float(budget), method=method, metric_p=1,
        representation="p1-simplicial", domain=[0, 6, 0, 6], row_tolerance=1e-10,
        vertices=[(x, y) for y in axis for x in axis],
        triangles=triangles, locator_triangles=triangles,
        output_ids=[f"report-{i:02d}" for i in range(16)],
        output_coords=[(x, y) for y in range(0, 7, 2) for x in range(0, 7, 2)],
        column_to_sampler=np.arange(16),
    )
    with np.load(path, allow_pickle=False) as data:
        z = data["z"]
        if z.dtype != np.float64 or z.shape != ((n + 1)**2, 16) or not np.isfinite(z).all():
            raise ValueError(f"{path.name}: invalid coefficient table")
        expected["active_mask"] = (z > 0).any(axis=0)
        if (z < 0).any() or not (z[:, expected["active_mask"]] > 0).all():
            raise ValueError(f"{path.name}: negative or partially active column")
        for key, value in expected.items():
            if not np.array_equal(data[key], value):
                raise ValueError(f"{path.name}: unexpected {key}")
    return z, triangles


def check_cones(coeff, den, triangles, cap, label):
    # For the L1 metric, the bound on the infinity norm of the gradient
    # reduces to two differences along the legs at the right angle b.
    for t, (a, b, c) in enumerate(triangles):
        if t % 2:
            b, c = c, b
        # Clear the three positive denominators before comparing.
        da, db, dc = den[a], den[b], den[c]
        for k, (u, v, w) in enumerate(zip(coeff[a], coeff[b], coeff[c])):
            u, v, w = u * db * dc, v * da * dc, w * da * db
            if max(abs(u - v), abs(v - w)) * cap.denominator > min(u, v, w) * cap.numerator:
                raise ValueError(f"{label}: failed cone at triangle {t}, report {k}")


def audit(path, method, case, budget, n, totals):
    z, triangles = load_field(path, method, case, budget, n)
    ratios = [[float(x).as_integer_ratio() for x in row] for row in z]
    # All denominators are powers of two, so the largest is a common multiple.
    scale = max(d for row in ratios for _, d in row)
    coeff = [[p * (scale // d) for p, d in row] for row in ratios]
    sums = [sum(row) for row in coeff]
    delta = Fraction(max(abs(s - scale) for s in sums), scale)
    if delta > Fraction(1, 10**10):
        raise ValueError(f"{path.name}: raw row outside normalization tolerance")
    cap = Fraction(6, n) * Fraction(budget)
    check_cones(coeff, [scale] * len(sums), triangles, cap, f"{path.name} raw")
    # The exact normalized row is coeff[i] / sums[i] and sums to one by construction.
    check_cones(coeff, sums, triangles, cap, f"{path.name} normalized")
    totals.fields += 1
    totals.rows += len(sums)
    totals.nonunit += sum(s != scale for s in sums)
    totals.worst = max(totals.worst, delta)
    totals.cones += len(triangles) * z.shape[1]
    return delta


def main():
    refined, repairs = Totals(), Totals()
    controls = {}
    for table, folder, method, n, budgets in TABLES:
        control = method == "CFEM-Refine"
        pending = {(case, e) for case in ("bridges", "corridor", "grid") for e in budgets}
        with (ROOT / "results" / f"{table}.csv").open(newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                key = row["benchmark"], row["epsilon"]
                if key not in pending or Fraction(row["metric_p"]) != 1:
                    raise ValueError(f"{table}: unexpected or duplicate case {key}")
                pending.remove(key)
                path = ROOT / "mechanisms" / folder / row["mechanism_file" if control else "tv_projection_file"]
                delta = audit(path, method, *key, n, refined if control else repairs)
                loss = Fraction(row["utility" if control else "tv_projection_utility"])
                if loss <= 0:
                    raise ValueError(f"{table}: invalid loss for {key}")
                if control:
                    controls[key] = loss, delta
                    continue
                base, error = controls[key]
                if abs(base - Fraction(row["cfem_refine_utility"])) > Fraction(1, 10**9):
                    raise ValueError(f"{table}: inconsistent CFEM loss for {key}")
                # Each nonnegative contribution to a P1 loss is multiplied by
                # 1/s, where the original vertex sum s lies in [1-delta,1+delta].
                if base / (1 - error) >= loss / (1 + delta):
                    raise ValueError(f"{table}: normalization bound inconclusive for {key}")
        if pending:
            raise ValueError(f"{table}: missing {sorted(pending)}")
    refined.report("CFEM-Refine")
    repairs.report("TV repairs")
    print(f"Normalization bounds preserve all {repairs.fields} CFEM wins using archived losses.")


if __name__ == "__main__":
    main()
