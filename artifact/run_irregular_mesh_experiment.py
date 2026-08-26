#!/usr/bin/env python3
"""Measured sensitivity to conforming but increasingly ill-conditioned meshes."""
from __future__ import annotations

from pathlib import Path
from time import perf_counter
import math
import numpy as np
import pandas as pd
import scipy.sparse as sp

import run_evaluation as base
from mesh_verifier import independent_locator, validate_mesh

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
MECH = HERE / "mechanisms"
RESULTS.mkdir(exist_ok=True)
MECH.mkdir(exist_ok=True)

QUALITIES = (("regular", 1.0), ("moderate", 1.8), ("poor", 3.0))


def clustered_mesh(n: int, gamma: float, length: float = base.L):
    xs = length * (np.arange(n + 1, dtype=float) / n) ** gamma
    ys = np.linspace(0.0, length, n + 1)
    vertices = np.array([(x, y) for y in ys for x in xs], dtype=float)
    idx = lambda ix, iy: iy * (n + 1) + ix
    triangles = []
    for iy in range(n):
        for ix in range(n):
            bl, br = idx(ix, iy), idx(ix + 1, iy)
            tl, tr = idx(ix, iy + 1), idx(ix + 1, iy + 1)
            triangles.extend(((bl, br, tr), (bl, tr, tl)))
    triangles = np.asarray(triangles, dtype=np.int32)
    gradients = np.empty((len(triangles), 2, 3), dtype=float)
    for ti, tri in enumerate(triangles):
        vv = vertices[tri]
        dmat = np.column_stack((vv[1] - vv[0], vv[2] - vv[0]))
        gradients[ti] = np.linalg.inv(dmat).T @ np.column_stack((-np.ones(2), np.eye(2)))
    return vertices, triangles, gradients


def assemble(bench: base.Benchmark, vertices, triangles, gradients, epsilon: float, directions: int = base.P2_DIRECTIONS):
    t0 = perf_counter()
    ids, weights = independent_locator(bench.points, vertices, triangles)
    cmat = base.objective_coefficients(bench.prior, bench.loss, ids, weights, len(vertices))
    axes = np.array([[math.cos(m * math.pi / directions), math.sin(m * math.pi / directions)]
                     for m in range(directions)], dtype=float)
    factor = epsilon * (1.0 - base.DESIGN_MARGIN) * math.cos(math.pi / (2 * directions))
    outputs = bench.loss.shape[1]
    nrows = len(triangles) * outputs * len(axes) * 2 * 3
    rows=[]; cols=[]; data=[]; row=0
    for ti, tri in enumerate(triangles):
        grad = gradients[ti]
        for k in range(outputs):
            for axis in axes:
                coeff = axis @ grad
                for sign in (1.0, -1.0):
                    for r in range(3):
                        for a, vi in enumerate(tri):
                            value = sign * coeff[a] - (factor if a == r else 0.0)
                            if abs(value) > 1e-15:
                                rows.append(row); cols.append(int(vi) * outputs + k); data.append(float(value))
                        row += 1
    aub = sp.csr_matrix((data, (rows, cols)), shape=(nrows, len(vertices)*outputs))
    aeq = base.normalization_matrix(len(vertices), outputs)
    return cmat.ravel(), aub, np.zeros(nrows), aeq, np.ones(len(vertices)), ids, weights, perf_counter()-t0


def run(force: bool = False):
    path = RESULTS / "revision_irregular_mesh.csv"
    if path.exists() and not force:
        return pd.read_csv(path)
    rows=[]
    for quality, gamma in QUALITIES:
        vertices, triangles, gradients = clustered_mesh(base.PRIMARY_N, gamma)
        report = validate_mesh(vertices, triangles, (0.0, base.L, 0.0, base.L))
        if not report.valid:
            raise RuntimeError(f"constructed mesh {quality} invalid: {report.message}")
        for name in base.NETWORKS:
            bench = base.build_benchmark(name)
            c, aub, bub, aeq, beq, ids, weights, assembly = assemble(bench, vertices, triangles, gradients, 0.8)
            res, solve_t = base.solve_lp(c, aub, bub, aeq, beq)
            if not res.success:
                raise RuntimeError(res.message)
            z = res.x.reshape(len(vertices), bench.loss.shape[1])
            util = base.utility(bench.prior, bench.loss, base.deploy_cfem(z, ids, weights))
            audit = base.audit_cfem(z, triangles, gradients, 2)
            rows.append({
                "benchmark": name, "epsilon": 0.8, "metric_p": 2,
                "mesh_quality": quality, "coordinate_gamma": gamma,
                "utility": util, "assembly_seconds": assembly, "solve_seconds": solve_t,
                "total_seconds": assembly + solve_t, "epsilon_audit": audit,
                "audit_ratio": audit / 0.8, "variables": z.size,
                "inequalities": aub.shape[0], "nonzeros_ub": aub.nnz,
                "max_primal_residual": base.max_residual(res, aub, bub, aeq, beq),
                "minimum_angle_deg": report.minimum_angle_deg,
                "maximum_edge_ratio": report.maximum_edge_ratio,
                "maximum_affine_condition": report.maximum_affine_condition,
                "minimum_triangle_area": min(abs(0.5*((vertices[t][1,0]-vertices[t][0,0])*(vertices[t][2,1]-vertices[t][0,1])-(vertices[t][1,1]-vertices[t][0,1])*(vertices[t][2,0]-vertices[t][0,0]))) for t in triangles),
                "maximum_triangle_area": max(abs(0.5*((vertices[t][1,0]-vertices[t][0,0])*(vertices[t][2,1]-vertices[t][0,1])-(vertices[t][1,1]-vertices[t][0,1])*(vertices[t][2,0]-vertices[t][0,0]))) for t in triangles),
                "mesh_valid": report.valid,
                "notes": "certified 16-facet inner approximation on conforming clustered-coordinate mesh",
            })
            np.savez_compressed(MECH / f"revision_{name}_eps0.8_CFEM-Poly16_mesh-{quality}.npz",
                                z=z, vertices=vertices, triangles=triangles, gamma=gamma)
            print(name, quality, util, report.minimum_angle_deg, report.maximum_affine_condition, solve_t, flush=True)
    df=pd.DataFrame(rows)
    regular=df[df.mesh_quality=='regular'].set_index('benchmark').utility
    df['utility_excess_vs_regular_pct']=[(r.utility/regular[r.benchmark]-1)*100 for r in df.itertuples()]
    df.to_csv(path,index=False)
    return df


if __name__ == '__main__':
    run(force=True)
