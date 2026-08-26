#!/usr/bin/env python3
"""Scaling of exact intrinsic-l1 CFEM with full and lazy sparse LP masters."""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from shapely.geometry import Polygon

import run_city_intrinsic_adaptive as core

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"


def regular_mesh(n: int, length: float = 6.0):
    xs = np.linspace(0.0, length, n + 1)
    ys = np.linspace(0.0, length, n + 1)
    vertices = np.array([(x, y) for y in ys for x in xs])
    idx = lambda i, j: j * (n + 1) + i
    triangles = []
    for j in range(n):
        for i in range(n):
            bl, br = idx(i, j), idx(i + 1, j)
            tl, tr = idx(i, j + 1), idx(i + 1, j + 1)
            triangles.extend(((bl, br, tr), (bl, tr, tl)))
    return vertices, np.asarray(triangles, dtype=np.int64)


def benchmark(n: int, k: int) -> core.CityBenchmark:
    vertices, triangles = regular_mesh(n)
    points = vertices.copy()
    center = np.array([3.0, 3.0])
    density = 0.1 + np.exp(-np.sum((points - np.array([1.5, 1.5]))**2, axis=1)/(2*0.9**2))
    density += 0.8*np.exp(-np.sum((points - np.array([4.5, 4.5]))**2, axis=1)/(2*1.1**2))
    prior = density/density.sum()
    if k <= len(points):
        output_ids = core.farthest_point_outputs(points, k)
        output_points = points[output_ids]
    else:
        side = int(math.ceil(math.sqrt(k)))
        grid = np.linspace(0.0, 6.0, side)
        output_points = np.array([(x, y) for y in grid for x in grid], dtype=float)[:k]
    loss = np.linalg.norm(points[:,None,:]-output_points[None,:,:], axis=2)
    area = np.ones(len(points))
    return core.CityBenchmark(
        name=f"regular_n{n}_K{k}", polygon=Polygon([(0,0),(6,0),(6,6),(0,6)]),
        points=points, point_area=area, prior=prior, loss=loss,
        output_points=output_points, reference_vertices=vertices, reference_triangles=triangles,
    )


def run():
    # Paired cases quantify lazy-row savings. Larger-output cases use the
    # measured crossover path rather than forcing repeated masters when one
    # sparse exact LP is faster.
    cases = [
        (6, 16, ("lazy", "full")),
        (8, 32, ("lazy", "full")),
        (4, 64, ("full",)),
        (4, 128, ("full",)),
    ]
    rows=[]
    for n,k,modes in cases:
        b=benchmark(n,k)
        v,t=regular_mesh(n)
        for mode in modes:
            print(f"[scaling] n={n} K={k} mode={mode}",flush=True)
            rec,*_=core.solve_lazy(b,v,t,solver_mode_override=mode,max_iterations=50)
            rec.update({"mesh_n":n,"case_outputs":k,"requested_mode":mode})
            rows.append(rec)
            print(json.dumps(rec,sort_keys=True),flush=True)
            pd.DataFrame(rows).to_csv(RESULTS/'revision_hybrid_scaling.csv',index=False)
    df=pd.DataFrame(rows)
    paired=[]
    for (n,k),sub in df.groupby(['mesh_n','case_outputs']):
        if set(sub.requested_mode)=={'lazy','full'}:
            a=sub.set_index('requested_mode')
            paired.append({
                'mesh_n':n,'outputs':k,
                'lazy_row_fraction':float(a.loc['lazy','constraint_fraction']),
                'lazy_seconds':float(a.loc['lazy','total_seconds']),
                'full_seconds':float(a.loc['full','total_seconds']),
                'speedup_full_over_lazy':float(a.loc['full','total_seconds']/a.loc['lazy','total_seconds']),
            })
    pd.DataFrame(paired).to_csv(RESULTS/'revision_hybrid_scaling_paired.csv',index=False)

if __name__=='__main__':
    run()
