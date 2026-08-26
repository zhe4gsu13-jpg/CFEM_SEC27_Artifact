#!/usr/bin/env python3
"""Definition-separated identity-query comparison with CCS'23 CGP.

CFEM is pure p=2 metric privacy on a bounded 2-D domain with 16 finite reports.
CGP uses the canonical Gaussian identity mechanism, projected onto the same
bounded domain.  We choose rho so the standard zCDP conversion at unit
metric distance equals the displayed (epsilon, delta=1e-6) budget:
    rho + 2 sqrt(rho log(1/delta)) = epsilon.
The table is explicitly not a same-definition ranking.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import ndtri
from scipy.stats import qmc

import run_evaluation as base

ROOT=Path(__file__).resolve().parent
RESULTS=ROOT/'results'
MECH=ROOT/'mechanisms'/'r16_cgp'
RESULTS.mkdir(exist_ok=True); MECH.mkdir(parents=True,exist_ok=True)
EPSILONS=(0.2,0.8,1.6)
DELTA=1e-6
MESH_N=6
DIRECTIONS=8
SOBOL_POWER=18


def identity_benchmark():
    full=base.build_benchmark('grid')
    output_coords=full.points[full.outputs]
    loss=np.linalg.norm(full.points[:,None,:]-output_coords[None,:,:],axis=2)
    return base.Benchmark('identity-grid',full.points,full.prior,loss,full.outputs,full.task_prior,full.graph)


def worker(epsilon:float):
    bench=identity_benchmark()
    rec,z=base.solve_cfem_method(bench,2,epsilon,n=MESH_N,directions=DIRECTIONS)
    vertices,triangles,_=base.regular_mesh(MESH_N)
    name=f'cfem_identity_p2_eps{epsilon:.1f}_n{MESH_N}_m{DIRECTIONS}.npz'
    base.save_mechanism(MECH/name,z,representation='p1-simplicial',vertices=vertices,triangles=triangles,
                        benchmark='identity-grid',p=2,epsilon=epsilon,method=rec.method)
    row={'method':'CFEM','epsilon':epsilon,'delta':0.0,'privacy':'pure p=2 mDP',
         'expected_l2_error':rec.utility,'epsilon_audit':rec.epsilon_audit,
         'construction_seconds':rec.total_seconds,'mechanism_file':name,
         'mesh_n':MESH_N,'directions':DIRECTIONS}
    part=RESULTS/'r16_cgp_parts';part.mkdir(exist_ok=True)
    (part/f'cfem_eps{epsilon:.1f}.json').write_text(json.dumps(row,indent=2,sort_keys=True)+'\n')
    print(json.dumps(row,sort_keys=True),flush=True)


def projected_gaussian_error(epsilon:float):
    bench=identity_benchmark()
    logd=math.log(1.0/DELTA)
    root_rho=math.sqrt(logd+epsilon)-math.sqrt(logd)
    rho=root_rho*root_rho
    sigma=1.0/math.sqrt(2.0*rho)
    sampler=qmc.Sobol(d=2,scramble=False)
    u=sampler.random_base2(SOBOL_POWER)
    u=np.clip(u,2.0**(-SOBOL_POWER-2),1.0-2.0**(-SOBOL_POWER-2))
    noise=ndtri(u)*sigma
    total=0.0
    for point,weight in zip(bench.points,bench.prior):
        released=np.clip(point[None,:]+noise,0.0,base.L)
        total += float(weight)*float(np.linalg.norm(released-point[None,:],axis=1).mean())
    return {'method':'CGP-Gaussian','epsilon':epsilon,'delta':DELTA,
            'privacy':'rho-CGP; unit-distance (epsilon,delta) conversion',
            'rho':rho,'sigma':sigma,'expected_l2_error':total,
            'unbounded_expected_l2_error':math.sqrt(math.pi)/(2.0*math.sqrt(rho)),
            'construction_seconds':0.0,'sobol_samples':2**SOBOL_POWER}


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--worker',type=float);args=ap.parse_args()
    if args.worker is not None:
        worker(args.worker);return
    part=RESULTS/'r16_cgp_parts';part.mkdir(exist_ok=True)
    for eps in EPSILONS:
        f=part/f'cfem_eps{eps:.1f}.json'
        if not f.exists():
            subprocess.run([sys.executable,str(Path(__file__).resolve()),'--worker',str(eps)],cwd=ROOT,
                           env=dict(os.environ),check=True,timeout=300)
    rows=[]
    for eps in EPSILONS:
        rows.append(json.loads((part/f'cfem_eps{eps:.1f}.json').read_text()))
        rows.append(projected_gaussian_error(eps))
    df=pd.DataFrame(rows).sort_values(['epsilon','method'])
    df.to_csv(RESULTS/'r16_cgp_identity.csv',index=False)
    provenance={'schema':'cfem-r16-cgp-context-v1','delta':DELTA,'sobol_power':SOBOL_POWER,
                'matching':'rho chosen by rho+2sqrt(rho log(1/delta))=epsilon at unit distance',
                'warning':'privacy definitions and output spaces differ; table is not a dominance claim'}
    (RESULTS/'r16_cgp_provenance.json').write_text(json.dumps(provenance,indent=2,sort_keys=True)+'\n')
    print(df.to_string(index=False))

if __name__=='__main__':main()
