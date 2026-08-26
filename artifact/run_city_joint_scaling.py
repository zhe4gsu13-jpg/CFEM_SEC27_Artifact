#!/usr/bin/env python3
"""Joint spatial/output scaling on one archived Manhattan adaptive mesh.

The K=64 two-round adaptive mesh is fixed across K so the experiment isolates
alphabet growth at city resolution.  Each LP is solved in full-master mode,
then (only if needed) mixed with the uniform mechanism by the smallest
bisection-found coefficient that restores the archived 0.9999 target audit.
"""
from __future__ import annotations
import argparse, json, math, sys
from pathlib import Path
import numpy as np
import pandas as pd
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import run_city_intrinsic_adaptive as city

RESULT=HERE/'results/revision_city_joint_scaling.csv'
MESH_SRC=HERE/'mechanisms/city_manhattan_adaptive2_K64_intrinsic_l1.npz'
TARGET_RATIO=0.9999

def repair(z,v,t,eps,cmat):
    grads=city.gradients(v,t)
    _,viol,audit=city.separate_p1(z,t,grads,eps,math.inf)
    raw=(float(np.sum(cmat*z)),viol,audit)
    if audit/eps <= TARGET_RATIO+1e-13:
        return z,0.0,raw,raw
    lo,hi=0.0,1e-2
    def ev(beta):
        zz=(1-beta)*z+beta/z.shape[1]
        _,vi,au=city.separate_p1(zz,t,grads,eps,math.inf)
        return zz,float(np.sum(cmat*zz)),vi,au
    while ev(hi)[3]/eps > TARGET_RATIO:
        hi*=2
        if hi>0.5: raise RuntimeError('uniform repair did not converge')
    for _ in range(80):
        mid=(lo+hi)/2
        if ev(mid)[3]/eps <= TARGET_RATIO: hi=mid
        else: lo=mid
    zz,u,vi,au=ev(hi)
    return zz,hi,raw,(u,vi,au)

def run_one(k):
    with np.load(MESH_SRC,allow_pickle=False) as d:
        v=np.asarray(d['vertices'],float); t=np.asarray(d['triangles'],np.int64)
    bench=city.build_benchmark('manhattan',k)
    rec,z,cmat,_,hist=city.solve_lazy(bench,v,t,solver_mode_override='full')
    zz,beta,raw,post=repair(z,v,t,0.8,cmat)
    rec.update({
        'mesh_strategy':'fixed-adaptive2-K64-mesh','level':2,'scaling_only':True,
        'mesh_source':MESH_SRC.name,'uniform_repair':beta,
        'raw_utility_km':raw[0],'raw_audit_ratio':raw[2]/0.8,
        'utility_km':post[0],'max_exact_cone_violation':post[1],
        'epsilon_audit':post[2],'audit_ratio':post[2]/0.8,
    })
    np.savez_compressed(HERE/f'mechanisms/city_manhattan_fixed_adaptive2mesh_K{k}_intrinsic_l1.npz',
        vertices=v,triangles=t,z=zz,output_points=bench.output_points,
        epsilon=np.asarray(0.8),metric=np.array('intrinsic-l1'),city=np.array('manhattan'))
    pd.DataFrame(hist).to_csv(HERE/f'results/city_manhattan_fixed_adaptive2mesh_K{k}_history.csv',index=False)
    print(json.dumps(rec,sort_keys=True),flush=True)
    return rec

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--outputs',type=int,nargs='*',default=[16,32,64]); args=ap.parse_args()
    rows=[]
    if RESULT.exists():
        rows=pd.read_csv(RESULT).to_dict('records')
    keep=[r for r in rows if int(r['outputs']) not in set(args.outputs)]
    for k in args.outputs: keep.append(run_one(k))
    pd.DataFrame(keep).sort_values('outputs').to_csv(RESULT,index=False)
if __name__=='__main__': main()
