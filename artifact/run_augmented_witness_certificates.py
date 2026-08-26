#!/usr/bin/env python3
"""Augmented finite-witness lower certificates with off-objective support sites.

The objective remains exactly the archived 13x13 empirical task distribution.
A nested 25x25 witness grid adds zero-objective sites, tightening the relaxation
without changing the objective.  All pair coefficients are outward rounded,
and the solver dual is repaired and checked with exact Fractions.
"""
from __future__ import annotations
import argparse, json, math, os
from fractions import Fraction
from pathlib import Path
from time import perf_counter
os.environ.setdefault('OMP_NUM_THREADS','1'); os.environ.setdefault('OPENBLAS_NUM_THREADS','1'); os.environ.setdefault('MKL_NUM_THREADS','1')
import mpmath as mp
import numpy as np
import pandas as pd
import scipy.sparse as sp
import run_evaluation as base
import run_global_witness_certificates as gw

HERE=Path(__file__).resolve().parent
RESULTS=HERE/'results'; CERTS=HERE/'certificates'/'augmented_witness'; CERTS.mkdir(parents=True,exist_ok=True)
OUT=RESULTS/'r9_augmented_witness_certificates.csv'
TOL=2e-9; MAX_IT=50

def witness_points(n:int):
    """Original (n+1)^2 grid plus one zero-objective center per cell."""
    xs=np.linspace(0.0,base.L,n+1); ys=np.linspace(0.0,base.L,n+1)
    grid=np.asarray([(x,y) for y in ys for x in xs],float)
    centers=np.asarray([((xs[i]+xs[i+1])/2,(ys[j]+ys[j+1])/2) for j in range(0,n,2) for i in range(0,n,2)],float)
    return np.vstack((grid,centers))

def objective_vector(bench:base.Benchmark,n:int):
    pts=witness_points(n); K=bench.loss.shape[1]; c=np.zeros((len(pts),K))
    h=base.L/n
    ix=np.rint(bench.points[:,0]/h).astype(int); iy=np.rint(bench.points[:,1]/h).astype(int)
    if not np.allclose(ix*h,bench.points[:,0]) or not np.allclose(iy*h,bench.points[:,1]):
        raise ValueError('objective support is not nested in witness grid')
    ids=iy*(n+1)+ix
    np.add.at(c,ids,bench.prior[:,None]*bench.loss)
    return pts,c,ids

def neighbor_cuts(n:int,K:int):
    from scipy.spatial import Delaunay
    pts=witness_points(n)
    simplices=Delaunay(pts).simplices
    edges=set()
    for tri in simplices:
        for a,b in ((tri[0],tri[1]),(tri[1],tri[2]),(tri[2],tri[0])):
            edges.add(tuple(sorted((int(a),int(b)))))
    cuts=set()
    for i,j in edges:
        for k in range(K): cuts.add((i,j,k)); cuts.add((j,i,k))
    return cuts

def solve_one(name:str,epsilon:float,n:int):
    bench=base.build_benchmark(name); pts,c2,ids=objective_vector(bench,n); N,K=c2.shape; c=c2.ravel()
    alpha=gw.outward_alpha(pts,2,epsilon); aeq=gw.normalization_matrix(N,K); beq=np.ones(N)
    cuts=neighbor_cuts(n,K); initial=len(cuts); history=[]; start=perf_counter(); res=ordered=aub=None
    for it in range(MAX_IT):
      aub,ordered=gw.assemble(cuts,alpha,N,K)
      res,sec=base.solve_lp(c,aub,np.zeros(aub.shape[0]),aeq,beq,time_limit=600)
      if not res.success: raise RuntimeError(res.message)
      z=res.x.reshape(N,K); new,maxv=gw.separate(z,alpha,cuts,TOL)
      before=len(cuts)
      for _,key in new[:5000]: cuts.add(key)
      added=len(cuts)-before
      row={'iteration':it,'constraints':before,'added':added,'objective':float(res.fun),'max_violation':maxv,'solve_seconds':sec}
      history.append(row); print(json.dumps({'benchmark':name,'epsilon':epsilon,'n':n,**row}),flush=True)
      if added==0: break
    if len(ordered)!=len(cuts):
      aub,ordered=gw.assemble(cuts,alpha,N,K); res,sec=base.solve_lp(c,aub,np.zeros(aub.shape[0]),aeq,beq,time_limit=600)
      if not res.success: raise RuntimeError(res.message)
    repair=gw.exact_dual_repair(c,ordered,alpha,res.ineqlin.marginals,res.eqlin.marginals,N,K)
    upper,upath,usha=gw.exact_upper(bench,epsilon); lower=repair['lower']; gap=upper-lower
    cert=CERTS/f'{name}_p2_eps{epsilon:.1f}_witness{n+1}.npz'
    np.savez_compressed(cert,schema_version=np.array('cfem-augmented-witness-v1'),benchmark=np.array(name),epsilon=np.array(str(epsilon)),witness_n=np.array(n),points=pts,c=c2,cuts=np.asarray(ordered,np.int32),alpha=alpha,mu=np.minimum(np.asarray(res.ineqlin.marginals),0.0),nu_num=np.asarray([str(v.numerator) for v in repair['nu']]),nu_den=np.asarray([str(v.denominator) for v in repair['nu']]),lower_num=np.array(str(lower.numerator)),lower_den=np.array(str(lower.denominator)),upper_num=np.array(str(upper.numerator)),upper_den=np.array(str(upper.denominator)),upper_release=np.array(upath.name),upper_sha=np.array(usha))
    pd.DataFrame(history).to_csv(RESULTS/f'r9_augmented_witness_history_{name}_eps{epsilon:.1f}_n{n}.csv',index=False)
    full=N*(N-1)*K
    return {'benchmark':name,'epsilon':epsilon,'witness_grid':n+1,'augmentation':'checkerboard-cell-centers','witness_points':N,'objective_support_points':len(ids),'outputs':K,'variables':N*K,'initial_rows':initial,'retained_rows':len(ordered),'full_pair_rows':full,'retained_fraction':len(ordered)/full,'iterations':len(history),'exact_lower':float(lower),'exact_upper':float(upper),'relative_gap_pct':float(gap/lower*100),'solve_total_seconds':perf_counter()-start,'certificate':cert.name}

def main():
 ap=argparse.ArgumentParser(); ap.add_argument('--benchmark',action='append',choices=base.NETWORKS); ap.add_argument('--epsilon',type=float,action='append'); ap.add_argument('--n',type=int,default=12)
 a=ap.parse_args(); names=a.benchmark or list(base.NETWORKS); eps=a.epsilon or [0.2,0.8,1.6]
 existing=pd.read_csv(OUT).to_dict('records') if OUT.exists() else []
 keyed={(r['benchmark'],float(r['epsilon']),int(r['witness_grid'])):r for r in existing}
 for name in names:
  for e in eps:
   r=solve_one(name,e,a.n); keyed[(name,e,a.n+1)]=r
 out=pd.DataFrame(keyed.values()).sort_values(['benchmark','epsilon','witness_grid']); out.to_csv(OUT,index=False); print(out.to_string(index=False))
if __name__=='__main__': main()
