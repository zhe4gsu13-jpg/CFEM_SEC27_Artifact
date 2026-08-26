#!/usr/bin/env python3
"""Exact replay of p=infinity primal and RT0 dual certificates."""
from __future__ import annotations
import hashlib,json
from fractions import Fraction
from pathlib import Path
import numpy as np,pandas as pd
from exact_release_runtime import audit_cones_exact
from export_signed_release import exact_vertices
from run_continuous_dual_city import mesh_edge_structure
ROOT=Path(__file__).resolve().parent;DIR=ROOT/'certificates'/'r10_norm_breadth';OUT=ROOT/'results'/'r10_norm_breadth_verification.csv'
def fs(n,d):return [Fraction(int(a),int(b)) for a,b in zip(np.asarray(n).ravel(),np.asarray(d).ravel())]
def sc(d,n):return Fraction(int(d[n+'_numerator'].item()),int(d[n+'_denominator'].item()))
def verify(path):
 with np.load(path,allow_pickle=False) as d:
  city=str(d['city'].item());level=int(d['level']);eps=Fraction(str(d['epsilon_decimal'].item()));v=np.asarray(d['vertices']);t=np.asarray(d['triangles'],dtype=np.int64);c=np.asarray(d['cost_nodal']);edges=np.asarray(d['interior_edges']);flux=fs(d['flux_numerator'],d['flux_denominator']);lam=fs(d['lambda_numerator'],d['lambda_denominator']);lower=sc(d,'lower');upper=sc(d,'upper');counts=np.asarray(d['probability_counts'],dtype=np.int64);den=int(d['probability_denominator'])
 vf=exact_vertices(v);audit=audit_cones_exact(vf,t,counts,den,eps,0);interior,boundary,local=mesh_edge_structure(t)
 if not np.array_equal(np.asarray(interior),edges):raise AssertionError('edge mismatch')
 K=c.shape[1];cf=[[Fraction.from_float(float(x)) for x in row] for row in c];lo=Fraction(0);up=Fraction(0);minslack=None
 for ti,tri in enumerate(t):
  a,b,cc=[vf[int(i)] for i in tri];A=((b[0]-a[0])*(cc[1]-a[1])-(b[1]-a[1])*(cc[0]-a[0]))/2;lo+=A*lam[ti]
  for k in range(K):
   lf=[]
   for lv in range(3):ei,sg=local[ti][lv];lf.append(Fraction(0) if ei<0 else sg*flux[ei*K+k])
   div=sum(lf,Fraction(0))/A
   for r in range(3):
    x=vf[int(tri[r])];px=py=Fraction(0)
    for lv in range(3):vi=vf[int(tri[lv])];scale=lf[lv]/(2*A);px+=scale*(x[0]-vi[0]);py+=scale*(x[1]-vi[1])
    slack=cf[int(tri[r])][k]-div-eps*max(abs(px),abs(py))-lam[ti]
    if slack<0:raise AssertionError('dual violation')
    minslack=slack if minslack is None else min(minslack,slack)
   lc=[cf[int(i)][k] for i in tri];lz=[Fraction(int(counts[int(i),k]),den) for i in tri];up+=A*sum(lz[j]*(sum(lc,Fraction(0))+lc[j]) for j in range(3))/12
 if lo!=lower or up!=upper or lower>upper:raise AssertionError('objective mismatch/order')
 return {'certificate':str(path.relative_to(ROOT)),'sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'city':city,'level':level,'triangles':len(t),'exact_lower':float(lower),'exact_upper':float(upper),'gap_pct_upper':100*float(upper-lower)/float(upper),'exact_primal_audit_ratio':audit['audit_ratio_float'],'minimum_exact_dual_slack':float(minslack or 0),'status':'p-infinity primal/dual exact'}
def main():
 rows=[verify(p) for p in sorted(DIR.glob('*.npz'))]
 for city in sorted({r['city'] for r in rows}):
  rr=sorted((r for r in rows if r['city']==city),key=lambda x:x['level'])
  if rr[1]['exact_lower']+1e-10<rr[0]['exact_lower'] or rr[1]['exact_upper']>rr[0]['exact_upper']+1e-10:raise AssertionError('nonmonotone')
 pd.DataFrame(rows).to_csv(OUT,index=False);print(json.dumps({'certificates':len(rows),'status':'all p-infinity exact certificates replayed'},indent=2))
if __name__=='__main__':main()
