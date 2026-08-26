#!/usr/bin/env python3
"""Independent exact replay of every R10 decoupled RT0 lower certificate."""
from __future__ import annotations
import hashlib,json
from fractions import Fraction
from pathlib import Path
import numpy as np,pandas as pd
from export_signed_release import exact_vertices
from run_continuous_dual_city import mesh_edge_structure
ROOT=Path(__file__).resolve().parent; CERTDIR=ROOT/'certificates'/'r10_decoupled_dual'; OUT=ROOT/'results'/'r10_continuous_hierarchy_verification.csv'

def fs(n,d):return [Fraction(int(a),int(b)) for a,b in zip(np.asarray(n).ravel(),np.asarray(d).ravel())]
def scalar(d,n):return Fraction(int(np.asarray(d[n+'_numerator']).item()),int(np.asarray(d[n+'_denominator']).item()))

def verify(path):
 with np.load(path,allow_pickle=False) as d:
  city=str(d['city'].item());level=int(d['level']);eps=Fraction(str(d['epsilon_decimal'].item()));v=np.asarray(d['vertices']);t=np.asarray(d['triangles'],dtype=np.int64);c=np.asarray(d['cost_nodal']);stored_edges=np.asarray(d['interior_edges'],dtype=np.int64);flux=fs(d['flux_numerator'],d['flux_denominator']);lam=fs(d['lambda_numerator'],d['lambda_denominator']);stored=scalar(d,'lower')
 vf=exact_vertices(v);interior,boundary,local=mesh_edge_structure(t);interior=np.asarray(interior,dtype=np.int64)
 if not np.array_equal(interior,stored_edges):raise AssertionError(f'{path}: interior edges changed')
 K=c.shape[1]
 if len(flux)!=len(interior)*K or len(lam)!=len(t):raise AssertionError('dimension mismatch')
 cf=[[Fraction.from_float(float(x)) for x in row] for row in c];total=Fraction(0);minslack=None
 for ti,tri in enumerate(t):
  a,b,cc=[vf[int(i)] for i in tri];A=((b[0]-a[0])*(cc[1]-a[1])-(b[1]-a[1])*(cc[0]-a[0]))/2
  if A<=0:raise AssertionError('orientation')
  total+=A*lam[ti]
  for k in range(K):
   lf=[]
   for lv in range(3):
    ei,sg=local[ti][lv];lf.append(Fraction(0) if ei<0 else sg*flux[ei*K+k])
   div=sum(lf,Fraction(0))/A
   for r in range(3):
    x=vf[int(tri[r])];px=Fraction(0);py=Fraction(0)
    for lv in range(3):
     vi=vf[int(tri[lv])];sc=lf[lv]/(2*A);px+=sc*(x[0]-vi[0]);py+=sc*(x[1]-vi[1])
    candidate=cf[int(tri[r])][k]-div-eps*(abs(px)+abs(py));slack=candidate-lam[ti]
    if slack<0:raise AssertionError(f'{path}: dual cone violation')
    minslack=slack if minslack is None else min(minslack,slack)
 if total!=stored:raise AssertionError(f'{path}: objective mismatch')
 return {'certificate':str(path.relative_to(ROOT)),'sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'city':city,'level':level,'triangles':len(t),'interior_edges':len(interior),'exact_lower':float(stored),'minimum_exact_slack':float(minslack or 0),'status':'exact RT0 lower valid'}

def main():
 rows=[verify(p) for p in sorted(CERTDIR.glob('*.npz'))]
 base=pd.read_csv(ROOT/'results'/'r9_continuous_dual_verification.csv').groupby('city')['exact_upper'].min()
 adap=pd.read_csv(ROOT/'results'/'r9_continuous_dual_adaptive.csv').groupby('city')['exact_p1_upper'].min()
 upp=pd.concat([base.rename('base'),adap.rename('adaptive')],axis=1).min(axis=1).to_dict()
 for r in rows:
  if r['exact_lower']>upp[r['city']]+1e-10:raise AssertionError('lower exceeds best independent upper')
  r['best_exact_upper']=upp[r['city']];r['gap_pct_upper']=100*(upp[r['city']]-r['exact_lower'])/upp[r['city']]
 for city in sorted({r['city'] for r in rows}):
  rr=sorted((r for r in rows if r['city']==city),key=lambda x:x['level'])
  if any(b['exact_lower']+1e-10<a['exact_lower'] for a,b in zip(rr,rr[1:])):raise AssertionError(f'{city}: lower hierarchy not monotone')
 pd.DataFrame(rows).to_csv(OUT,index=False);print(json.dumps({'certificates':len(rows),'cities':sorted({r['city'] for r in rows}),'deepest':{c:max((r for r in rows if r['city']==c),key=lambda x:x['level']) for c in sorted({r['city'] for r in rows})},'status':'all exact decoupled lower certificates replayed'},indent=2,sort_keys=True))
if __name__=='__main__':main()
