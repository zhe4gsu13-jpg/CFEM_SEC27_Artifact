#!/usr/bin/env python3
"""Optimizer-free exact replay of R11 Euclidean P1/RT0 certificates."""
from __future__ import annotations
import hashlib
from fractions import Fraction
from pathlib import Path
import numpy as np,pandas as pd
from exact_release_runtime import audit_cones_exact
from export_signed_release import exact_vertices
from r11_rt0_l2 import sqrt_upper
from run_continuous_dual_city import mesh_edge_structure
HERE=Path(__file__).resolve().parent; CERTS=HERE/'certificates'/'r11_l2'; RESULTS=HERE/'results'
def fr(ns,ds):return [Fraction(int(str(n)),int(str(d))) for n,d in zip(ns,ds)]
def one(p):
 z=np.load(p,allow_pickle=False);v=np.asarray(z['vertices'],float);t=np.asarray(z['triangles'],np.int64);c=np.asarray(z['cost_nodal'],float)
 eps=Fraction(str(z['epsilon_decimal'].item()));counts=np.asarray(z['probability_counts'],np.int64);Q=int(z['probability_denominator'])
 upper=Fraction(int(z['upper_numerator'].item()),int(z['upper_denominator'].item()));lower=Fraction(int(z['lower_numerator'].item()),int(z['lower_denominator'].item()))
 flux=fr(z['flux_numerator'],z['flux_denominator']);lam=fr(z['lambda_numerator'],z['lambda_denominator']);vf=exact_vertices(v);audit=audit_cones_exact(vf,t,counts,Q,eps,2)
 interior,boundary,local=mesh_edge_structure(t);K=c.shape[1];cf=[[Fraction.from_float(float(x)) for x in row] for row in c];areas=[];minsl=None
 for ti,tri in enumerate(t):
  a,b,cc=[vf[int(i)] for i in tri];A=((b[0]-a[0])*(cc[1]-a[1])-(b[1]-a[1])*(cc[0]-a[0]))/2;assert A>0;areas.append(A)
  for k in range(K):
   lf=[]
   for lv in range(3):
    ei,sg=local[ti][lv];lf.append(Fraction(0) if ei<0 else sg*flux[ei*K+k])
   div=sum(lf,Fraction(0))/A
   for r in range(3):
    x=vf[int(tri[r])];px=py=Fraction(0)
    for lv in range(3):
     vi=vf[int(tri[lv])];sc=lf[lv]/(2*A);px+=sc*(x[0]-vi[0]);py+=sc*(x[1]-vi[1])
    sl=cf[int(tri[r])][k]-div-eps*sqrt_upper(px*px+py*py)-lam[ti];assert sl>=0;minsl=sl if minsl is None else min(minsl,sl)
 assert sum(A*l for A,l in zip(areas,lam))==lower
 up=Fraction(0)
 for tri,A in zip(t,areas):
  for k in range(K):
   lc=[cf[int(i)][k] for i in tri];lz=[Fraction(int(counts[int(i),k]),Q) for i in tri]
   up+=A*sum(lz[j]*(sum(lc,Fraction(0))+lc[j]) for j in range(3))/12
 assert up==upper and lower<=upper
 return {'certificate':str(p.relative_to(HERE)),'sha256':hashlib.sha256(p.read_bytes()).hexdigest(),'city':str(z['city'].item()),'level':int(z['level']),'triangles':len(t),'exact_lower':float(lower),'exact_upper':float(upper),'audit_ratio':audit['audit_ratio_float'],'minimum_slack':float(minsl or 0),'status':'PASS'}
def main():
 rows=[one(p) for p in sorted(CERTS.glob('*.npz'))];assert len(rows)==6
 pd.DataFrame(rows).to_csv(RESULTS/'r11_l2_verification.csv',index=False);print(pd.DataFrame(rows).to_string(index=False));print('PASS: 6 Euclidean certificates')
if __name__=='__main__':main()
