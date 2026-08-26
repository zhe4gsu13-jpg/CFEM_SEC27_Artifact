#!/usr/bin/env python3
"""Exact continuous certificates for an additional metric norm (p=infinity).

For p=infinity, the relative cone uses the l1 gradient norm and the continuous
dual uses the l-infinity flux norm.  Both are polyhedral in 2D, so the P1
upper and P0/RT0 lower remain LPs and admit exact rational replay.
"""
from __future__ import annotations
import argparse,json,math
from fractions import Fraction
from pathlib import Path
from time import perf_counter
import numpy as np,pandas as pd,scipy.sparse as sp
from scipy.optimize import linprog
from exact_release_runtime import audit_cones_exact,validate_mesh_exact
from export_signed_release import exact_vertices,quantize_with_privacy_margin,boundary_loop_from_triangles
from run_city_intrinsic_adaptive import CITY_SPECS,gradients,triangle_areas
from run_continuous_dual_city import (build_continuous_benchmark,red_refine,
    continuous_objective_coefficients,normalization_matrix,mesh_edge_structure,DENOMINATOR,_integral_p1)
HERE=Path(__file__).resolve().parent; RESULTS=HERE/'results'; CERTS=HERE/'certificates'/'r10_norm_breadth'; CERTS.mkdir(parents=True,exist_ok=True)
EPS=0.8

def solve_primal_inf(v,t,c,eps):
 coeff=continuous_objective_coefficients(v,t,c); nv,k=coeff.shape; g=gradients(v,t)
 rows=[];cols=[];data=[];rhs=[]
 for ti,tri in enumerate(t):
  for out in range(k):
   for sx,sy in ((-1,-1),(-1,1),(1,-1),(1,1)):
    for r in range(3):
     row=len(rhs)
     for a,vi in enumerate(tri):
      val=sx*g[ti,0,a]+sy*g[ti,1,a]-(eps*(1-1e-4) if a==r else 0.0)
      if abs(val)>1e-15: rows.append(row);cols.append(int(vi)*k+out);data.append(val)
     rhs.append(0.0)
 aub=sp.csr_matrix((data,(rows,cols)),shape=(len(rhs),nv*k)); aeq=normalization_matrix(nv,k)
 st=perf_counter(); res=linprog(coeff.ravel(),A_ub=aub,b_ub=np.asarray(rhs),A_eq=aeq,b_eq=np.ones(nv),bounds=(0,None),method='highs',options={'presolve':True,'primal_feasibility_tolerance':1e-9,'dual_feasibility_tolerance':1e-9})
 if not res.success: raise RuntimeError(res.message)
 z=res.x.reshape(nv,k); z[np.abs(z)<1e-12]=0; z/=z.sum(axis=1,keepdims=True)
 return z,float(np.sum(coeff*z)),perf_counter()-st,aub.shape[0]

def solve_dual_inf(v,t,c,eps):
 T=len(t); K=c.shape[1]; interior,boundary,local=mesh_edge_structure(t); E=len(interior); nf=E*K; nvar=nf+T; areas=triangle_areas(v,t)
 obj=np.zeros(nvar);obj[nf:]=-areas; rows=[];cols=[];data=[];rhs=[]
 def fv(e,k):return e*K+k
 for ti,tri in enumerate(t):
  A=float(areas[ti])
  for k in range(K):
   div={}
   for lv in range(3):
    ei,sg=local[ti][lv]
    if ei>=0: div[fv(ei,k)]=div.get(fv(ei,k),0)+sg/A
   for r in range(3):
    psi=[{},{}]; x=v[int(tri[r])]
    for lv in range(3):
     ei,sg=local[ti][lv]
     if ei<0:continue
     vec=(x-v[int(tri[lv])])/(2*A); idx=fv(ei,k)
     psi[0][idx]=psi[0].get(idx,0)+sg*float(vec[0]);psi[1][idx]=psi[1].get(idx,0)+sg*float(vec[1])
    for dim,sign in ((0,-1),(0,1),(1,-1),(1,1)):
     d=dict(div);d[nf+ti]=1.0
     for idx,val in psi[dim].items():d[idx]=d.get(idx,0)+eps*sign*val
     row=len(rhs)
     for idx,val in d.items():
      if abs(val)>1e-15:rows.append(row);cols.append(idx);data.append(val)
     rhs.append(float(c[int(tri[r]),k]))
 aub=sp.csr_matrix((data,(rows,cols)),shape=(len(rhs),nvar));st=perf_counter();res=linprog(obj,A_ub=aub,b_ub=np.asarray(rhs),bounds=[(None,None)]*nvar,method='highs',options={'presolve':True,'primal_feasibility_tolerance':1e-9,'dual_feasibility_tolerance':1e-9})
 if not res.success:raise RuntimeError(res.message)
 vf=exact_vertices(v); ef=Fraction(str(eps)); flux=[Fraction.from_float(float(x)) for x in res.x[:nf]]; cf=[[Fraction.from_float(float(x)) for x in row] for row in c]; lamb=[]; af=[]
 for ti,tri in enumerate(t):
  a,b,cc=[vf[int(i)] for i in tri];A=((b[0]-a[0])*(cc[1]-a[1])-(b[1]-a[1])*(cc[0]-a[0]))/2;af.append(A); cand=[]
  for k in range(K):
   lf=[]
   for lv in range(3):
    ei,sg=local[ti][lv];lf.append(Fraction(0) if ei<0 else sg*flux[fv(ei,k)])
   div=sum(lf,Fraction(0))/A
   for r in range(3):
    x=vf[int(tri[r])];px=py=Fraction(0)
    for lv in range(3):
     vi=vf[int(tri[lv])];sc=lf[lv]/(2*A);px+=sc*(x[0]-vi[0]);py+=sc*(x[1]-vi[1])
    cand.append(cf[int(tri[r])][k]-div-ef*max(abs(px),abs(py)))
  lamb.append(min(cand))
 lower=sum((A*l for A,l in zip(af,lamb)),Fraction(0))
 return {'lower':lower,'flux':flux,'lambda':lamb,'interior':interior,'boundary':boundary,'seconds':perf_counter()-st,'variables':nvar,'inequalities':len(rhs)}

def exact_upper_inf(v,t,c,z,eps):
 counts,margin,audit=quantize_with_privacy_margin(z,v,t,Fraction(str(eps)),0,DENOMINATOR)
 vf=exact_vertices(v);validate_mesh_exact(vf,t,boundary_loop_from_triangles(v,t));audit_cones_exact(vf,t,counts,DENOMINATOR,Fraction(str(eps)),0)
 cf=[[Fraction.from_float(float(x)) for x in row] for row in c];total=Fraction(0)
 for tri in t:
  a,b,cc=[vf[int(i)] for i in tri];A=((b[0]-a[0])*(cc[1]-a[1])-(b[1]-a[1])*(cc[0]-a[0]))/2
  for k in range(c.shape[1]):
   lc=[cf[int(i)][k] for i in tri];lz=[Fraction(int(counts[int(i),k]),DENOMINATOR) for i in tri]
   total+=A*sum(lz[j]*(sum(lc,Fraction(0))+lc[j]) for j in range(3))/12
 return total,counts,margin,audit

def run(city,levels):
 b=build_continuous_benchmark(city,8);v,t,c,r=b.vertices,b.triangles,b.cost_nodal,b.prior_nodal;rows=[]
 for level in range(levels+1):
  print(f'[pinf] {city} level={level} T={len(t)}',flush=True);z,fo,ps,pi=solve_primal_inf(v,t,c,EPS);d=solve_dual_inf(v,t,c,EPS);u,counts,margin,audit=exact_upper_inf(v,t,c,z,EPS)
  if d['lower']>u:raise AssertionError('lower>upper')
  path=CERTS/f'{city}_K8_eps0.8_pinf_red{level}_v1.npz';np.savez_compressed(path,schema_version=np.array('cfem-r10-pinf-certificate-v1'),city=np.array(city),level=np.array(level),metric_p=np.array(0),epsilon_decimal=np.array('0.8'),vertices=v,triangles=t,cost_nodal=c,interior_edges=np.asarray(d['interior']),flux_numerator=np.asarray([str(x.numerator) for x in d['flux']]),flux_denominator=np.asarray([str(x.denominator) for x in d['flux']]),lambda_numerator=np.asarray([str(x.numerator) for x in d['lambda']]),lambda_denominator=np.asarray([str(x.denominator) for x in d['lambda']]),lower_numerator=np.array(str(d['lower'].numerator)),lower_denominator=np.array(str(d['lower'].denominator)),upper_numerator=np.array(str(u.numerator)),upper_denominator=np.array(str(u.denominator)),probability_counts=counts,probability_denominator=np.array(DENOMINATOR))
  row={'city':city,'metric_p':'infinity','level':level,'vertices':len(v),'triangles':len(t),'outputs':8,'epsilon':EPS,'exact_lower':float(d['lower']),'exact_upper':float(u),'gap_pct_upper':100*float(u-d['lower'])/float(u),'primal_seconds':ps,'dual_seconds':d['seconds'],'certificate_file':str(path.relative_to(HERE))};rows.append(row);print(json.dumps(row,sort_keys=True),flush=True)
  if level<levels:v,t,c,r=red_refine(v,t,c,r)
 return rows

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--city',choices=tuple(CITY_SPECS)+('all',),default='all');ap.add_argument('--levels',type=int,default=1,choices=(0,1));a=ap.parse_args();cities=tuple(CITY_SPECS) if a.city=='all' else (a.city,);rows=[]
 for city in cities:rows+=run(city,a.levels)
 pd.DataFrame(rows).to_csv(RESULTS/'r10_norm_breadth.csv',index=False)
if __name__=='__main__':main()
