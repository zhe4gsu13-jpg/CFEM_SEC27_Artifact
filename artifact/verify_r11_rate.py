#!/usr/bin/env python3
"""Exact optimizer-free replay of the controlled R11 rate study."""
from __future__ import annotations
import hashlib,math
from fractions import Fraction
from pathlib import Path
import numpy as np,pandas as pd
from exact_release_runtime import audit_cones_exact
from export_signed_release import exact_vertices
from run_continuous_dual_city import mesh_edge_structure
from verify_r11_bdm1 import replay as replay_bdm1
from r11_rt1_bernstein import (_bernstein_points,_cost_bernstein_fraction,_div_basis_fraction,_dot_fraction,
 _fraction_point,_global_edge_normal_fraction,_invert_fraction_matrix,_lambda_eval_fraction,_matvec_fraction,
 _psi_x_basis_fraction,_psi_y_basis_fraction,_quadratic_bernstein_from_evals,edge_structure,local_dof_matrix_fraction,sign_vectors)
HERE=Path(__file__).resolve().parent;D=HERE/'certificates'/'r11_rate';R=HERE/'results'
def F(n,d):return Fraction(int(str(n)),int(str(d)))
def vec(n,d):return [F(a,b) for a,b in zip(n,d)]

def replay_upper_rt0(p):
 z=np.load(p,allow_pickle=False);v=np.asarray(z['vertices'],float);t=np.asarray(z['triangles'],np.int64);c=np.asarray(z['cost_nodal'],float);vf=exact_vertices(v)
 eps=Fraction(str(z['epsilon_decimal'].item()));counts=np.asarray(z['probability_counts'],np.int64);Q=int(z['probability_denominator']);audit=audit_cones_exact(vf,t,counts,Q,eps,1)
 upper=F(z['upper_numerator'].item(),z['upper_denominator'].item());lower=F(z['rt0_lower_numerator'].item(),z['rt0_lower_denominator'].item());flux=vec(z['flux_numerator'],z['flux_denominator']);lam=vec(z['lambda_numerator'],z['lambda_denominator'])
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
    sl=cf[int(tri[r])][k]-div-eps*(abs(px)+abs(py))-lam[ti];assert sl>=0;minsl=sl if minsl is None else min(minsl,sl)
 assert sum(A*l for A,l in zip(areas,lam))==lower
 up=Fraction(0)
 for tri,A in zip(t,areas):
  for k in range(K):
   lc=[cf[int(i)][k] for i in tri];lz=[Fraction(int(counts[int(i),k]),Q) for i in tri]
   up+=A*sum(lz[j]*(sum(lc,Fraction(0))+lc[j]) for j in range(3))/12
 assert up==upper
 return {'level':int(z['level']),'triangles':len(t),'upper':upper,'rt0':lower,'audit':audit['audit_ratio_float'],'minsl':minsl or Fraction(0),'sha':hashlib.sha256(p.read_bytes()).hexdigest()}

def replay_rt1(p):
 z=np.load(p,allow_pickle=False);v=np.asarray(z['vertices'],float);t=np.asarray(z['triangles'],np.int64);c=np.asarray(z['cost_nodal'],float);vf=exact_vertices(v);cf=[[Fraction.from_float(float(x)) for x in row] for row in c];eps=Fraction(str(z['epsilon_decimal'].item()));metric=int(z['metric_p']);S=sign_vectors(metric);st=edge_structure(t);K=c.shape[1]
 es=tuple(map(int,z['edge_dof_shape']));edge=np.empty(es,dtype=object);ev=vec(z['edge_dof_numerator'],z['edge_dof_denominator'])
 for q,x in zip(np.ndindex(es),ev):edge[q]=x
 ins=tuple(map(int,z['internal_dof_shape']));internal=np.empty(ins,dtype=object);iv=vec(z['internal_dof_numerator'],z['internal_dof_denominator'])
 for q,x in zip(np.ndindex(ins),iv):internal[q]=x
 ls=tuple(map(int,z['lambda_shape']));lv=vec(z['lambda_numerator'],z['lambda_denominator']);lam=[[lv[3*i+r] for r in range(3)] for i in range(ls[0])]
 coeffs=[];areas=[];minres=None
 for ti,tri in enumerate(t):
  a,b,cc=[vf[int(i)] for i in tri];A=((b[0]-a[0])*(cc[1]-a[1])-(b[1]-a[1])*(cc[0]-a[0]))/2;assert A>0;areas.append(A)
  inv=_invert_fraction_matrix(local_dof_matrix_fraction(vf,tri,st.triangle_edges[ti]));tc=[]
  for k in range(K):
   dofs=[]
   for e in st.triangle_edges[ti]:
    if e in st.edge_index:
     ei=st.edge_index[e];dofs.extend((edge[ei,0,k],edge[ei,1,k]))
    else:dofs.extend((Fraction(0),Fraction(0)))
   dofs.extend((internal[ti,0,k],internal[ti,1,k]));co=_matvec_fraction(inv,dofs);tc.append(co)
   pxv=[];pyv=[];dv=[]
   for r in range(3):
    x,y=vf[int(tri[r])];pxv.append(_dot_fraction(_psi_x_basis_fraction(x,y),co));pyv.append(_dot_fraction(_psi_y_basis_fraction(x,y),co));dv.append(_dot_fraction(_div_basis_fraction(x,y),co))
   for sx,sy in S:
    left=[lam[ti][r]+dv[r]+eps*(sx*pxv[r]+sy*pyv[r]) for r in range(3)]
    for kind,ids in _bernstein_points(tri):
     if kind=='v':lc=left[ids[0]]
     else:
      x,y=_fraction_point(vf,tri,kind,ids);pmx=_dot_fraction(_psi_x_basis_fraction(x,y),co);pmy=_dot_fraction(_psi_y_basis_fraction(x,y),co);dm=_dot_fraction(_div_basis_fraction(x,y),co);lm=_lambda_eval_fraction(lam[ti],kind,ids);mid=lm+dm+eps*(sx*pmx+sy*pmy);lc=_quadratic_bernstein_from_evals(left,mid,kind,ids)
     res=_cost_bernstein_fraction(cf,tri,k,kind,ids)-lc;assert res>=0;minres=res if minres is None else min(minres,res)
  coeffs.append(tc)
 mismatch=Fraction(0)
 for e in st.interior:
  nx,ny=_global_edge_normal_fraction(vf,e);touch=st.touches[e]
  for endpoint in e:
   x,y=vf[endpoint]
   for k in range(K):
    vals=[]
    for ti in touch:
     co=coeffs[ti][k];vals.append(nx*_dot_fraction(_psi_x_basis_fraction(x,y),co)+ny*_dot_fraction(_psi_y_basis_fraction(x,y),co))
    mismatch=max(mismatch,abs(vals[0]-vals[1]))
 assert mismatch==0
 lower=sum(areas[i]*sum(lam[i],Fraction(0))/3 for i in range(len(t)));claimed=F(z['lower_numerator'].item(),z['lower_denominator'].item());assert lower==claimed
 return {'lower':lower,'minres':minres or Fraction(0),'sha':hashlib.sha256(p.read_bytes()).hexdigest()}

def main():
 rows=[];prev={}
 for level in range(3):
  a=replay_upper_rt0(D/f'controlled_square_red{level}_upper_rt0_v1.npz');b=replay_bdm1(D/f'controlled_square_red{level}_bdm1_v1.npz');r=replay_rt1(D/f'controlled_square_red{level}_rt1_bernstein_v1.npz')
  U=float(a['upper']);width={'rt0':U-float(a['rt0']),'bdm1':U-float(b['exact_lower']),'rt1':U-float(r['lower'])}
  row={'level':level,'triangles':a['triangles'],'exact_upper':U,'exact_rt0_lower':float(a['rt0']),'exact_bdm1_lower':float(b['exact_lower']),'exact_rt1_lower':float(r['lower']),**{k+'_width':v for k,v in width.items()},'rt0_order':math.nan if not prev else math.log(prev['rt0']/width['rt0'],2),'bdm1_order':math.nan if not prev else math.log(prev['bdm1']/width['bdm1'],2),'rt1_order':math.nan if not prev else math.log(prev['rt1']/width['rt1'],2),'status':'PASS'};rows.append(row);prev=width
 pd.DataFrame(rows).to_csv(R/'r11_rate_verification.csv',index=False);print(pd.DataFrame(rows).to_string(index=False));print('PASS: controlled rate hierarchy')
if __name__=='__main__':main()
