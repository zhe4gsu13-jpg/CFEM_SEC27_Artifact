#!/usr/bin/env python3
"""End-to-end certificate including prior and output-alphabet discretization.

X=Y=[0,1]^2 with l1 privacy and l1 task loss.  The objective prior nu is
uniform on 64 dyadic cell centers.  A declared deployment prior mu moves 5%
of each mass unit to a neighboring center, giving the explicit coupling bound
W1(mu,nu)<=1/160.  Output grids are exact l1 delta-nets.  The witness LP has
all ordered pairs and its HiGHS dual is repaired to an exact Fraction dual.
The P1 upper is quantized and exact-cone audited before its exact objective is
computed.
"""
from __future__ import annotations
import json, math, os
from fractions import Fraction
from pathlib import Path
from time import perf_counter
os.environ.setdefault('OMP_NUM_THREADS','1'); os.environ.setdefault('OPENBLAS_NUM_THREADS','1'); os.environ.setdefault('MKL_NUM_THREADS','1')
import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.optimize import linprog
from export_signed_release import quantize_with_privacy_margin, exact_vertices
from run_global_witness_certificates import outward_alpha, exact_dual_repair
from exact_release_runtime import audit_cones_exact
ROOT=Path(__file__).resolve().parent; RESULTS=ROOT/'results'; CERTS=ROOT/'certificates'/'end_to_end'; CERTS.mkdir(parents=True,exist_ok=True)
EPS=0.8; EPSF=Fraction(4,5); MESH_N=4; SUPPORT_N=8; DESIGN=1e-4

def grid_mesh(n):
    vv=np.asarray([(Fraction(i,n),Fraction(j,n)) for j in range(n+1) for i in range(n+1)],dtype=object)
    vf=np.asarray([[float(x),float(y)] for x,y in vv],float); tri=[]
    idx=lambda i,j:j*(n+1)+i
    for j in range(n):
        for i in range(n):
            a,b,c,d=idx(i,j),idx(i+1,j),idx(i,j+1),idx(i+1,j+1); tri += [(a,b,d),(a,d,c)]
    return vf,np.asarray(tri,np.int64)

def grads(v,t):
    out=[]
    for tri in t:
        x=v[tri]; A=np.column_stack((x[1]-x[0],x[2]-x[0])); out.append(np.linalg.inv(A).T@np.column_stack((-np.ones(2),np.eye(2))))
    return np.asarray(out)

def basis(points,n):
    u=points*n; ix=np.minimum(np.floor(u[:,0]).astype(int),n-1); iy=np.minimum(np.floor(u[:,1]).astype(int),n-1); tx=u[:,0]-ix; ty=u[:,1]-iy
    idx=lambda x,y:y*(n+1)+x; a=idx(ix,iy); b=idx(ix+1,iy); c=idx(ix,iy+1); d=idx(ix+1,iy+1); lower=ty<=tx
    ids=np.empty((len(points),3),int); w=np.empty((len(points),3),float)
    ids[lower]=np.column_stack((a[lower],b[lower],d[lower])); w[lower]=np.column_stack((1-tx[lower],tx[lower]-ty[lower],ty[lower]))
    ids[~lower]=np.column_stack((a[~lower],d[~lower],c[~lower])); w[~lower]=np.column_stack((1-ty[~lower],tx[~lower],ty[~lower]-tx[~lower]))
    return ids,w

def normmat(n,k):
    rows=np.repeat(np.arange(n),k); cols=np.arange(n*k); return sp.csr_matrix((np.ones(n*k),(rows,cols)),shape=(n,n*k))

def cfem_rows(v,t,g,k):
    rows=[]; cols=[]; data=[]; r=0; eps=EPS*(1-DESIGN)
    for ti,tri in enumerate(t):
        for out in range(k):
            for dim in range(2):
                for sign in (-1,1):
                    for m in range(3):
                        for a,vi in enumerate(tri):
                            val=sign*g[ti,dim,a]-(eps if a==m else 0)
                            if val: rows.append(r); cols.append(int(vi)*k+out); data.append(val)
                        r+=1
    return sp.csr_matrix((data,(rows,cols)),shape=(r,len(v)*k))

def all_pair_rows(alpha,n,k):
    m=n*(n-1)*k; rows=np.repeat(np.arange(m,dtype=np.int32),2); cols=np.empty(2*m,np.int32); data=np.empty(2*m,float); ordered=[]; p=r=0
    for i in range(n):
        for j in range(n):
            if i==j: continue
            for out in range(k):
                cols[p:p+2]=(i*k+out,j*k+out); data[p:p+2]=(1,-alpha[i,j]); p+=2; ordered.append((i,j,out)); r+=1
    return sp.csr_matrix((data,(rows,cols)),shape=(m,n*k)),ordered

def exact_basis_point(x:Fraction,y:Fraction,n:int):
    ux=x*n; uy=y*n; ix=min(ux.numerator//ux.denominator,n-1); iy=min(uy.numerator//uy.denominator,n-1); tx=ux-ix; ty=uy-iy; idx=lambda i,j:j*(n+1)+i
    a,b,c,d=idx(ix,iy),idx(ix+1,iy),idx(ix,iy+1),idx(ix+1,iy+1)
    return ((a,b,d),(1-tx,tx-ty,ty)) if ty<=tx else ((a,d,c),(1-ty,tx,ty-tx))

def run(m):
    support_frac=[(Fraction(2*i+1,2*SUPPORT_N),Fraction(2*j+1,2*SUPPORT_N)) for j in range(SUPPORT_N) for i in range(SUPPORT_N)]
    support=np.asarray([[float(x),float(y)] for x,y in support_frac]); outputs_frac=[(Fraction(i,m),Fraction(j,m)) for j in range(m+1) for i in range(m+1)]; outputs=np.asarray([[float(x),float(y)] for x,y in outputs_frac]); n=len(support); k=len(outputs)
    loss=np.sum(np.abs(support[:,None]-outputs[None]),axis=2)
    # Exact dyadic hotspot prior: lower-left 4x4 cells have weight 5, the
    # remaining 48 cells weight 1; total weight is exactly 128.
    prior_weight=np.ones(n,dtype=np.int64)
    for idx,(x,y) in enumerate(support_frac):
        if x < Fraction(1,2) and y < Fraction(1,2): prior_weight[idx]=5
    assert int(prior_weight.sum())==128
    # Explicit deployment prior mu: retain 19/20 of each nu mass and move
    # 1/20 horizontally to the adjacent center (left at the right boundary).
    # Every moved unit travels exactly 1/8, so this archived coupling has
    # total l1 cost (1/20)(1/8)=1/160.
    neighbor=np.empty(n,dtype=np.int64)
    for idx in range(n):
        i=idx % SUPPORT_N
        neighbor[idx]=idx+1 if i<SUPPORT_N-1 else idx-1
    mu_numerator=19*prior_weight.copy()
    for idx in range(n): mu_numerator[neighbor[idx]] += prior_weight[idx]
    mu_denominator=128*20
    assert int(mu_numerator.sum())==mu_denominator
    coupling_move_numerator=prior_weight.copy()
    coupling_denominator=mu_denominator
    c_w=(loss*prior_weight[:,None]/128.0).astype(float)
    v,t=grid_mesh(MESH_N); g=grads(v,t); ids,w=basis(support,MESH_N); cmesh=np.zeros((len(v),k))
    for a in range(3): np.add.at(cmesh,ids[:,a],w[:,a,None]*c_w)
    aub=cfem_rows(v,t,g,k); aeq=normmat(len(v),k); start=perf_counter(); res=linprog(cmesh.ravel(),A_ub=aub,b_ub=np.zeros(aub.shape[0]),A_eq=aeq,b_eq=np.ones(len(v)),bounds=(0,None),method='highs-ds',options={'presolve':True,'primal_feasibility_tolerance':1e-9,'dual_feasibility_tolerance':1e-9}); cfem_s=perf_counter()-start
    if not res.success: raise RuntimeError(res.message)
    z=res.x.reshape(len(v),k); z[np.abs(z)<1e-12]=0; z/=z.sum(axis=1,keepdims=True)
    Q=k*(1<<46); counts,margin,audit=quantize_with_privacy_margin(z,v,t,EPSF,1,Q,1e-12)
    upper=Fraction(0)
    for i,(x,y) in enumerate(support_frac):
        tri,bw=exact_basis_point(x,y,MESH_N)
        for out in range(k):
            num=sum(bw[a]*int(counts[tri[a],out]) for a in range(3)); prob=num/Q; upper += Fraction.from_float(float(c_w[i,out]))*prob
    alpha=outward_alpha(support,1,EPS); waub,ordered=all_pair_rows(alpha,n,k); start=perf_counter(); wr=linprog(c_w.ravel(),A_ub=waub,b_ub=np.zeros(waub.shape[0]),A_eq=normmat(n,k),b_eq=np.ones(n),bounds=(0,None),method='highs-ds',options={'presolve':True,'primal_feasibility_tolerance':1e-9,'dual_feasibility_tolerance':1e-9}); ws=perf_counter()-start
    if not wr.success: raise RuntimeError(wr.message)
    repair=exact_dual_repair(c_w.ravel(),ordered,alpha,wr.ineqlin.marginals,wr.eqlin.marginals,n,k); lower=repair['lower']
    delta=Fraction(1,m); W=Fraction(1,160); H=Fraction(1); G=Fraction(1); B=Fraction(2); C=G+B*EPSF
    continuous_lower=lower-C*W-H*delta; population_upper=upper+C*W; excess=population_upper-continuous_lower
    cert=CERTS/f'square_m{m}_end_to_end_v1.npz'
    np.savez_compressed(
        cert,
        schema_version=np.array('cfem-end-to-end-certificate-v2'),
        m=np.asarray(m), metric_p=np.asarray(1, dtype=np.int64),
        epsilon=np.array('4/5'), w1_upper=np.array('1/160'),
        output_cover_radius=np.array(f'{delta.numerator}/{delta.denominator}'),
        input_lipschitz_G=np.array('1'), loss_bound_B=np.array('2'),
        output_lipschitz_H=np.array('1'), transfer_constant_C=np.array('13/5'),
        support_coords=support, prior_weight=prior_weight,
        prior_weight_denominator=np.asarray(128, dtype=np.int64),
        deployment_prior_numerator=mu_numerator,
        deployment_prior_denominator=np.asarray(mu_denominator, dtype=np.int64),
        coupling_destination=neighbor,
        coupling_move_numerator=coupling_move_numerator,
        coupling_denominator=np.asarray(coupling_denominator, dtype=np.int64),
        output_coords=outputs, objective_coefficients=c_w,
        cuts=np.asarray(ordered, dtype=np.int32), alpha=alpha,
        dual_mu=repair['mu_float'],
        dual_nu_numerator=np.asarray([str(vv.numerator) for vv in repair['nu']]),
        dual_nu_denominator=np.asarray([str(vv.denominator) for vv in repair['nu']]),
        minimum_reduced_cost_numerator=np.array(str(repair['min_reduced'].numerator)),
        minimum_reduced_cost_denominator=np.array(str(repair['min_reduced'].denominator)),
        lower_num=np.array(str(lower.numerator)), lower_den=np.array(str(lower.denominator)),
        upper_num=np.array(str(upper.numerator)), upper_den=np.array(str(upper.denominator)),
        continuous_lower_num=np.array(str(continuous_lower.numerator)),
        continuous_lower_den=np.array(str(continuous_lower.denominator)),
        population_upper_num=np.array(str(population_upper.numerator)),
        population_upper_den=np.array(str(population_upper.denominator)),
        excess_num=np.array(str(excess.numerator)), excess_den=np.array(str(excess.denominator)),
        counts=counts, count_denominator=np.asarray(Q, dtype=np.int64),
        vertices=v, triangles=t, mesh_n=np.asarray(MESH_N, dtype=np.int64),
    )
    row={'output_grid_m':m,'outputs':k,'input_witnesses':n,'mesh_vertices':len(v),'mesh_triangles':len(t),'cfem_variables':len(v)*k,'cfem_inequalities':aub.shape[0],'witness_inequalities':waub.shape[0],'epsilon':EPS,'exact_audit_ratio':audit['audit_ratio_float'],'quantization_margin':margin,'finite_alphabet_exact_lower':float(lower),'finite_alphabet_exact_upper':float(upper),'finite_alphabet_gap':float(upper-lower),'output_cover_radius_delta':float(delta),'prior_w1_upper':float(W),'prior_transfer_each_side':float(C*W),'continuous_output_population_lower':float(continuous_lower),'deployed_population_upper':float(population_upper),'end_to_end_excess_bound':float(excess),'cfem_solve_seconds':cfem_s,'witness_solve_seconds':ws,'certificate_file':str(cert.relative_to(ROOT))}
    print(json.dumps(row,sort_keys=True),flush=True); return row

def main():
    rows=[run(m) for m in (2,4)]; pd.DataFrame(rows).to_csv(RESULTS/'r9_end_to_end_certificate.csv',index=False); print(pd.DataFrame(rows).to_string(index=False))
if __name__=='__main__': main()
