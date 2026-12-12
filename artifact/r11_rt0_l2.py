#!/usr/bin/env python3
"""Exact-repaired RT0 lower candidates for Euclidean (p=2) input privacy."""
from __future__ import annotations
import math
from fractions import Fraction
from time import perf_counter
import numpy as np
from export_signed_release import exact_vertices
from run_city_intrinsic_adaptive import triangle_areas
from run_continuous_dual_city import mesh_edge_structure

SQRT_DEN=1<<80

def sqrt_upper(x:Fraction,den:int=SQRT_DEN)->Fraction:
    if x<0: raise ValueError
    if x==0:return Fraction(0)
    target=x.numerator*den*den; q=math.isqrt(target//x.denominator)
    while q*q*x.denominator<target:q+=1
    while q and (q-1)*(q-1)*x.denominator>=target:q-=1
    return Fraction(q,den)

def exact_repair(vertices,triangles,cost,epsilon,flux_float,interior,boundary,local_flux):
    K=cost.shape[1]; E=len(interior); vf=exact_vertices(vertices); eps=Fraction(str(epsilon))
    flux=[Fraction.from_float(float(x)) for x in np.asarray(flux_float).reshape(E*K)]
    cf=[[Fraction.from_float(float(x)) for x in row] for row in cost]
    areas=[]; lam=[]; minsl=None; maxover=Fraction(0)
    for ti,tri in enumerate(triangles):
        a,b,c=[vf[int(i)] for i in tri]; orient=(b[0]-a[0])*(c[1]-a[1])-(b[1]-a[1])*(c[0]-a[0]); assert orient>0
        A=orient/2;areas.append(A); cand=[]
        for k in range(K):
            lf=[]
            for lv in range(3):
                ei,sg=local_flux[ti][lv];lf.append(Fraction(0) if ei<0 else sg*flux[ei*K+k])
            div=sum(lf,Fraction(0))/A
            for r in range(3):
                x=vf[int(tri[r])];px=py=Fraction(0)
                for lv in range(3):
                    vi=vf[int(tri[lv])];sc=lf[lv]/(2*A);px+=sc*(x[0]-vi[0]);py+=sc*(x[1]-vi[1])
                sq=px*px+py*py;ub=sqrt_upper(sq);maxover=max(maxover,ub*ub-sq)
                cand.append(cf[int(tri[r])][k]-div-eps*ub)
        l=min(cand);lam.append(l);s=min(x-l for x in cand);minsl=s if minsl is None else min(minsl,s)
    lower=sum((A*l for A,l in zip(areas,lam)),Fraction(0))
    return {'schema':'cfem-r11-rt0-l2-lower-v1','lower':lower,'minimum_exact_cone_slack':minsl or Fraction(0),
            'maximum_squared_norm_overestimate':maxover,'flux':flux,'lambda':lam,'area':areas,
            'interior_edges':interior,'boundary_edges':boundary,'sqrt_denominator':SQRT_DEN}

def solve_rt0_l2(vertices,triangles,cost,epsilon,adam_steps=400,lbfgs_steps=80,seed=0):
    # Only candidate optimization needs PyTorch. Replay uses the helpers above.
    import torch

    torch.set_num_threads(1);torch.manual_seed(seed);started=perf_counter()
    vertices=np.asarray(vertices,float);triangles=np.asarray(triangles,np.int64);cost=np.asarray(cost,float)
    T=len(triangles);K=cost.shape[1];interior,boundary,local_flux=mesh_edge_structure(triangles);E=len(interior)
    edge_idx=np.zeros((T,3),np.int64);sg=np.zeros((T,3),float)
    for ti in range(T):
        for lv in range(3):
            ei,s=local_flux[ti][lv]
            if ei>=0:edge_idx[ti,lv]=ei;sg[ti,lv]=s
    areas=triangle_areas(vertices,triangles);basis=np.empty((T,3,3,2),float)
    for ti,tri in enumerate(triangles):
        for r in range(3):
            for lv in range(3):basis[ti,r,lv]=(vertices[int(tri[r])]-vertices[int(tri[lv])])/(2*areas[ti])
    dtype=torch.float64; idx=torch.as_tensor(edge_idx); sgt=torch.as_tensor(sg,dtype=dtype);At=torch.as_tensor(areas,dtype=dtype)
    bt=torch.as_tensor(basis,dtype=dtype);ct=torch.as_tensor(cost[triangles],dtype=dtype);x=torch.nn.Parameter(torch.zeros((E,K),dtype=dtype))
    def val(tau,delta):
        g=x[idx]*sgt[:,:,None];div=g.sum(1)/At[:,None];psi=torch.einsum('tlk,trld->trkd',g,bt)
        nrm=torch.sqrt(psi.square().sum(-1)+delta*delta);cand=ct-div[:,None,:]-epsilon*nrm
        sm=-tau*torch.logsumexp(-cand.reshape(T,-1)/tau,dim=1);return (At*sm).sum()
    opt=torch.optim.Adam([x],lr=max(1e-5,min(.05,.02*float(np.median(areas))*max(float(np.median(np.abs(cost))),1e-3))))
    for it in range(adam_steps):
        tau=.1*(.2**(it/max(1,adam_steps-1)));opt.zero_grad();obj=val(tau,max(1e-9,tau*1e-3));(-obj).backward();torch.nn.utils.clip_grad_norm_([x],1e4);opt.step()
    for tau in (.1,.03,.01):
        opt=torch.optim.LBFGS([x],lr=1,max_iter=lbfgs_steps,tolerance_grad=1e-9,tolerance_change=1e-12,history_size=50,line_search_fn='strong_wolfe')
        def closure():opt.zero_grad();o=val(tau,max(1e-10,tau*1e-4));(-o).backward();return -o
        opt.step(closure)
    flux=x.detach().numpy();solve=perf_counter()-started; r0=perf_counter();cert=exact_repair(vertices,triangles,cost,epsilon,flux,interior,boundary,local_flux);rep=perf_counter()-r0
    return {'certificate':cert,'exact_lower':float(cert['lower']),'variables':E*K+T,'implicit_inequalities':T*K*3,
            'solve_seconds':solve,'repair_seconds':rep,'total_seconds':perf_counter()-started,'flux_float':flux}
