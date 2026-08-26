#!/usr/bin/env python3
"""One projective-AIPO angle per process (used to bound nonlinear solver stalls)."""
from __future__ import annotations
import argparse,json,math
from pathlib import Path
from time import perf_counter
import numpy as np
from scipy.optimize import minimize
import run_evaluation as base
import run_revision_experiments as rev
import run_projective_aipo_optimization as pa

HERE=Path(__file__).resolve().parent
RESULTS=HERE/'results'; MECH=HERE/'mechanisms'


def main():
 p=argparse.ArgumentParser(); p.add_argument('--network',choices=base.NETWORKS,required=True); p.add_argument('--angle-index',type=int,required=True); p.add_argument('--epsilon',type=float,default=.8); args=p.parse_args()
 bench=base.build_benchmark(args.network); eps=args.epsilon; n=base.PRIMARY_N
 vertices,_,_=base.regular_mesh(n); ids,w=base.point_basis(bench.points,n,False)
 zc=np.load(base.mechanism_path(args.network,2,eps,'AIPO'))['z']; active=np.flatnonzero(np.max(zc,axis=0)>1e-10)
 x0=np.zeros(len(vertices)*(len(active)-1))
 angle=np.linspace(0,math.pi/2,pa.PROJECTIVE_ANGLES)[args.angle_index]
 beta=(eps*math.cos(angle),eps*math.sin(angle)); A,b=pa.constraint_matrix(len(vertices),len(active),n,beta); Ad=A.toarray()
 fun=lambda x:pa.objective_and_gradient(x,len(vertices),active,ids,w,bench.prior,bench.loss)[0]
 jac=lambda x:pa.objective_and_gradient(x,len(vertices),active,ids,w,bench.prior,bench.loss)[1]
 cons={'type':'ineq','fun':lambda x:b-Ad@x,'jac':lambda x:-Ad}
 t=perf_counter(); res=minimize(fun,x0,jac=jac,method='SLSQP',constraints=[cons],bounds=[(-30,30)]*len(x0),options={'maxiter':200,'ftol':1e-9,'disp':False}); elapsed=perf_counter()-t
 xr=res.x; probs,theta=pa.deploy_from_logits(xr,len(vertices),active,ids,w,bench.loss.shape[1]); z=pa.vertex_probabilities(theta,active,bench.loss.shape[1]); cert,bx,by,waxis,wedge=rev.projective_audit(z,n,2)
 target=eps*(1-pa.MARGIN); scale=1.0
 if cert>target and cert>0:
  scale=target/cert; xr=xr*scale; probs,theta=pa.deploy_from_logits(xr,len(vertices),active,ids,w,bench.loss.shape[1]); z=pa.vertex_probabilities(theta,active,bench.loss.shape[1]); cert,bx,by,waxis,wedge=rev.projective_audit(z,n,2)
 row={'benchmark':args.network,'epsilon':eps,'angle_index':args.angle_index,'budget_angle_deg':math.degrees(angle),'beta_x':beta[0],'beta_y':beta[1],'active_outputs':len(active),'utility':base.utility(bench.prior,bench.loss,probs),'solver_success':bool(res.success),'solver_status':int(res.status),'solver_message':str(res.message),'iterations':int(res.nit),'solve_seconds':elapsed,'linear_constraint_max_violation':float(np.max(A@res.x-b)),'safety_logit_scale':scale,'projective_epsilon':cert,'projective_ratio':cert/eps,'audit_beta_x':bx,'audit_beta_y':by,'witness_axis':waxis,'witness_edge':wedge,'gradient_inf_norm':float(np.max(np.abs(jac(xr))))}
 out=RESULTS/f'projective_single_{args.network}_eps{eps:.1f}_angle{args.angle_index:02d}.json'; out.write_text(json.dumps(row,indent=2))
 np.savez_compressed(MECH/f'projective_single_{args.network}_eps{eps:.1f}_angle{args.angle_index:02d}.npz',z=z,x=xr,active_outputs=active)
 print(json.dumps(row))
if __name__=='__main__': main()
