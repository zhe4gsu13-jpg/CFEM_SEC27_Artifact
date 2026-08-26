#!/usr/bin/env python3
"""Direct deployed-objective refinement of the matched AIPO comparator.

The paper-faithful AIPO LP optimizes its published arithmetic surrogate.  This
script keeps exactly the same sufficient anchor privacy polytope but applies a
feasible Frank-Wolfe procedure to the *actual normalized geometric deployed
objective*.  Every iterate is a convex combination of LP-feasible anchors;
line search is performed on the deployed objective and never worsens it.
"""
from __future__ import annotations
import argparse,json,math
from pathlib import Path
from time import perf_counter
import numpy as np,pandas as pd
from scipy.optimize import minimize_scalar
from run_berlin_aipo_matched import (ROOT,RESULTS,MECH,DEFAULT_EPS,make_grid,basis,normalization,
 objective,aipo_constraints,solve,deploy_aipo,audit_aipo_anchor_budget,load_zone_coordinates,
 parse_network,zone_shortest_paths,parse_trips,od_conditioned_loss,ZONE_FILE,NET_FILE,TRIPS_FILE)
OUT=RESULTS/'r10_aipo_direct.csv'

def deployed_value_gradient(z,ids,w,prior,loss):
 local=z[ids]
 if np.any(local<=0):raise RuntimeError('active AIPO support lost')
 logs=np.sum(w[:,:,None]*np.log(local),axis=1);shift=logs.max(axis=1,keepdims=True);score=np.exp(logs-shift);p=score/score.sum(axis=1,keepdims=True)
 fi=np.sum(loss*p,axis=1);value=float(np.sum(prior*fi));g=np.zeros_like(z)
 common=prior[:,None]*p*(loss-fi[:,None])
 for a in range(ids.shape[1]):np.add.at(g,ids[:,a],common*w[:,a,None]/z[ids[:,a]])
 return value,g,p

def optimize(z0,ids,w,prior,loss,aub,aeq,max_iter=20,positive_floor=0.0):
 z=z0.copy();history=[];started=perf_counter()
 value,grad,_=deployed_value_gradient(z,ids,w,prior,loss)
 for it in range(max_iter):
  sres,secs=solve(grad.ravel(),aub,aeq,time_limit=300,bounds=(positive_floor,None));s=sres.x.reshape(z.shape);gap=float(np.sum(grad*(z-s)))
  if gap<=1e-9*max(1.0,abs(value)):
   history.append({'iteration':it,'value':value,'fw_gap':gap,'gamma':0.0,'linear_solve_seconds':secs});break
  def fgam(gamma):return deployed_value_gradient((1-gamma)*z+gamma*s,ids,w,prior,loss)[0]
  ls=minimize_scalar(fgam,bounds=(0.0,0.999999),method='bounded',options={'xatol':1e-8,'maxiter':60})
  gamma=float(ls.x);candidate=(1-gamma)*z+gamma*s;new_value,grad,_=deployed_value_gradient(candidate,ids,w,prior,loss)
  if new_value>value+1e-9:raise AssertionError('direct objective increased')
  history.append({'iteration':it+1,'value':new_value,'fw_gap':gap,'gamma':gamma,'linear_solve_seconds':secs})
  z,value=candidate,new_value
  if gamma<1e-7:break
 return z,value,history,perf_counter()-started

def run(nx,eps,max_iter):
 coords=load_zone_coordinates(ZONE_FILE);adj,_=parse_network(NET_FILE);short=zone_shortest_paths(adj);dem,total=parse_trips(TRIPS_FILE);prior=dem.sum(axis=1)/total;loss=od_conditioned_loss(short,dem)
 grid=make_grid(coords,nx,nx);ids,w=basis(coords,grid,triangular=False);v,k=len(grid.vertices),len(coords);c=objective(prior,loss,ids,w,v).ravel();aub=aipo_constraints(grid,k,eps);aeq=normalization(v,k);res,lpsecs=solve(c,aub,aeq);zfull=res.x.reshape(v,k);active=np.max(zfull,axis=0)>1e-12;za=zfull[:,active];la=loss[:,active]
 # Rebuild the same polytope after deleting globally inactive reports.
 auba=aipo_constraints(grid,int(active.sum()),eps);aeqa=normalization(v,int(active.sum()))
 before=float(np.sum(prior[:,None]*loss*deploy_aipo(zfull,ids,w)));zopt,val,hist,secs=optimize(za,ids,w,prior,la,auba,aeqa,max_iter=max_iter)
 full=np.zeros_like(zfull);full[:,active]=zopt;audit=audit_aipo_anchor_budget(full,grid,eps)
 path=MECH/f'berlin_matched_aipo_direct_{nx}x{nx}_eps{eps:.1f}_anchors_v1.npz';np.savez_compressed(path,schema_version=np.array('cfem-r10-aipo-direct-v1'),vertices=grid.vertices,nx=np.array(nx),ny=np.array(nx),anchor_probabilities=full,active_outputs=np.flatnonzero(active),epsilon=np.array(eps),before=np.array(before),after=np.array(val),history_json=np.array(json.dumps(hist)))
 old=pd.read_csv(RESULTS/'r9_berlin_aipo_matched.csv');cf=float(old[(old.anchor_nx==nx)&(np.isclose(old.epsilon,eps))].iloc[0].cfem_deployed_utility)
 row={'anchor_nx':nx,'epsilon':eps,'anchors':v,'active_outputs':int(active.sum()),'aipo_published_surrogate_deployed':before,'aipo_direct_deployed':val,'direct_improvement_pct':100*(1-val/before),'cfem_deployed':cf,'cfem_reduction_vs_direct_aipo_pct':100*(1-cf/val),'iterations':len(hist),'final_fw_gap':hist[-1]['fw_gap'],'direct_seconds':secs,'initial_lp_seconds':lpsecs,'aipo_audit_ratio':audit['normalized_epsilon_bound']/eps,'mechanism_file':str(path.relative_to(ROOT))};print(json.dumps(row,sort_keys=True),flush=True);return row

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--nx',type=int,action='append');ap.add_argument('--epsilon',type=float,action='append');ap.add_argument('--iterations',type=int,default=15);a=ap.parse_args();nxs=a.nx or [4,8];eps=a.epsilon or list(DEFAULT_EPS);rows=[]
 for n in nxs:
  for e in eps:rows.append(run(n,e,a.iterations))
 pd.DataFrame(rows).sort_values(['anchor_nx','epsilon']).to_csv(OUT,index=False)
if __name__=='__main__':main()
