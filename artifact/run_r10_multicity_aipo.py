#!/usr/bin/env python3
"""Matched CFEM/AIPO comparison on three public city-boundary workloads.

Each workload uses public polygon vertices, a deterministic geometry-derived
lumped prior, intrinsic vertex-graph task loss, eight common reports, a common
8x8 rectangular anchor grid, the same l1 privacy metric, and the actual deployed
interpolants.  AIPO's deployed objective is additionally checked by feasible
Frank-Wolfe refinement.
"""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np,pandas as pd
from scipy.optimize import linprog
from run_city_intrinsic_adaptive import CITY_SPECS,triangle_areas
from run_continuous_dual_city import build_continuous_benchmark
from run_berlin_aipo_matched import (ROOT,RESULTS,MECH,make_grid,basis,normalization,objective,
 cfem_constraints,aipo_constraints,solve,deploy_cfem,deploy_aipo,audit_cfem,audit_aipo_anchor_budget,
 finite_node_lower,exact_cfem_node_upper)
from run_r10_aipo_direct import optimize
OUT=RESULTS/'r10_multicity_aipo.csv'

def workload(city):
 b=build_continuous_benchmark(city,8);areas=triangle_areas(b.vertices,b.triangles);lump=np.zeros(len(b.vertices))
 for A,tri in zip(areas,b.triangles):lump[tri]+=A/3
 prior=b.prior_nodal*lump;prior/=prior.sum();loss=b.cost_nodal/b.prior_nodal[:,None]
 return b.vertices,prior,loss,b.output_vertex_ids

def run(city,eps,nx=8):
 coords,prior,loss,outs=workload(city);grid=make_grid(coords,nx,nx);tri_ids,tri_w=basis(coords,grid,True);box_ids,box_w=basis(coords,grid,False);v=len(grid.vertices);k=loss.shape[1];aeq=normalization(v,k)
 cc=objective(prior,loss,tri_ids,tri_w,v).ravel();ca=objective(prior,loss,box_ids,box_w,v).ravel();ac=cfem_constraints(grid,k,eps);aa=aipo_constraints(grid,k,eps)
 rc,tc=solve(cc,ac,aeq);zc=rc.x.reshape(v,k);pc=deploy_cfem(zc,tri_ids,tri_w);uc=float(np.sum(prior[:,None]*loss*pc))
 ra0,ta0=solve(ca,aa,aeq);z0=ra0.x.reshape(v,k)
 # The connected AIPO support is selected from the unconstrained LP, then the
 # same reduced LP is re-solved with a numerically meaningful positive floor.
 # This removes solver-tolerance ghost zeros without changing the support.
 active=np.max(z0,axis=0)>1e-7
 if not np.any(active):
  active[np.argmax(np.max(z0,axis=0))]=True
 ka=int(active.sum());aad=aipo_constraints(grid,ka,eps);aed=normalization(v,ka)
 car=objective(prior,loss[:,active],box_ids,box_w,v).ravel()
 positive_floor=1e-4
 ra,ta=solve(car,aad,aed,bounds=(positive_floor,None));za=ra.x.reshape(v,ka)
 pa=deploy_aipo(za,box_ids,box_w);ua=float(np.sum(prior[:,None]*loss[:,active]*pa))
 zd,ud,hist,td=optimize(za,box_ids,box_w,prior,loss[:,active],aad,aed,max_iter=12,positive_floor=positive_floor);full=np.zeros((v,k));full[:,active]=zd
 lb,tl,nrows,minred,cert=finite_node_lower(coords,prior,loss,eps,cert_stem=f"{city}_{len(coords)}node_l1")
 qu,margin,qa,qfile=exact_cfem_node_upper(zc,grid,coords,prior,loss,eps,mech_stem=f"{city}_matched_cfem")
 path=MECH/f'{city}_matched_aipo_direct_8x8_eps{eps:.1f}_v1.npz';np.savez_compressed(path,schema_version=np.array('cfem-r10-multicity-aipo-v1'),city=np.array(city),vertices=grid.vertices,anchor_probabilities=full,prior=prior,task_loss=loss,objective_coords=coords,epsilon=np.array(eps),deployed_utility=np.array(ud),history_json=np.array(json.dumps(hist)))
 row={'city':city,'epsilon':eps,'anchors':v,'objective_points':len(coords),'outputs':k,'cfem_deployed':uc,'aipo_published_deployed':ua,'aipo_direct_deployed':ud,'aipo_direct_improvement_pct':100*(1-ud/ua),'cfem_reduction_vs_direct_aipo_pct':100*(1-uc/ud),'cfem_audit_ratio':audit_cfem(zc,grid)/eps,'aipo_audit_ratio':audit_aipo_anchor_budget(full,grid,eps)['normalized_epsilon_bound']/eps,'finite_node_lower':lb,'cfem_exact_upper':qu,'cfem_gap_vs_node_lower_pct':100*(qu/lb-1),'cfem_seconds':tc,'aipo_seconds':ta,'aipo_support_selection_seconds':ta0,'aipo_direct_seconds':td,'finite_lower_seconds':tl,'aipo_active_outputs':ka,'aipo_positive_floor':positive_floor,'mechanism_file':str(path.relative_to(ROOT)),'finite_certificate_file':str(cert.relative_to(ROOT)),'cfem_exact_mechanism_file':str(qfile.relative_to(ROOT))};print(json.dumps(row,sort_keys=True),flush=True);return row

def main():
 rows=[]
 for city in CITY_SPECS:
  for eps in (0.2,0.8,1.6):rows.append(run(city,eps))
 pd.DataFrame(rows).sort_values(['city','epsilon']).to_csv(OUT,index=False)
if __name__=='__main__':main()
