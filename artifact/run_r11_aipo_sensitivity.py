#!/usr/bin/env python3
"""Deterministic multistart and positive-floor sensitivity for AIPO-Direct.

This is not a global-optimality certificate for the nonlinear deployed
objective.  It tests whether the paper's comparison signs depend on the
initial feasible point or the numerical support floor.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from run_berlin_aipo_matched import (
    NET_FILE, TRIPS_FILE, ZONE_FILE, aipo_constraints, audit_aipo_anchor_budget,
    basis, load_zone_coordinates, make_grid, normalization, objective,
    od_conditioned_loss, parse_network, parse_trips, solve, zone_shortest_paths,
)
from run_continuous_dual_city import build_continuous_benchmark
from run_city_intrinsic_adaptive import CITY_SPECS, triangle_areas
from run_r10_aipo_direct import optimize

HERE=Path(__file__).resolve().parent; RESULTS=HERE/'results'; MECH=HERE/'mechanisms'/'r11_aipo_sensitivity'
RESULTS.mkdir(exist_ok=True); MECH.mkdir(parents=True,exist_ok=True)
FLOORS=(1e-6,1e-4,1e-3)
STARTS=('surrogate','midpoint','uniform')
SUPPORT_SELECTION_THRESHOLD=1e-7


def city_workload(city):
    b=build_continuous_benchmark(city,8); areas=triangle_areas(b.vertices,b.triangles); lump=np.zeros(len(b.vertices))
    for A,tri in zip(areas,b.triangles): lump[tri]+=A/3
    prior=b.prior_nodal*lump; prior/=prior.sum(); loss=b.cost_nodal/b.prior_nodal[:,None]
    return b.vertices,prior,loss,8


def berlin_workload():
    coords=load_zone_coordinates(ZONE_FILE); adj,_=parse_network(NET_FILE); shortest=zone_shortest_paths(adj)
    demand,total=parse_trips(TRIPS_FILE); prior=demand.sum(axis=1)/total; loss=od_conditioned_loss(shortest,demand)
    return coords,prior,loss,26


def cfem_values():
    out={}
    mc=pd.read_csv(RESULTS/'r10_multicity_aipo.csv')
    for r in mc.itertuples(): out[(r.city,float(r.epsilon))]=float(r.cfem_deployed)
    be=pd.read_csv(RESULTS/'r10_aipo_direct.csv')
    for r in be.itertuples():
        if int(r.anchor_nx)==8: out[('berlin_tiergarten',float(r.epsilon))]=float(r.cfem_deployed)
    return out


def run_one(name,coords,prior,loss,eps,cfem):
    grid=make_grid(coords,8,8); ids,w=basis(coords,grid,triangular=False); v=len(grid.vertices); k=loss.shape[1]
    aa=aipo_constraints(grid,k,eps); ae=normalization(v,k); ca=objective(prior,loss,ids,w,v).ravel()
    base,_=solve(ca,aa,ae); z0=base.x.reshape(v,k); active=np.max(z0,axis=0)>SUPPORT_SELECTION_THRESHOLD
    if not np.any(active): active[np.argmax(np.max(z0,axis=0))]=True
    ka=int(active.sum()); aar=aipo_constraints(grid,ka,eps); aer=normalization(v,ka); car=objective(prior,loss[:,active],ids,w,v).ravel()
    records=[]
    for floor in FLOORS:
        res,_=solve(car,aar,aer,bounds=(floor,None)); surrogate=res.x.reshape(v,ka)
        uniform=np.full_like(surrogate,1.0/ka)
        starts={'surrogate':surrogate,'midpoint':0.5*(surrogate+uniform),'uniform':uniform}
        for label,start in starts.items():
            z,val,hist,seconds=optimize(start,ids,w,prior,loss[:,active],aar,aer,max_iter=20,positive_floor=floor)
            full=np.zeros((v,k)); full[:,active]=z
            audit=audit_aipo_anchor_budget(full,grid,eps)['normalized_epsilon_bound']/eps
            records.append({'floor':floor,'start':label,'value':val,'seconds':seconds,
                            'iterations':len(hist),'final_fw_gap':float(hist[-1]['fw_gap']),'audit_ratio':audit,
                            'anchor_probabilities':full})
    vals=np.asarray([r['value'] for r in records]); besti=int(np.argmin(vals)); worsti=int(np.argmax(vals))
    best=records[besti]; worst=records[worsti]
    signs=[np.sign(cfem-r['value']) for r in records] # negative means CFEM lower
    stable=all(s==signs[0] for s in signs)
    path=MECH/f'{name}_eps{eps:.1f}_multistart_v1.npz'
    np.savez_compressed(path,schema_version=np.array('cfem-r11-aipo-sensitivity-v1'),workload=np.array(name),epsilon=np.array(eps),
        floors=np.asarray([r['floor'] for r in records]),starts=np.asarray([r['start'] for r in records]),
        values=vals,final_fw_gaps=np.asarray([r['final_fw_gap'] for r in records]),audit_ratios=np.asarray([r['audit_ratio'] for r in records]),
        best_anchor_probabilities=best['anchor_probabilities'],active_outputs=np.flatnonzero(active),vertices=grid.vertices)
    return {
        'workload':name,'epsilon':eps,'active_outputs':ka,'candidate_runs':len(records),
        'cfem_deployed':cfem,'best_aipo_direct':best['value'],'worst_aipo_direct':worst['value'],
        'aipo_range_abs':worst['value']-best['value'],'aipo_range_pct_best':100*(worst['value']/best['value']-1),
        'cfem_reduction_vs_best_aipo_pct':100*(1-cfem/best['value']),
        'cfem_reduction_vs_worst_aipo_pct':100*(1-cfem/worst['value']),
        'winner_sign_stable':stable,'best_floor':best['floor'],'best_start':best['start'],
        'max_final_fw_gap':max(r['final_fw_gap'] for r in records),'min_final_fw_gap':min(r['final_fw_gap'] for r in records),
        'max_audit_ratio':max(r['audit_ratio'] for r in records),'total_seconds':sum(r['seconds'] for r in records),
        'archive_file':str(path.relative_to(HERE)),
        'claim':'deterministic 3-floor x 3-start sensitivity; feasible candidates only, no global-optimum claim',
    }


def main():
    cv=cfem_values(); rows=[]
    bcoords,bprior,bloss,_=berlin_workload()
    for eps in (0.2,0.8,1.6):
        row=run_one('berlin_tiergarten',bcoords,bprior,bloss,eps,cv[('berlin_tiergarten',eps)]); rows.append(row); print(json.dumps(row,sort_keys=True),flush=True)
    for city in CITY_SPECS:
        coords,prior,loss,_=city_workload(city)
        for eps in (0.2,0.8,1.6):
            row=run_one(city,coords,prior,loss,eps,cv[(city,eps)]); rows.append(row); print(json.dumps(row,sort_keys=True),flush=True)
    out=RESULTS/'r11_aipo_sensitivity.csv'; pd.DataFrame(rows).sort_values(['workload','epsilon']).to_csv(out,index=False); print(f'wrote {out}')

if __name__=='__main__': main()
