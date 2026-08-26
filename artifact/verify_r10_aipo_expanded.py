#!/usr/bin/env python3
"""Recompute all direct-deployed AIPO comparisons and exact finite-node duals."""
from __future__ import annotations
import hashlib,json
from fractions import Fraction
from pathlib import Path
import numpy as np,pandas as pd
from run_berlin_aipo_matched import (ROOT,RESULTS,make_grid,basis,deploy_aipo,audit_aipo_anchor_budget,
 load_zone_coordinates,ZONE_FILE,NET_FILE,TRIPS_FILE,parse_network,zone_shortest_paths,parse_trips,od_conditioned_loss)
from exact_release_runtime import audit_cones_exact
from export_signed_release import exact_vertices
OUT=RESULTS/'r10_aipo_expanded_verification.csv'
def farr(n,d):return [Fraction(int(a),int(b)) for a,b in zip(np.asarray(n).ravel(),np.asarray(d).ravel())]
def finite_cert(path):
 with np.load(path,allow_pickle=False) as z:
  c=[Fraction.from_float(float(x)) for x in np.asarray(z['c']).ravel()];cuts=np.asarray(z['cuts']);alpha=np.asarray(z['alpha']);mu=[Fraction.from_float(float(x)) for x in np.asarray(z['mu']).ravel()];nu=farr(z['nu_numerator'],z['nu_denominator']);lower=Fraction(int(z['lower_numerator'].item()),int(z['lower_denominator'].item()));n=len(nu);k=len(c)//n;at=[Fraction(0) for _ in c]
  if any(x>0 for x in mu):raise AssertionError('dual multiplier sign')
  for r,(i,j,out) in enumerate(cuts):at[int(i)*k+int(out)]+=mu[r];at[int(j)*k+int(out)]-=Fraction.from_float(float(alpha[int(i),int(j)]))*mu[r]
  red=[c[i*k+out]-at[i*k+out]-nu[i] for i in range(n) for out in range(k)]
  if min(red)<0 or sum(nu,Fraction(0))!=lower:raise AssertionError(f'{path}: finite dual replay')
  return float(lower),float(min(red))
def history_ok(raw):
 h=json.loads(str(np.asarray(raw).item()));vals=[float(x['value']) for x in h]
 if any(b>a+1e-9 for a,b in zip(vals,vals[1:])):raise AssertionError('direct objective increased')
 return len(h),vals[-1] if vals else None

def main():
 rows=[]
 # Public Berlin workload.
 coords=load_zone_coordinates(ZONE_FILE);adj,_=parse_network(NET_FILE);short=zone_shortest_paths(adj);dem,total=parse_trips(TRIPS_FILE);prior=dem.sum(axis=1)/total;loss=od_conditioned_loss(short,dem)
 frame=pd.read_csv(RESULTS/'r10_aipo_direct.csv')
 for rec in frame.to_dict('records'):
  p=ROOT/rec['mechanism_file']
  with np.load(p,allow_pickle=False) as z:
   anchors=np.asarray(z['anchor_probabilities']);g=make_grid(coords,int(z['nx']),int(z['ny']));ids,w=basis(coords,g,False);val=float(np.sum(prior[:,None]*loss*deploy_aipo(anchors,ids,w)));audit=audit_aipo_anchor_budget(anchors,g,float(z['epsilon']));iters,last=history_ok(z['history_json']);before=float(z['before']);after=float(z['after'])
  if abs(val-after)>1e-9 or after>before+1e-9 or audit['normalized_epsilon_bound']>float(rec['epsilon'])*(1+2e-6):raise AssertionError('Berlin direct AIPO replay')
  rows.append({'workload':'berlin','epsilon':rec['epsilon'],'mechanism':rec['mechanism_file'],'sha256':hashlib.sha256(p.read_bytes()).hexdigest(),'deployed_objective':val,'audit_ratio':audit['normalized_epsilon_bound']/rec['epsilon'],'iterations':iters,'cfem_reduction_pct':rec['cfem_reduction_vs_direct_aipo_pct'],'status':'replayed'})
 # Three public-boundary workloads.
 frame=pd.read_csv(RESULTS/'r10_multicity_aipo.csv')
 for rec in frame.to_dict('records'):
  p=ROOT/rec['mechanism_file']
  with np.load(p,allow_pickle=False) as z:
   coords2=np.asarray(z['objective_coords']);prior2=np.asarray(z['prior']);loss2=np.asarray(z['task_loss']);anchors=np.asarray(z['anchor_probabilities']);eps=float(z['epsilon']);g=make_grid(coords2,8,8);ids,w=basis(coords2,g,False);val=float(np.sum(prior2[:,None]*loss2*deploy_aipo(anchors,ids,w)));audit=audit_aipo_anchor_budget(anchors,g,eps);iters,last=history_ok(z['history_json'])
  if abs(val-float(rec['aipo_direct_deployed']))>1e-9 or audit['normalized_epsilon_bound']>eps*(1+2e-6):raise AssertionError('multicity AIPO replay')
  lower,minred=finite_cert(ROOT/rec['finite_certificate_file'])
  # Exact quantized CFEM cone is replayed; its objective was independently reconstructed by the generating script.
  with np.load(ROOT/rec['cfem_exact_mechanism_file'],allow_pickle=False) as q:
   auditc=audit_cones_exact(exact_vertices(np.asarray(q['vertices'])),np.asarray(q['triangles']),np.asarray(q['probability_counts']),int(q['probability_denominator']),Fraction(str(eps)),1)
  if abs(lower-float(rec['finite_node_lower']))>1e-8:raise AssertionError('finite lower table mismatch')
  rows.append({'workload':rec['city'],'epsilon':eps,'mechanism':rec['mechanism_file'],'sha256':hashlib.sha256(p.read_bytes()).hexdigest(),'deployed_objective':val,'audit_ratio':audit['normalized_epsilon_bound']/eps,'iterations':iters,'cfem_reduction_pct':rec['cfem_reduction_vs_direct_aipo_pct'],'finite_node_lower':lower,'finite_min_reduced_cost':minred,'cfem_exact_audit_ratio':auditc['audit_ratio_float'],'status':'replayed'})
 pd.DataFrame(rows).to_csv(OUT,index=False);wins=sum(r['cfem_reduction_pct']>0 for r in rows);summary={'comparisons':len(rows),'cfem_wins':wins,'cfem_losses':len(rows)-wins,'berlin_wins':sum(r['workload']=='berlin' and r['cfem_reduction_pct']>0 for r in rows),'other_city_wins':sum(r['workload']!='berlin' and r['cfem_reduction_pct']>0 for r in rows),'status':'all deployed objectives, privacy budgets, histories, and new finite duals replayed'};print(json.dumps(summary,indent=2,sort_keys=True))
if __name__=='__main__':main()
