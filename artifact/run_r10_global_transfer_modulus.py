#!/usr/bin/env python3
"""Exact global mDP transfer modulus for the Berlin prior pair.

The modulus maximizes J_nu(M)-J_mu(M) over all probability tables on the 26
public zones satisfying every ordered mDP constraint.  Every continuous mDP
mechanism restricts to such a table, so the repaired dual gives a valid upper
bound on prior transfer without a global Lipschitz constant or pairwise
relaxation.
"""
from __future__ import annotations
import json
from fractions import Fraction
from pathlib import Path
import numpy as np,pandas as pd,scipy.sparse as sp
from scipy.optimize import linprog
from r13_berlin_source import load_berlin_source
from r13_exact_chain import TAYLOR_ORDER, npz_metadata_arrays, rigorous_outward_alpha_l1, source_metadata
from run_berlin_prior_transfer import (ROOT,RESULTS,TRIPS_FILE,NET_FILE,EPSILON,CORESET_SIZE,
 parse_trips_fraction,farthest_point_coreset,assignment_coupling,load_zone_coordinates,
 parse_network,zone_shortest_paths,od_conditioned_loss)
from run_berlin_aipo_matched import normalization
CERT=ROOT/'certificates'/'berlin_matched'/'berlin_global_transfer_modulus_eps0.8_v1.npz'

def main():
 source=load_berlin_source()
 coords=load_zone_coordinates(ROOT/'data'/'berlin-tiergarten_zone_nodes.csv');adj,_=parse_network(NET_FILE);short=zone_shortest_paths(adj)
 demx=parse_trips_fraction(TRIPS_FILE);dem=np.asarray([[float(v) for v in row] for row in demx]);loss=od_conditioned_loss(short,dem);lf=[[Fraction.from_float(float(x)) for x in row] for row in loss]
 origin=[sum(row,Fraction(0)) for row in demx];total=sum(origin,Fraction(0));mu=[x/total for x in origin];sel=farthest_point_coreset(coords,mu,CORESET_SIZE);assignment,coupling,nu,rho=assignment_coupling(coords,mu,sel)
 n=len(coords);k=n
 # maximize sum (nu-mu)c p; solve the negative minimization.
 gain=[[ (nu[i]-mu[i])*lf[i][out] for out in range(k)] for i in range(n)]
 c_exact=[-x for row in gain for x in row];c=np.array([float(x) for x in c_exact])
 alpha=rigorous_outward_alpha_l1(coords,EPSILON,TAYLOR_ORDER);ordered=[(i,j,out) for i in range(n) for j in range(n) if i!=j for out in range(k)]
 m=len(ordered);rows=np.repeat(np.arange(m,dtype=np.int32),2);cols=np.empty(2*m,dtype=np.int32);data=np.empty(2*m)
 for r,(i,j,out) in enumerate(ordered):cols[2*r:2*r+2]=(i*k+out,j*k+out);data[2*r:2*r+2]=(1.0,-alpha[i,j])
 aub=sp.csr_matrix((data,(rows,cols)),shape=(m,n*k));res=linprog(c,A_ub=aub,b_ub=np.zeros(m),A_eq=normalization(n,k),b_eq=np.ones(n),bounds=(0,None),method='highs',options={'presolve':True,'primal_feasibility_tolerance':1e-9,'dual_feasibility_tolerance':1e-9})
 if not res.success:raise RuntimeError(res.message)
 # Exact dual repair for min problem, generalized to signed objective.
 y=[min(Fraction(0),Fraction.from_float(float(v))) for v in res.ineqlin.marginals]
 at=[Fraction(0) for _ in range(n*k)]
 for r,(i,j,out) in enumerate(ordered):
  a=Fraction.from_float(float(alpha[i,j]));at[i*k+out]+=y[r];at[j*k+out]-=a*y[r]
 nu_dual=[]
 for i in range(n):nu_dual.append(min(c_exact[i*k+out]-at[i*k+out] for out in range(k)))
 red=[c_exact[i*k+out]-at[i*k+out]-nu_dual[i] for i in range(n) for out in range(k)]
 if min(red)<0:raise AssertionError('repair')
 min_lower=sum(nu_dual,Fraction(0));modulus=-min_lower
 pair=json.loads((RESULTS/'r10_berlin_pairwise_transfer_summary.json').read_text());old=pd.read_csv(RESULTS/'r9_berlin_prior_transfer.csv').iloc[0]
 deployment=Fraction.from_float(float(old['exact_release_population_objective']))-Fraction.from_float(float(old['exact_release_upper_nu']));width=Fraction.from_float(float(old['finite_prior_width']));new=width+deployment+modulus
 metadata=npz_metadata_arrays(source_metadata(zone_file=source.zone_file,network_file=source.network_file,trips_file=source.trips_file,coords=source.coords,prior=source.prior_exact,prior_float=source.prior_float,task_loss=source.task_loss))
 np.savez_compressed(CERT,schema_version=np.array('cfem-r10-global-transfer-modulus-v2'),epsilon_decimal=np.array(str(float(EPSILON))),coords=coords,mu_numerator=np.asarray([str(x.numerator) for x in mu]),mu_denominator=np.asarray([str(x.denominator) for x in mu]),nu_numerator=np.asarray([str(x.numerator) for x in nu]),nu_denominator=np.asarray([str(x.denominator) for x in nu]),task_loss=loss,cuts=np.asarray(ordered,dtype=np.int32),alpha=alpha,dual_y_numerator=np.asarray([str(x.numerator) for x in y]),dual_y_denominator=np.asarray([str(x.denominator) for x in y]),dual_nu_numerator=np.asarray([str(x.numerator) for x in nu_dual]),dual_nu_denominator=np.asarray([str(x.denominator) for x in nu_dual]),modulus_numerator=np.array(str(modulus.numerator)),modulus_denominator=np.array(str(modulus.denominator)),min_reduced_numerator=np.array(str(min(red).numerator)),min_reduced_denominator=np.array(str(min(red).denominator)),new_bound_numerator=np.array(str(new.numerator)),new_bound_denominator=np.array(str(new.denominator)),**metadata)
 summary={'global_mdp_transfer_modulus':float(modulus),'pairwise_transfer_upper':pair['exact_pairwise_reverse_transfer'],'deployment_exact_signed_transfer':float(deployment),'finite_prior_width':float(width),'new_certified_excess_bound':float(new),'old_global_bound':float(old['certified_population_excess_bound']),'reduction_pct':100*(1-float(new)/float(old['certified_population_excess_bound'])),'floating_primal_modulus':float(-res.fun),'min_exact_reduced_cost':float(min(red)),'certificate_file':str(CERT.relative_to(ROOT))}
 (RESULTS/'r10_berlin_global_transfer_summary.json').write_text(json.dumps(summary,indent=2,sort_keys=True));print(json.dumps(summary,indent=2,sort_keys=True))
if __name__=='__main__':main()
