#!/usr/bin/env python3
"""Coupling-local exact transfer certificate for Berlin prior shift.

For each nonzero coupling pair (x_i,x_j), solve the sharp two-distribution LP
that maximizes f_M(x_j)-f_M(x_i) over all distributions obeying the two-sided
mDP likelihood-ratio constraints for that pair.  The floating dual is repaired
in Fraction arithmetic.  Coupling-weighted pair upper bounds replace the loose
global Lipschitz-Wasserstein term.
"""
from __future__ import annotations
import json,math
from fractions import Fraction
from pathlib import Path
import numpy as np,pandas as pd,scipy.sparse as sp
from scipy.optimize import linprog
from run_berlin_prior_transfer import (ROOT,RESULTS,TRIPS_FILE,NET_FILE,EPSILON,CORESET_SIZE,
 parse_trips_fraction,farthest_point_coreset,assignment_coupling,load_zone_coordinates,
 parse_network,zone_shortest_paths,od_conditioned_loss)
from r13_berlin_source import load_berlin_source
from r13_exact_chain import (
    TAYLOR_ORDER, npz_metadata_arrays, rigorous_outward_alpha_l1, source_metadata,
)

OUT=RESULTS/'r10_berlin_pairwise_transfer.csv'
CERT=ROOT/'certificates'/'berlin_matched'/'berlin_pairwise_transfer_coreset13_eps0.8_v1.npz'
CERT.parent.mkdir(parents=True,exist_ok=True)

def pair_upper(ci:list[Fraction],cj:list[Fraction],alpha_float:float):
 k=len(ci); af=Fraction.from_float(float(alpha_float))
 # minimize c*x = ci*p - cj*q, whose negative is desired maximum.
 c_exact=ci+[-x for x in cj]; c=np.array([float(x) for x in c_exact])
 rows=[];cols=[];data=[]
 for out in range(k):
  # p - alpha q <=0
  r=2*out; rows += [r,r]; cols += [out,k+out]; data += [1.0,-alpha_float]
  # q - alpha p <=0
  r+=1; rows += [r,r]; cols += [k+out,out]; data += [1.0,-alpha_float]
 aub=sp.csr_matrix((data,(rows,cols)),shape=(2*k,2*k))
 aeq=sp.csr_matrix((np.ones(2*k),(np.repeat([0,1],k),np.arange(2*k))),shape=(2,2*k))
 res=linprog(c,A_ub=aub,b_ub=np.zeros(2*k),A_eq=aeq,b_eq=np.ones(2),bounds=(0,None),method='highs',options={'presolve':True,'primal_feasibility_tolerance':1e-10,'dual_feasibility_tolerance':1e-10})
 if not res.success:raise RuntimeError(res.message)
 y=[min(Fraction(0),Fraction.from_float(float(v))) for v in res.ineqlin.marginals]
 atp=[];atq=[]
 for out in range(k):
  y1,y2=y[2*out],y[2*out+1]
  atp.append(y1-af*y2);atq.append(-af*y1+y2)
 nu_p=min(c_exact[out]-atp[out] for out in range(k))
 nu_q=min(c_exact[k+out]-atq[out] for out in range(k))
 reduced=[c_exact[out]-atp[out]-nu_p for out in range(k)]+[c_exact[k+out]-atq[out]-nu_q for out in range(k)]
 if min(reduced)<0:raise AssertionError('pair dual repair failed')
 min_lower=nu_p+nu_q; upper=-min_lower
 primal_max=-Fraction.from_float(float(res.fun))
 if upper+Fraction(1,10**10)<primal_max:raise AssertionError('dual upper below floating primal')
 return upper,nu_p,nu_q,y,min(reduced),float(-res.fun)

def main():
 source=load_berlin_source()
 coords=load_zone_coordinates(ROOT/'data'/'berlin-tiergarten_zone_nodes.csv');adj,_=parse_network(NET_FILE);short=zone_shortest_paths(adj)
 demx=parse_trips_fraction(TRIPS_FILE);dem=np.asarray([[float(v) for v in row] for row in demx]);loss=od_conditioned_loss(short,dem);lf=[[Fraction.from_float(float(x)) for x in row] for row in loss]
 origin=[sum(row,Fraction(0)) for row in demx];total=sum(origin,Fraction(0));mu=[x/total for x in origin];sel=farthest_point_coreset(coords,mu,CORESET_SIZE);assignment,coupling,nu,rho=assignment_coupling(coords,mu,sel)
 rows=[];total_upper=Fraction(0);tv_upper=Fraction(0)
 alphas=[];uppers=[];nups=[];nuqs=[];dualys=[];weights=[];pairs=[];mins=[]
 for i in range(len(coords)):
  for j in range(len(coords)):
   w=coupling[i][j]
   if not w:continue
   d=float(np.sum(np.abs(coords[i]-coords[j])));alpha=float(rigorous_outward_alpha_l1(coords[[i,j]],EPSILON,TAYLOR_ORDER)[0,1])
   upper,npv,nqv,y,mr,fp=pair_upper(lf[i],lf[j],alpha);total_upper+=w*upper
   # Exact analytic TV envelope retained as an independently checked comparator.
   de=abs(Fraction.from_float(float(coords[i,0]))-Fraction.from_float(float(coords[j,0])))+abs(Fraction.from_float(float(coords[i,1]))-Fraction.from_float(float(coords[j,1])))
   tv=min(Fraction(1),EPSILON*de/2);ri=max(lf[i])-min(lf[i]);tvb=max(lf[j][k]-lf[i][k] for k in range(len(coords)))+ri*tv;tv_upper+=w*tvb
   rows.append({'source':i+1,'target':j+1,'coupling_weight':float(w),'distance_l1':d,'alpha_outward':alpha,'exact_pair_upper':float(upper),'tv_pair_upper':float(tvb),'floating_pair_primal':fp,'min_reduced_cost':float(mr)})
   pairs.append((i,j));weights.append(w);alphas.append(alpha);uppers.append(upper);nups.append(npv);nuqs.append(nqv);dualys.append(y);mins.append(mr)
 frame=pd.DataFrame(rows);frame.to_csv(OUT,index=False)
 # Existing exact deployment transfer and finite width.
 old=pd.read_csv(RESULTS/'r9_berlin_prior_transfer.csv').iloc[0]
 deployment_delta=Fraction.from_float(float(old['exact_release_population_objective']))-Fraction.from_float(float(old['exact_release_upper_nu']))
 width=Fraction.from_float(float(old['finite_prior_width']))
 new_bound=width+deployment_delta+total_upper
 metadata=npz_metadata_arrays(source_metadata(zone_file=source.zone_file,network_file=source.network_file,trips_file=source.trips_file,coords=source.coords,prior=source.prior_exact,prior_float=source.prior_float,task_loss=source.task_loss))
 np.savez_compressed(CERT,schema_version=np.array('cfem-r10-pairwise-transfer-v2'),epsilon_numerator=np.array(str(EPSILON.numerator)),epsilon_denominator=np.array(str(EPSILON.denominator)),pairs=np.asarray(pairs,dtype=np.int32),weight_numerator=np.asarray([str(x.numerator) for x in weights]),weight_denominator=np.asarray([str(x.denominator) for x in weights]),alpha_outward=np.asarray(alphas),pair_upper_numerator=np.asarray([str(x.numerator) for x in uppers]),pair_upper_denominator=np.asarray([str(x.denominator) for x in uppers]),nu_p_numerator=np.asarray([str(x.numerator) for x in nups]),nu_p_denominator=np.asarray([str(x.denominator) for x in nups]),nu_q_numerator=np.asarray([str(x.numerator) for x in nuqs]),nu_q_denominator=np.asarray([str(x.denominator) for x in nuqs]),dual_y_numerator=np.asarray([[str(x.numerator) for x in row] for row in dualys]),dual_y_denominator=np.asarray([[str(x.denominator) for x in row] for row in dualys]),total_upper_numerator=np.array(str(total_upper.numerator)),total_upper_denominator=np.array(str(total_upper.denominator)),tv_upper_numerator=np.array(str(tv_upper.numerator)),tv_upper_denominator=np.array(str(tv_upper.denominator)),deployment_delta_numerator=np.array(str(deployment_delta.numerator)),deployment_delta_denominator=np.array(str(deployment_delta.denominator)),new_bound_numerator=np.array(str(new_bound.numerator)),new_bound_denominator=np.array(str(new_bound.denominator)),**metadata)
 summary={'coupling_pairs':len(rows),'exact_pairwise_reverse_transfer':float(total_upper),'analytic_tv_reverse_transfer':float(tv_upper),'deployment_exact_signed_transfer':float(deployment_delta),'finite_prior_width':float(width),'new_certified_excess_bound':float(new_bound),'old_global_bound':float(old['certified_population_excess_bound']),'reduction_pct':100*(1-float(new_bound)/float(old['certified_population_excess_bound'])),'certificate_file':str(CERT.relative_to(ROOT))}
 (RESULTS/'r10_berlin_pairwise_transfer_summary.json').write_text(json.dumps(summary,indent=2,sort_keys=True));print(json.dumps(summary,indent=2,sort_keys=True))
if __name__=='__main__':main()
