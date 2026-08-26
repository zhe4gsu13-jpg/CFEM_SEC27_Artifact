#!/usr/bin/env python3
"""R10 decoupled red-2 RT0 lower enrichment with exact repair."""
from __future__ import annotations
import argparse, json
from fractions import Fraction
from pathlib import Path
import numpy as np, pandas as pd
from run_city_intrinsic_adaptive import CITY_SPECS
from run_continuous_dual_city import build_continuous_benchmark, red_refine
from r10_smooth_rt0 import prolong_rt0_one_red, solve_rt0_dual_smooth

HERE=Path(__file__).resolve().parent
RESULTS=HERE/'results'; CERTS=HERE/'certificates'/'r10_decoupled_dual'
RESULTS.mkdir(exist_ok=True); CERTS.mkdir(parents=True,exist_ok=True)

def load_flux(path: Path):
 d=np.load(path,allow_pickle=False)
 return np.array([float(Fraction(int(n),int(q))) for n,q in zip(d['flux_numerator'],d['flux_denominator'])])

def save(path, city, vertices, triangles, cost, dual):
 c=dual['certificate']
 np.savez_compressed(path,
  schema_version=np.array('cfem-r10-smooth-rt0-lower-v1'), city=np.array(city), level=np.array(2),
  epsilon_decimal=np.array('0.8'), metric_p=np.array(1), vertices=vertices, triangles=triangles, cost_nodal=cost,
  interior_edges=np.asarray(c['interior_edges'],dtype=np.int64),
  flux_numerator=np.asarray([str(x.numerator) for x in c['flux']]), flux_denominator=np.asarray([str(x.denominator) for x in c['flux']]),
  lambda_numerator=np.asarray([str(x.numerator) for x in c['lambda']]), lambda_denominator=np.asarray([str(x.denominator) for x in c['lambda']]),
  lower_numerator=np.array(str(c['lower'].numerator)), lower_denominator=np.array(str(c['lower'].denominator)),
  minimum_slack_numerator=np.array(str(c['minimum_exact_cone_slack'].numerator)), minimum_slack_denominator=np.array(str(c['minimum_exact_cone_slack'].denominator)),
  floating_surrogate=np.array(dual['floating_surrogate']), optimizer=np.array(dual['optimizer']))

def run(city):
 b=build_continuous_benchmark(city,8)
 v0,t0,c0,r0=b.vertices,b.triangles,b.cost_nodal,b.prior_nodal
 v1,t1,c1,r1=red_refine(v0,t0,c0,r0)
 old=HERE/'certificates'/'continuous_dual'/f'{city}_K8_eps0.8_red1_rt0_v1.npz'
 f1=load_flux(old)
 v2,t2,c2,r2=red_refine(v1,t1,c1,r1)
 f2=prolong_rt0_one_red(v1,t1,f1,8,v2,t2)
 d=solve_rt0_dual_smooth(v2,t2,c2,0.8,initial_flux=f2,adam_steps=1500,lbfgs_steps=300,tau_schedule=(0.01,0.002,0.0005,0.0001))
 path=CERTS/f'{city}_K8_eps0.8_red2_smooth_rt0_lower_v1.npz'
 save(path,city,v2,t2,c2,d)
 up=pd.read_csv(RESULTS/'r9_continuous_dual_adaptive.csv')
 upper=float(up[(up.city==city)&(up.outputs==8)].exact_p1_upper.min())
 row={'city':city,'level':2,'vertices':len(v2),'triangles':len(t2),'outputs':8,'epsilon':0.8,
      'exact_rt0_lower':d['exact_lower'],'independent_best_p1_upper':upper,
      'decoupled_gap':upper-d['exact_lower'],'decoupled_gap_pct_of_upper':100*(upper-d['exact_lower'])/upper,
      'floating_surrogate':d['floating_surrogate'],'solve_seconds':d['solve_seconds'],'repair_seconds':d['repair_seconds'],
      'total_seconds':d['total_seconds'],'certificate_file':str(path.relative_to(HERE)),
      'optimizer':d['optimizer']}
 print(json.dumps(row,sort_keys=True),flush=True)
 return row

def main():
 ap=argparse.ArgumentParser(); ap.add_argument('--city',choices=tuple(CITY_SPECS)+('all',),default='all'); a=ap.parse_args()
 cities=tuple(CITY_SPECS) if a.city=='all' else (a.city,)
 rows=[run(c) for c in cities]
 pd.DataFrame(rows).sort_values('city').to_csv(RESULTS/'r10_smooth_dual_enrichment.csv',index=False)
if __name__=='__main__': main()
