#!/usr/bin/env python3
from __future__ import annotations
import argparse,json
from fractions import Fraction
from pathlib import Path
import numpy as np,pandas as pd
from run_continuous_dual_city import build_continuous_benchmark,red_refine
from r10_smooth_rt0 import prolong_rt0_one_red,solve_rt0_dual_smooth
HERE=Path(__file__).resolve().parent; RESULTS=HERE/'results'; CERTS=HERE/'certificates'/'r10_decoupled_dual'
def ff(d): return np.array([float(Fraction(int(n),int(q))) for n,q in zip(d['flux_numerator'],d['flux_denominator'])])
def main():
 ap=argparse.ArgumentParser(); ap.add_argument('--city',required=True,choices=('manhattan','san_francisco','washington_dc')); a=ap.parse_args(); city=a.city
 b=build_continuous_benchmark(city,8); v,t,c,r=b.vertices,b.triangles,b.cost_nodal,b.prior_nodal
 for _ in range(3): v,t,c,r=red_refine(v,t,c,r)
 d3=np.load(CERTS/f'{city}_K8_eps0.8_red3_smooth_rt0_lower_v1.npz',allow_pickle=False); f3=ff(d3)
 v4,t4,c4,r4=red_refine(v,t,c,r); f4=prolong_rt0_one_red(v,t,f3,8,v4,t4)
 d=solve_rt0_dual_smooth(v4,t4,c4,0.8,initial_flux=f4,adam_steps=500,lbfgs_steps=70,tau_schedule=(0.001,0.0002,0.00005))
 cc=d['certificate']; path=CERTS/f'{city}_K8_eps0.8_red4_smooth_rt0_lower_v1.npz'
 np.savez_compressed(path,schema_version=np.array('cfem-r10-smooth-rt0-lower-v1'),city=np.array(city),level=np.array(4),epsilon_decimal=np.array('0.8'),metric_p=np.array(1),vertices=v4,triangles=t4,cost_nodal=c4,interior_edges=np.asarray(cc['interior_edges'],dtype=np.int64),flux_numerator=np.asarray([str(x.numerator) for x in cc['flux']]),flux_denominator=np.asarray([str(x.denominator) for x in cc['flux']]),lambda_numerator=np.asarray([str(x.numerator) for x in cc['lambda']]),lambda_denominator=np.asarray([str(x.denominator) for x in cc['lambda']]),lower_numerator=np.array(str(cc['lower'].numerator)),lower_denominator=np.array(str(cc['lower'].denominator)),optimizer=np.array(d['optimizer']))
 up=pd.read_csv(RESULTS/'r9_continuous_dual_adaptive.csv'); upper=float(up[(up.city==city)&(up.outputs==8)].exact_p1_upper.min())
 row={'city':city,'level':4,'vertices':len(v4),'triangles':len(t4),'exact_rt0_lower':d['exact_lower'],'upper':upper,'gap':upper-d['exact_lower'],'gap_pct_upper':100*(upper-d['exact_lower'])/upper,'total_seconds':d['total_seconds'],'certificate_file':str(path.relative_to(HERE))}; print(json.dumps(row,sort_keys=True));
 out=RESULTS/'r10_smooth_dual_red4.csv'; fr=pd.DataFrame([row]);
 if out.exists(): fr=pd.concat([pd.read_csv(out),fr]).drop_duplicates('city',keep='last')
 fr.to_csv(out,index=False)
if __name__=='__main__':main()
