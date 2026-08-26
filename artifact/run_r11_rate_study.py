#!/usr/bin/env python3
"""Controlled quantitative convergence and exact higher-order certificate study.

The declared cost is a P1 field on the 2x2 base triangulation and is restricted
exactly to red refinements, so the cost correction is zero.  Each displayed
endpoint is an exact rational certificate.  The rate columns are empirical
orders, not assumptions used by the theorem.
"""
from __future__ import annotations

import json
import math
from fractions import Fraction
from pathlib import Path

import numpy as np
import pandas as pd

from r11_bdm1 import save_certificate as save_bdm1, solve_bdm1_dual
from r11_rt1_bernstein import save_rt1_certificate, solve_rt1_bernstein_dual
from run_continuous_dual_city import (
    DENOMINATOR, exact_primal_upper, red_refine, solve_primal, solve_rt0_dual,
)

HERE=Path(__file__).resolve().parent
RESULTS=HERE/'results'; CERTS=HERE/'certificates'/'r11_rate'
RESULTS.mkdir(exist_ok=True); CERTS.mkdir(parents=True,exist_ok=True)


def base_problem():
    n=2
    v=np.asarray([(i/n,j/n) for j in range(n+1) for i in range(n+1)],dtype=float)
    def idx(i,j): return j*(n+1)+i
    tt=[]
    for j in range(n):
        for i in range(n):
            a,b,c,d=idx(i,j),idx(i+1,j),idx(i,j+1),idx(i+1,j+1)
            tt.extend(((a,b,d),(a,d,c)))
    t=np.asarray(tt,dtype=np.int64)
    reports=np.asarray(((0,0),(1,0),(0,1),(1,1)),dtype=float)
    # Values are sampled once on the base mesh.  The declared continuous loss
    # is the resulting P1 interpolant and is therefore inherited exactly by
    # every red refinement.
    c=np.stack([
        np.sqrt(np.sum((v-r)**2,axis=1)) + 0.15*((v[:,0]-r[0])*(v[:,1]-r[1]))**2
        for r in reports
    ],axis=1)
    return v,t,c


def hmax(v,t):
    return max(float(np.linalg.norm(v[int(a)]-v[int(b)]))
               for tri in t for a,b in ((tri[0],tri[1]),(tri[1],tri[2]),(tri[2],tri[0])))


def save_upper_rt0(path:Path, level:int, v,t,c, upper, rt0):
    d=rt0['certificate']
    np.savez_compressed(path,
        schema_version=np.array('cfem-r11-rate-upper-rt0-v1'), level=np.asarray(level,dtype=np.int64),
        epsilon_decimal=np.array('0.8'), metric_p=np.asarray(1,dtype=np.int64),
        vertices=v,triangles=t,cost_nodal=c,
        probability_counts=upper['counts'],probability_denominator=np.asarray(DENOMINATOR,dtype=np.int64),
        upper_numerator=np.array(str(upper['upper'].numerator)),upper_denominator=np.array(str(upper['upper'].denominator)),
        interior_edges=np.asarray(d['interior_edges'],dtype=np.int64),
        flux_numerator=np.asarray([str(x.numerator) for x in d['flux']]),
        flux_denominator=np.asarray([str(x.denominator) for x in d['flux']]),
        lambda_numerator=np.asarray([str(x.numerator) for x in d['lambda']]),
        lambda_denominator=np.asarray([str(x.denominator) for x in d['lambda']]),
        rt0_lower_numerator=np.array(str(d['lower'].numerator)),rt0_lower_denominator=np.array(str(d['lower'].denominator)),
        rt0_min_slack_numerator=np.array(str(d['minimum_exact_cone_slack'].numerator)),
        rt0_min_slack_denominator=np.array(str(d['minimum_exact_cone_slack'].denominator)),
    )


def main():
    v,t,c=base_problem(); eps=.8
    rows=[]; prev={}
    for level in range(3):
        print(f'[r11-rate] level={level} V={len(v)} T={len(t)}',flush=True)
        primal=solve_primal(v,t,c,eps); upper=exact_primal_upper(v,t,c,primal['z'],eps)
        rt0=solve_rt0_dual(v,t,c,eps)
        bdm1=solve_bdm1_dual(v,t,c,eps)
        rt1=solve_rt1_bernstein_dual(v,t,c,eps)
        combined=CERTS/f'controlled_square_red{level}_upper_rt0_v1.npz'
        save_upper_rt0(combined,level,v,t,c,upper,rt0)
        bpath=CERTS/f'controlled_square_red{level}_bdm1_v1.npz'
        save_bdm1(bpath,city='controlled_square',level=level,epsilon=eps,metric_p=1,
                  vertices=v,triangles=t,cost_nodal=c,result=bdm1)
        rpath=CERTS/f'controlled_square_red{level}_rt1_bernstein_v1.npz'
        save_rt1_certificate(rpath,city='controlled_square',level=level,epsilon=eps,metric_p=1,
                             vertices=v,triangles=t,cost_nodal=c,result=rt1)
        U=float(upper['upper']); L0=float(rt0['certificate']['lower']);
        LB=float(bdm1['exact_lower']); L1=float(rt1['exact_lower'])
        widths={'rt0':U-L0,'bdm1':U-LB,'rt1':U-L1}
        row={
            'level':level,'vertices':len(v),'triangles':len(t),'hmax':hmax(v,t),
            'exact_upper':U,'exact_rt0_lower':L0,'exact_bdm1_lower':LB,'exact_rt1_lower':L1,
            'rt0_width':widths['rt0'],'bdm1_width':widths['bdm1'],'rt1_width':widths['rt1'],
            'rt0_empirical_order': math.nan if level==0 else math.log(prev['rt0']/widths['rt0'],2),
            'bdm1_empirical_order': math.nan if level==0 else math.log(prev['bdm1']/widths['bdm1'],2),
            'rt1_empirical_order': math.nan if level==0 else math.log(prev['rt1']/widths['rt1'],2),
            'primal_variables':primal['variables'],'primal_rows':primal['inequalities'],'primal_seconds':primal['total_seconds'],
            'rt0_variables':rt0['variables'],'rt0_rows':rt0['inequalities'],'rt0_seconds':rt0['total_seconds'],
            'bdm1_variables':bdm1['variables'],'bdm1_rows':bdm1['inequalities'],'bdm1_seconds':bdm1['total_seconds'],
            'rt1_variables':rt1['variables'],'rt1_rows':rt1['inequalities'],'rt1_seconds':rt1['total_seconds'],
            'upper_rt0_certificate':str(combined.relative_to(HERE)),
            'bdm1_certificate':str(bpath.relative_to(HERE)),
            'rt1_certificate':str(rpath.relative_to(HERE)),
            'statement':'all endpoints exact; observed orders are descriptive and the declared P1 cost has zero interpolation correction',
        }
        rows.append(row); prev=widths
        print(json.dumps(row,sort_keys=True),flush=True)
        if level<2: v,t,c=red_refine(v,t,c)
    out=RESULTS/'r11_rate_study.csv'; pd.DataFrame(rows).to_csv(out,index=False)
    print(f'wrote {out}')

if __name__=='__main__': main()
