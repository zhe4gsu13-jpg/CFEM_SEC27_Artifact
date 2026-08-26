#!/usr/bin/env python3
"""Independent exact checker for archived continuous RT0/P1 certificates."""
from __future__ import annotations
import argparse, hashlib, json
from fractions import Fraction
from pathlib import Path
import numpy as np
import pandas as pd
from exact_release_runtime import audit_cones_exact, validate_mesh_exact
from export_signed_release import boundary_loop_from_triangles, exact_vertices
from run_continuous_dual_city import mesh_edge_structure
ROOT=Path(__file__).resolve().parent; CERTS=ROOT/'certificates'/'continuous_dual'; RESULTS=ROOT/'results'

def fracs(nums,dens): return [Fraction(int(n),int(d)) for n,d in zip(nums,dens)]

def verify(path:Path):
    with np.load(path,allow_pickle=False) as d:
        schema=str(d['schema_version'].item()); city=str(d['city'].item()); level=int(d['level']); eps=Fraction(str(d['epsilon_decimal'].item())); metric=int(d['metric_p']); vertices=np.asarray(d['vertices'],float); triangles=np.asarray(d['triangles'],np.int64); cost=np.asarray(d['cost_nodal'],float); archived_edges=np.asarray(d['interior_edges'],np.int64); flux=fracs(d['flux_numerator'],d['flux_denominator']); lam=fracs(d['lambda_numerator'],d['lambda_denominator']); lower=Fraction(int(d['lower_numerator'].item()),int(d['lower_denominator'].item())); upper=Fraction(int(d['upper_numerator'].item()),int(d['upper_denominator'].item())); counts=np.asarray(d['probability_counts'],np.int64); Q=int(d['probability_denominator'])
    if schema!='cfem-continuous-rt0-certificate-v1' or metric!=1: raise RuntimeError('schema/metric')
    vf=exact_vertices(vertices); loop=boundary_loop_from_triangles(vertices,triangles); validate_mesh_exact(vf,triangles,loop); audit=audit_cones_exact(vf,triangles,counts,Q,eps,1)
    if np.any(counts<0) or not np.all(np.sum(counts,axis=1,dtype=object)==Q): raise RuntimeError('normalization')
    interior,boundary,local_flux=mesh_edge_structure(triangles)
    if not np.array_equal(np.asarray(interior,np.int64),archived_edges): raise RuntimeError('edge mismatch')
    K=cost.shape[1]
    if len(flux)!=len(interior)*K or len(lam)!=len(triangles): raise RuntimeError('dimension mismatch')
    cfrac=[[Fraction.from_float(float(x)) for x in row] for row in cost]
    min_slack=None; areas=[]
    def fvar(e,k): return e*K+k
    for ti,tri in enumerate(triangles):
        a,b,c=[vf[int(i)] for i in tri]; orient=(b[0]-a[0])*(c[1]-a[1])-(b[1]-a[1])*(c[0]-a[0]);
        if orient<=0: raise RuntimeError('orientation')
        area=orient/2; areas.append(area)
        for k in range(K):
            lf=[]
            for lv in range(3):
                ei,sign=local_flux[ti][lv]; lf.append(Fraction(0) if ei<0 else sign*flux[fvar(ei,k)])
            div=sum(lf,Fraction(0))/area
            for r in range(3):
                x=vf[int(tri[r])]; px=Fraction(0); py=Fraction(0)
                for lv in range(3):
                    vi=vf[int(tri[lv])]; scale=lf[lv]/(2*area); px+=scale*(x[0]-vi[0]); py+=scale*(x[1]-vi[1])
                slack=cfrac[int(tri[r])][k]-div-eps*(abs(px)+abs(py))-lam[ti]
                if slack<0: raise RuntimeError(f'negative dual slack {ti},{k},{r}: {slack}')
                min_slack=slack if min_slack is None else min(min_slack,slack)
    lower2=sum((a*l for a,l in zip(areas,lam)),Fraction(0))
    if lower2!=lower: raise RuntimeError('lower objective mismatch')
    upper2=Fraction(0)
    for tri,area in zip(triangles,areas):
        for k in range(K):
            lc=[cfrac[int(i)][k] for i in tri]; lz=[Fraction(int(counts[int(i),k]),Q) for i in tri]
            upper2 += area*sum(lz[j]*(sum(lc,Fraction(0))+lc[j]) for j in range(3))/12
    if upper2!=upper or lower>upper: raise RuntimeError('upper/bracket mismatch')
    return {'certificate':path.name,'sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'city':city,'level':level,'outputs':K,'vertices':len(vertices),'triangles':len(triangles),'dual_variables':len(flux)+len(lam),'minimum_exact_dual_slack':float(min_slack or 0),'exact_lower':float(lower),'exact_upper':float(upper),'absolute_gap':float(upper-lower),'exact_audit_ratio':audit['audit_ratio_float'],'status':'PASS'}

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('paths',nargs='*',type=Path); args=ap.parse_args(); paths=args.paths or sorted(CERTS.glob('*_K8_eps0.8_red[01]_rt0_v1.npz')); rows=[]
    for p in paths:
        row=verify(p); rows.append(row); print(json.dumps(row,sort_keys=True),flush=True)
    pd.DataFrame(rows).to_csv(RESULTS/'r9_continuous_dual_verification.csv',index=False)
if __name__=='__main__': main()
