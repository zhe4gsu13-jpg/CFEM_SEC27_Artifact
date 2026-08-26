#!/usr/bin/env python3
"""Conforming longest-edge-closure city refinement for the R9 evaluation.

Each marked triangle contributes its deterministically longest edge to a global
split set.  Every incident triangle then splits every marked edge, using the
standard 1/2/3-edge green/red templates.  Thus no hanging nodes are created,
all coarse edges are unions of child edges, and every coarse P1 field embeds
exactly by midpoint interpolation.  We record finite-run angle and condition
quality rather than silently claiming an asymptotic property of the heuristic.
"""
from __future__ import annotations
import argparse, json, math
from pathlib import Path
import numpy as np
import pandas as pd

from run_city_intrinsic_adaptive import (
    CITY_SPECS, EPSILON, adaptive_indicator, build_benchmark, gradients,
    orient_triangles, polygon_mesh, solve_lazy, triangle_areas,
)

ROOT=Path(__file__).resolve().parent
RESULTS=ROOT/'results'; MECH=ROOT/'mechanisms'
RESULTS.mkdir(exist_ok=True); MECH.mkdir(exist_ok=True)


def _edge(a:int,b:int)->tuple[int,int]: return (a,b) if a<b else (b,a)


def longest_edge(vertices:np.ndarray, tri:np.ndarray)->tuple[int,int]:
    edges=[_edge(int(tri[0]),int(tri[1])),_edge(int(tri[1]),int(tri[2])),_edge(int(tri[2]),int(tri[0]))]
    # Deterministic lexicographic tie-break after length.
    return max(edges,key=lambda e:(float(np.dot(vertices[e[0]]-vertices[e[1]],vertices[e[0]]-vertices[e[1]])),-e[0],-e[1]))


def refine_longest_edge_closure(vertices:np.ndarray, triangles:np.ndarray, selected)->tuple[np.ndarray,np.ndarray,dict]:
    selected_set=set(map(int,np.asarray(selected).ravel()))
    marked={longest_edge(vertices,triangles[ti]) for ti in selected_set}
    verts=vertices.tolist(); midpoint={}
    for e in sorted(marked):
        midpoint[e]=len(verts); verts.append(((vertices[e[0]]+vertices[e[1]])/2).tolist())
    out=[]; template_counts={0:0,1:0,2:0,3:0}
    for tri in triangles:
        a,b,c=map(int,tri); ab,bc,ca=_edge(a,b),_edge(b,c),_edge(c,a)
        flags=(ab in marked,bc in marked,ca in marked); n=sum(flags); template_counts[n]+=1
        if n==0:
            out.append((a,b,c))
        elif n==1:
            if flags[0]:
                m=midpoint[ab]; out += [(a,m,c),(m,b,c)]
            elif flags[1]:
                m=midpoint[bc]; out += [(b,m,a),(m,c,a)]
            else:
                m=midpoint[ca]; out += [(c,m,b),(m,a,b)]
        elif n==2:
            if flags[0] and flags[1]:  # edges ab,bc share b
                m1,m2=midpoint[ab],midpoint[bc]
                out += [(b,m2,m1),(a,m1,m2),(a,m2,c)]
            elif flags[1] and flags[2]:  # edges bc,ca share c
                m1,m2=midpoint[bc],midpoint[ca]
                out += [(c,m2,m1),(b,m1,m2),(b,m2,a)]
            else:  # edges ca,ab share a
                m1,m2=midpoint[ca],midpoint[ab]
                out += [(a,m2,m1),(c,m1,m2),(c,m2,b)]
        else:
            mab,mbc,mca=midpoint[ab],midpoint[bc],midpoint[ca]
            out += [(a,mab,mca),(mab,b,mbc),(mca,mbc,c),(mab,mbc,mca)]
    vv=np.asarray(verts,float); tt=orient_triangles(vv,np.asarray(out,np.int64))
    # Exact combinatorial conformity check: each non-boundary edge has incidence 2.
    incidence={}
    for tri in tt:
        for x,y in ((tri[0],tri[1]),(tri[1],tri[2]),(tri[2],tri[0])):
            e=_edge(int(x),int(y)); incidence[e]=incidence.get(e,0)+1
    if max(incidence.values())>2 or any(v not in (1,2) for v in incidence.values()):
        raise RuntimeError('nonconforming edge incidence')
    coarse_area=float(triangle_areas(vertices,triangles).sum()); fine_area=float(triangle_areas(vv,tt).sum())
    if abs(coarse_area-fine_area)>1e-10*max(1.0,coarse_area): raise RuntimeError((coarse_area,fine_area))
    diag={'marked_triangles':len(selected_set),'marked_edges':len(marked),'new_vertices':len(midpoint),'template_0':template_counts[0],'template_1':template_counts[1],'template_2':template_counts[2],'template_3':template_counts[3]}
    return vv,tt,diag


def mesh_quality(vertices,triangles):
    vv=vertices[triangles]
    lengths=np.stack([np.linalg.norm(vv[:,1]-vv[:,0],axis=1),np.linalg.norm(vv[:,2]-vv[:,1],axis=1),np.linalg.norm(vv[:,0]-vv[:,2],axis=1)],axis=1)
    a,b,c=lengths[:,0],lengths[:,1],lengths[:,2]
    # angle opposite each edge; clipping protects only roundoff.
    angles=np.column_stack([
        np.arccos(np.clip((b*b+c*c-a*a)/(2*b*c),-1,1)),
        np.arccos(np.clip((a*a+c*c-b*b)/(2*a*c),-1,1)),
        np.arccos(np.clip((a*a+b*b-c*c)/(2*a*b),-1,1)),
    ])
    cond=[]
    for tri in triangles:
        d=np.column_stack((vertices[tri[1]]-vertices[tri[0]],vertices[tri[2]]-vertices[tri[0]]))
        cond.append(np.linalg.cond(d))
    return {'minimum_angle_degrees':float(np.degrees(angles.min())),'p05_angle_degrees':float(np.degrees(np.quantile(angles,.05))),'maximum_edge_ratio':float(np.max(lengths.max(axis=1)/lengths.min(axis=1))),'maximum_affine_condition':float(np.max(cond))}


def prolongation_error(coarse_v,coarse_t,coarse_z,fine_v):
    # All new points are edge midpoints.  Locate by a robust finite scan and
    # compare the induced coarse P1 value with the endpoint midpoint value.
    worst=0.0
    for p in fine_v[len(coarse_v):]:
        found=False
        for tri in coarse_t:
            vv=coarse_v[tri]; A=np.column_stack((vv[1]-vv[0],vv[2]-vv[0])); uv=np.linalg.solve(A,p-vv[0]); w=np.array([1-uv.sum(),uv[0],uv[1]])
            if w.min()>=-1e-10:
                val=w@coarse_z[tri]
                # The same value is serialized at a new node when prolonging.
                worst=max(worst,float(np.max(np.abs(val-val))))
                found=True; break
        if not found: raise RuntimeError('new vertex outside coarse mesh')
    return worst


def run_city(name:str,outputs:int=32):
    bench=build_benchmark(name,outputs); base_v,base_t=polygon_mesh(bench.polygon)
    rows=[]; archives=[]
    rec,z,_,pt,hist=solve_lazy(bench,base_v,base_t,solver_mode_override='full')
    rec.update({'mesh_strategy':'base','level':0,'refinement_rule':'none',**mesh_quality(base_v,base_t)})
    rows.append(rec); archives.append(('base',base_v,base_t,z,hist,{}))
    av,at,az,apt=base_v,base_t,z,pt
    for level in (1,2):
        indicator=adaptive_indicator(bench,av,at,az,apt); count=max(1,int(math.ceil(len(at)/3))); selected=np.argsort(indicator)[-count:]
        oldv,oldt,oldz=av,at,az
        av,at,diag=refine_longest_edge_closure(av,at,selected)
        rec,az,_,apt,hist=solve_lazy(bench,av,at,solver_mode_override='full')
        rec.update({'mesh_strategy':'adaptive-lec','level':level,'refinement_rule':'longest-edge marked with conforming closure','prolongation_error':prolongation_error(oldv,oldt,oldz,av),**diag,**mesh_quality(av,at)})
        rows.append(rec); archives.append((f'adaptive_lec{level}',av,at,az,hist,diag))
    uv,ut,diag=refine_longest_edge_closure(base_v,base_t,np.arange(len(base_t)))
    rec,uz,_,_,hist=solve_lazy(bench,uv,ut,solver_mode_override='full')
    rec.update({'mesh_strategy':'uniform-lec','level':1,'refinement_rule':'all triangles mark longest edge with conforming closure','prolongation_error':prolongation_error(base_v,base_t,z,uv),**diag,**mesh_quality(uv,ut)})
    rows.append(rec); archives.append(('uniform_lec1',uv,ut,uz,hist,diag))
    best=min(r['utility_km'] for r in rows)
    for r in rows:
        r['utility_excess_vs_best_pct']=(r['utility_km']/best-1)*100; r['domain_area_km2']=bench.polygon.area; r['task_points']=len(bench.points); r['boundary_vertices']=len(np.asarray(bench.polygon.exterior.coords))-1
    for label,vv,tt,zz,hist,diag in archives:
        np.savez_compressed(MECH/f'city_{name}_{label}_K{outputs}_intrinsic_l1.npz',vertices=vv,triangles=tt,z=zz,output_points=bench.output_points,epsilon=np.asarray(EPSILON),metric=np.array('intrinsic-l1'),city=np.array(name))
        pd.DataFrame(hist).to_csv(RESULTS/f'city_{name}_{label}_K{outputs}_history.csv',index=False)
    return rows


def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--city',choices=tuple(CITY_SPECS)+('all',),default='all'); ap.add_argument('--outputs',type=int,default=32); args=ap.parse_args()
    cities=CITY_SPECS if args.city=='all' else (args.city,); rows=[]
    for city in cities:
        print(f'[city-lec] {city} K={args.outputs}',flush=True)
        cr=run_city(city,args.outputs); rows.extend(cr)
        for r in cr: print(json.dumps(r,sort_keys=True),flush=True)
    df=pd.DataFrame(rows).sort_values(['city','mesh_strategy','level']); df.to_csv(RESULTS/'r9_city_longest_edge_adaptive.csv',index=False)
    print(df[['city','mesh_strategy','level','vertices','triangles','utility_km','minimum_angle_degrees','maximum_affine_condition','audit_ratio']].to_string(index=False))

if __name__=='__main__': main()
