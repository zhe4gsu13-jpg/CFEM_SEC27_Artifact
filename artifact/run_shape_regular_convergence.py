#!/usr/bin/env python3
"""Shape-regular nested red-refinement consistency experiment on Manhattan."""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import pandas as pd
from run_city_intrinsic_adaptive import build_benchmark, orient_triangles, polygon_mesh, solve_lazy, triangle_areas
from run_city_longest_edge_adaptive import mesh_quality
ROOT=Path(__file__).resolve().parent; RESULTS=ROOT/'results'; MECH=ROOT/'mechanisms'

def edge(a,b): return (int(a),int(b)) if a<b else (int(b),int(a))

def uniform_red(vertices,triangles):
    verts=vertices.tolist(); mids={}
    for tri in triangles:
        for a,b in ((tri[0],tri[1]),(tri[1],tri[2]),(tri[2],tri[0])):
            e=edge(a,b)
            if e not in mids:
                mids[e]=len(verts); verts.append(((vertices[e[0]]+vertices[e[1]])/2).tolist())
    out=[]
    for a,b,c in triangles:
        a,b,c=map(int,(a,b,c)); ab,bc,ca=mids[edge(a,b)],mids[edge(b,c)],mids[edge(c,a)]
        out += [(a,ab,ca),(ab,b,bc),(ca,bc,c),(ab,bc,ca)]
    vv=np.asarray(verts,float); tt=orient_triangles(vv,np.asarray(out,np.int64))
    if abs(triangle_areas(vv,tt).sum()-triangle_areas(vertices,triangles).sum())>1e-9: raise RuntimeError('area mismatch')
    return vv,tt

def main():
    bench=build_benchmark('manhattan',8); v,t=polygon_mesh(bench.polygon); rows=[]
    initial_quality=mesh_quality(v,t)
    for level in range(3):
        rec,z,_,_,hist=solve_lazy(bench,v,t,solver_mode_override='full')
        q=mesh_quality(v,t)
        rec.update({'level':level,'refinement_rule':'uniform midpoint red refinement','shape_regular_family':True,'minimum_angle_ratio_to_base':q['minimum_angle_degrees']/initial_quality['minimum_angle_degrees'],**q})
        rows.append(rec); print(json.dumps(rec,sort_keys=True),flush=True)
        np.savez_compressed(MECH/f'manhattan_uniform_red_level{level}_K8.npz',vertices=v,triangles=t,z=z,epsilon=np.asarray(.8))
        if level<2: v,t=uniform_red(v,t)
    df=pd.DataFrame(rows); df['utility_improvement_vs_base_pct']=(1-df.utility_km/df.utility_km.iloc[0])*100; df.to_csv(RESULTS/'r9_shape_regular_convergence.csv',index=False)
    print(df[['level','vertices','triangles','variables','full_constraints','utility_km','utility_improvement_vs_base_pct','minimum_angle_degrees','maximum_affine_condition','audit_ratio','solve_seconds']].to_string(index=False))
if __name__=='__main__': main()
