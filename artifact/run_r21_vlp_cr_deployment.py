#!/usr/bin/env python3
"""Paper-derived VLP-CR deployment baseline.

Uses the archived numerical node-LP solution on the reduced adjacent-edge graph
(the constraint-reduction principle in Qiu et al., IEEE TMC 2022), then evaluates
nearest-cell, direct P1, uniform repair, and prior-weighted minimum-change P1 repair.
This is a same-host paper-derived port, not the authors' Dantzig-Wolfe implementation.
"""
from __future__ import annotations
import json, math
from pathlib import Path
import numpy as np
import pandas as pd
import run_evaluation as base
import semantic_verifier
import run_r17_continuous_deployment as dep

ROOT=Path(__file__).resolve().parent
RESULTS=ROOT/'results'; MECH=ROOT/'mechanisms'/'r21_external'
RESULTS.mkdir(exist_ok=True); MECH.mkdir(parents=True,exist_ok=True)
BENCHMARKS=('grid','corridor','bridges'); EPS=0.8; MESH_N=12

def run_one(name):
    benchmark=base.build_benchmark(name)
    source=ROOT/'mechanisms'/f'{name}_p1_eps0.8_Node-LP-LB_n6_m8.npz'
    with np.load(source,allow_pickle=False) as d:
        node=np.asarray(d['z'],float)
    if np.any(node < -1e-12) or not np.allclose(node.sum(axis=1),1,atol=1e-9):
        raise AssertionError('invalid node table')
    # Close tiny partial support for log diagnostics without changing the source objective materially.
    node=np.maximum(node,0.0)
    vertices,triangles,gradients=base.regular_mesh(MESH_N)
    node_u=base.utility(benchmark.prior,benchmark.loss,node)
    jump=dep.nearest_cell_jump(benchmark,np.maximum(node,1e-300))
    direct_audit=base.audit_cfem(node,triangles,gradients,1)
    target_eps=EPS*(1-base.DESIGN_MARGIN)
    alpha=dep.safe_uniform_mix_alpha(node,triangles,gradients,target_eps)
    mixed=dep.apply_uniform_mix(node,alpha)
    mixed_audit=base.audit_cfem(mixed,triangles,gradients,1)
    mixed_u=base.utility(benchmark.prior,benchmark.loss,mixed)
    projected,meta=dep.projection_lp(benchmark,node,EPS)
    proj_u=base.utility(benchmark.prior,benchmark.loss,projected)
    proj_tv=float(np.sum(benchmark.prior[:,None]*np.abs(projected-node)))
    mixed_name=f'vlpcr_{name}_p1_eps0.8_uniform_repair.npz'
    proj_name=f'vlpcr_{name}_p1_eps0.8_tv_projection.npz'
    base.save_mechanism(MECH/mixed_name,mixed,representation='p1-simplicial',vertices=vertices,triangles=triangles,benchmark=name,p=1,epsilon=EPS,method='VLP-CR-uniform-repair')
    base.save_mechanism(MECH/proj_name,projected,representation='p1-simplicial',vertices=vertices,triangles=triangles,benchmark=name,p=1,epsilon=EPS,method='VLP-CR-TV-P1-repair')
    for fn,u in [(mixed_name,mixed_u),(proj_name,proj_u)]:
        rep=semantic_verifier.verify_file(MECH/fn)
        if not rep.valid or abs(rep.utility_audit-u)>2e-7:
            raise AssertionError(f'replay failed {fn}: {rep}')
    r16=pd.read_csv(RESULTS/'r16_refined_cfem.csv')
    cfem=float(r16[(r16.benchmark==name)&np.isclose(r16.epsilon,EPS)].iloc[0].utility)
    row={
      'schema':'cfem-r21-vlp-cr-deployment-v1','benchmark':name,'epsilon':EPS,'metric_p':1,
      'method':'VLP-CR-port','venue':'IEEE TMC 2022','node_utility':node_u,
      'direct_p1_epsilon_audit':direct_audit,'direct_p1_audit_ratio':direct_audit/EPS,
      'uniform_repair_alpha':alpha,'uniform_repair_utility':mixed_u,'uniform_repair_epsilon_audit':mixed_audit,
      'tv_projection_utility':proj_u,'tv_projection_epsilon_audit':meta['projection_epsilon_audit'],
      'tv_projection_prior_weighted_l1':proj_tv,'cfem_refine_utility':cfem,
      'cfem_reduction_vs_tv_projection_pct':100*(1-cfem/proj_u),
      'source_node_file':str(source.relative_to(ROOT)),'uniform_repair_file':mixed_name,'tv_projection_file':proj_name,
      'port_scope':'paper-derived constraint-reduced finite-node VLP objective; archived numerical node-LP table on the small matched graph; not native Dantzig-Wolfe code',
      **jump,**meta,
    }
    (MECH/proj_name.replace('.npz','.json')).write_text(json.dumps(row,indent=2,sort_keys=True,allow_nan=True)+'\n')
    print(name,node_u,direct_audit/EPS,proj_u,cfem,row['cfem_reduction_vs_tv_projection_pct'])
    return row

def main():
    df=pd.DataFrame([run_one(x) for x in BENCHMARKS]).sort_values('benchmark')
    df.to_csv(RESULTS/'r21_vlp_cr_deployment.csv',index=False)

if __name__=='__main__': main()
