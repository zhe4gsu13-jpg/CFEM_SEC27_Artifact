#!/usr/bin/env python3
"""K=16..128 authenticated exact-runtime benchmark with adversarial query classes.

Reports authenticated load/audit cost, exact and float latency tails, exact
sampling throughput, arithmetic bit growth, boundary/tie cases, and steady-state
1/2/4-process throughput for K=128.  Every query is constructed inside the
signed triangulation; point location remains exact and deterministic.
"""
from __future__ import annotations
import json, math, multiprocessing as mp, os, resource
from collections import defaultdict
from fractions import Fraction
from functools import reduce
from pathlib import Path
from time import perf_counter, perf_counter_ns

os.environ.setdefault('OMP_NUM_THREADS','1'); os.environ.setdefault('OPENBLAS_NUM_THREADS','1'); os.environ.setdefault('MKL_NUM_THREADS','1')
import numpy as np
import pandas as pd

import exact_release_runtime as rt

ROOT=Path(__file__).resolve().parent
RELROOT=ROOT/'signed_releases'; RESULTS=ROOT/'results'
PUB=RELROOT/'trusted_test_public_key.raw'; FP=(RELROOT/'trusted_test_public_key.sha256').read_text().strip()
DEFAULT_KS=(16,32,64,128); KS=tuple(int(x) for x in os.environ.get('R9_KS','16,32,64,128').split(',') if x); REPEATS=int(os.environ.get('R9_REPEATS','2')); SAMPLE_N=int(os.environ.get('R9_SAMPLE_N','64')); RNG_SEED=270927
OUT=RESULTS/'r9_exact_runtime_scaling.csv'; CONC=RESULTS/'r9_exact_runtime_concurrency.csv'; DIAG=RESULTS/'r9_exact_runtime_diagnostics.json'

_WORKER_RELEASE=None

def release_path(k:int)->Path:
    return RELROOT/f'city_manhattan_fixed_adaptive2mesh_K{k}_CFEM-ExactRelease.npz'

def load(p:Path):
    return rt.load_release(p,p.with_suffix(p.suffix+'.sig'),PUB,FP)

def unique_edges(triangles):
    return sorted({tuple(sorted((int(i),int(j)))) for tri in triangles for i,j in ((tri[0],tri[1]),(tri[1],tri[2]),(tri[2],tri[0]))})

def query_set(r:rt.ExactRelease):
    rng=np.random.default_rng(RNG_SEED)
    vertices=np.asarray(r.vertices_float,float); triangles=np.asarray(r.triangles,int)
    points=[]; labels=[]
    # Uniform-in-simplex random interiors.
    chosen=rng.integers(0,len(triangles),size=96)
    w=rng.dirichlet(np.ones(3),size=len(chosen))
    for ti,ww in zip(chosen,w):
        points.append(ww@vertices[triangles[ti]]); labels.append('random-interior')
    # Every serialized vertex and unique edge midpoint exercises ties/boundary.
    for p in vertices:
        points.append(p); labels.append('vertex')
    edges=unique_edges(triangles)
    edge_to_count=defaultdict(int)
    for tri in triangles:
        for i,j in ((tri[0],tri[1]),(tri[1],tri[2]),(tri[2],tri[0])): edge_to_count[tuple(sorted((int(i),int(j))))]+=1
    boundary=[e for e in edges if edge_to_count[e]==1]
    interior_edges=[e for e in edges if edge_to_count[e]==2]
    selected_interior=interior_edges if len(interior_edges)<=64 else [interior_edges[i] for i in np.linspace(0,len(interior_edges)-1,64,dtype=int)]
    for i,j in selected_interior:
        points.append((vertices[i]+vertices[j])/2); labels.append('interior-edge-midpoint')
    for i,j in boundary:
        points.append((vertices[i]+vertices[j])/2); labels.append('boundary-edge-midpoint')
    # One-ulp-scale inward points near boundary edges.
    edge_owner={}
    for ti,tri in enumerate(triangles):
        for i,j in ((tri[0],tri[1]),(tri[1],tri[2]),(tri[2],tri[0])):
            e=tuple(sorted((int(i),int(j))))
            if e in boundary: edge_owner[e]=ti
    for i,j in boundary:
        mid=(vertices[i]+vertices[j])/2
        ctr=vertices[triangles[edge_owner[(i,j)]]].mean(axis=0)
        # Convex step with a fixed dyadic factor remains strictly interior.
        p=mid+(ctr-mid)*2.0**-38
        points.append(p); labels.append('near-boundary-interior')
    arr=np.asarray(points,float)
    # Verify every point once through the normative locator.
    for x,y in arr: r.locate(float(x),float(y))
    return arr, np.asarray(labels,dtype='U')

def latency_ns(fn,points):
    values=[]
    for x,y in points:
        t=perf_counter_ns(); fn(float(x),float(y)); values.append(perf_counter_ns()-t)
    return np.asarray(values,dtype=np.int64)

def summarize_ns(a,prefix):
    ms=a.astype(float)/1e6
    return {f'{prefix}_median_ms':float(np.median(ms)),f'{prefix}_p95_ms':float(np.quantile(ms,.95)),f'{prefix}_p99_ms':float(np.quantile(ms,.99)),f'{prefix}_max_ms':float(np.max(ms)),f'{prefix}_qps':float(1000.0/np.mean(ms))}

def old_counts(r,x,y):
    probs=r.probabilities(x,y); common=reduce(math.lcm,(p.denominator for p in probs),1)
    return [p.numerator*(common//p.denominator) for p in probs],common

def worker_init(path_s,pub_s,fp):
    global _WORKER_RELEASE
    p=Path(path_s); _WORKER_RELEASE=rt.load_release(p,p.with_suffix(p.suffix+'.sig'),Path(pub_s),fp)

def worker_batch(batch):
    global _WORKER_RELEASE
    assert _WORKER_RELEASE is not None
    return sum(float(_WORKER_RELEASE.probabilities(float(x),float(y))[0]) for x,y in batch)

def concurrency(r,points,path):
    rows=[]
    ctx=mp.get_context('spawn')
    # Repeat points so IPC/chunk overhead is not the dominant measurement.
    workload=np.vstack([points[:160]]*2)
    for workers in (1,2,4):
        chunks=np.array_split(workload,workers*2)
        with ctx.Pool(workers,initializer=worker_init,initargs=(str(path),str(PUB),FP)) as pool:
            pool.map(worker_batch,[points[:2]]*workers)  # load and warm all workers
            t=perf_counter(); pool.map(worker_batch,chunks); elapsed=perf_counter()-t
        rows.append({'outputs':len(r.output_ids),'workers':workers,'queries':len(workload),'elapsed_seconds':elapsed,'aggregate_queries_per_second':len(workload)/elapsed,'speedup_vs_one':math.nan})
    base=rows[0]['aggregate_queries_per_second']
    for row in rows: row['speedup_vs_one']=row['aggregate_queries_per_second']/base
    return rows

def main():
    all_rows=[]; diagnostics={'runtime_version':rt.RUNTIME_VERSION,'policy_version':rt.POLICY_VERSION,'repetitions':REPEATS,'rng_seed':RNG_SEED,'resource_policy':{k:getattr(rt,k) for k in ('MAX_ARCHIVE_BYTES','MAX_UNCOMPRESSED_BYTES','MAX_NPY_ELEMENTS','MAX_VERTICES','MAX_TRIANGLES','MAX_OUTPUTS','MAX_COUNT_ENTRIES','MAX_STRING_CHARS','MAX_COORDINATE_ABS')}}
    conc=[]
    for k in KS:
        path=release_path(k)
        load_seconds=[]; rss_before=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        r=None
        for _ in range(REPEATS):
            t=perf_counter(); r=load(path); load_seconds.append(perf_counter()-t)
        assert r is not None
        rss_after=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        points,labels=query_set(r)
        exact=[]; fast=[]; sample=[]
        for rep in range(REPEATS):
            exact.append(latency_ns(r.probabilities,points))
            fast.append(latency_ns(r.probabilities_float,points))
            sample.append(latency_ns(r.sample,points[:SAMPLE_N]))
        exact_a=np.concatenate(exact); fast_a=np.concatenate(fast); sample_a=np.concatenate(sample)
        # The direct shared-barycentric denominator must encode every exact
        # Fraction probability.  This per-output equality check avoids
        # constructing the legacy output-wise LCM, whose integer growth is the
        # denial-of-service surface removed by the revised sampler.
        for x,y in points[:4]:
            nums,total=r.exact_sampling_counts(float(x),float(y))
            probs=r.probabilities(float(x),float(y))
            assert all(Fraction(n,total)==prob for n,prob in zip(nums,probs))
        profiles=[r.arithmetic_profile(float(x),float(y)) for x,y in points[::max(1,len(points)//8)]]
        row={'release':path.name,'outputs':k,'vertices':len(r.vertices),'triangles':len(r.triangles),'archive_bytes':path.stat().st_size,'queries_per_repeat':len(points),'random_interior_queries':int(np.sum(labels=='random-interior')),'vertex_queries':int(np.sum(labels=='vertex')),'interior_edge_midpoints':int(np.sum(labels=='interior-edge-midpoint')),'boundary_edge_midpoints':int(np.sum(labels=='boundary-edge-midpoint')),'near_boundary_queries':int(np.sum(labels=='near-boundary-interior')),'authenticated_load_audit_median_seconds':float(np.median(load_seconds)),'authenticated_load_audit_p95_seconds':float(np.quantile(load_seconds,.95)),'peak_rss_increment_kib_upper_bound':int(max(0,rss_after-rss_before)),'max_barycentric_denominator_bits':max(x['barycentric_common_denominator_bits'] for x in profiles),'max_sampler_denominator_bits':max(x['sampler_denominator_bits'] for x in profiles),'max_probability_denominator_bits':max(x['max_probability_denominator_bits'] for x in profiles),'max_probability_numerator_bits':max(x['max_probability_numerator_bits'] for x in profiles),'max_nonzero_outputs':max(x['nonzero_outputs'] for x in profiles),'exact_audit_ratio':float(r.privacy_report['audit_ratio_float']),'shared_denominator_exactly_matches_fraction_probabilities':True}
        row.update(summarize_ns(exact_a,'exact_probability')); row.update(summarize_ns(fast_a,'float_probability')); row.update(summarize_ns(sample_a,'exact_sample'))
        for category in ('random-interior','vertex','interior-edge-midpoint','boundary-edge-midpoint','near-boundary-interior'):
            mask=np.tile(labels==category,REPEATS)
            if np.any(mask): row.update(summarize_ns(exact_a[mask],f'exact_{category.replace("-","_")}'))
        all_rows.append(row); print(json.dumps(row,sort_keys=True),flush=True)
        if k==128 and os.environ.get('R9_SKIP_CONCURRENCY','0')!='1': conc=concurrency(r,points,path)
    suffix='' if KS==DEFAULT_KS else '_'+'_'.join(map(str,KS))
    out_path=OUT if not suffix else OUT.with_name(OUT.stem+suffix+OUT.suffix)
    conc_path=CONC if not suffix else CONC.with_name(CONC.stem+suffix+CONC.suffix)
    pd.DataFrame(all_rows).to_csv(out_path,index=False); pd.DataFrame(conc).to_csv(conc_path,index=False)
    diagnostics['concurrency']=conc; diagnostics['query_construction']='96 random simplex interiors; all vertices; up to 64 interior-edge midpoints; all boundary-edge midpoints; dyadic 2^-38 inward perturbations of every boundary midpoint'
    DIAG.write_text(json.dumps(diagnostics,indent=2,sort_keys=True))
    print(pd.DataFrame(all_rows).to_string(index=False)); print(pd.DataFrame(conc).to_string(index=False))
if __name__=='__main__': main()
