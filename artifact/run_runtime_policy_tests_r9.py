#!/usr/bin/env python3
"""Adversarial resource-policy and exact-sampler regression tests for R9."""
from __future__ import annotations
import json, math, tempfile
from fractions import Fraction
from pathlib import Path
import numpy as np
import exact_release_runtime as rt

ROOT=Path(__file__).resolve().parent
REL=ROOT/'signed_releases'
PUB=REL/'trusted_test_public_key.raw'
FP=(REL/'trusted_test_public_key.sha256').read_text().strip()
RESULT=ROOT/'results'/'r9_runtime_policy_tests.json'

def expect(name, fn, contains):
    try:
        fn()
    except rt.ReleaseError as exc:
        msg=str(exc)
        if contains not in msg:
            raise AssertionError(f'{name}: wrong rejection: {msg}') from exc
        return {'name':name,'status':'rejected-as-designed','message':msg}
    raise AssertionError(f'{name}: unexpectedly accepted')

def main():
    p=REL/'city_manhattan_fixed_adaptive2mesh_K128_CFEM-ExactRelease.npz'
    r=rt.load_release(p,p.with_suffix(p.suffix+'.sig'),PUB,FP)
    center=tuple(np.asarray(r.vertices_float).mean(axis=0))
    tests=[]
    tests.append(expect('nonfinite-query',lambda:r.probabilities(math.nan,float(center[1])),'non-finite'))
    tests.append(expect('query-magnitude-cap',lambda:r.probabilities(rt.MAX_COORDINATE_ABS*2,0.0),'magnitude policy'))
    tests.append(expect('outside-domain-query',lambda:r.probabilities(-1.0e6,-1.0e6),'outside'))
    # A sparse oversized file proves the pre-read stat guard triggers without
    # allocating or parsing attacker-controlled bytes.
    with tempfile.TemporaryDirectory() as td:
        huge=Path(td)/'oversized.npz';
        with huge.open('wb') as fh: fh.truncate(rt.MAX_ARCHIVE_BYTES+1)
        sig=Path(td)/'oversized.npz.sig'; sig.write_bytes(b'0'*64)
        tests.append(expect('pre-read-archive-cap',lambda:rt.load_release(huge,sig,PUB,FP),'archive-size policy'))
    # Exact shared-denominator conversion equivalence on all adversarial query
    # classes represented by vertices and triangle centroids.
    queries=[tuple(map(float,v)) for v in r.vertices_float]
    for tri in r.triangles[:32]:
        queries.append(tuple(np.asarray(r.vertices_float[tri]).mean(axis=0)))
    max_bits=0
    for x,y in queries:
        probs=r.probabilities(x,y)
        nums,total=r.exact_sampling_counts(x,y)
        assert sum(nums)==total and all(Fraction(n,total)==q for n,q in zip(nums,probs))
        max_bits=max(max_bits,total.bit_length())
    report={
      'runtime_version':rt.RUNTIME_VERSION,'policy_version':rt.POLICY_VERSION,
      'valid_k128_load':'passed','adversarial_rejections':tests,
      'shared_denominator_equivalence_queries':len(queries),
      'maximum_sampler_denominator_bits':max_bits,
      'resource_policy':{
        'max_archive_bytes':rt.MAX_ARCHIVE_BYTES,'max_uncompressed_bytes':rt.MAX_UNCOMPRESSED_BYTES,
        'max_vertices':rt.MAX_VERTICES,'max_triangles':rt.MAX_TRIANGLES,'max_outputs':rt.MAX_OUTPUTS,
        'max_count_entries':rt.MAX_COUNT_ENTRIES,'max_coordinate_abs':rt.MAX_COORDINATE_ABS,
        'max_query_fraction_bits':rt.MAX_QUERY_FRACTION_BITS,
      }
    }
    RESULT.write_text(json.dumps(report,indent=2,sort_keys=True))
    print(json.dumps(report,indent=2,sort_keys=True))
if __name__=='__main__': main()
