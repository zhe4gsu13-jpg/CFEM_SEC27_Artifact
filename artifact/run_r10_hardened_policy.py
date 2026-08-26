#!/usr/bin/env python3
"""Generate and benchmark a test-only 2-of-3 chained release policy."""
from __future__ import annotations
import hashlib, json, statistics, tempfile, time
from pathlib import Path
import numpy as np
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
import hardened_release_policy as hp

ROOT=Path(__file__).resolve().parent
REL=ROOT/'signed_releases'/'city_manhattan_fixed_adaptive2mesh_K128_CFEM-ExactRelease.npz'
SIG=REL.with_suffix(REL.suffix+'.sig')
PUB=ROOT/'signed_releases'/'trusted_test_public_key.raw'
FP=(ROOT/'signed_releases'/'trusted_test_public_key.sha256').read_text().strip()
OUTDIR=ROOT/'hardened_releases'; OUTDIR.mkdir(exist_ok=True)
RESULT=ROOT/'results'/'r10_hardened_policy.json'

def key(name):
 return Ed25519PrivateKey.from_private_bytes(hashlib.sha256(('CFEM R10 QUORUM TEST ONLY '+name).encode()).digest())

def write_json(path,value):path.write_bytes(hp.canonical_json(value)+b'\n')

def main():
 payload=REL.read_bytes();keys={f'authority-{i}':key(str(i)) for i in range(3)}
 policy={'schema_version':hp.POLICY_SCHEMA,'key_epoch':1,'threshold':2,'keys':{n:k.public_key().public_bytes(serialization.Encoding.Raw,serialization.PublicFormat.Raw).hex() for n,k in keys.items()}}
 pp=OUTDIR/'trusted_quorum_policy_test_only.json';write_json(pp,policy)
 b0=hp.make_body(payload,sequence=0,previous_envelope_sha256=hp.ZERO_HASH,key_epoch=1,threshold=2);e0=hp.sign_body(b0,{'authority-0':keys['authority-0'],'authority-1':keys['authority-1']});p0=OUTDIR/(REL.name+'.seq0.envelope.json');write_json(p0,e0)
 b1=hp.make_body(payload,sequence=1,previous_envelope_sha256=hp.envelope_hash(e0),key_epoch=1,threshold=2);e1=hp.sign_body(b1,{'authority-1':keys['authority-1'],'authority-2':keys['authority-2']});p1=OUTDIR/(REL.name+'.seq1.envelope.json');write_json(p1,e1)
 loaded_policy=hp.load_policy(pp);times=[]
 for _ in range(200):
  t=time.perf_counter();hp.verify_envelope(p0,payload,loaded_policy);times.append((time.perf_counter()-t)*1000)
 with tempfile.TemporaryDirectory() as td:
  state=Path(td)/'state.json';t=time.perf_counter();r0=hp.accept_release(release_path=REL,release_signature_path=SIG,exact_public_key_path=PUB,exact_public_key_fingerprint=FP,envelope_path=p0,policy_path=pp,state_path=state);accept0=time.perf_counter()-t
  t=time.perf_counter();r1=hp.accept_release(release_path=REL,release_signature_path=SIG,exact_public_key_path=PUB,exact_public_key_fingerprint=FP,envelope_path=p1,policy_path=pp,state_path=state);accept1=time.perf_counter()-t
 summary={'schema_version':'cfem-r10-hardened-policy-results-v1','payload':str(REL.relative_to(ROOT)),'payload_bytes':len(payload),'outputs':len(r1.output_ids),'threshold':2,'trusted_keys':3,'envelope_bytes_seq0':p0.stat().st_size,'envelope_verify_median_ms':statistics.median(times),'envelope_verify_p99_ms':float(np.quantile(times,.99)),'envelope_verify_max_ms':max(times),'accept_exact_seq0_seconds':accept0,'accept_exact_seq1_seconds':accept1,'accepted_sequence':1,'policy_file':str(pp.relative_to(ROOT)),'envelope_seq0_file':str(p0.relative_to(ROOT)),'envelope_seq1_file':str(p1.relative_to(ROOT)),'tested_rejections':['one-of-three signature','rollback','fork','sequence gap','duplicate signer','corrupt state','payload mismatch','invalid exact signature'],'side_channel_claim':'none; reference Python/Fraction runtime is not constant-time'}
 RESULT.write_text(json.dumps(summary,indent=2,sort_keys=True)+'\n');print(json.dumps(summary,sort_keys=True))
if __name__=='__main__':main()
