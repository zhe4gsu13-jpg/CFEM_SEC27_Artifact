#!/usr/bin/env python3
from __future__ import annotations
import json,time
from pathlib import Path
import numpy as np,pandas as pd
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from hardened_release_policy import ZERO_HASH
from r11_transparency_policy import *
HERE=Path(__file__).resolve().parent

def ks(offset,prefix):
 p={f'{prefix}{i}':Ed25519PrivateKey.from_private_bytes(bytes([offset+i])*32) for i in range(3)}
 q={k:v.public_key().public_bytes(serialization.Encoding.Raw,serialization.PublicFormat.Raw) for k,v in p.items()};return p,q

def bench(fn,n=1000):
 x=[]
 for _ in range(n):s=time.perf_counter_ns();fn();x.append((time.perf_counter_ns()-s)/1e6)
 return float(np.median(x)),float(np.quantile(x,.99)),float(max(x))

def main():
 o,op=ks(40,'o');n,npub=ks(50,'n');po=policy_document(0,2,op);pn=policy_document(1,2,npub);os=dict(list(o.items())[:2]);ns=dict(list(n.items())[:2])
 rot=make_rotation(po,pn,17,'1'*64,os,ns);cp=make_checkpoint(mechanism_id='m',sequence=0,envelope_sha256='2'*64,policy=po,previous_checkpoint_sha256=ZERO_HASH,signers=os)
 rm=bench(lambda:verify_rotation(rot,po,pn,17,'1'*64));cm=bench(lambda:verify_checkpoint(cp,po))
 row={'rotation_bytes':len(canonical_json(rot)),'checkpoint_bytes':len(canonical_json(cp)),
      'dual_quorum_rotation_verify_median_ms':rm[0],'dual_quorum_rotation_verify_p99_ms':rm[1],'dual_quorum_rotation_verify_max_ms':rm[2],
      'checkpoint_verify_median_ms':cm[0],'checkpoint_verify_p99_ms':cm[1],'checkpoint_verify_max_ms':cm[2],
      'iterations':1000,'claim':'cryptographic control-plane microbenchmark; excludes exact semantic release audit'}
 out=HERE/'results'/'r11_transparency_benchmark.csv';pd.DataFrame([row]).to_csv(out,index=False);print(json.dumps(row,indent=2,sort_keys=True))
if __name__=='__main__':main()
