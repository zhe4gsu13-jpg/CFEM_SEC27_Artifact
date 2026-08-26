#!/usr/bin/env python3
"""Independent exact checker for CFEM end-to-end certificates."""
from __future__ import annotations
from fractions import Fraction
from hashlib import sha256
from pathlib import Path
import csv, json
import numpy as np
from exact_release_runtime import audit_cones_exact
from export_signed_release import exact_vertices

ROOT=Path(__file__).resolve().parent
CERTS=ROOT/'certificates'/'end_to_end'
RESULTS=ROOT/'results'

def F(n,d): return Fraction(int(str(n)), int(str(d)))
def parse(s): return Fraction(str(np.asarray(s).item()))

def exact_basis_point(x:Fraction,y:Fraction,n:int):
    ux=x*n; uy=y*n
    ix=min(ux.numerator//ux.denominator,n-1); iy=min(uy.numerator//uy.denominator,n-1)
    tx=ux-ix; ty=uy-iy; idx=lambda i,j:j*(n+1)+i
    a,b,c,d=idx(ix,iy),idx(ix+1,iy),idx(ix,iy+1),idx(ix+1,iy+1)
    return ((a,b,d),(1-tx,tx-ty,ty)) if ty<=tx else ((a,d,c),(1-ty,tx,ty-tx))

def check(path:Path):
    raw=path.read_bytes(); z=np.load(path,allow_pickle=False)
    assert str(z['schema_version'])=='cfem-end-to-end-certificate-v2'
    n=len(z['support_coords']); k=len(z['output_coords'])
    c=[Fraction.from_float(float(x)) for x in z['objective_coefficients'].ravel()]
    alpha=z['alpha']; cuts=z['cuts']; mu=[Fraction.from_float(float(x)) for x in z['dual_mu']]
    nu=[F(a,b) for a,b in zip(z['dual_nu_numerator'],z['dual_nu_denominator'])]
    assert len(nu)==n and len(mu)==len(cuts)
    atmu=[Fraction(0) for _ in range(n*k)]
    for r,(i,j,o) in enumerate(cuts):
        m=mu[r]; assert m<=0
        atmu[int(i)*k+int(o)] += m
        atmu[int(j)*k+int(o)] -= Fraction.from_float(float(alpha[int(i),int(j)]))*m
    reduced=[c[i*k+o]-atmu[i*k+o]-nu[i] for i in range(n) for o in range(k)]
    minred=min(reduced); assert minred>=0
    stored_min=F(z['minimum_reduced_cost_numerator'],z['minimum_reduced_cost_denominator'])
    assert minred==stored_min
    lower=sum(nu,Fraction(0)); assert lower==F(z['lower_num'],z['lower_den'])

    vertices=np.asarray(z['vertices'],float); triangles=np.asarray(z['triangles'],np.int64)
    counts=np.asarray(z['counts'],np.int64); Q=int(z['count_denominator'])
    eps=parse(z['epsilon']); audit=audit_cones_exact(exact_vertices(vertices),triangles,counts,Q,eps,1)
    mesh_n=int(z['mesh_n'])
    support=[tuple(Fraction.from_float(float(q)) for q in row) for row in z['support_coords']]
    upper=Fraction(0)
    for i,(x,y) in enumerate(support):
        tri,bw=exact_basis_point(x,y,mesh_n)
        for o in range(k):
            p=sum(bw[a]*int(counts[tri[a],o]) for a in range(3))/Q
            upper += c[i*k+o]*p
    assert upper==F(z['upper_num'],z['upper_den'])

    rho=parse(z['w1_upper']); delta=parse(z['output_cover_radius'])
    # Reconstruct the archived prior coupling and its exact l1 transportation cost.
    pw=np.asarray(z['prior_weight'],dtype=np.int64); pden=int(z['prior_weight_denominator'])
    mud=np.asarray(z['deployment_prior_numerator'],dtype=np.int64); muden=int(z['deployment_prior_denominator'])
    dest=np.asarray(z['coupling_destination'],dtype=np.int64)
    moved=np.asarray(z['coupling_move_numerator'],dtype=np.int64); cden=int(z['coupling_denominator'])
    assert int(pw.sum())==pden and int(mud.sum())==muden and cden==muden
    reconstructed=19*pw.copy()
    for i in range(n): reconstructed[int(dest[i])] += int(pw[i])
    assert np.array_equal(reconstructed,mud)
    coupling_cost=Fraction(0)
    for i,j in enumerate(dest):
        xi=[Fraction.from_float(float(v)) for v in z['support_coords'][i]]
        xj=[Fraction.from_float(float(v)) for v in z['support_coords'][int(j)]]
        dist=sum(abs(a-b) for a,b in zip(xi,xj))
        coupling_cost += Fraction(int(moved[i]),cden)*dist
    assert coupling_cost==rho
    G=parse(z['input_lipschitz_G']); B=parse(z['loss_bound_B']); H=parse(z['output_lipschitz_H']); C=parse(z['transfer_constant_C'])
    assert C==G+B*eps
    continuous_lower=lower-C*rho-H*delta
    population_upper=upper+C*rho
    excess=population_upper-continuous_lower
    assert continuous_lower==F(z['continuous_lower_num'],z['continuous_lower_den'])
    assert population_upper==F(z['population_upper_num'],z['population_upper_den'])
    assert excess==F(z['excess_num'],z['excess_den'])
    return {
        'certificate':path.name,'sha256':sha256(raw).hexdigest(),'outputs':k,
        'minimum_exact_reduced_cost':float(minred),'finite_lower':float(lower),
        'finite_upper':float(upper),'exact_audit_ratio':audit['audit_ratio_float'],
        'continuous_population_lower':float(continuous_lower),
        'deployed_population_upper':float(population_upper),
        'end_to_end_excess_bound':float(excess),'status':'PASS'
    }

def main():
    rows=[check(p) for p in sorted(CERTS.glob('square_m*_end_to_end_v1.npz'))]
    out=RESULTS/'r9_end_to_end_verification.csv'
    with out.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    for r in rows: print(json.dumps(r,sort_keys=True))
if __name__=='__main__': main()
