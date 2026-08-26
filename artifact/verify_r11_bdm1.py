#!/usr/bin/env python3
"""Optimizer-free exact replay of all R11 BDM1 certificates."""
from __future__ import annotations

import hashlib
from fractions import Fraction
from pathlib import Path

import numpy as np
import pandas as pd

from export_signed_release import exact_vertices
from r11_bdm1 import (
    _bxq, _byq, _divq, _dotq, _invq, _matvecq, _normalq,
    local_matrix_q, signs, structure,
)

HERE = Path(__file__).resolve().parent
CERTS = HERE / "certificates" / "r11_bdm1"
RESULTS = HERE / "results"


def f(n: object, d: object) -> Fraction:
    return Fraction(int(str(n)), int(str(d)))


def replay(path: Path) -> dict[str, object]:
    z = np.load(path, allow_pickle=False)
    v = np.asarray(z["vertices"], dtype=float)
    t = np.asarray(z["triangles"], dtype=np.int64)
    c = np.asarray(z["cost_nodal"], dtype=float)
    vf = exact_vertices(v)
    cf = [[Fraction.from_float(float(x)) for x in row] for row in c]
    eps = Fraction(str(z["epsilon_decimal"].item()))
    metric_p = int(z["metric_p"])
    st = structure(t)
    K = c.shape[1]

    eshape = tuple(int(x) for x in z["edge_dof_shape"])
    edge = np.empty(eshape, dtype=object)
    en = z["edge_dof_numerator"].reshape(-1)
    ed = z["edge_dof_denominator"].reshape(-1)
    for i, idx in enumerate(np.ndindex(eshape)):
        edge[idx] = f(en[i], ed[i])
    lshape = tuple(int(x) for x in z["lambda_shape"])
    ln = z["lambda_numerator"].reshape(-1)
    ld = z["lambda_denominator"].reshape(-1)
    lam = [[f(ln[3*ti+r], ld[3*ti+r]) for r in range(3)] for ti in range(lshape[0])]

    coeffs: list[list[list[Fraction]]] = []
    areas: list[Fraction] = []
    min_res: Fraction | None = None
    for ti, tri in enumerate(t):
        a,b,cc=[vf[int(i)] for i in tri]
        orient=(b[0]-a[0])*(cc[1]-a[1])-(b[1]-a[1])*(cc[0]-a[0])
        assert orient>0
        areas.append(orient/2)
        inv=_invq(local_matrix_q(vf,st.tri_edges[ti]))
        tc=[]
        for k in range(K):
            dofs=[]
            for e in st.tri_edges[ti]:
                if e in st.index:
                    ei=st.index[e]; dofs.extend((edge[ei,0,k],edge[ei,1,k]))
                else: dofs.extend((Fraction(0),Fraction(0)))
            co=_matvecq(inv,dofs); tc.append(co)
            div=_dotq(_divq(),co)
            for r,vid in enumerate(tri):
                x,y=vf[int(vid)]; px=_dotq(_bxq(x,y),co); py=_dotq(_byq(x,y),co)
                for sx,sy in signs(metric_p):
                    res=cf[int(vid)][k]-(lam[ti][r]+div+eps*(sx*px+sy*py))
                    if res<0: raise AssertionError(f"negative residual {res} in {path}")
                    min_res=res if min_res is None else min(min_res,res)
        coeffs.append(tc)

    max_mismatch=Fraction(0)
    for e in st.interior:
        nx,ny=_normalq(vf,e); ta,tb=st.touches[e]
        for vid in e:
            x,y=vf[vid]
            for k in range(K):
                vals=[]
                for ti in (ta,tb):
                    co=coeffs[ti][k]
                    vals.append(nx*_dotq(_bxq(x,y),co)+ny*_dotq(_byq(x,y),co))
                max_mismatch=max(max_mismatch,abs(vals[0]-vals[1]))
    assert max_mismatch==0
    lower=sum((areas[ti]*sum(lam[ti],Fraction(0))/3 for ti in range(len(t))),Fraction(0))
    claimed=f(z["lower_numerator"].item(),z["lower_denominator"].item())
    assert lower==claimed
    claimed_min=f(z["minimum_residual_numerator"].item(),z["minimum_residual_denominator"].item())
    assert min_res==claimed_min
    digest=hashlib.sha256(path.read_bytes()).hexdigest()
    return {
        "certificate": str(path.relative_to(HERE)), "sha256": digest,
        "city": str(z["city"].item()), "level": int(z["level"]),
        "triangles": len(t), "interior_edges": len(st.interior),
        "exact_lower": float(lower), "minimum_exact_residual": float(min_res or 0),
        "maximum_trace_mismatch": float(max_mismatch), "status": "PASS",
    }


def main() -> None:
    rows=[replay(p) for p in sorted(CERTS.glob("*_v1.npz"))]
    if len(rows)!=6: raise AssertionError(f"expected six certificates, found {len(rows)}")
    out=RESULTS/"r11_bdm1_verification.csv"
    pd.DataFrame(rows).sort_values(["city","level"]).to_csv(out,index=False)
    print(pd.DataFrame(rows).to_string(index=False))
    print(f"PASS: {len(rows)} BDM1 certificates; wrote {out}")


if __name__=="__main__": main()
