#!/usr/bin/env python3
"""Locally optimize a geometrically interpolated mechanism under a projective sufficient privacy bound.

This experiment is deliberately labeled local/nonconvex.  The projective edge
constraints are linear in vertex logits, while the exact deployed utility is a
smooth nonconvex function of those logits.  We grid-search 19 budget
angles (the archived projective experiment is explicitly lower-resolution than
the 37-angle AIPO-Cert search) and solve each constrained problem with SLSQP.  Every final
mechanism is independently projectively audited and scaled toward the uniform
mechanism when needed to create a deterministic numerical margin.
"""
from __future__ import annotations

from pathlib import Path
from time import perf_counter
import math
import json
import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.optimize import minimize
import multiprocessing as mp

import run_evaluation as base
import run_revision_experiments as rev

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
MECH = HERE / "mechanisms"
RESULTS.mkdir(exist_ok=True)
MECH.mkdir(exist_ok=True)

EPS_SET = (0.8,)
MARGIN = 1e-6
PROJECTIVE_ANGLES = 19


def objective_and_gradient(x: np.ndarray, vertices: int, active: np.ndarray,
                           ids: np.ndarray, weights: np.ndarray,
                           prior: np.ndarray, loss: np.ndarray):
    k = len(active)
    theta = np.zeros((vertices, k), dtype=float)
    theta[:, :k-1] = x.reshape(vertices, k-1)
    eta = np.sum(theta[ids] * weights[:, :, None], axis=1)
    eta -= np.max(eta, axis=1, keepdims=True)
    prob = np.exp(eta)
    prob /= prob.sum(axis=1, keepdims=True)
    loss_a = loss[:, active]
    conditional = np.sum(prob * loss_a, axis=1)
    value = float(np.sum(prior * conditional))
    deta = prior[:, None] * prob * (loss_a - conditional[:, None])
    grad = np.zeros((vertices, k-1), dtype=float)
    for a in range(ids.shape[1]):
        np.add.at(grad, ids[:, a], weights[:, a, None] * deta[:, :k-1])
    return value, grad.ravel()


def constraint_matrix(vertices: int, active_count: int, n: int, beta: tuple[float, float]):
    """A x <= b for oscillation of every edge logit difference."""
    edges = base.grid_edges(n)
    h = base.L / n
    rows=[]; cols=[]; data=[]; rhs=[]; row=0
    def add_coeff(v: int, k: int, value: float):
        nonlocal row
        if k == active_count - 1:  # gauge/reference logit is zero
            return
        rows.append(row); cols.append(v*(active_count-1)+k); data.append(value)
    for i,j,axis in edges:
        bound = beta[axis] * h * (1.0 - MARGIN)
        for k in range(active_count):
            for l in range(active_count):
                if k == l:
                    continue
                # (theta_jk-theta_ik) - (theta_jl-theta_il) <= bound
                add_coeff(j,k,1.0); add_coeff(i,k,-1.0)
                add_coeff(j,l,-1.0); add_coeff(i,l,1.0)
                rhs.append(bound); row += 1
    A = sp.csr_matrix((data,(rows,cols)),shape=(row,vertices*(active_count-1)))
    return A, np.asarray(rhs,float)


def deploy_from_logits(x: np.ndarray, vertices: int, active: np.ndarray, ids, weights, total_outputs: int):
    k=len(active)
    theta=np.zeros((vertices,k),float)
    theta[:,:k-1]=x.reshape(vertices,k-1)
    eta=np.sum(theta[ids]*weights[:,:,None],axis=1)
    eta-=eta.max(axis=1,keepdims=True)
    p=np.exp(eta); p/=p.sum(axis=1,keepdims=True)
    full=np.zeros((len(ids),total_outputs),float); full[:,active]=p
    return full, theta


def vertex_probabilities(theta: np.ndarray, active: np.ndarray, total_outputs: int):
    t=theta-theta.max(axis=1,keepdims=True)
    p=np.exp(t); p/=p.sum(axis=1,keepdims=True)
    z=np.zeros((len(theta),total_outputs),float); z[:,active]=p
    return z




def _slsqp_worker(queue, x0, A, b, vertices, active, ids, weights, prior, loss):
    try:
        fun=lambda x: objective_and_gradient(x,vertices,active,ids,weights,prior,loss)[0]
        jac=lambda x: objective_and_gradient(x,vertices,active,ids,weights,prior,loss)[1]
        cons={"type":"ineq","fun":lambda x: b-A@x,"jac":lambda x: -A}
        res=minimize(fun,x0,jac=jac,method="SLSQP",constraints=[cons],
                     bounds=[(-30,30)]*len(x0),
                     options={"maxiter":200,"ftol":1e-9,"disp":False})
        queue.put({"x":res.x,"success":bool(res.success),"status":int(res.status),
                   "message":str(res.message),"nit":int(res.nit),"fun":float(res.fun)})
    except Exception as exc:
        queue.put({"error":repr(exc)})


def timed_slsqp(x0, A, b, vertices, active, ids, weights, prior, loss, timeout=12.0):
    ctx=mp.get_context("fork")
    q=ctx.Queue()
    proc=ctx.Process(target=_slsqp_worker,args=(q,x0,A,b,vertices,active,ids,weights,prior,loss))
    proc.start(); proc.join(timeout)
    if proc.is_alive():
        proc.terminate(); proc.join()
        return {"x":x0.copy(),"success":False,"status":-99,"message":f"terminated after {timeout}s",
                "nit":0,"fun":objective_and_gradient(x0,vertices,active,ids,weights,prior,loss)[0],
                "timed_out":True}
    if q.empty():
        return {"x":x0.copy(),"success":False,"status":-98,"message":"worker exited without result",
                "nit":0,"fun":objective_and_gradient(x0,vertices,active,ids,weights,prior,loss)[0],
                "timed_out":False}
    out=q.get()
    if "error" in out:
        return {"x":x0.copy(),"success":False,"status":-97,"message":out["error"],
                "nit":0,"fun":objective_and_gradient(x0,vertices,active,ids,weights,prior,loss)[0],
                "timed_out":False}
    out["timed_out"]=False
    return out


def solve_one(bench: base.Benchmark, epsilon: float, n: int=base.PRIMARY_N):
    vertices,_,_=base.regular_mesh(n)
    ids,weights=base.point_basis(bench.points,n,triangular=False)
    z_cert=np.load(base.mechanism_path(bench.name,2,epsilon,"AIPO"))["z"]
    active=np.flatnonzero(np.max(z_cert,axis=0)>1e-10)
    if len(active)<2:
        raise RuntimeError("projective optimization requires at least two active outputs")
    # Seed candidates: uniform plus the theorem-faithful AIPO logits when feasible.
    z_a=np.clip(z_cert[:,active],1e-300,None)
    theta_cert=np.log(z_a)-np.log(z_a[:,-1:])
    x_cert=theta_cert[:,:-1].ravel()
    zero=np.zeros_like(x_cert)

    best=None; angle_rows=[]
    previous=None
    total_start=perf_counter()
    for ai,theta_angle in enumerate(np.linspace(0.0,math.pi/2.0,PROJECTIVE_ANGLES)):
        beta=(epsilon*math.cos(theta_angle),epsilon*math.sin(theta_angle))
        A,b=constraint_matrix(len(vertices),len(active),n,beta)
        A_dense=A.toarray()
        candidates=[zero]
        if np.max(A@x_cert-b)<=1e-10:
            candidates.append(x_cert)
        if previous is not None and np.max(A@previous-b)<=1e-10:
            candidates.append(previous)
        x0=min(candidates,key=lambda q: objective_and_gradient(q,len(vertices),active,ids,weights,bench.prior,bench.loss)[0]).copy()
        t0=perf_counter()
        rout=timed_slsqp(x0,A_dense,b,len(vertices),active,ids,weights,bench.prior,bench.loss)
        elapsed=perf_counter()-t0
        x_result=np.asarray(rout["x"],float)
        max_violation=float(np.max(A@x_result-b))
        # Scale all logits toward zero so the independently audited privacy bound has margin.
        probs, theta=deploy_from_logits(x_result,len(vertices),active,ids,weights,bench.loss.shape[1])
        z=vertex_probabilities(theta,active,bench.loss.shape[1])
        cert,bx,by,waxis,wedge=rev.projective_audit(z,n,2)
        scale=1.0
        target=epsilon*(1.0-MARGIN)
        if cert>target and cert>0:
            scale=target/cert
            x_safe=x_result*scale
            probs,theta=deploy_from_logits(x_safe,len(vertices),active,ids,weights,bench.loss.shape[1])
            z=vertex_probabilities(theta,active,bench.loss.shape[1])
            cert,bx,by,waxis,wedge=rev.projective_audit(z,n,2)
        else:
            x_safe=x_result
        util=base.utility(bench.prior,bench.loss,probs)
        row={
            "benchmark":bench.name,"epsilon":epsilon,"angle_index":ai,
            "budget_angle_deg":math.degrees(theta_angle),"beta_x":beta[0],"beta_y":beta[1],
            "active_outputs":len(active),"utility":util,"solver_success":bool(rout["success"]),
            "solver_status":int(rout["status"]),"solver_message":str(rout["message"]),"iterations":int(rout["nit"]),
            "solver_timed_out":bool(rout.get("timed_out",False)),
            "solve_seconds":elapsed,"linear_constraint_max_violation":max_violation,
            "safety_logit_scale":scale,"projective_epsilon":cert,"projective_ratio":cert/epsilon,
            "audit_beta_x":bx,"audit_beta_y":by,"witness_axis":waxis,"witness_edge":wedge,
            "gradient_inf_norm":float(np.max(np.abs(objective_and_gradient(x_safe,len(vertices),active,ids,weights,bench.prior,bench.loss)[1]))),
        }
        angle_rows.append(row)
        if cert<=epsilon+1e-9 and (best is None or util<best[0]-1e-12):
            best=(util,x_safe,z,row,rout)
        previous=x_safe
        print(bench.name,epsilon,ai,row['budget_angle_deg'],util,rout["success"],cert/epsilon,elapsed,flush=True)
    if best is None:
        raise RuntimeError("no certified local solution")
    util,x,z,row,rout=best
    pd.DataFrame(angle_rows).to_csv(RESULTS/f"projective_aipo_angles_{bench.name}_eps{epsilon:.1f}.csv",index=False)
    # Canonical deployed representation: the authenticated active mask is
    # serialized and every output outside it is exactly zero.
    inactive = np.ones(z.shape[1], dtype=bool)
    inactive[active] = False
    z[:, inactive] = 0.0
    if np.any(z[:, active] <= 0.0) or np.any(z[:, inactive] != 0.0):
        raise RuntimeError("projective support canonicalization failed")
    base.save_mechanism(
        MECH / f"revision_{bench.name}_p2_eps{epsilon:.1f}_AIPO-Projective-Local_n{n}.npz",
        z,
        representation="projective-orthotope",
        vertices=np.asarray(vertices, dtype=float),
        active_outputs=np.asarray(active, dtype=np.int64),
        benchmark=bench.name,
        p=2,
        epsilon=float(epsilon),
        method="AIPO-Projective-Local",
    )
    summary=dict(row)
    summary.update({
        "method":"AIPO-Projective-Local","utility":util,
        "total_angle_solve_seconds":perf_counter()-total_start,
        "angles_searched":PROJECTIVE_ANGLES,
        "variables":len(x),"constraints":constraint_matrix(len(vertices),len(active),n,(epsilon,epsilon))[0].shape[0],
        "notes":"best independently privacy-verified SLSQP local solution found over 19 projective budget angles; not an optimality certificate",
    })
    return summary


def run(force: bool = False, networks: tuple[str, ...] | None = None,
        epsilons: tuple[float, ...] = EPS_SET):
    path = RESULTS / "revision_projective_aipo_optimization.csv"
    networks = base.NETWORKS if networks is None else networks
    selected = {(name, round(float(eps), 6)) for name in networks for eps in epsilons}
    if path.exists():
        old_df = pd.read_csv(path)
        if force:
            keep = [
                (row.benchmark, round(float(row.epsilon), 6)) not in selected
                for row in old_df.itertuples()
            ]
            old = old_df.loc[keep].to_dict("records")
        else:
            old = old_df.to_dict("records")
    else:
        old = []
    done = {(r["benchmark"], round(float(r["epsilon"]), 6)) for r in old}
    rows = list(old)
    for name in networks:
        bench = base.build_benchmark(name)
        for eps in epsilons:
            key = (name, round(float(eps), 6))
            if key in done:
                continue
            rec = solve_one(bench, float(eps))
            rows.append(rec)
            pd.DataFrame(rows).sort_values(["benchmark", "epsilon"]).to_csv(path, index=False)
            print("BEST", rec, flush=True)
    return pd.DataFrame(rows)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--network", choices=base.NETWORKS + ("all",), default="all")
    parser.add_argument("--epsilon", type=float, default=0.8)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    networks = base.NETWORKS if args.network == "all" else (args.network,)
    run(force=args.force, networks=networks, epsilons=(args.epsilon,))
